"""
Day 15-16: 全链路可观测性引擎（OpenTelemetry / Langfuse 风格的本地 SQLite Tracing）

大白话核心设计（面试可观测性高频考点）：
1. 两级追踪模型：
   - Trace：一次完整用户研究任务（绑定 thread_id 与 user_id），汇总端到端耗时、总 Token、缓存命中率、美元成本与失败归因。
   - Span ：Trace 内部每一道工序（node 状态节点 / llm 模型推理 / tool 工具调用），通过 parent_span_id 串联成完整调用树与瀑布流。
2. 零侵入 ContextVar 透传：
   - 利用 Python 标准库 contextvars 隐式传递当前 trace_id 与 parent_span_id，无需把 trace 参数污染到所有业务函数签名；
   - 配合 ThreadPoolExecutor 时使用 copy_context().run(...) 跨线程透传，保证并发工具调用不断链！
3. 精准成本核算与失败归因分类（Failure Taxonomy）：
   - 区分 input / cached_input（前缀缓存折扣）/ output Token，精确核算每次调用的美元成本；
   - 将异常标准化归类（llm_rate_limit / llm_unavailable / network_tls_error / tool_validation_error / tool_runtime_error / human_rejected 等），直接支撑第 3 周 Eval 评测与 P50/P95 延迟分析。
"""

from __future__ import annotations

import contextvars
import json
import math
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_TRACE_DB = DATA_DIR / "traces.db"

# 模型参考单价表（美元 / 百万 Token）：(input_per_1m, cached_input_per_1m, output_per_1m)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.025, 0.40),
    "gemini-3.5-flash": (0.30, 0.075, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.025, 0.40),
    "gemini-2.5-flash": (0.30, 0.075, 2.50),
    "gemini-embedding-001": (0.15, 0.15, 0.00),
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "deepseek-chat": (0.27, 0.07, 1.10),
}

_active_trace_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("active_trace_id", default=None)
_active_span_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("active_span_id", default=None)


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> float:
    """根据模型单价与前缀缓存命中情况，精准估算单次推理成本（USD）。"""
    key = (model or "").strip().lower()
    in_price, cache_price, out_price = MODEL_PRICING_USD_PER_1M.get(key, (0.15, 0.0375, 0.60))
    cached = max(0, min(cached_tokens, input_tokens))
    billable_in = max(0, input_tokens - cached)
    cost = (billable_in * in_price + cached * cache_price + max(0, output_tokens) * out_price) / 1_000_000.0
    return round(cost, 6)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 1)


class SpanHandle:
    """供上下文内动态写入 Token、模型名、成本、错误类型与自定义属性。"""

    def __init__(self, span_id: str, trace_id: str) -> None:
        self.span_id = span_id
        self.trace_id = trace_id
        self.model: str = ""
        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.cached_tokens: int = 0
        self.cost_usd: float = 0.0
        self.status: str = "ok"
        self.error_category: str = ""
        self.error_message: str = ""
        self.attributes: dict[str, Any] = {}

    def set_llm_usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
    ) -> None:
        self.model = model
        self.input_tokens = int(input_tokens or 0)
        self.output_tokens = int(output_tokens or 0)
        self.cached_tokens = int(cached_tokens or 0)
        self.cost_usd = estimate_cost_usd(
            model=model,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_tokens=self.cached_tokens,
        )

    def mark_error(self, category: str, message: str) -> None:
        self.status = "error"
        self.error_category = category
        self.error_message = message[:500]


class TraceStore:
    """线程安全的本地 SQLite 全链路追踪存储与聚合查询引擎。"""

    def __init__(self, db_path: Path = DEFAULT_TRACE_DB) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    thread_id TEXT,
                    user_id TEXT,
                    name TEXT,
                    user_query TEXT,
                    status TEXT,
                    started_at TEXT,
                    ended_at TEXT,
                    start_ts REAL,
                    duration_ms REAL DEFAULT 0,
                    total_input_tokens INTEGER DEFAULT 0,
                    total_output_tokens INTEGER DEFAULT 0,
                    total_cached_tokens INTEGER DEFAULT 0,
                    total_cost_usd REAL DEFAULT 0,
                    error_category TEXT DEFAULT '',
                    metadata_json TEXT DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS spans (
                    span_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    span_type TEXT NOT NULL,
                    name TEXT NOT NULL,
                    status TEXT DEFAULT 'ok',
                    started_at TEXT,
                    start_offset_ms REAL DEFAULT 0,
                    duration_ms REAL DEFAULT 0,
                    model TEXT DEFAULT '',
                    input_tokens INTEGER DEFAULT 0,
                    output_tokens INTEGER DEFAULT 0,
                    cached_tokens INTEGER DEFAULT 0,
                    cost_usd REAL DEFAULT 0,
                    error_category TEXT DEFAULT '',
                    error_message TEXT DEFAULT '',
                    attributes_json TEXT DEFAULT '{}',
                    FOREIGN KEY(trace_id) REFERENCES traces(trace_id)
                );

                CREATE INDEX IF NOT EXISTS idx_traces_thread ON traces(thread_id);
                CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);
                """
            )

    def find_trace_by_thread(self, thread_id: str) -> str | None:
        """用于 LangGraph HITL 恢复时按 thread_id 自动续接同一条 Trace。"""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT trace_id FROM traces WHERE thread_id = ? ORDER BY start_ts DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
            return str(row["trace_id"]) if row else None

    def start_or_resume_trace(
        self,
        name: str,
        user_id: str = "director_chen",
        thread_id: str = "",
        user_query: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """新建 Trace；若相同 thread_id 已存在则续接原 Trace（适配 HITL 挂起恢复）。"""
        if thread_id:
            existing = self.find_trace_by_thread(thread_id)
            if existing:
                with self._lock, self._connect() as conn:
                    conn.execute("UPDATE traces SET status = 'running' WHERE trace_id = ?", (existing,))
                return existing

        trace_id = f"tr_{uuid.uuid4().hex[:10]}"
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        now_ts = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO traces (
                    trace_id, thread_id, user_id, name, user_query, status,
                    started_at, start_ts, metadata_json
                ) VALUES (?, ?, ?, ?, ?, 'running', ?, ?, ?)
                """,
                (
                    trace_id,
                    thread_id,
                    user_id,
                    name,
                    user_query,
                    now_iso,
                    now_ts,
                    json.dumps(metadata or {}, ensure_ascii=False),
                ),
            )
        return trace_id

    def finish_trace(
        self,
        trace_id: str,
        status: str = "completed",
        error_category: str = "",
    ) -> None:
        """汇总该 Trace 下所有 Span 的 Token、成本与墙钟耗时。"""
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        now_ts = time.time()
        with self._lock, self._connect() as conn:
            t_row = conn.execute(
                "SELECT start_ts FROM traces WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()
            if not t_row:
                return
            agg = conn.execute(
                """
                SELECT
                    COALESCE(SUM(input_tokens), 0) AS in_tok,
                    COALESCE(SUM(output_tokens), 0) AS out_tok,
                    COALESCE(SUM(cached_tokens), 0) AS cache_tok,
                    COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                    COALESCE(SUM(CASE WHEN span_type = 'node' THEN duration_ms ELSE 0 END), 0.0) AS active_ms
                FROM spans WHERE trace_id = ?
                """,
                (trace_id,),
            ).fetchone()

            # 对跨人工审批长时间等待的任务，优先用节点活跃耗时反映系统真实执行延迟
            wall_ms = max(0.0, (now_ts - float(t_row["start_ts"])) * 1000.0)
            active_ms = float(agg["active_ms"] or 0.0)
            duration_ms = active_ms if active_ms > 0 else wall_ms

            conn.execute(
                """
                UPDATE traces
                SET status = ?, ended_at = ?, duration_ms = ?,
                    total_input_tokens = ?, total_output_tokens = ?,
                    total_cached_tokens = ?, total_cost_usd = ?,
                    error_category = CASE WHEN ? != '' THEN ? ELSE error_category END
                WHERE trace_id = ?
                """,
                (
                    status,
                    now_iso,
                    round(duration_ms, 1),
                    int(agg["in_tok"]),
                    int(agg["out_tok"]),
                    int(agg["cache_tok"]),
                    round(float(agg["cost_usd"]), 6),
                    error_category,
                    error_category,
                    trace_id,
                ),
            )

    @contextmanager
    def trace_context(
        self,
        name: str,
        user_id: str = "director_chen",
        thread_id: str = "",
        user_query: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[str]:
        trace_id = self.start_or_resume_trace(
            name=name,
            user_id=user_id,
            thread_id=thread_id,
            user_query=user_query,
            metadata=metadata,
        )
        tok_tr = _active_trace_id.set(trace_id)
        tok_sp = _active_span_id.set(None)
        try:
            yield trace_id
        except Exception as exc:
            self.finish_trace(trace_id, status="error", error_category=type(exc).__name__)
            raise
        finally:
            _active_span_id.reset(tok_sp)
            _active_trace_id.reset(tok_tr)

    @contextmanager
    def span(
        self,
        name: str,
        span_type: str,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        """自动挂接到当前活跃 Trace；若无活跃 Trace 则静默空跑，零侵入不影响单测脚本。"""
        trace_id = _active_trace_id.get()
        if not trace_id:
            yield SpanHandle(span_id="", trace_id="")
            return

        parent_id = _active_span_id.get()
        span_id = f"sp_{uuid.uuid4().hex[:10]}"
        handle = SpanHandle(span_id=span_id, trace_id=trace_id)
        if attributes:
            handle.attributes.update(attributes)

        started_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        start_wall = time.time()
        t0 = time.perf_counter()
        tok = _active_span_id.set(span_id)

        try:
            yield handle
        except Exception as exc:
            if handle.status == "ok":
                handle.mark_error(type(exc).__name__, str(exc))
            raise
        finally:
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            _active_span_id.reset(tok)
            with self._lock, self._connect() as conn:
                t_row = conn.execute("SELECT start_ts FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
                offset_ms = round(max(0.0, (start_wall - float(t_row["start_ts"])) * 1000.0), 1) if t_row else 0.0
                conn.execute(
                    """
                    INSERT INTO spans (
                        span_id, trace_id, parent_span_id, span_type, name, status,
                        started_at, start_offset_ms, duration_ms, model,
                        input_tokens, output_tokens, cached_tokens, cost_usd,
                        error_category, error_message, attributes_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        span_id,
                        trace_id,
                        parent_id,
                        span_type,
                        name,
                        handle.status,
                        started_iso,
                        offset_ms,
                        duration_ms,
                        handle.model,
                        handle.input_tokens,
                        handle.output_tokens,
                        handle.cached_tokens,
                        handle.cost_usd,
                        handle.error_category,
                        handle.error_message,
                        json.dumps(handle.attributes, ensure_ascii=False, default=str),
                    ),
                )

    # -------------------------------------------------------------------------
    # 可观测看板聚合查询 API
    # -------------------------------------------------------------------------

    def list_traces(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT t.*, (SELECT COUNT(*) FROM spans s WHERE s.trace_id = t.trace_id) AS span_count,
                       (SELECT COUNT(*) FROM spans s WHERE s.trace_id = t.trace_id AND s.status = 'error') AS error_span_count
                FROM traces t
                ORDER BY t.start_ts DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_trace_detail(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            t_row = conn.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
            if not t_row:
                return None
            s_rows = conn.execute(
                "SELECT * FROM spans WHERE trace_id = ? ORDER BY start_offset_ms ASC, rowid ASC",
                (trace_id,),
            ).fetchall()
            spans: list[dict[str, Any]] = []
            for r in s_rows:
                item = dict(r)
                try:
                    item["attributes"] = json.loads(item.pop("attributes_json", "{}") or "{}")
                except Exception:
                    item["attributes"] = {}
                spans.append(item)

            # 按 parent_span_id 做树形前序排序，保证父节点永远严格排在子节点前面
            by_id = {s["span_id"]: s for s in spans}
            children_map: dict[str | None, list[dict[str, Any]]] = {}
            for s in spans:
                pid = s["parent_span_id"] if s["parent_span_id"] in by_id else None
                children_map.setdefault(pid, []).append(s)
            for grp in children_map.values():
                grp.sort(key=lambda x: (float(x["start_offset_ms"] or 0.0), float(x["duration_ms"] or 0.0)))

            ordered_spans: list[dict[str, Any]] = []

            def _dfs(parent_id: str | None) -> None:
                for child in children_map.get(parent_id, []):
                    ordered_spans.append(child)
                    _dfs(child["span_id"])

            _dfs(None)

            trace_dict = dict(t_row)
            try:
                trace_dict["metadata"] = json.loads(trace_dict.pop("metadata_json", "{}") or "{}")
            except Exception:
                trace_dict["metadata"] = {}
            trace_dict["spans"] = ordered_spans
            return trace_dict

    def get_overview_metrics(self) -> dict[str, Any]:
        """汇总全局运维指标：总任务数、P50/P95 延迟、Token 与缓存命中率、累计美元成本与失败归因。"""
        with self._lock, self._connect() as conn:
            t_rows = conn.execute("SELECT * FROM traces").fetchall()
            err_rows = conn.execute(
                """
                SELECT error_category, COUNT(*) AS cnt
                FROM spans
                WHERE error_category != ''
                GROUP BY error_category
                ORDER BY cnt DESC
                """
            ).fetchall()
            model_rows = conn.execute(
                """
                SELECT model, COUNT(*) AS calls,
                       COALESCE(SUM(input_tokens), 0) AS in_tok,
                       COALESCE(SUM(output_tokens), 0) AS out_tok,
                       COALESCE(SUM(cached_tokens), 0) AS cache_tok,
                       COALESCE(SUM(cost_usd), 0.0) AS cost_usd,
                       COALESCE(AVG(duration_ms), 0.0) AS avg_ms
                FROM spans
                WHERE span_type = 'llm' AND model != ''
                GROUP BY model
                ORDER BY calls DESC
                """
            ).fetchall()

        total = len(t_rows)
        completed = sum(1 for r in t_rows if r["status"] in ("published", "completed", "waiting_approval"))
        durations = [float(r["duration_ms"]) for r in t_rows if float(r["duration_ms"] or 0) > 0]
        total_in = sum(int(r["total_input_tokens"] or 0) for r in t_rows)
        total_out = sum(int(r["total_output_tokens"] or 0) for r in t_rows)
        total_cached = sum(int(r["total_cached_tokens"] or 0) for r in t_rows)
        total_cost = round(sum(float(r["total_cost_usd"] or 0.0) for r in t_rows), 6)
        cache_rate = round((total_cached / total_in) * 100.0, 1) if total_in > 0 else 0.0

        return {
            "total_traces": total,
            "success_rate_pct": round((completed / total) * 100.0, 1) if total else 0.0,
            "p50_ms": percentile(durations, 50),
            "p95_ms": percentile(durations, 95),
            "avg_ms": round(sum(durations) / len(durations), 1) if durations else 0.0,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_cached_tokens": total_cached,
            "cache_hit_rate_pct": cache_rate,
            "total_cost_usd": total_cost,
            "avg_cost_usd": round(total_cost / total, 6) if total else 0.0,
            "error_taxonomy": [dict(r) for r in err_rows],
            "model_breakdown": [
                {
                    "model": r["model"],
                    "calls": int(r["calls"]),
                    "input_tokens": int(r["in_tok"]),
                    "output_tokens": int(r["out_tok"]),
                    "cached_tokens": int(r["cache_tok"]),
                    "cost_usd": round(float(r["cost_usd"]), 6),
                    "avg_ms": round(float(r["avg_ms"]), 1),
                }
                for r in model_rows
            ],
        }


# 全局默认 Tracer 单例（支持无侵入埋点）
default_tracer = TraceStore()
