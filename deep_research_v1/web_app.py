"""
Day 14: Enterprise Deep Research Agent V1 —— FastAPI + SSE 可视化交互后端服务

核心接口：
- GET  /                         返回单页可视化工作台（零前端构建依赖）
- POST /api/research/stream      启动新研究任务，通过 SSE 实时推送 7 节点流转进度与 HITL 审批挂起事件
- POST /api/research/resume      携带 thread_id 与人工审批决定（approve / revise / reject），断点恢复执行
- GET  /api/memories             查询指定 user_id 的长期记忆（多租户隔离）
- POST /api/memories/ingest      直接输入偏好或规则，实时执行 ADD / UPDATE / SKIP 归并
- DELETE /api/memories/{id}      单条记忆删除（用户遗忘权）
- POST /api/memories/reset_demo  一键初始化/重置演示记忆（含无关噪声测试项）

运行方式：
    pip install fastapi uvicorn
    python -m deep_research_v1.web_app
然后在浏览器打开 http://127.0.0.1:8000
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from deep_research_v1.graph import build_research_graph
from deep_research_v1.llm_client import ResilientLLMClient
from deep_research_v1.memory_store import LongTermMemoryStore
from deep_research_v1.rag_engine import HybridRAGEngine
from deep_research_v1.tracing import default_tracer

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
STATIC_TRACES = Path(__file__).resolve().parent / "static" / "traces.html"

app = FastAPI(title="Enterprise Deep Research Agent V1", version="1.0.0")


# =============================================================================
# 延迟单例服务容器（共享同一个 MemorySaver Checkpoint 与向量缓存）
# =============================================================================


class ServiceRuntime:
    def __init__(self) -> None:
        self.llm: ResilientLLMClient | None = None
        self.rag: HybridRAGEngine | None = None
        self.memory: LongTermMemoryStore | None = None
        self.graph: Any = None
        self._lock = threading.Lock()

    def ensure_ready(self) -> None:
        if self.graph is not None:
            return
        with self._lock:
            if self.graph is not None:
                return
            self.llm = ResilientLLMClient()
            self.rag = HybridRAGEngine(llm=self.llm)
            self.memory = LongTermMemoryStore(llm=self.llm)
            self.graph = build_research_graph(
                llm=self.llm,
                rag_engine=self.rag,
                memory_store=self.memory,
            )


runtime = ServiceRuntime()


# =============================================================================
# Pydantic 请求模型
# =============================================================================


class StartResearchRequest(BaseModel):
    user_id: str = Field(default="director_chen", min_length=1)
    query: str = Field(..., min_length=2)


class ResumeApprovalRequest(BaseModel):
    thread_id: str = Field(..., min_length=3)
    decision: str = Field(..., pattern="^(approve|revise|reject)$")
    feedback: str = Field(default="")
    save_rule: bool = Field(default=False)


class IngestMemoryRequest(BaseModel):
    user_id: str = Field(default="director_chen", min_length=1)
    text: str = Field(..., min_length=2)


# =============================================================================
# SSE 通用事件流桥接器（后台线程跑 LangGraph，异步队列实时推给浏览器）
# =============================================================================


def _sse_line(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


def _stream_graph_execution(
    input_or_cmd: Any,
    thread_id: str,
    user_id: str = "director_chen",
    user_query: str = "",
) -> StreamingResponse:
    runtime.ensure_ready()
    q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    config = {"configurable": {"thread_id": thread_id}}
    t0 = time.perf_counter()

    def _worker() -> None:
        try:
            with default_tracer.trace_context(
                name="deep_research_v1",
                user_id=user_id,
                thread_id=thread_id,
                user_query=user_query,
            ) as trace_id:
                q.put({"type": "session_started", "thread_id": thread_id, "trace_id": trace_id})
                for update in runtime.graph.stream(input_or_cmd, config=config, stream_mode="updates"):
                    if not isinstance(update, dict):
                        continue
                    for node_name, node_data in update.items():
                        if node_name == "__interrupt__":
                            continue
                        q.put(
                            {
                                "type": "node_update",
                                "node": node_name,
                                "elapsed_sec": round(time.perf_counter() - t0, 2),
                                "data": node_data if isinstance(node_data, dict) else {},
                            }
                        )

                snapshot = runtime.graph.get_state(config)
                if snapshot.next:
                    default_tracer.finish_trace(trace_id, status="waiting_approval")
                    interrupt_val: Any = {}
                    if snapshot.tasks and snapshot.tasks[0].interrupts:
                        interrupt_val = snapshot.tasks[0].interrupts[0].value
                    q.put(
                        {
                            "type": "approval_required",
                            "thread_id": thread_id,
                            "trace_id": trace_id,
                            "elapsed_sec": round(time.perf_counter() - t0, 2),
                            "payload": interrupt_val,
                        }
                    )
                else:
                    vals = snapshot.values or {}
                    final_status = vals.get("final_status", "completed")
                    err_cat = ""
                    if final_status == "rejected_by_human":
                        err_cat = "human_rejected"
                    elif final_status == "blocked_by_guardrail":
                        err_cat = str(vals.get("guardrail_category") or "guardrail_blocked")
                    default_tracer.finish_trace(trace_id, status=final_status, error_category=err_cat)
                    q.put(
                        {
                            "type": "completed",
                            "thread_id": thread_id,
                            "trace_id": trace_id,
                            "elapsed_sec": round(time.perf_counter() - t0, 2),
                            "final_status": final_status,
                            "published_file": vals.get("published_file", ""),
                            "draft_report": vals.get("draft_report", ""),
                            "citations_hit": vals.get("citations_hit", []),
                            "saved_memory_ops": vals.get("saved_memory_ops", []),
                        }
                    )
        except Exception as exc:
            q.put({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    async def _event_gen():
        while True:
            item = await asyncio.to_thread(q.get)
            if item is None:
                break
            yield _sse_line(item)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _format_memories_api(user_id: str) -> list[dict[str, Any]]:
    assert runtime.memory is not None
    items = runtime.memory.list_memories(user_id)
    return [
        {
            "memory_id": m.memory_id,
            "user_id": m.user_id,
            "category": m.category,
            "content": m.content,
            "importance": m.importance,
            "source": m.source,
            "updated_at": m.updated_at,
            "hit_count": m.hit_count,
        }
        for m in items
    ]


# =============================================================================
# 路由定义
# =============================================================================


@app.get("/")
def serve_home() -> FileResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="前端页面 static/index.html 不存在")
    return FileResponse(STATIC_INDEX)


@app.get("/traces")
def serve_traces_page() -> FileResponse:
    if not STATIC_TRACES.exists():
        raise HTTPException(status_code=404, detail="监控看板页面 static/traces.html 不存在")
    return FileResponse(STATIC_TRACES)


@app.get("/api/traces/summary")
def get_traces_summary() -> dict[str, Any]:
    return default_tracer.get_overview_metrics()


@app.get("/api/traces")
def get_traces_list(limit: int = Query(default=30, ge=1, le=200)) -> dict[str, Any]:
    return {"items": default_tracer.list_traces(limit=limit)}


@app.get("/api/traces/{trace_id}")
def get_trace_by_id(trace_id: str) -> dict[str, Any]:
    detail = default_tracer.get_trace_detail(trace_id)
    if not detail:
        raise HTTPException(status_code=404, detail="未找到对应的 Trace 记录")
    return detail


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    runtime.ensure_ready()
    assert runtime.rag is not None
    return {
        "status": "ok",
        "chunks_loaded": len(runtime.rag.chunks),
        "embed_model": runtime.rag.vector.active_model,
    }


@app.post("/api/research/stream")
def start_research_stream(req: StartResearchRequest) -> StreamingResponse:
    thread_id = f"research-{uuid.uuid4().hex[:8]}"
    return _stream_graph_execution(
        {"user_id": req.user_id.strip(), "user_query": req.query.strip()},
        thread_id=thread_id,
        user_id=req.user_id.strip(),
        user_query=req.query.strip(),
    )


@app.post("/api/research/resume")
def resume_research_stream(req: ResumeApprovalRequest) -> StreamingResponse:
    resume_payload = {
        "decision": req.decision,
        "feedback": req.feedback.strip(),
        "save_rule": req.save_rule,
    }
    return _stream_graph_execution(Command(resume=resume_payload), thread_id=req.thread_id)


@app.get("/api/memories")
def get_memories(user_id: str = Query(default="director_chen")) -> dict[str, Any]:
    runtime.ensure_ready()
    return {"user_id": user_id, "items": _format_memories_api(user_id)}


@app.post("/api/memories/ingest")
def ingest_memory(req: IngestMemoryRequest) -> dict[str, Any]:
    runtime.ensure_ready()
    assert runtime.memory is not None
    ops = runtime.memory.extract_and_consolidate(
        user_id=req.user_id.strip(),
        interaction_text=req.text.strip(),
        source="web_ui_manual",
    )
    return {
        "user_id": req.user_id.strip(),
        "operations": ops,
        "items": _format_memories_api(req.user_id.strip()),
    }


@app.delete("/api/memories/{memory_id}")
def delete_memory_item(memory_id: str, user_id: str = Query(default="director_chen")) -> dict[str, Any]:
    runtime.ensure_ready()
    assert runtime.memory is not None
    ok = runtime.memory.delete_memory(user_id=user_id, memory_id=memory_id)
    if not ok:
        raise HTTPException(status_code=404, detail="未找到对应的记忆条目")
    return {"deleted": memory_id, "items": _format_memories_api(user_id)}


@app.post("/api/memories/reset_demo")
def reset_demo_memories(user_id: str = Query(default="director_chen")) -> dict[str, Any]:
    """为演示账号一键还原标准测试记忆（含偏好、审批规则、历史结论与 1 条无关噪声）。"""
    runtime.ensure_ready()
    assert runtime.memory is not None
    runtime.memory.clear_user(user_id)
    if user_id == "director_chen":
        runtime.memory.add_manual_memory(
            user_id=user_id,
            category="preference",
            content="用户是华南区销售总监陈明，高管汇报要求结论先行、使用简洁项目符号替代表格，总字数控制在 500 字以内。",
            importance=5,
            source="demo_seed",
        )
        runtime.memory.add_manual_memory(
            user_id=user_id,
            category="rule",
            content="复盘华南区经营情况时，必须同步拉上华东区 Q3 营收和 NDR 做参照对比。",
            importance=5,
            source="demo_seed",
        )
        runtime.memory.add_manual_memory(
            user_id=user_id,
            category="episodic",
            content="2026-Q3 大模型算力头号烧钱模块是智能合同长文档审查模块，单季耗资 185 万元（占总推理费 54.4%）。",
            importance=4,
            source="demo_seed",
        )
        runtime.memory.add_manual_memory(
            user_id=user_id,
            category="episodic",
            content="2026-Q2 行政部采购了 3 台彩色激光打印机，总花费 3.2 万元，供应商为深圳办公佳。",
            importance=2,
            source="demo_seed_noise",
        )
    return {"user_id": user_id, "items": _format_memories_api(user_id)}


if __name__ == "__main__":
    import uvicorn

    print("=" * 72)
    print("正在启动 Enterprise Deep Research Agent V1 Web 工作台...")
    print("研究工作台：http://127.0.0.1:8000")
    print("监控看板  ：http://127.0.0.1:8000/traces")
    print("=" * 72)
    uvicorn.run("deep_research_v1.web_app:app", host="127.0.0.1", port=8000, reload=False)
