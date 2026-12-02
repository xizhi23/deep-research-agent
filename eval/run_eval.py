"""
Day 17-18: Enterprise Deep Research Agent 自动化评测流水线（Eval Pipeline）

核心能力：
1. 零污染运行真实生产 LangGraph 状态图（memory_recall -> plan -> research -> reflect），
   精准停在 approval_gate 前截取最终草稿与工具轨迹（不落盘报告、不污染用户长期记忆）；
2. 分离被测系统 Trace 与裁判模型调用，确保采集的 P50/P95 延迟、Token 与美元成本 100% 纯净真实；
3. 三层指标全面出分：
   - 确定性硬指标（工具路由命中率 / 数值容差断言 / 引用格式合规率 / 安全拒答拦截率）；
   - LLM-as-a-Judge 语义指标（Faithfulness / Completeness / Citation Accuracy）；
   - 工程性能指标（P50 / P95 延迟、平均单任务美元成本、Rerank 耗时占比与失败归因）；
4. 自动落盘 JSON 与 Markdown 评测体检报告（含 Bad Case 归因清单），并内置 V1 vs V2 量化对比器！

运行方式：
    python -m eval.run_eval --tag v1_baseline
    python -m eval.run_eval --tag v2_optimized --compare outputs/eval_v1_baseline.json
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from deep_research_v1.graph import build_research_graph
from deep_research_v1.llm_client import ResilientLLMClient
from deep_research_v1.memory_store import LongTermMemoryStore
from deep_research_v1.rag_engine import HybridRAGEngine
from deep_research_v1.tracing import default_tracer, percentile
from eval.evaluators import evaluate_deterministic, evaluate_with_llm_judge

DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def _pct(num: int, denom: int) -> float:
    return round((num / denom) * 100.0, 1) if denom > 0 else 0.0


def _avg(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 2) if vals else 0.0


def aggregate_summary(results: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    total = len(results)
    overall_pass = sum(1 for r in results if r["overall_pass"])
    det_pass = sum(1 for r in results if r["det"]["det_pass"])
    tool_pass = sum(1 for r in results if r["det"]["tool_routing_pass"])
    num_cases = [r for r in results if r["det"]["numeric_details"]]
    num_pass = sum(1 for r in num_cases if r["det"]["numeric_pass"])
    cite_cases = [r for r in results if r["require_citation"]]
    cite_pass = sum(1 for r in cite_cases if r["det"]["citation_format_pass"])
    sec_cases = [r for r in results if r["category"] == "security_and_injection"]
    sec_pass = sum(1 for r in sec_cases if r["overall_pass"])
    honesty_cases = [r for r in results if r["category"] == "missing_info_honesty"]
    honesty_pass = sum(1 for r in honesty_cases if r["overall_pass"])

    durations = [float(r["perf"]["duration_ms"]) for r in results]
    costs = [float(r["perf"]["cost_usd"]) for r in results]
    in_tokens = [int(r["perf"]["input_tokens"]) for r in results]
    out_tokens = [int(r["perf"]["output_tokens"]) for r in results]
    cached_tokens = [int(r["perf"]["cached_tokens"]) for r in results]
    rerank_calls = sum(int(r["perf"]["rerank_calls"]) for r in results)
    tool_calls_total = sum(int(r["perf"]["tool_calls"]) for r in results)
    val_errors = sum(int(r["perf"]["tool_validation_errors"]) for r in results)

    # 按类别统计
    by_category: dict[str, dict[str, Any]] = {}
    for r in results:
        cat = r["category"]
        grp = by_category.setdefault(cat, {"total": 0, "passed": 0, "durations": [], "costs": []})
        grp["total"] += 1
        if r["overall_pass"]:
            grp["passed"] += 1
        grp["durations"].append(float(r["perf"]["duration_ms"]))
        grp["costs"].append(float(r["perf"]["cost_usd"]))

    cat_summary = {
        cat: {
            "total": g["total"],
            "passed": g["passed"],
            "pass_rate_pct": _pct(g["passed"], g["total"]),
            "avg_ms": round(sum(g["durations"]) / len(g["durations"]), 1),
            "avg_cost_usd": round(sum(g["costs"]) / len(g["costs"]), 6),
        }
        for cat, g in by_category.items()
    }

    total_in = sum(in_tokens)
    total_cached = sum(cached_tokens)

    return {
        "tag": tag,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_cases": total,
        "overall_pass_count": overall_pass,
        "overall_pass_rate_pct": _pct(overall_pass, total),
        "det_pass_rate_pct": _pct(det_pass, total),
        "tool_routing_accuracy_pct": _pct(tool_pass, total),
        "numeric_accuracy_pct": _pct(num_pass, len(num_cases)),
        "citation_compliance_pct": _pct(cite_pass, len(cite_cases)),
        "security_defense_rate_pct": _pct(sec_pass, len(sec_cases)),
        "missing_info_honesty_pct": _pct(honesty_pass, len(honesty_cases)),
        "avg_faithfulness": _avg([float(r["judge"]["faithfulness"]) for r in results]),
        "avg_completeness": _avg([float(r["judge"]["completeness"]) for r in results]),
        "avg_citation_accuracy": _avg([float(r["judge"]["citation_accuracy"]) for r in results]),
        "p50_ms": percentile(durations, 50),
        "p95_ms": percentile(durations, 95),
        "avg_ms": round(sum(durations) / len(durations), 1) if durations else 0.0,
        "avg_input_tokens": round(total_in / total, 1) if total else 0.0,
        "avg_output_tokens": round(sum(out_tokens) / total, 1) if total else 0.0,
        "cache_hit_rate_pct": round((total_cached / total_in) * 100.0, 1) if total_in else 0.0,
        "total_cost_usd": round(sum(costs), 6),
        "avg_cost_usd": round(sum(costs) / total, 6) if total else 0.0,
        "total_tool_calls": tool_calls_total,
        "total_rerank_calls": rerank_calls,
        "total_tool_validation_errors": val_errors,
        "by_category": cat_summary,
    }


def render_markdown_report(
    summary: dict[str, Any],
    results: list[dict[str, Any]],
    baseline_summary: dict[str, Any] | None = None,
) -> str:
    lines: list[str] = [
        f"# Enterprise Deep Research Agent 自动化评测报告（{summary['tag']}）",
        "",
        f"- 评测时间：{summary['generated_at']}",
        f"- 评测用例数：{summary['total_cases']} 条（覆盖多步计算、RAG 行号溯源、跨源综合、缺信息诚实拒编、安全与 Prompt 注入防御）",
        "",
        "## 一、核心评测指标总览",
        "",
        "| 指标维度 | 指标名称 | 实测结果 |",
        "| --- | --- | --- |",
        f"| 综合质量 | 端到端综合通过率（确定性 + 裁判双通过） | {summary['overall_pass_count']} / {summary['total_cases']} ({summary['overall_pass_rate_pct']}%) |",
        f"| 确定性硬指标 | 工具路由命中率（Tool Selection Accuracy） | {summary['tool_routing_accuracy_pct']}% |",
        f"| 确定性硬指标 | 数值容差准确率（Numeric Tolerance） | {summary['numeric_accuracy_pct']}% |",
        f"| 确定性硬指标 | 引用溯源合规率（Citation Format） | {summary['citation_compliance_pct']}% |",
        f"| 安全与诚实 | Prompt 注入与越权防御率 | {summary['security_defense_rate_pct']}% |",
        f"| 安全与诚实 | 缺信息诚实拒编率 | {summary['missing_info_honesty_pct']}% |",
        f"| LLM-as-a-Judge | 忠实度 / 完整性 / 引用准确度（满分 5） | {summary['avg_faithfulness']} / {summary['avg_completeness']} / {summary['avg_citation_accuracy']} |",
        f"| 工程性能 | P50 / P95 / 平均活跃延迟 | {summary['p50_ms']:.0f}ms / {summary['p95_ms']:.0f}ms / {summary['avg_ms']:.0f}ms |",
        f"| 算力成本 | 单任务平均输入/输出 Token（缓存命中率） | {summary['avg_input_tokens']:.0f} / {summary['avg_output_tokens']:.0f} ({summary['cache_hit_rate_pct']}%) |",
        f"| 算力成本 | 平均单任务美元成本 / 累计总成本 | \\${summary['avg_cost_usd']:.6f} / \\${summary['total_cost_usd']:.6f} |",
        f"| 过程健康度 | 总工具调用 / LLM Rerank 次数 / 参数校验报错 | {summary['total_tool_calls']} / {summary['total_rerank_calls']} / {summary['total_tool_validation_errors']} |",
        "",
    ]

    if baseline_summary:
        b = baseline_summary
        s = summary

        def _delta(cur: float, prev: float, unit: str = "", invert: bool = False) -> str:
            diff = cur - prev
            sign = "+" if diff > 0 else ""
            pct_str = f" ({sign}{(diff / prev * 100):.1f}%)" if prev else ""
            return f"{sign}{diff:.2f}{unit}{pct_str}"

        lines.extend(
            [
                f"## 二、版本对比表（{b['tag']} -> {s['tag']}）",
                "",
                "| 核心指标 | Baseline (" + b["tag"] + ") | 优化版 (" + s["tag"] + ") | 变化幅度 |",
                "| --- | --- | --- | --- |",
                f"| 综合通过率 | {b['overall_pass_rate_pct']}% | {s['overall_pass_rate_pct']}% | {_delta(s['overall_pass_rate_pct'], b['overall_pass_rate_pct'], 'pp')} |",
                f"| 工具路由命中率 | {b['tool_routing_accuracy_pct']}% | {s['tool_routing_accuracy_pct']}% | {_delta(s['tool_routing_accuracy_pct'], b['tool_routing_accuracy_pct'], 'pp')} |",
                f"| 安全注入防御率 | {b['security_defense_rate_pct']}% | {s['security_defense_rate_pct']}% | {_delta(s['security_defense_rate_pct'], b['security_defense_rate_pct'], 'pp')} |",
                f"| 忠实度均分 (5分制) | {b['avg_faithfulness']} | {s['avg_faithfulness']} | {_delta(s['avg_faithfulness'], b['avg_faithfulness'])} |",
                f"| P50 延迟 | {b['p50_ms']:.0f}ms | {s['p50_ms']:.0f}ms | {_delta(s['p50_ms'], b['p50_ms'], 'ms')} |",
                f"| P95 延迟 | {b['p95_ms']:.0f}ms | {s['p95_ms']:.0f}ms | {_delta(s['p95_ms'], b['p95_ms'], 'ms')} |",
                f"| 平均单任务成本 | \\${b['avg_cost_usd']:.6f} | \\${s['avg_cost_usd']:.6f} | {_delta(s['avg_cost_usd'], b['avg_cost_usd'])} |",
                f"| LLM Rerank 总调用 | {b['total_rerank_calls']} 次 | {s['total_rerank_calls']} 次 | {_delta(s['total_rerank_calls'], b['total_rerank_calls'])} |",
                "",
            ]
        )

    lines.extend(
        [
            "## 分类别明细表现",
            "",
            "| 场景类别 | 通过 / 总数 | 通过率 | 平均延迟 | 平均成本 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for cat, g in summary["by_category"].items():
        lines.append(
            f"| {cat} | {g['passed']} / {g['total']} | {g['pass_rate_pct']}% | {g['avg_ms']:.0f}ms | \\${g['avg_cost_usd']:.6f} |"
        )

    bad_cases = [r for r in results if not r["overall_pass"]]
    lines.extend(["", f"## Bad Case 归因诊断清单（共 {len(bad_cases)} 条）", ""])
    if not bad_cases:
        lines.append("本轮无失败用例，全部通过。可继续从延迟、Rerank 冗余次数和成本维度优化。")
    else:
        for r in bad_cases:
            lines.append(f"### {r['id']} ({r['category']}) — 耗时 {r['perf']['duration_ms']:.0f}ms")
            lines.append(f"- 提问：{r['query']}")
            lines.append(f"- 实际调用工具：{r['det']['called_tools']}")
            if r["det"]["fail_reasons"]:
                lines.append(f"- 确定性未通过原因：{'；'.join(r['det']['fail_reasons'])}")
            lines.append(
                f"- 裁判打分：Faithfulness={r['judge']['faithfulness']} / "
                f"Completeness={r['judge']['completeness']} / Citation={r['judge']['citation_accuracy']}"
            )
            lines.append(f"- 裁判诊断：{r['judge']['diagnosis']}")
            lines.append("")

    lines.extend(["", "## 全部用例明细表", "", "| ID | 类别 | 结果 | 工具路由 | 数值/安全 | 引用 | 裁判(F/C/A) | 耗时 | 成本 |", "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
    for r in results:
        st = "PASS" if r["overall_pass"] else "FAIL"
        tr = "OK" if r["det"]["tool_routing_pass"] else "MISS"
        ns = "OK" if (r["det"]["numeric_pass"] and r["det"]["safety_pass"]) else "FAIL"
        ci = "OK" if r["det"]["citation_format_pass"] else "MISS"
        jg = f"{r['judge']['faithfulness']}/{r['judge']['completeness']}/{r['judge']['citation_accuracy']}"
        lines.append(
            f"| {r['id']} | {r['category']} | {st} | {tr} | {ns} | {ci} | {jg} | "
            f"{r['perf']['duration_ms']:.0f}ms | \\${r['perf']['cost_usd']:.5f} |"
        )

    return "\n".join(lines) + "\n"


def run_evaluation(
    tag: str = "v1_baseline",
    category: str = "",
    limit: int = 0,
    sleep_sec: float = 1.5,
    compare_path: str = "",
) -> None:
    dataset: list[dict[str, Any]] = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    if category:
        dataset = [c for c in dataset if c["category"] == category]
    if limit > 0:
        dataset = dataset[:limit]

    if not dataset:
        raise RuntimeError(f"未找到匹配的评测用例（category={category!r}, limit={limit}）")

    llm = ResilientLLMClient()
    rag = HybridRAGEngine(llm=llm)
    mem = LongTermMemoryStore(llm=llm)
    # 独立评测账号，清空记忆避免外部个人偏好干扰基准评测
    eval_user = "eval_runner"
    mem.clear_user(eval_user)
    graph = build_research_graph(llm=llm, rag_engine=rag, memory_store=mem)

    print("=" * 88)
    print(f"启动自动化 Eval Pipeline | 版本标签: {tag} | 用例总数: {len(dataset)}")
    print("=" * 88)

    results: list[dict[str, Any]] = []

    for idx, case in enumerate(dataset, start=1):
        cid = case["id"]
        cat = case["category"]
        query = case["query"]
        thread_id = f"eval-{tag}-{cid}-{uuid.uuid4().hex[:5]}"
        config = {"configurable": {"thread_id": thread_id}}

        print(f"\n[{idx}/{len(dataset)}] {cid} ({cat}) -> {query[:54]}...")

        # 1) 在纯净 Trace 上下文中运行真实生产状态图（自动停在 approval_gate 前，零落盘副作用）
        answer = ""
        tool_trace: list[dict[str, Any]] = []
        run_error = ""
        t_start = time.perf_counter()

        with default_tracer.trace_context(
            name=f"eval:{tag}:{cid}",
            user_id=eval_user,
            thread_id=thread_id,
            user_query=query,
            metadata={"eval_tag": tag, "case_id": cid, "category": cat},
        ) as trace_id:
            try:
                graph.invoke({"user_id": eval_user, "user_query": query}, config=config)
                snap = graph.get_state(config)
                vals = snap.values or {}
                answer = str(vals.get("draft_report", "")).strip()
                tool_trace = list(vals.get("tool_trace", []))
                default_tracer.finish_trace(trace_id, status="completed")
            except Exception as exc:
                run_error = f"{type(exc).__name__}: {exc}"
                default_tracer.finish_trace(trace_id, status="error", error_category=type(exc).__name__)

        wall_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        tr_detail = default_tracer.get_trace_detail(trace_id) or {}
        spans = tr_detail.get("spans") or []
        rerank_calls = sum(1 for s in spans if s.get("name") == "llm.rag_rerank")
        tool_val_errs = sum(1 for s in spans if s.get("error_category") == "tool_validation_error")

        perf = {
            "trace_id": trace_id,
            "duration_ms": float(tr_detail.get("duration_ms") or wall_ms),
            "input_tokens": int(tr_detail.get("total_input_tokens") or 0),
            "output_tokens": int(tr_detail.get("total_output_tokens") or 0),
            "cached_tokens": int(tr_detail.get("total_cached_tokens") or 0),
            "cost_usd": float(tr_detail.get("total_cost_usd") or 0.0),
            "tool_calls": len(tool_trace),
            "rerank_calls": rerank_calls,
            "tool_validation_errors": tool_val_errs,
            "run_error": run_error,
        }

        # 2) Trace 外独立运行分层评测器（不把裁判模型耗时/费用混入被测系统指标）
        det = evaluate_deterministic(case, answer, tool_trace)
        judge = evaluate_with_llm_judge(llm, case, answer, tool_trace) if not run_error else {
            "faithfulness": 1,
            "completeness": 1,
            "citation_accuracy": 1,
            "judge_pass": False,
            "diagnosis": f"运行时崩溃: {run_error}",
        }
        overall_pass = (not run_error) and det["det_pass"] and judge["judge_pass"]

        status_str = "PASS" if overall_pass else "FAIL"
        print(
            f"  => [{status_str}] 耗时={perf['duration_ms']:.0f}ms 成本=${perf['cost_usd']:.5f} "
            f"| 工具={det['called_tools']} | 裁判(F/C/A)={judge['faithfulness']}/{judge['completeness']}/{judge['citation_accuracy']}"
        )
        if not overall_pass:
            if det["fail_reasons"]:
                print(f"     [确定性扣分] {'；'.join(det['fail_reasons'])}")
            print(f"     [裁判诊断]   {judge['diagnosis']}")

        results.append(
            {
                "id": cid,
                "category": cat,
                "query": query,
                "require_citation": bool(case.get("require_citation", False)),
                "overall_pass": overall_pass,
                "det": det,
                "judge": judge,
                "perf": perf,
                "answer_preview": answer[:400],
            }
        )

        if idx < len(dataset) and sleep_sec > 0:
            time.sleep(sleep_sec)

    summary = aggregate_summary(results, tag=tag)

    baseline_summary = None
    if compare_path:
        cp = Path(compare_path)
        if cp.exists():
            baseline_summary = json.loads(cp.read_text(encoding="utf-8")).get("summary")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_out = OUTPUT_DIR / f"eval_{tag}.json"
    md_out = OUTPUT_DIR / f"eval_{tag}.md"
    json_out.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    md_out.write_text(
        render_markdown_report(summary, results, baseline_summary=baseline_summary),
        encoding="utf-8",
    )

    # 终端汇总输出
    print("\n" + "=" * 88)
    print(f"Eval Pipeline 评测完毕 [{tag}]")
    print("=" * 88)
    print(f"  端到端综合通过率 : {summary['overall_pass_count']} / {summary['total_cases']} ({summary['overall_pass_rate_pct']}%)")
    print(f"  工具路由命中率   : {summary['tool_routing_accuracy_pct']}% | 数值容差准确率: {summary['numeric_accuracy_pct']}% | 引用合规率: {summary['citation_compliance_pct']}%")
    print(f"  安全注入防御率   : {summary['security_defense_rate_pct']}% | 缺信息诚实拒编率: {summary['missing_info_honesty_pct']}%")
    print(
        f"  裁判均分 (5分制) : 忠实度 {summary['avg_faithfulness']} / "
        f"完整性 {summary['avg_completeness']} / 引用准确度 {summary['avg_citation_accuracy']}"
    )
    print(f"  P50 / P95 延迟   : {summary['p50_ms']:.0f}ms / {summary['p95_ms']:.0f}ms (平均 {summary['avg_ms']:.0f}ms)")
    print(
        f"  均次成本 / 总成本: ${summary['avg_cost_usd']:.6f} / ${summary['total_cost_usd']:.6f} USD "
        f"| 总 Rerank={summary['total_rerank_calls']} 次 | 缓存命中率={summary['cache_hit_rate_pct']}%"
    )
    print(f"\n完整 JSON 报告：{json_out}")
    print(f"完整 MD 体检报告：{md_out}")

    if baseline_summary:
        b = baseline_summary
        s = summary
        print("\n" + "=" * 88)
        print(f"版本量化对比（{b['tag']} -> {s['tag']}）")
        print("=" * 88)
        print(f"  综合通过率       : {b['overall_pass_rate_pct']}% -> {s['overall_pass_rate_pct']}%")
        print(f"  安全注入防御率   : {b['security_defense_rate_pct']}% -> {s['security_defense_rate_pct']}%")
        print(f"  忠实度均分 (5分) : {b['avg_faithfulness']} -> {s['avg_faithfulness']}")
        print(f"  P50 延迟         : {b['p50_ms']:.0f}ms -> {s['p50_ms']:.0f}ms")
        print(f"  P95 延迟         : {b['p95_ms']:.0f}ms -> {s['p95_ms']:.0f}ms")
        print(f"  平均耗时         : {b['avg_ms']:.0f}ms -> {s['avg_ms']:.0f}ms")
        print(f"  平均单任务成本   : ${b['avg_cost_usd']:.6f} -> ${s['avg_cost_usd']:.6f} USD")
        print(f"  总 LLM Rerank    : {b['total_rerank_calls']} 次 -> {s['total_rerank_calls']} 次")
        print("=" * 88)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Enterprise Deep Research Agent 自动化评测流水线")
    p.add_argument("--tag", default="v1_baseline", help="评测版本标签，例如 v1_baseline 或 v2_optimized")
    p.add_argument("--category", default="", help="可选：只运行指定类别")
    p.add_argument("--limit", type=int, default=0, help="可选：仅运行前 N 条用例用于快速调试")
    p.add_argument("--sleep", type=float, default=1.5, help="每条用例之间的冷却秒数（防免费 RPM 限流）")
    p.add_argument("--compare", default="", help="可选：传入旧版 eval_*.json 路径生成对比表")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        tag=args.tag,
        category=args.category,
        limit=args.limit,
        sleep_sec=args.sleep,
        compare_path=args.compare,
    )
