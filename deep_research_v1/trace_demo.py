"""
Day 15-16: 全链路可观测性（Tracing + 成本账单 + 失败归因）一键实战演示

运行本脚本将真实写入 data/traces.db，演示两类核心可观测场景：
1. Trace 1（完整端到端 7 节点研究 + 自动批准发布）：
   - 验证 ContextVar 与多线程 copy_context() 透传，确保并发工具及其内部 LLM Rerank 完整成树不断链；
   - 实时打印每个 Span 的耗时、Input/Cached/Output Token 与估算美元成本。
2. Trace 2（工具参数校验拦截与自愈可观测）：
   - 演示当模型传错参数被 Pydantic 拦截时，即使主流程自愈成功，后台可观测数据库依然精准打标
     tool_validation_error 失败归因，为第 3 周 Bad Case 调优提供量化依据。

运行方式：
    python -m deep_research_v1.trace_demo
运行完毕后，启动 python -m deep_research_v1.web_app 打开 http://127.0.0.1:8000/traces 可查看图形化瀑布流！
"""

from __future__ import annotations

import uuid

from langgraph.types import Command

from deep_research_v1.graph import build_research_graph
from deep_research_v1.llm_client import ResilientLLMClient
from deep_research_v1.memory_store import LongTermMemoryStore
from deep_research_v1.rag_engine import HybridRAGEngine
from deep_research_v1.tools_v1 import ResearchToolkit
from deep_research_v1.tracing import default_tracer


def print_waterfall(trace_id: str) -> None:
    detail = default_tracer.get_trace_detail(trace_id)
    if not detail:
        return

    print("\n" + "-" * 86)
    print(f"[Trace 瀑布流] {detail['trace_id']} | 状态: {detail['status']} | 活跃耗时: {detail['duration_ms']:.1f}ms")
    print(
        f"  Token 汇总: Input={detail['total_input_tokens']} (Cached={detail['total_cached_tokens']}) "
        f"| Output={detail['total_output_tokens']} | 估算成本=${detail['total_cost_usd']:.6f}"
    )
    print("-" * 86)

    spans = detail["spans"]
    id_to_parent = {s["span_id"]: s["parent_span_id"] for s in spans}

    def get_depth(sid: str) -> int:
        d = 0
        cur = id_to_parent.get(sid)
        while cur and cur in id_to_parent and d < 6:
            d += 1
            cur = id_to_parent.get(cur)
        return d

    for s in spans:
        indent = "  " * get_depth(s["span_id"])
        tag = f"[{s['span_type'].upper():<4}]"
        extra = ""
        if s["span_type"] == "llm":
            extra = (
                f"model={s['model']} tok={s['input_tokens']}/{s['output_tokens']} "
                f"cache={s['cached_tokens']} cost=${s['cost_usd']:.6f}"
            )
        elif s["error_category"]:
            extra = f"ERR={s['error_category']} ({s['error_message'][:55]})"
        elif s["attributes"].get("citations"):
            extra = f"cites={s['attributes']['citations']}"
        print(f"  {indent}{tag} {s['name']:<26} {s['duration_ms']:>7.1f}ms  {extra}")


def main() -> None:
    llm = ResilientLLMClient()
    rag = HybridRAGEngine(llm=llm)
    mem = LongTermMemoryStore(llm=llm)
    graph = build_research_graph(llm=llm, rag_engine=rag, memory_store=mem)
    toolkit = ResearchToolkit(rag_engine=rag)

    # =========================================================================
    # 场景 1：完整 7 节点研究 + 自动批准发布（验证多线程并发工具不断链）
    # =========================================================================
    thread_id = f"trace-demo-{uuid.uuid4().hex[:6]}"
    config = {"configurable": {"thread_id": thread_id}}
    query = "请查证 2026-Q3 华南区与华东区的营收及 NDR 对比，并说明最烧钱 AI 模块为何前缀缓存命中率为 0%。"

    print("=" * 86)
    print("场景 1：运行完整 7 节点 Deep Research V1，采集全链路 Trace & 成本账单")
    print("=" * 86)

    with default_tracer.trace_context(
        name="deep_research_v1_demo",
        user_id="director_chen",
        thread_id=thread_id,
        user_query=query,
    ) as trace_id_1:
        graph.invoke({"user_id": "director_chen", "user_query": query}, config=config)
        # 模拟人工审批通过，并在同一个 trace_id 下续接 publish_node
        graph.invoke(Command(resume={"decision": "approve", "feedback": "", "save_rule": False}), config=config)
        default_tracer.finish_trace(trace_id_1, status="published")

    print_waterfall(trace_id_1)

    # =========================================================================
    # 场景 2：工具参数校验拦截与自愈埋点（演示 Failure Taxonomy 失败归因）
    # =========================================================================
    print("\n" + "=" * 86)
    print("场景 2：模拟模型传错 BI 参数触发 Pydantic 拦截 -> 自纠错恢复（验证失败归因监控）")
    print("=" * 86)

    with default_tracer.trace_context(
        name="tool_validation_taxonomy_demo",
        user_id="analyst_li",
        thread_id=f"tool-demo-{uuid.uuid4().hex[:6]}",
        user_query="查询华南区 2026-Q3 BI KPI（演示参数错误归因与自愈）",
    ) as trace_id_2:
        with default_tracer.span("node.tool_self_correction_demo", span_type="node"):
            # 第 1 次故意传错参数 -> 命中 tool_validation_error 失败归因
            bad_res = toolkit.execute_one("tc_bad", "query_region_kpi", '{"region": "华南", "quarter": "2026年Q3"}')
            print(f"  [第 1 次错误入参被拦截] {bad_res.output.splitlines()[0]}")
            # 第 2 次修正参数 -> 成功返回
            ok_res = toolkit.execute_one("tc_ok", "query_region_kpi", '{"region": "华南区", "quarter": "2026-Q3"}')
            print(f"  [第 2 次自纠错成功]     {ok_res.output}")
        default_tracer.finish_trace(trace_id_2, status="completed")

    print_waterfall(trace_id_2)

    # =========================================================================
    # 全局运维指标汇总（SQLite 实时聚合）
    # =========================================================================
    overview = default_tracer.get_overview_metrics()
    print("\n" + "=" * 86)
    print("[全局可观测指标汇总（data/traces.db 实时聚合）]")
    print("=" * 86)
    print(f"  总 Trace 数      : {overview['total_traces']} (完成率 {overview['success_rate_pct']}%)")
    print(f"  P50 / P95 延迟   : {overview['p50_ms']:.1f}ms / {overview['p95_ms']:.1f}ms (平均 {overview['avg_ms']:.1f}ms)")
    print(
        f"  累计 Token       : Input={overview['total_input_tokens']} "
        f"(Cached={overview['total_cached_tokens']}, 缓存命中率 {overview['cache_hit_rate_pct']}%) "
        f"| Output={overview['total_output_tokens']}"
    )
    print(f"  累计 / 均次成本  : ${overview['total_cost_usd']:.6f} / ${overview['avg_cost_usd']:.6f} USD")
    print(f"  失败归因统计     : {overview['error_taxonomy'] or '无异常'}")
    print("\n提示：现在运行 `python -m deep_research_v1.web_app`，打开 http://127.0.0.1:8000/traces 即可查看图形化瀑布流看板！")


if __name__ == "__main__":
    main()
