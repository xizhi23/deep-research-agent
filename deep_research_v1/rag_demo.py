"""
Day 11-12: 混合检索四层漏斗对比 + Agentic RAG 实战演示

本脚本演示两部分核心内容：
1. Part 1（拆解混合检索威力）：用 2 个典型刁钻查询，现场打印 BM25 vs 向量检索 vs RRF融合+Rerank 精排的排名对比：
   - 精确编号题：体现 BM25 对专有编号的降维打击；
   - 口语语义题：体现语义向量对“意思相近但用词完全不同”的召回优势。
2. Part 2（Agentic RAG 闭环）：把 HybridRAGEngine 包装成工具交给 Agent，
   观察它如何把复杂问题拆解改写成多个子查询（Query Rewrite）并发检索，并输出精确到行号 [文件名:L起-L止] 的研究结论！

运行方式：
    python -m deep_research_v1.rag_demo
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from deep_research_v1.llm_client import ResilientLLMClient
from deep_research_v1.rag_engine import HybridRAGEngine


def demo_part1_compare_retrieval(rag: HybridRAGEngine) -> None:
    print("\n" + "=" * 74)
    print("Part 1：混合检索四层漏斗透明对比（BM25 vs 语义向量 vs RRF + Rerank）")
    print("=" * 74)

    test_queries = [
        ("精确编号题（考验 BM25）", "DOC-2026-Q3-OPS-LOG 里面花 185 万元的是哪个模块？"),
        ("口语语义题（考验向量检索）", "为什么客户吐槽我们产品难上手、用起来很卡顿？"),
    ]

    for label, q in test_queries:
        print(f"\n>>> 测试类型：{label}")
        print(f"    查询语句：{q}")
        res = rag.search_with_debug(q, top_k=3, use_rerank=True)

        print("  [BM25 关键词 Top-3]")
        for i, (ch, sc) in enumerate(res["bm25"][:3], start=1):
            print(f"    #{i} score={sc:.2f} | {ch.citation} | {ch.section_title}")

        print("  [语义向量 Top-3]")
        for i, (ch, sc) in enumerate(res["vector"][:3], start=1):
            print(f"    #{i} cos={sc:.3f}   | {ch.citation} | {ch.section_title}")

        print("  [RRF 融合 + LLM Rerank 最终 Top-3]")
        for i, hit in enumerate(res["final"], start=1):
            print(
                f"    #{i} {hit.chunk.citation} ({hit.chunk.section_title}) "
                f"| BM25=#{hit.bm25_rank} 向量=#{hit.vector_rank} | 理由: {hit.rerank_reason}"
            )


def demo_part2_agentic_rag(rag: HybridRAGEngine, llm: ResilientLLMClient) -> None:
    print("\n" + "=" * 74)
    print("Part 2：Agentic RAG 实战（自主查询改写 Query Rewrite + 多路精排 + 行号级溯源）")
    print("=" * 74)

    rag_tools_schema = [
        {
            "type": "function",
            "function": {
                "name": "hybrid_search_kb",
                "description": (
                    "在企业文档知识库中执行混合检索（BM25关键词 + 语义向量 + RRF融合 + Rerank精排），"
                    "返回带精确行号 [文件名:L起-L止] 的最相关片段。复杂问题建议拆成 2~3 个聚焦短查询并发检索。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "改写后的聚焦检索语句，例如 '华南区流失客户访谈痛点' 或 '大模型推理成本 185万 合同审查'。",
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "返回精排片段条数，默认 3。",
                        },
                    },
                    "required": ["query"],
                },
            },
        }
    ]

    user_question = (
        "请用混合检索工具深入查证：1) 客户吐槽产品难用和响应慢的具体细节是什么？"
        "2) 竞品 A 的致命短板和我方护城河是什么？"
        "3) 算力账单里最烧钱模块为啥前缀缓存命中率是 0%？"
        "注意：不要全文硬读，每条结论后面必须标注精确到行号的来源，如 [q3_operation_logs.md:L22-L35]。"
    )

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "你是精通 Agentic RAG 的企业研究专家。\n"
                "接到复合问题时，先将问题改写拆解成 2~3 个精准子查询，并行调用 hybrid_search_kb 检索；"
                "如果某方面证据不足，主动换关键词二次补搜；最后输出条理清晰、带精确行号引用的结论。"
            ),
        },
        {"role": "user", "content": user_question},
    ]

    print(f"[用户问题] {user_question}\n")
    t0 = time.perf_counter()

    for step in range(1, 6):
        resp, model_used = llm.chat(messages, tools=rag_tools_schema, temperature=0.1)
        msg = resp.choices[0].message
        print(f"--- Step {step} ({model_used}) ---")

        if not msg.tool_calls:
            print(f"\n[Agentic RAG 完成 | 耗时 {time.perf_counter() - t0:.2f}s]")
            print("-" * 74)
            print(msg.content or "")
            print("-" * 74)
            return

        messages.append(msg.model_dump(exclude_none=True))

        def _run_search(tc: Any) -> tuple[str, str, str]:
            args = json.loads(tc.function.arguments or "{}")
            q = str(args.get("query", ""))
            k = int(args.get("top_k", 3))
            print(f"  [Agent 改写查询 ->] hybrid_search_kb(query={q!r}, top_k={k})")
            result = rag.search_with_debug(q, top_k=k, use_rerank=True)
            formatted = rag.format_hits_for_agent(result["final"])
            cites = [h.chunk.citation for h in result["final"]]
            print(f"  [精排命中 <-]      {', '.join(cites)}")
            return tc.id, tc.function.name, formatted

        with ThreadPoolExecutor(max_workers=min(3, len(msg.tool_calls))) as pool:
            outputs = list(pool.map(_run_search, msg.tool_calls))

        for tc_id, t_name, content in outputs:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": t_name,
                    "content": content,
                }
            )


if __name__ == "__main__":
    llm_client = ResilientLLMClient()
    rag_engine = HybridRAGEngine(llm=llm_client)
    print(f"[知识库加载完成] 共切出 {len(rag_engine.chunks)} 个带标题上下文与行号的文档切片。")

    demo_part1_compare_retrieval(rag_engine)
    demo_part2_agentic_rag(rag_engine, llm_client)
