"""
Day 13: 跨会话长期记忆三幕剧演示（提炼归并 + 冲突更新 + 按需召回防污染 + 多租户隔离）

演示亮点：
- 第一幕（Session 1）：用户首次表达偏好 + 模拟 Day 10 人工审批打回意见 + 沉淀历史调研结论 -> 自动 ADD 分类入库，闲聊自动 SKIP。
- 第二幕（Session 2）：全新会话中用户改变汇报排版偏好（不要表格改项目符号、放宽至 400 字） -> 自动触发 UPDATE 原地覆写旧偏好，杜绝新旧冲突；同时故意注入一条“行政采购打印机 3 万元”噪声记忆。
- 第三幕（Session 3）：空聊天历史的全新会话，用户只提一句简短需求 -> 现场查看“精准召回 vs 噪声拦截”对照表，并联动 Day 11-12 混合检索引擎生成完全贴合最新偏好与历史规则的高管汇报；最后用另一用户账号验证多租户零泄漏！

运行方式：
    python -m deep_research_v1.memory_demo
"""

from __future__ import annotations

import json
import time
from typing import Any

from deep_research_v1.llm_client import ResilientLLMClient
from deep_research_v1.memory_store import LongTermMemoryStore
from deep_research_v1.rag_engine import HybridRAGEngine


def print_ops(ops: list[dict[str, Any]]) -> None:
    for op in ops:
        act = op["action"]
        if act == "ADD":
            print(f"  [Memory ADD]    ({op['category']}) {op['content']}  | 理由: {op['reason']}")
        elif act == "UPDATE":
            print(f"  [Memory UPDATE] ({op['category']}) {op['memory_id']}")
            print(f"                  旧: {op['old_content']}")
            print(f"                  新: {op['content']}  | 理由: {op['reason']}")
        else:
            print(f"  [Memory SKIP]   忽略无关/重复内容: {op['reason']}")


def run_demo() -> None:
    llm = ResilientLLMClient()
    store = LongTermMemoryStore(llm=llm)

    user_a = "director_chen"
    user_b = "analyst_li"

    # 为保证每次演示结果干净可复现，先清空演示账号的旧测试记忆
    store.clear_user(user_a)
    store.clear_user(user_b)

    print("=" * 74)
    print("第一幕（Session 1）：初次对话 + 人工审批打回意见沉淀（ADD / SKIP）")
    print("=" * 74)
    session1_text = (
        "用户发言：你好呀，今天天气真不错！我是华南区销售总监陈明，以后给高管写汇报必须结论先行、"
        "用 Markdown 表格对比数据，总字数严格控制在 300 字以内。\n"
        "人工审批打回意见（HITL 反馈）：凡是复盘华南区经营情况时，必须同步拉上华东区 Q3 营收和 NDR 做参照对比。\n"
        "本轮调研已确认结论：2026-Q3 大模型算力头号烧钱模块是智能合同长文档审查模块，单季耗资 185 万元（占总推理费 54.4%）。"
    )
    print(f"[输入交互]\n{session1_text}\n")
    ops1 = store.extract_and_consolidate(user_a, session1_text, source="session_1_hitl")
    print_ops(ops1)

    time.sleep(1.0)

    print("\n" + "=" * 74)
    print("第二幕（Session 2）：跨会话偏好冲突更新（UPDATE）+ 噪声记忆注入")
    print("=" * 74)
    session2_text = (
        "用户发言：对了，老板反馈 Markdown 表格在手机上看太宽了！以后给高管写汇报不要用表格，"
        "改成 3 条以内的简洁项目符号，总字数可以放宽到 400 字以内。顺便一提我最爱喝冰美式，中午打算去吃顺德菜。"
    )
    print(f"[输入交互]\n{session2_text}\n")
    ops2 = store.extract_and_consolidate(user_a, session2_text, source="session_2_chat")
    print_ops(ops2)

    # 故意往陈明的记忆库写入一条与本次业务复盘无关的陈年行政事件，用来检验“按需召回防污染”
    noise = store.add_manual_memory(
        user_id=user_a,
        category="episodic",
        content="2026-Q2 行政部采购了 3 台彩色激光打印机，总花费 3.2 万元，供应商为深圳办公佳。",
        importance=2,
        source="session_old_admin",
    )
    print(f"  [注入噪声测试项] ({noise.category}) {noise.content}")

    print(f"\n[当前 {user_a} 长期记忆库全貌（共 {len(store.list_memories(user_a))} 条）]")
    for m in store.list_memories(user_a):
        print(f"  - {m.memory_id} | {m.category:<10} | imp={m.importance} | {m.content}")

    print("\n" + "=" * 74)
    print("第三幕（Session 3）：全新空对话按需召回 + 联动混合检索生成定制汇报")
    print("=" * 74)
    new_query = "帮我起草一份华南区 Q3 复盘给高管，顺带提一句上次查出来的那个头号烧钱模块。"
    print(f"[全新会话提问（无任何旧聊天历史）]\n  {new_query}\n")

    recall_res = store.recall_with_debug(user_a, new_query, max_items=4)
    print("[按需召回命中（将注入本次 Prompt）]")
    for r in recall_res["recalled"]:
        it = r["item"]
        print(
            f"  + [{it.category:<10}] ({r['match_mode']} | sem={r['sem_score']} lex={r['lex_score']}) "
            f"{it.content}"
        )

    print("[成功拦截的无关噪声（未注入 Prompt，防上下文污染）]")
    for f in recall_res["filtered_out"]:
        it = f["item"]
        print(f"  x [{it.category:<10}] ({f['filter_reason']}) {it.content}")

    # 验证多租户隔离：换一个用户 analyst_li 查同样的问题，必须返回 0 条
    other_res = store.recall_with_debug(user_b, new_query)
    print(f"\n[多租户安全隔离校验] 用户 {user_b} 召回条数 = {len(other_res['recalled'])}（预期为 0，绝不串号）")

    # 联动 Day 11-12 的混合检索引擎（秒级加载磁盘向量缓存），用召回后的长期记忆生成最终汇报
    print("\n[联动 Day 11-12 混合检索 + 长期记忆，开始执行全新会话任务...]")
    rag = HybridRAGEngine(llm=llm)
    memory_block = store.format_for_prompt(recall_res["recalled"])

    tools_schema = [
        {
            "type": "function",
            "function": {
                "name": "hybrid_search_kb",
                "description": "检索企业内部 Q3 销售、竞品与运营文档片段，返回带行号的精确证据。",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "聚焦的检索关键词"}},
                    "required": ["query"],
                },
            },
        }
    ]

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "你是企业高管研究助手。请严格遵循召回的用户长期偏好与历史审批规则，"
                "必要时调用 hybrid_search_kb 补查实时数据（例如规则要求的区域对比数据），"
                "绝不编造数字，也不要提及任何无关的行政琐事。\n\n" + memory_block
            ),
        },
        {"role": "user", "content": new_query},
    ]

    for step in range(1, 5):
        resp, model_used = llm.chat(messages, tools=tools_schema, temperature=0.1)
        msg = resp.choices[0].message
        if not msg.tool_calls:
            report = (msg.content or "").strip()
            print(f"\n[定制高管汇报生成完毕 | 模型: {model_used} | 字数: {len(report)} 字]")
            print("-" * 74)
            print(report)
            print("-" * 74)
            print("\n[验收自查清单]")
            print(f"  1. 是否未用 Markdown 表格（遵守最新 UPDATE 偏好）：{'通过' if '|' not in report else '注意检查'}")
            print(f"  2. 是否自动带出华东区对比（遵守历史 HITL 审批规则）：{'通过' if '华东' in report else '未命中'}")
            print(f"  3. 是否衔接上次 185 万合同审查结论（episodic 记忆）：{'通过' if '185' in report else '未命中'}")
            print(f"  4. 是否零提及打印机噪声（按需召回防污染）：{'通过' if '打印机' not in report else '污染泄漏'}")
            return

        messages.append(msg.model_dump(exclude_none=True))
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            q = str(args.get("query", ""))
            print(f"  [Step {step} 自主补查 ->] hybrid_search_kb({q!r})")
            hits = rag.search_with_debug(q, top_k=3, use_rerank=True)["final"]
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.function.name,
                    "content": rag.format_hits_for_agent(hits),
                }
            )


if __name__ == "__main__":
    run_demo()
