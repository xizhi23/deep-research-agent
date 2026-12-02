"""
Day 8-10: 交互式运行入口 —— 亲身体验 LangGraph 断点暂停 + 人类审阅打回修改 + 原地恢复发布！

运行方式（先安装 langgraph：pip install langgraph）：
    python -m deep_research_v1.run_cli
"""

from __future__ import annotations

import uuid

from langgraph.types import Command

from deep_research_v1.graph import build_research_graph


def main() -> None:
    graph = build_research_graph()

    # thread_id 就像游戏存档槽位号：只要传同一个 thread_id，暂停后就能原地读档继续跑！
    thread_id = f"research-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}

    question = (
        "请调研 2026-Q3 华南区净留存率与流失客户数，分析竞品 A 造成的冲击，"
        "并汇总 Q4 修复两大高烧钱 AI 模块预计能节省的算力费用，起草一份给高管的汇报邮件。"
    )

    print("=" * 74)
    print(f"启动 Enterprise Deep Research Agent V1 (thread_id={thread_id})")
    print(f"研究任务：{question}")
    print("=" * 74)

    # 第一次调用：状态图会自动跑完 plan -> research -> reflect，然后精准停在 approval_gate！
    graph.invoke({"user_query": question}, config=config)

    # 循环处理人工审批（支持你反复提修改意见打回重写，直到满意再批准发布！）
    while True:
        snapshot = graph.get_state(config)
        # 如果已经没有待执行节点，说明流程走到 END 彻底结束了
        if not snapshot.next:
            final_state = snapshot.values
            print("\n" + "=" * 74)
            print(f"流程已结束 | 最终状态：{final_state.get('final_status')}")
            if final_state.get("published_file"):
                print(f"正式落盘文件：{final_state['published_file']}")
            print("=" * 74)
            break

        # 读取 interrupt() 暂停时抛出来的待审批详情
        pending_payload = None
        if snapshot.tasks and snapshot.tasks[0].interrupts:
            pending_payload = snapshot.tasks[0].interrupts[0].value

        print("\n" + "!" * 74)
        print("【触发 Human-in-the-Loop 人工审批关口 —— 状态图已挂起并完成 Checkpoint 存档】")
        if isinstance(pending_payload, dict):
            print(f"即将执行的高危操作：{pending_payload.get('action')}")
            print(f"本轮工具查证次数：{pending_payload.get('tools_used_count')} 次")
            print("\n--- 待审批报告草稿预览 ---")
            print(pending_payload.get("draft_preview", ""))
            print("--- 草稿结束 ---")
        print("!" * 74)

        print("\n请你作为负责人审批这份报告：")
        print("  输入 y  -> 批准发布（立即落盘报告并模拟发送高管邮件）")
        print("  输入 r  -> 打回修改（输入你的修改意见，Agent 会带着意见重新查证改稿再送审）")
        print("  输入 n  -> 拒绝取消（安全中止，绝不写入或外发）")

        choice = input("\n请输入你的决定 (y / r / n): ").strip().lower()

        if choice == "y":
            resume_data = {"decision": "approve", "feedback": ""}
        elif choice == "r":
            fb = input("请输入你的修改意见（例如：请补充华东区 Q3 营收对比，并把结尾压到 3 条以内）：").strip()
            resume_data = {"decision": "revise", "feedback": fb or "请把结论写得更精炼，突出核心数字。"}
        else:
            resume_data = {"decision": "reject", "feedback": "人工取消发布"}

        # 核心机制：用同一个 thread_id + Command(resume=...) 从断点原地恢复执行！
        graph.invoke(Command(resume=resume_data), config=config)


if __name__ == "__main__":
    main()
