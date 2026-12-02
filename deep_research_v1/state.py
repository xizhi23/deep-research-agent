"""
Day 19-21: Enterprise Deep Research Agent V2 全局状态定义

在 V1 基础上新增生产级治理字段：
- 前置安全护栏状态（guardrail_blocked / guardrail_category）；
- 轻量复杂度路由标识（route_mode: fast | deep）；
- 保留多租户长期记忆、行号溯源、反思质检与 HITL 审批完整闭环。
"""

from __future__ import annotations

from typing import Any, Literal, TypedDict


class ResearchState(TypedDict, total=False):
    # 多租户用户标识与原始研究问题
    user_id: str
    user_query: str

    # Node -1: 前置零延迟安全护栏状态
    guardrail_blocked: bool
    guardrail_category: str
    guardrail_reason: str

    # 复杂度路由：fast（单双点查证快速通道）| deep（复杂汇报/跨源深度研究）
    route_mode: Literal["fast", "deep"]

    # Node 0: 跨会话长期记忆按需召回结果
    recalled_memories: list[dict[str, Any]]
    filtered_memories: list[dict[str, Any]]
    memory_block: str

    # Node 1: Plan 节点拆解出来的调研子任务清单
    plan_steps: list[str]

    # Node 2: Research 节点收集并整理好的研究报告草稿与溯源轨迹
    draft_report: str
    tool_trace: list[dict[str, Any]]
    citations_hit: list[str]

    # Node 3: Reflect 质量自检节点输出
    reflect_passed: bool
    reflect_feedback: str
    revision_count: int
    max_revisions: int

    # Node 4: Human-in-the-Loop（人工审批）节点状态
    approval_decision: Literal["pending", "approve", "revise", "reject"]
    human_feedback: str
    save_feedback_as_rule: bool

    # Node 5/6: 最终发布产出与自动沉淀的长期记忆变更日志
    published_file: str
    saved_memory_ops: list[dict[str, Any]]
    final_status: str
