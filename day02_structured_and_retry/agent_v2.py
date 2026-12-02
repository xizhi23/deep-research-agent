"""
Day 2: 两阶段结构化深度研究 Agent（Tool Calling 自纠错 + Structured Outputs）

大白话核心思路（面试加分架构）：
把整个任务拆成干净的两步，而不是硬塞在一次调用里：
- 阶段 1【自由查证阶段】：走 ReAct 循环，放手让大模型调文档、查 BI 库、做计算，如果传错参数就靠 Pydantic 报错提示自己改错。
- 阶段 2【按表填单阶段】：资料查齐后，用 Structured Outputs 强制把结果填进 Pydantic 的 ResearchReport 模板里，
  直接输出强类型 Python 对象 + 标准 JSON 文件，前端/数据库无缝对接！

运行方式（在项目根目录执行）：
    python -m day02_structured_and_retry.agent_v2
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from openai import APIStatusError, APITimeoutError, OpenAI

from day01_minimal_agent.agent import build_client
from day02_structured_and_retry.schemas import ResearchReport
from day02_structured_and_retry.tools_v2 import TOOLS_SCHEMA_V2, execute_tool_v2

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

RESEARCH_SYSTEM_PROMPT = """你是一名严谨的企业级深度研究与数据分析师。

工作规则：
1. 必须先用工具查清所有事实和数据，绝不编造数字。
2. 除了查阅本地文档，凡涉及各区域经营明细与『流失客户数』，务必调用 query_region_kpi 查询 BI 数据库。
3. 凡涉及增长率、百分比、差额计算，必须调用 calculate 工具。
4. 如果工具返回“参数校验失败”，请认真阅读报错提示，按要求修改参数后立即重试。
5. 当所有事实与计算都收集完毕后，给出一份完整、带来源标注的调研草稿即可。
"""


def _call_chat_with_fallback(
    client: OpenAI,
    model_chain: list[str],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    timeout: float = 25.0,
) -> tuple[Any, str]:
    """带超时与 429/503 自动降级的通用对话调用。"""
    last_exc: Exception | None = None

    for model_name in model_chain:
        for attempt in range(1, 3):
            try:
                kwargs: dict[str, Any] = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": 0.2,
                    "timeout": timeout,
                }
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"
                resp = client.chat.completions.create(**kwargs)
                return resp, model_name
            except APITimeoutError as exc:
                last_exc = exc
                print(f"  [Fallback] {model_name} 超过 {timeout:.0f}s 未响应，自动切换下一个模型...")
                break
            except APIStatusError as exc:
                last_exc = exc
                if exc.status_code in (429, 500, 502, 503, 504):
                    if attempt == 1:
                        print(f"  [Retry]    {model_name} 返回 HTTP {exc.status_code}，1.5s 后重试...")
                        time.sleep(1.5)
                        continue
                    print(f"  [Fallback] {model_name} 仍返回 HTTP {exc.status_code}，切换备选模型...")
                    break
                raise

    assert last_exc is not None
    raise RuntimeError(f"所有候选模型均不可用：{model_chain}，最后错误：{last_exc}") from last_exc


def phase1_gather_evidence(
    client: OpenAI,
    model_chain: list[str],
    user_query: str,
    max_steps: int = 8,
) -> tuple[str, list[str]]:
    """阶段 1：ReAct 工具调用循环，查文档 + 查 BI + 算数据 + 遇错自纠错。"""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": RESEARCH_SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    print("\n================ 阶段 1：自主查证与工具自纠错循环 ================")
    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        response, used_model = _call_chat_with_fallback(
            client, model_chain, messages, tools=TOOLS_SCHEMA_V2
        )
        # 触发降级后置顶健康模型，避免后续步骤反复踩雷
        if used_model != model_chain[0]:
            model_chain = [used_model] + [m for m in model_chain if m != used_model]

        choice = response.choices[0]
        msg = choice.message
        print(f"\n--- Step {step} | 模型: {used_model} | 耗时: {time.perf_counter() - t0:.2f}s ---")

        if not msg.tool_calls:
            print("  [阶段 1 完成] 证据收集完毕，准备进入阶段 2（按表填单生成结构化报告）。")
            return msg.content or "", model_chain

        messages.append(msg.model_dump(exclude_none=True))

        for tc in msg.tool_calls:
            tool_name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            print(f"  [Tool Call]   {tool_name}({raw_args})")

            try:
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    raise ValueError("参数必须是 JSON 对象")
            except Exception as exc:
                tool_output = f"参数 JSON 解析失败（{exc}），请返回合法 JSON 对象。"
            else:
                tool_output = execute_tool_v2(tool_name, parsed_args)

            # 如果触发了自纠错，高亮标出来方便你观察！
            tag = "[⚠️触发纠错提示]" if "校验失败" in tool_output else "[Tool Result]"
            preview = tool_output.replace("\n", " ")[:180]
            print(f"  {tag} {preview}{'...' if len(tool_output) > 180 else ''}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tool_name,
                    "content": tool_output,
                }
            )

    raise RuntimeError(f"阶段 1 达到最大步数上限 ({max_steps})，强制熔断。")


def phase2_format_structured_report(
    client: OpenAI,
    model_chain: list[str],
    user_query: str,
    research_draft: str,
) -> ResearchReport:
    """
    阶段 2：Structured Outputs（按 Pydantic 模板严格填表）。
    采用双保险策略：
    - 方案 A（首选）：直接走原生 Structured Outputs（response_format=ResearchReport）
    - 方案 B（兼容兜底）：如果某模型网关不支持嵌套 Schema，自动切到 JSON Mode + Pydantic 校验
    """
    print("\n================ 阶段 2：Structured Outputs 按表填单 ================")
    t0 = time.perf_counter()
    model_name = model_chain[0]

    format_messages = [
        {
            "role": "system",
            "content": (
                "你是数据整理专家。请严格依据提供的【调研草稿】，将其整理为结构化 JSON 报告。"
                "严禁捏造草稿中不存在的数字或文档名。"
            ),
        },
        {
            "role": "user",
            "content": f"【用户原始问题】\n{user_query}\n\n【调研草稿】\n{research_draft}",
        },
    ]

    # 兼容新旧版 openai SDK 的 .parse() 入口
    parse_fn = getattr(client.chat.completions, "parse", client.beta.chat.completions.parse)

    try:
        parsed_resp = parse_fn(
            model=model_name,
            messages=format_messages,
            response_format=ResearchReport,
            temperature=0.0,  # 填表任务用 0 温度，最稳最听话
            timeout=25.0,
        )
        report = parsed_resp.choices[0].message.parsed
        if report is not None:
            print(f"  ✅ 原生 Structured Outputs 成功！模型: {model_name} | 耗时: {time.perf_counter() - t0:.2f}s")
            return report
    except Exception as exc:
        print(f"  ⚠️ 原生 .parse() 未直接通过（{type(exc).__name__}），自动切换兜底方案（JSON Mode + Pydantic 校验）...")

    # 兜底方案：把 Pydantic 的 JSON Schema 放进提示词，开启 json_object 模式再做强校验
    schema_json = json.dumps(ResearchReport.model_json_schema(), ensure_ascii=False)
    fallback_messages = [
        {
            "role": "system",
            "content": f"你必须只输出合法 JSON，且严格符合以下 JSON Schema：\n{schema_json}",
        },
        format_messages[1],
    ]
    raw_resp = client.chat.completions.create(
        model=model_name,
        messages=fallback_messages,
        response_format={"type": "json_object"},
        temperature=0.0,
        timeout=25.0,
    )
    raw_json = raw_resp.choices[0].message.content or "{}"
    report = ResearchReport.model_validate_json(raw_json)
    print(f"  ✅ 兜底 JSON Mode + Pydantic 校验成功！耗时: {time.perf_counter() - t0:.2f}s")
    return report


def run_structured_agent(user_query: str) -> ResearchReport:
    client, model_chain = build_client()
    overall_start = time.perf_counter()

    print(f"\n{'=' * 72}")
    print(f"[用户问题] {user_query}")
    print(f"[模型降级链] {' -> '.join(model_chain)}")
    print(f"{'=' * 72}")

    # 阶段 1：查证取证
    draft, healthy_chain = phase1_gather_evidence(client, model_chain, user_query)

    # 阶段 2：按表填单，产出强类型 Pydantic 对象
    report = phase2_format_structured_report(client, healthy_chain, user_query, draft)

    # 落盘保存为标准 JSON，后端/前端/评测脚本可以直接消费
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_DIR / "q3_research_report.json"
    out_file.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print(f"\n[全流程完成] 总耗时: {time.perf_counter() - overall_start:.2f}s")
    print(f"[JSON 报告已落盘] {out_file}")
    return report


if __name__ == "__main__":
    # 注意看这个问题：特意要求查“华南第三季度流失客户数”
    # 你可以观察大模型第一次调用 query_region_kpi 时，如果传成 "华南" / "Q3"，是如何被 Pydantic 拦下并自己改错的！
    question = (
        "帮我调研 2026 年第三季度华南区的经营状况（包括从 BI 数据库查出华南流失客户数），"
        "计算公司总营收同比增速，以及我方价格比竞品 A 贵多少百分比，并给出 Q4 行动建议。"
    )

    report = run_structured_agent(question)

    # 演示后端/前端拿到强类型对象后，像操作普通 Python 类一样取字段（IDE 还有自动补全！）
    print("\n" + "=" * 72)
    print(f"📌 标题：{report.title}")
    print(f"🚦 风险等级：{report.risk_level.upper()}")
    print(f"📝 老板速览：{report.executive_summary}")
    print("\n📊 核心指标卡片：")
    for m in report.key_metrics:
        print(f"  - {m.name}: {m.value}  （依据：{m.formula_or_detail} | 来源：{m.source_doc}）")
    print("\n🎯 Q4 行动清单：")
    for a in report.action_items:
        print(f"  - [{a.priority}] {a.owner_team}: {a.action} -> 预期：{a.expected_impact}")
    print(f"\n📚 引用来源：{', '.join(report.cited_sources)}")
