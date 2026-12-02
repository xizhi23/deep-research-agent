"""
Day 1: 零框架最小 ReAct Agent 内核

核心本质（面试必考）：
Agent 不是什么神秘黑盒，本质上就是一个 while 循环：
    while step < max_steps:
        1. 把当前完整上下文 messages + tools 定义发给 LLM
        2. 如果 LLM 没请求调用工具 -> 返回最终回答，循环结束
        3. 如果 LLM 请求调用工具 -> 本地逐个执行工具，把结果以 role="tool" 追加进 messages，进入下一轮
        4. 如果超过 max_steps -> 触发熔断，防止死循环烧干 Token

运行方式（在项目根目录执行）：
    python -m day01_minimal_agent.agent
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from dotenv import load_dotenv
from openai import APIStatusError, APITimeoutError, OpenAI

from day01_minimal_agent.tools import TOOLS_SCHEMA, execute_tool

SYSTEM_PROMPT = """你是一名严谨的企业级深度研究与数据分析助手（Enterprise Deep Research Agent）。

工作规范：
1. 先查证再回答：面对涉及公司经营数据、区域表现或竞品情报的问题，必须通过工具查阅知识库，禁止凭空编造数据。
2. 精确计算：涉及增长率、占比、差价等计算，务必调用 calculate 工具，不要自己口算。
3. 强制引用溯源：在最终结论中，每个关键数据和事实后面必须标注来源文档，格式如 [来源: q3_sales_report.md]。
4. 结构化输出：结论清晰分层（核心结论 -> 数据支撑 -> 原因分析 -> 行动建议）。
"""


def build_client() -> tuple[OpenAI, list[str]]:
    """从 .env 加载模型配置与主备降级链，兼容 Gemini / DeepSeek / 通义千问 / OpenAI。"""
    load_dotenv()

    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    primary_model = os.getenv("LLM_MODEL", "gemini-3.8-flash").strip()
    fallback_raw = os.getenv("LLM_FALLBACK_MODELS", "").strip()

    if not api_key or "粘贴在这里" in api_key:
        raise RuntimeError(
            "未检测到有效的 LLM_API_KEY！请先将 .env.example 复制为 .env，并填入你的 API Key。"
        )

    models = [primary_model]
    if fallback_raw:
        models.extend(m.strip() for m in fallback_raw.split(",") if m.strip())
    elif "generativelanguage.googleapis.com" in base_url:
        # Gemini 免费/高峰期易出现 503，默认配置同族 Flash 备选降级链
        models.extend(["gemini-3.5-flash", "gemini-3.5-flash-lite"])

    # 去重并保持顺序
    model_chain = list(dict.fromkeys(models))
    client = OpenAI(api_key=api_key, base_url=base_url or None)
    return client, model_chain


def call_llm_with_fallback(
    client: OpenAI,
    model_chain: list[str],
    messages: list[dict[str, Any]],
) -> tuple[Any, str]:
    """
    生产高可用核心模式（面试高频考点）：
    遇到 429(限流) / 503(过载) 等瞬时错误时，先短退避重试，再自动降级切换到备选模型。
    """
    last_exc: Exception | None = None

    for model_name in model_chain:
        for attempt in range(1, 3):  # 每个模型最多尝试 2 次
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    tools=TOOLS_SCHEMA,
                    tool_choice="auto",
                    temperature=0.2,  # 分析与工具调用场景用低温提升稳定性
                    timeout=25.0,  # 单次请求超过 25 秒直接放弃，触发降级，不死等
                )
                return resp, model_name
            except APITimeoutError as exc:
                last_exc = exc
                print(f"  [Fallback] {model_name} 超过 25s 无响应，立刻切换备选模型...")
                break
            except APIStatusError as exc:
                last_exc = exc
                if exc.status_code in (429, 500, 502, 503, 504):
                    if attempt == 1:
                        print(f"  [Retry]    {model_name} 返回 HTTP {exc.status_code}，1.5s 后重试...")
                        time.sleep(1.5)
                        continue
                    print(f"  [Fallback] {model_name} 仍不可用 (HTTP {exc.status_code})，尝试切换备选模型...")
                    break
                # 400/401/403/404 等非瞬时错误直接抛出，不盲目重试
                req_url = exc.response.request.url if exc.response is not None else "unknown"
                body = exc.response.text[:500] if exc.response is not None else ""
                raise RuntimeError(
                    f"LLM API 请求失败！HTTP {exc.status_code}\n"
                    f"  请求 URL: {req_url}\n"
                    f"  模型名称: {model_name}\n"
                    f"  服务端返回: {body}"
                ) from exc

    assert last_exc is not None
    raise RuntimeError(
        f"所有候选模型 {model_chain} 均不可用，最后错误：{last_exc}"
    ) from last_exc


def run_agent(user_query: str, max_steps: int = 8) -> str:
    """
    执行零框架 ReAct Agent 循环，并打印每一步的 Trace 观测信息（耗时、Token、工具调用）。
    """
    client, model_chain = build_client()

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    total_prompt_tokens = 0
    total_completion_tokens = 0
    overall_start = time.perf_counter()

    print(f"\n{'=' * 72}")
    print(f"[用户问题] {user_query}")
    print(f"[接口地址] {client.base_url}")
    print(f"[模型降级链] {' -> '.join(model_chain)} | [最大步数熔断] {max_steps}")
    print(f"{'=' * 72}")

    for step in range(1, max_steps + 1):
        step_start = time.perf_counter()

        response, used_model = call_llm_with_fallback(client, model_chain, messages)
        # 如果触发了降级，把当前健康模型置顶，避免本轮后续 Step 重复踩 503 浪费延迟
        if used_model != model_chain[0]:
            model_chain = [used_model] + [m for m in model_chain if m != used_model]

        step_latency = time.perf_counter() - step_start
        usage = response.usage
        if usage:
            total_prompt_tokens += usage.prompt_tokens or 0
            total_completion_tokens += usage.completion_tokens or 0

        choice = response.choices[0]
        assistant_msg = choice.message

        print(
            f"\n--- Step {step} | 模型: {used_model} | 耗时: {step_latency:.2f}s | "
            f"finish_reason: {choice.finish_reason} ---"
        )

        # 情况 A：LLM 不再请求调用工具，直接输出最终答案
        if not assistant_msg.tool_calls:
            final_answer = assistant_msg.content or ""
            total_elapsed = time.perf_counter() - overall_start
            print(
                f"\n[运行完成] 总步数: {step} | 总耗时: {total_elapsed:.2f}s | "
                f"累计 Token: input={total_prompt_tokens}, output={total_completion_tokens}"
            )
            return final_answer

        # 情况 B：LLM 决定调用一个或多个工具
        # 1) 必须先把包含 tool_calls 的 assistant 消息完整写回上下文
        #    使用 model_dump(exclude_none=True) 既符合 OpenAI 协议，也能自动保留 Gemini 等模型的扩展字段
        messages.append(assistant_msg.model_dump(exclude_none=True))

        # 2) 本地逐个执行工具，并将结果以 role="tool" 追加回 messages
        for tc in assistant_msg.tool_calls:
            tool_name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            print(f"  [Tool Call]   {tool_name}({raw_args})")

            try:
                parsed_args = json.loads(raw_args)
                if not isinstance(parsed_args, dict):
                    raise ValueError("工具参数必须是 JSON 对象")
            except Exception as exc:
                # 工程容错：参数 JSON 解析失败时不崩溃，把报错反馈给模型让它重写参数
                tool_output = f"参数 JSON 解析失败（{exc}），原始参数为: {raw_args}。请返回合法 JSON。"
            else:
                tool_output = execute_tool(tool_name, parsed_args)

            preview = tool_output.replace("\n", " ")[:140]
            print(f"  [Tool Result] {preview}{'...' if len(tool_output) > 140 else ''}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tool_name,
                    "content": tool_output,
                }
            )

    # 触发 max_steps 熔断兜底
    return (
        f"⚠️ 已达到最大执行步数限制（{max_steps} 步），Agent 自动熔断以防止死循环。"
        "请检查工具返回值是否清晰或拆分问题。"
    )


if __name__ == "__main__":
    # 这是一个典型的多步深度研究问题：
    # 需要跨 2 份文档查数据 + 用计算器算同比增速和价差 + 综合分析并带引用输出
    demo_question = (
        "帮我分析一下 2026 年 Q3 我们公司总营收同比增长率是多少？"
        "同时结合竞品情报，分析华南区续费下滑的原因，以及我们的价格比竞品 A 贵多少百分比，"
        "最后给出 Q4 的改进建议。"
    )

    answer = run_agent(demo_question)
    print(f"\n{'=' * 72}\n[最终研究报告]\n{'=' * 72}\n{answer}")
