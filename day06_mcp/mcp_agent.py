"""
Day 6-7: 零硬编码工具的 MCP Client + 大模型 Agent

最核心的架构震撼点（看文件顶部的 import 就懂了！）：
本文件一行 tools.py 都没导入！它压根不知道后端有哪些工具函数。
它的工作流程完美体现了【MCP 协议】与【Function Calling】的上下游配合：
1. 启动并连上 MCP Server（Stdio 管道握手）
2. 通过 MCP 动态发现：拉取只读资源（Resources）+ 拉取工具列表（list_tools）
3. 协议翻译：把 MCP 的 tool.inputSchema 转成大模型认识的 OpenAI Function Calling 格式
4. ReAct 循环：大模型靠 Function Calling 决定调什么工具 -> Agent 通过 MCP 的 call_tool 跨进程执行并拿回结果！

运行方式（先安装 mcp：pip install mcp）：
    python -m day06_mcp.mcp_agent
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import APIStatusError, APITimeoutError, AsyncOpenAI


def build_async_client() -> tuple[AsyncOpenAI, list[str]]:
    """加载 .env 配置并创建异步 OpenAI 客户端与模型降级链。"""
    load_dotenv()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    base_url = os.getenv("LLM_BASE_URL", "").strip()
    primary_model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite").strip()
    fallback_raw = os.getenv("LLM_FALLBACK_MODELS", "").strip()

    if not api_key or "粘贴在这里" in api_key:
        raise RuntimeError("未检测到有效 LLM_API_KEY，请先检查项目根目录的 .env 文件。")

    models = [primary_model]
    if fallback_raw:
        models.extend(m.strip() for m in fallback_raw.split(",") if m.strip())
    elif "generativelanguage.googleapis.com" in base_url:
        models.extend(["gemini-3.5-flash-lite", "gemini-3.5-flash"])

    model_chain = list(dict.fromkeys(models))
    client = AsyncOpenAI(api_key=api_key, base_url=base_url or None)
    return client, model_chain


def mcp_tool_to_openai_schema(mcp_tool: Any) -> dict[str, Any]:
    """
    面试常考的协议桥接函数：
    将 MCP list_tools() 返回的工具对象，动态翻译成 OpenAI Function Calling 要求的 Schema。
    同时兼容 MCP SDK v2 (input_schema) 与 v1 (inputSchema)。
    """
    raw = getattr(mcp_tool, "input_schema", None) or getattr(mcp_tool, "inputSchema", None)
    raw_schema = dict(raw or {"type": "object", "properties": {}})
    raw_schema.pop("title", None)
    raw_schema.pop("$schema", None)
    return {
        "type": "function",
        "function": {
            "name": mcp_tool.name,
            "description": (mcp_tool.description or "").strip(),
            "parameters": raw_schema,
        },
    }


def extract_mcp_result_text(call_result: Any) -> str:
    """从 MCP call_tool 返回的 content blocks 中提取纯文本内容（兼容 v1/v2 字段名）。"""
    parts: list[str] = []
    for block in getattr(call_result, "content", []) or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
        else:
            parts.append(str(block))
    combined = "\n".join(parts).strip() or "(工具无文本返回)"
    is_err = getattr(call_result, "is_error", False) or getattr(call_result, "isError", False)
    if is_err:
        return f"MCP 工具返回错误：{combined}"
    return combined


async def call_llm_async(
    client: AsyncOpenAI,
    model_chain: list[str],
    messages: list[dict[str, Any]],
    openai_tools: list[dict[str, Any]],
    timeout: float = 25.0,
) -> tuple[Any, str]:
    """带 429/503/超时自动重试与降级的异步大模型调用。"""
    last_exc: Exception | None = None
    for model_name in model_chain:
        for attempt in range(1, 3):
            try:
                resp = await client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    tools=openai_tools,
                    tool_choice="auto",
                    temperature=0.2,
                    timeout=timeout,
                )
                return resp, model_name
            except APITimeoutError as exc:
                last_exc = exc
                print(f"  [Fallback] {model_name} 超时，自动切换下一个模型...")
                break
            except APIStatusError as exc:
                last_exc = exc
                if exc.status_code in (429, 500, 502, 503, 504):
                    if attempt == 1:
                        wait = 3.5 if exc.status_code == 429 else 1.5
                        print(f"  [Retry]    {model_name} 返回 HTTP {exc.status_code}，{wait:.1f}s 后重试...")
                        await asyncio.sleep(wait)
                        continue
                    print(f"  [Fallback] {model_name} 仍返回 HTTP {exc.status_code}，切换备选模型...")
                    break
                raise
    assert last_exc is not None
    raise RuntimeError(f"所有候选模型不可用：{model_chain}，最后错误：{last_exc}") from last_exc


async def run_mcp_agent(user_query: str, max_steps: int = 8) -> str:
    client, model_chain = build_async_client()
    overall_start = time.perf_counter()

    # Windows 防坑要点：
    # 1. 用 sys.executable 确保子进程使用当前 PyCharm 虚拟环境里的 Python（装了 mcp 包的那个）
    # 2. 设置 PYTHONUTF8=1 防止 Windows 管道中文编解码乱码
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"

    project_root = Path(__file__).resolve().parent.parent
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "day06_mcp.mcp_server"],
        cwd=str(project_root),
        env=env,
    )

    print("=" * 74)
    print("[MCP Client] 正在通过 Stdio 管道启动并连接本地 MCP Server...")
    print("=" * 74)

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            # 1. MCP 协议握手初始化
            init_res = await session.initialize()
            server_info = getattr(init_res, "server_info", None) or getattr(init_res, "serverInfo", None)
            server_name = getattr(server_info, "name", "unknown")
            print(f"[MCP 握手成功] 已连接服务端: {server_name}")

            # 2. 动态发现并读取 MCP 只读资源（Resources）
            resources_resp = await session.list_resources()
            glossary_text = ""
            print(f"[MCP 动态发现 Resources] 共 {len(resources_resp.resources)} 个只读资源：")
            for res in resources_resp.resources:
                print(f"  - {res.uri} ({res.name})")
                read_res = await session.read_resource(str(res.uri))
                for item in read_res.contents:
                    if getattr(item, "text", None):
                        glossary_text += item.text + "\n"

            # 3. 动态发现 MCP Tools，并翻译为大模型认识的 Function Calling Schema
            tools_resp = await session.list_tools()
            openai_tools = [mcp_tool_to_openai_schema(t) for t in tools_resp.tools]
            tool_names = [t.name for t in tools_resp.tools]
            print(f"[MCP 动态发现 Tools] 共 {len(tool_names)} 个工具: {', '.join(tool_names)}")
            print(f"[用户问题] {user_query}")
            print("=" * 74)

            system_prompt = (
                "你是一名严谨的企业深度研究助手，你当前所有外部工具都通过标准 MCP 协议动态接入。\n"
                "工作要求：必须通过工具查证事实与精确计算，并在关键数字后标注来源文档。\n\n"
                f"{glossary_text.strip()}"
            )

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query},
            ]

            # 4. 标准 ReAct 循环（大模型 Function Calling 决策 + MCP 跨进程执行）
            for step in range(1, max_steps + 1):
                t0 = time.perf_counter()
                resp, used_model = await call_llm_async(client, model_chain, messages, openai_tools)
                if used_model != model_chain[0]:
                    model_chain = [used_model] + [m for m in model_chain if m != used_model]

                msg = resp.choices[0].message
                print(f"\n--- Step {step} | 模型: {used_model} | 决策耗时: {time.perf_counter() - t0:.2f}s ---")

                if not msg.tool_calls:
                    answer = msg.content or ""
                    print(
                        f"\n[运行完成] 总步数: {step} | 全流程耗时: {time.perf_counter() - overall_start:.2f}s"
                    )
                    return answer

                messages.append(msg.model_dump(exclude_none=True))

                # 异步并发调用本轮所有 MCP 工具！
                async def _invoke_one(tc: Any) -> tuple[str, str, str]:
                    t_name = tc.function.name
                    raw_args = tc.function.arguments or "{}"
                    print(f"  [MCP call_tool ->] {t_name}({raw_args})")
                    try:
                        parsed = json.loads(raw_args)
                        if not isinstance(parsed, dict):
                            raise ValueError("参数必须是 JSON 对象")
                    except Exception as exc:
                        return tc.id, t_name, f"参数 JSON 解析失败（{exc}），请修正后重试。"

                    try:
                        mcp_res = await session.call_tool(t_name, arguments=parsed)
                        text = extract_mcp_result_text(mcp_res)
                    except Exception as exc:
                        text = f"MCP 调用异常（{type(exc).__name__}）：{exc}"
                    return tc.id, t_name, text

                results = await asyncio.gather(*[_invoke_one(tc) for tc in msg.tool_calls])

                for tc_id, t_name, out_text in results:
                    preview = out_text.replace("\n", " ")[:130]
                    print(f"  [MCP result <-]   {t_name}: {preview}{'...' if len(out_text) > 130 else ''}")
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": t_name,
                            "content": out_text,
                        }
                    )

            return f"已达到最大步数上限 ({max_steps})，自动熔断。"


if __name__ == "__main__":
    demo_query = (
        "请通过 MCP 工具查阅公司 Q3 销售报告、竞品情报和 BI 数据库，"
        "按照公司统一指标口径计算：1) Q3 总营收同比增速；2) 我方标准版相对竞品 A 的价格溢价率；"
        "3) 判断华南区 NDR 是否触及流失红线并列出本季度流失客户数。"
    )
    final_report = asyncio.run(run_mcp_agent(demo_query))
    print("\n" + "=" * 74)
    print("[最终研究报告]")
    print("=" * 74)
    print(final_report)
