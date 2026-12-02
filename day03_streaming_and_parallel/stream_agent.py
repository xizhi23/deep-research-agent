"""
Day 3: 流式响应（Streaming / SSE 事件流）+ 工具分片拼装 + 并发工具执行

面试超高频三大实战亮点：
1. 标准化事件生成器（yield 事件流）：内核与 UI 解耦，后面接 FastAPI SSE 推给网页前端几乎零改动。
2. 流式 Tool Calling 碎片拼装器：
   - 解决流式下工具名和 JSON 参数被切碎成几十块碎片飘过来的拼接难题；
   - 专门防住了 Gemini OpenAI 兼容层的两个真实生产坑：
     (a) 工具碎片偶尔漏掉 index 或 index 重复（靠 id + index 联合定位兜底）；
     (b) 调工具时 finish_reason 偶尔误报为 "stop"（靠判断拼出的 tool_calls 是否非空来决策，不盲信 finish_reason）。
3. 真实多线程并发工具调用 + 实时打印 TTFT（首字延迟）与并发提速对比。

运行方式（在项目根目录执行）：
    python -m day03_streaming_and_parallel.stream_agent
"""

from __future__ import annotations

import sys
import time
import uuid
from typing import Any, Iterator

from openai import APIStatusError, APITimeoutError, OpenAI

from day01_minimal_agent.agent import build_client
from day03_streaming_and_parallel.parallel_tools import (
    TOOLS_SCHEMA_V3,
    execute_tools_parallel,
)

STREAM_SYSTEM_PROMPT = """你是一名高效严谨的企业深度研究助手。

工作规范：
1. 接到复杂调研问题时，尽量在同一轮并行调用多个需要的工具（如同时读取多份文档、查询 BI 数据和外部行业基准），减少不必要的等待轮次。
2. 涉及数值计算务必调用 calculate 工具，不要心算。
3. 遇到工具参数校验报错时，按提示修正参数后重试。
4. 资料查齐后，直接输出清晰、精炼、带来源标注（如 [来源: q3_sales_report.md]）的研究结论。
"""


class StreamToolCallAssembler:
    """
    流式 Tool Calling 拼图桶：
    把大模型流式吐出的一堆残缺工具碎片，完整拼装成标准的 tool_calls 列表。
    同时兼容 OpenAI / DeepSeek / 通义千问 / Gemini（防 index 缺失和重复坑）。
    """

    def __init__(self) -> None:
        self._slots: list[dict[str, Any]] = []
        self._id_to_pos: dict[str, int] = {}
        self._index_to_pos: dict[int, int] = {}

    def feed(self, delta_tool_calls: list[Any]) -> None:
        for tc in delta_tool_calls:
            tc_id = getattr(tc, "id", None) or ""
            tc_index = getattr(tc, "index", None)
            fn = getattr(tc, "function", None)
            fn_name = (getattr(fn, "name", None) or "") if fn else ""
            fn_args = (getattr(fn, "arguments", None) or "") if fn else ""

            # 定位这个碎片属于哪个工具槽位
            pos: int | None = None
            if tc_id and tc_id in self._id_to_pos:
                pos = self._id_to_pos[tc_id]
            elif tc_id:
                # 收到全新 tool_call_id，开一个新槽位（防某些网关所有并行调用都发 index=0）
                pos = len(self._slots)
                self._slots.append(self._new_slot(tc_id))
                self._id_to_pos[tc_id] = pos
                if tc_index is not None:
                    self._index_to_pos[tc_index] = pos
            elif tc_index is not None and tc_index in self._index_to_pos:
                pos = self._index_to_pos[tc_index]
            elif self._slots:
                # 既没 id 也没 index 时，归入最近一个槽位
                pos = len(self._slots) - 1
            else:
                # 极端情况：第一片碎片既无 id 也无已有槽位，自动生成兜底 id
                fallback_id = f"call_{uuid.uuid4().hex[:10]}"
                pos = len(self._slots)
                self._slots.append(self._new_slot(fallback_id))
                self._id_to_pos[fallback_id] = pos
                if tc_index is not None:
                    self._index_to_pos[tc_index] = pos

            slot = self._slots[pos]
            if fn_name:
                # 防止部分兼容层重复发送完整函数名
                if not slot["function"]["name"]:
                    slot["function"]["name"] = fn_name
                elif not slot["function"]["name"].endswith(fn_name):
                    slot["function"]["name"] += fn_name
            if fn_args:
                slot["function"]["arguments"] += fn_args

            # 保留模型商扩展字段（例如 Gemini 的 extra_content / thought_signature）
            extra_content = getattr(tc, "extra_content", None)
            if extra_content is None and hasattr(tc, "model_extra") and tc.model_extra:
                extra_content = tc.model_extra.get("extra_content")
            if extra_content:
                slot["extra_content"] = extra_content

    @staticmethod
    def _new_slot(tc_id: str) -> dict[str, Any]:
        return {
            "id": tc_id,
            "type": "function",
            "function": {"name": "", "arguments": ""},
        }

    def build(self) -> list[dict[str, Any]]:
        return [s for s in self._slots if s["function"]["name"]]


def _open_stream_with_fallback(
    client: OpenAI,
    model_chain: list[str],
    messages: list[dict[str, Any]],
    timeout: float = 25.0,
) -> tuple[Any, str]:
    """建立流式连接，并在建连阶段遇到 429/503/超时时自动降级到备选模型。"""
    last_exc: Exception | None = None

    for model_name in model_chain:
        for attempt in range(1, 3):
            try:
                stream = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    tools=TOOLS_SCHEMA_V3,
                    tool_choice="auto",
                    temperature=0.2,
                    stream=True,
                    timeout=timeout,
                )
                return stream, model_name
            except APITimeoutError as exc:
                last_exc = exc
                print(f"  [Fallback] {model_name} 建连超时，自动切换下一个模型...")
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
    raise RuntimeError(f"所有模型流式建连失败：{model_chain}，最后错误：{last_exc}") from last_exc


def stream_agent_events(
    user_query: str,
    max_steps: int = 8,
) -> Iterator[dict[str, Any]]:
    """
    事件驱动的流式 Agent 内核（Python Generator）：
    对外只 yield 结构化事件字典，既可以在命令行实时渲染，也可以直接给 FastAPI SSE 推给前端。
    """
    client, model_chain = build_client()
    overall_start = time.perf_counter()

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": STREAM_SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]

    yield {"type": "init", "query": user_query, "model_chain": model_chain}

    for step in range(1, max_steps + 1):
        step_start = time.perf_counter()
        stream, used_model = _open_stream_with_fallback(client, model_chain, messages)
        if used_model != model_chain[0]:
            model_chain = [used_model] + [m for m in model_chain if m != used_model]

        yield {"type": "step_start", "step": step, "model": used_model}

        assembler = StreamToolCallAssembler()
        content_chunks: list[str] = []
        first_token_sec: float | None = None
        finish_reason: str | None = None

        for chunk in stream:
            # 生产防坑 1：流式末尾的 usage 统计包 choices 往往是空列表
            if not chunk.choices:
                continue
            choice = chunk.choices[0]
            if choice.finish_reason:
                finish_reason = choice.finish_reason

            delta = choice.delta
            if delta is None:
                continue

            # 如果流里吐出了工具调用碎片，喂给拼图桶
            if delta.tool_calls:
                assembler.feed(delta.tool_calls)

            # 如果流里吐出了正文文字碎片，立刻 yield 给前端做打字机显示
            if delta.content:
                if first_token_sec is None:
                    first_token_sec = time.perf_counter() - step_start
                    yield {"type": "first_token", "ttft_sec": first_token_sec}
                content_chunks.append(delta.content)
                yield {"type": "token", "text": delta.content}

        assembled_calls = assembler.build()
        full_text = "".join(content_chunks)
        step_elapsed = time.perf_counter() - step_start

        # 生产防坑 2：绝不盲信 finish_reason，直接看是否拼出了工具调用
        if not assembled_calls:
            yield {
                "type": "done",
                "steps": step,
                "step_elapsed_sec": step_elapsed,
                "ttft_sec": first_token_sec,
                "total_elapsed_sec": time.perf_counter() - overall_start,
                "final_text": full_text,
            }
            return

        # 写回包含 tool_calls 的 assistant 消息
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "tool_calls": assembled_calls,
        }
        if full_text:
            assistant_msg["content"] = full_text
        messages.append(assistant_msg)

        yield {
            "type": "tools_dispatch",
            "step": step,
            "llm_elapsed_sec": step_elapsed,
            "finish_reason": finish_reason,
            "tools": [
                {"name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                for c in assembled_calls
            ],
        }

        # 并发执行本轮所有工具！
        tool_results, wall_sec, serial_est_sec = execute_tools_parallel(assembled_calls)

        for res in tool_results:
            yield {
                "type": "tool_result",
                "name": res.name,
                "elapsed_sec": res.elapsed_sec,
                "output": res.output,
            }
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": res.tool_call_id,
                    "name": res.name,
                    "content": res.output,
                }
            )

        yield {
            "type": "parallel_summary",
            "count": len(tool_results),
            "wall_sec": wall_sec,
            "serial_est_sec": serial_est_sec,
        }

    yield {
        "type": "error",
        "message": f"达到最大步数限制 ({max_steps})，触发防死循环熔断。",
    }


def render_cli(user_query: str) -> None:
    """命令行消费者：演示前端拿到事件流后，如何丝滑展示状态提示 + 实时打字机输出。"""
    streaming_answer = False

    for event in stream_agent_events(user_query):
        etype = event["type"]

        if etype == "init":
            print("=" * 72)
            print(f"[用户问题] {event['query']}")
            print(f"[模型降级链] {' -> '.join(event['model_chain'])}")
            print("=" * 72)

        elif etype == "step_start":
            print(f"\n--- Step {event['step']} | 模型: {event['model']} ---")

        elif etype == "tools_dispatch":
            if streaming_answer:
                print("\n" + "-" * 72)
                streaming_answer = False
            names = [f"{t['name']}({t['arguments']})" for t in event["tools"]]
            print(
                f"  [模型决策耗时: {event['llm_elapsed_sec']:.2f}s | "
                f"本轮并行下发 {len(names)} 个工具]"
            )
            for item in names:
                print(f"    -> 派发工具: {item}")

        elif etype == "tool_result":
            tag = "[触发纠错]" if "校验失败" in event["output"] else "[工具完成]"
            preview = event["output"].replace("\n", " ")[:120]
            print(
                f"    {tag} {event['name']} ({event['elapsed_sec']:.2f}s): "
                f"{preview}{'...' if len(event['output']) > 120 else ''}"
            )

        elif etype == "parallel_summary":
            if event["count"] > 1:
                speedup = event["serial_est_sec"] / max(event["wall_sec"], 0.001)
                print(
                    f"  [并发提速对比] 共 {event['count']} 个工具 | "
                    f"串行预计 {event['serial_est_sec']:.2f}s -> "
                    f"并发实测 {event['wall_sec']:.2f}s (提速 {speedup:.2f}x)"
                )

        elif etype == "first_token":
            print(f"  [首字延迟 TTFT: {event['ttft_sec']:.2f}s] 开始实时流式输出：\n")
            print("-" * 72)
            streaming_answer = True

        elif etype == "token":
            # flush=True 确保不攒缓冲，立刻逐字蹦在终端屏幕上！
            sys.stdout.write(event["text"])
            sys.stdout.flush()

        elif etype == "done":
            if streaming_answer:
                print("\n" + "-" * 72)
            ttft_str = f"{event['ttft_sec']:.2f}s" if event["ttft_sec"] is not None else "N/A"
            print(
                f"\n[运行完成] 总步数: {event['steps']} | 最终回复 TTFT: {ttft_str} | "
                f"总耗时: {event['total_elapsed_sec']:.2f}s"
            )

        elif etype == "error":
            print(f"\n[错误] {event['message']}")


if __name__ == "__main__":
    # 故意设计一个需要同时查内部文档 + BI 实时数据 + 外部行业基准的综合调研题，
    # 方便你亲眼看到：1) 多线程并发执行提速  2) 最终报告逐字打字机流式输出 + TTFT 首字延迟！
    demo_query = (
        "请对比内部报告、BI 数据库和外部行业基准，分析 2026-Q3 华南区净留存率与流失客户情况"
        "是否落后于 SaaS 行业平均水平，并结合外部大模型推理降本基准，给出 Q4 降本与挽留建议。"
    )
    render_cli(demo_query)
