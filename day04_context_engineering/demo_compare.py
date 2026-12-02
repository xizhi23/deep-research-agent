"""
Day 4: 上下文工程 A/B 量化对比实验（裸奔版 vs 上下文工程优化版）

用同一套 3 轮连续追问任务，分别跑两组实验：
- A 组（对照组 - 裸奔版）：不做任何上下文裁剪与压缩，所有读过的长文档和旧历史每轮全量重传。
- B 组（优化组 - 上下文工程版）：启用一级旧工具瘦身 + 二级超预算自动摘要压缩 + 静态前缀缓存友好规范。

最终直接打印量化对比表（累计 Input Token 降幅、峰值上下文降幅、关键硬事实保真度检查）。

运行方式（在项目根目录执行）：
    python -m day04_context_engineering.demo_compare
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from openai import APIStatusError, APITimeoutError, OpenAI

from day01_minimal_agent.agent import build_client
from day03_streaming_and_parallel.parallel_tools import (
    TOOLS_SCHEMA_V3,
    execute_tools_parallel,
)
from day04_context_engineering.context_manager import (
    ContextManager,
    estimate_messages_tokens,
)

# Prompt Caching 黄金规范：System Prompt 必须 100% 静态不变！绝不要在头部放 datetime.now()
STATIC_SYSTEM_PROMPT = """你是一名严谨的企业深度研究与数据分析助手。

工作规范：
1. 必须优先调用工具查阅企业文档与 BI 数据库，严禁凭空编造数字。
2. 涉及比例、增速或节省金额计算时，调用 calculate 工具确保准确。
3. 结论简明扼要，所有关键数字后注明来源文档（如 [来源: q3_operation_logs.md]）。
"""

MULTI_TURN_QUESTIONS = [
    # 第 1 轮：逼着 Agent 读进 2500 字长运营日志 + 销售报告，让上下文迅速膨胀
    "第 1 轮调研：请读取 q3_operation_logs.md 和 q3_sales_report.md，找出 2026 年 Q3 大模型推理 API 340 万元费用中，最烧钱的两个模块分别花了多少钱、技术根因与预计节省金额，以及日志里华南区流失客户的访谈痛点。",
    # 第 2 轮：继续读竞品报告并查 BI，进一步拉长上下文
    "第 2 轮调研：请查阅 competitor_brief.md 并调用 BI 工具查出 2026-Q3 华南区流失客户数，分析竞品 A 的定价和短板。",
    # 第 3 轮：综合前两轮硬事实（专门检验上下文压缩后有没有“变傻”或忘掉第 1 轮数字！）
    "第 3 轮综合决策：无需再重读文档，直接综合前两轮查到的精确数字，给老板写一份简短的 Q4 行动方案：用 calculate 算出修复合同审查与智能客服模块预计合计能省多少钱，并明确针对华南区 11 家流失客户应推出什么价位的精简版套餐。",
]


@dataclass
class RunMetrics:
    label: str
    total_llm_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_tokens: int = 0
    peak_input_tokens: int = 0
    elapsed_sec: float = 0.0
    final_answer: str = ""
    tool_pruned_count: int = 0
    compaction_count: int = 0


def _call_llm(
    client: OpenAI,
    model_chain: list[str],
    messages: list[dict[str, Any]],
    timeout: float = 25.0,
) -> tuple[Any, str]:
    last_exc: Exception | None = None
    for model_name in model_chain:
        for attempt in range(1, 3):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    tools=TOOLS_SCHEMA_V3,
                    tool_choice="auto",
                    temperature=0.1,
                    timeout=timeout,
                )
                return resp, model_name
            except APITimeoutError as exc:
                last_exc = exc
                print(f"  [Fallback] {model_name} 超时，切换下一个模型...")
                break
            except APIStatusError as exc:
                last_exc = exc
                if exc.status_code in (429, 500, 502, 503, 504):
                    if attempt == 1:
                        wait = 4.0 if exc.status_code == 429 else 1.5
                        print(f"  [Retry]    {model_name} 返回 HTTP {exc.status_code}，{wait:.1f}s 后重试...")
                        time.sleep(wait)
                        continue
                    print(f"  [Fallback] {model_name} 仍返回 HTTP {exc.status_code}，切换备选模型...")
                    break
                raise
    assert last_exc is not None
    raise RuntimeError(f"所有模型不可用：{model_chain}，错误：{last_exc}") from last_exc


def _extract_cached_tokens(usage: Any) -> int:
    """尝试读取厂商返回的前缀缓存命中 Token 数（Prompt Caching 监控指标）。"""
    if usage is None:
        return 0
    details = getattr(usage, "prompt_tokens_details", None)
    if details is None:
        return 0
    return int(getattr(details, "cached_tokens", 0) or 0)


def run_multi_turn_session(
    label: str,
    use_context_engineering: bool,
) -> RunMetrics:
    client, model_chain = build_client()
    ctx_mgr = ContextManager(
        token_budget=1500,
        min_old_history_tokens=900,
        tool_clear_char_threshold=450,
    )
    metrics = RunMetrics(label=label)
    messages: list[dict[str, Any]] = [{"role": "system", "content": STATIC_SYSTEM_PROMPT}]
    t_start = time.perf_counter()

    print(f"\n{'=' * 74}")
    print(f"开始运行：{label}")
    print(f"{'=' * 74}")

    for turn_idx, question in enumerate(MULTI_TURN_QUESTIONS, start=1):
        messages.append({"role": "user", "content": question})
        print(f"\n[Turn {turn_idx}] {question[:52]}...")

        # 关键修复：只在每轮新对话开始时整理一次上下文，单轮内部多步调用保持前缀稳定！
        if use_context_engineering and turn_idx > 1:
            prev_events = len(ctx_mgr.stats.events)
            messages = ctx_mgr.prepare_on_new_turn(messages, client, model_chain)
            for ev in ctx_mgr.stats.events[prev_events:]:
                print(f"  {ev}")

        for step in range(1, 7):
            est_tokens = estimate_messages_tokens(messages)
            resp, used_model = _call_llm(client, model_chain, messages)
            if used_model != model_chain[0]:
                model_chain = [used_model] + [m for m in model_chain if m != used_model]

            usage = resp.usage
            in_tok = (usage.prompt_tokens or 0) if usage else est_tokens
            out_tok = (usage.completion_tokens or 0) if usage else 0
            cached_tok = _extract_cached_tokens(usage)

            metrics.total_llm_calls += 1
            metrics.total_input_tokens += in_tok
            metrics.total_output_tokens += out_tok
            metrics.total_cached_tokens += cached_tok
            metrics.peak_input_tokens = max(metrics.peak_input_tokens, in_tok)

            choice = resp.choices[0]
            msg = choice.message
            print(
                f"  Step {step} ({used_model}) | 实际 input={in_tok} tokens "
                f"(cache命中={cached_tok}) | output={out_tok}"
            )

            if not msg.tool_calls:
                answer = msg.content or ""
                messages.append({"role": "assistant", "content": answer})
                metrics.final_answer = answer
                print(f"  [Turn {turn_idx} 完成] 回答长度 {len(answer)} 字")
                break

            # 写回 assistant 的 tool_calls 并并发执行工具
            messages.append(msg.model_dump(exclude_none=True))
            calls_payload = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
                }
                for tc in msg.tool_calls
            ]
            tool_results, _, _ = execute_tools_parallel(calls_payload)
            for res in tool_results:
                print(f"    -> 工具 {res.name} 返回 {len(res.output)} 字符")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": res.tool_call_id,
                        "name": res.name,
                        "content": res.output,
                    }
                )

    metrics.elapsed_sec = time.perf_counter() - t_start
    metrics.tool_pruned_count = ctx_mgr.stats.tool_pruned_count
    metrics.compaction_count = ctx_mgr.stats.compaction_count
    return metrics


def check_key_facts(answer: str) -> tuple[int, list[str]]:
    """自动核对第 3 轮最终答案是否完整保留了前两轮查到的硬事实（验证瘦身不降智）。"""
    checks = {
        "合同+客服合计节省 151 万": ("151" in answer),
        "合同审查节省 102 万或支出 185 万": ("102" in answer or "185" in answer),
        "智能客服节省 49 万或支出 98 万": ("49" in answer or "98" in answer),
        "华南区流失 11 家客户": ("11" in answer),
        "精简版参考价位 2.5~3.0 万 / 2.8 万": ("2.5" in answer or "2.8" in answer or "3.0" in answer or "3 万" in answer),
    }
    passed = [k for k, ok in checks.items() if ok]
    return len(passed), [f"{'PASS' if ok else 'MISS'} - {k}" for k, ok in checks.items()]


if __name__ == "__main__":
    baseline = run_multi_turn_session(
        label="A 组（对照组：无上下文管理，全量重传）",
        use_context_engineering=False,
    )
    time.sleep(2.5)  # 避免连续跑两组触发免费层短时间 RPM 限流
    optimized = run_multi_turn_session(
        label="B 组（优化组：旧工具瘦身 + 自动摘要压缩）",
        use_context_engineering=True,
    )

    # 量化对比计算
    input_diff = baseline.total_input_tokens - optimized.total_input_tokens
    input_save_pct = (input_diff / baseline.total_input_tokens * 100) if baseline.total_input_tokens else 0.0
    peak_diff = baseline.peak_input_tokens - optimized.peak_input_tokens
    peak_save_pct = (peak_diff / baseline.peak_input_tokens * 100) if baseline.peak_input_tokens else 0.0

    base_score, base_details = check_key_facts(baseline.final_answer)
    opt_score, opt_details = check_key_facts(optimized.final_answer)

    print("\n" + "=" * 74)
    print("Day 4 上下文工程 A/B 量化对比报告（可直接写进简历的实验思维！）")
    print("=" * 74)
    print(f"{'核心指标':<24} | {'A 组（裸奔版）':>16} | {'B 组（上下文工程）':>18}")
    print("-" * 74)
    print(f"{'LLM 调用次数':<24} | {baseline.total_llm_calls:>16} | {optimized.total_llm_calls:>18}")
    print(f"{'累计 Input Tokens':<24} | {baseline.total_input_tokens:>16} | {optimized.total_input_tokens:>18}")
    print(f"{'峰值单次 Input Tokens':<24} | {baseline.peak_input_tokens:>16} | {optimized.peak_input_tokens:>18}")
    print(f"{'Prefix Cache 命中 Tokens':<24} | {baseline.total_cached_tokens:>16} | {optimized.total_cached_tokens:>18}")
    print(f"{'旧工具折叠 / 摘要压缩次数':<24} | {'0 / 0':>16} | {f'{optimized.tool_pruned_count} / {optimized.compaction_count}':>18}")
    print(f"{'第 3 轮硬事实保真得分':<24} | {f'{base_score} / 5':>16} | {f'{opt_score} / 5':>18}")
    print(f"{'总耗时 (秒)':<24} | {baseline.elapsed_sec:>15.2f}s | {optimized.elapsed_sec:>17.2f}s")
    print("-" * 74)
    print(f"累计 Input Token 变化：{input_save_pct:+.1f}%（节省 {input_diff} tokens）")
    print(f"峰值单次上下文变化  ：{peak_save_pct:+.1f}%（压降 {peak_diff} tokens）")
    print("\nB 组第 3 轮关键事实核对明细：")
    for line in opt_details:
        print(f"  - {line}")
    print("\nB 组第 3 轮最终汇报预览：\n" + "-" * 74)
    print(optimized.final_answer)
