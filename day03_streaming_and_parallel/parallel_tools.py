"""
Day 3: 多线程并发工具执行器（ThreadPoolExecutor）

大白话核心思路：
Day 1 和 Day 2 虽然大模型一轮能同时发 3 个工具请求，但代码用普通 for 循环一个一个排队跑（串行）。
只要某个工具需要查数据库或调外部网页接口（I/O 等待），串行耗时就会翻倍。
这里改用线程池 ThreadPoolExecutor 让同一轮的多个工具同时出发，跑完再按原顺序汇总，
并自动计算“串行总耗时 vs 实际并发耗时”的提速对比。
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field

from day02_structured_and_retry.tools_v2 import (
    REGISTERED_TOOLS,
    ToolSpec,
    execute_tool_v2,
)

# 模拟外部行业研报/竞品基准接口（带有真实网络 I/O 等待感，方便肉眼观察并发提速效果）
_EXTERNAL_BENCHMARKS: dict[str, str] = {
    "saas": "[行业基准库 | 2026企业SaaS] 行业平均净留存率 NDR=105%，优秀水平 >=115%；中小客户价格敏感度极高，常见低价入门版定价在 2.5~3.2 万元/年。",
    "ai成本": "[行业基准库 | 2026大模型推理成本] 企业落地大小模型路由 + 语义缓存后，单次问答推理成本平均下降 42%~58%，毛利率可修复 2~4 个百分点。",
    "华南": "[行业基准库 | 2026华南区域市场] 华南跨境电商与中小 SaaS 客群偏好低门槛、即开即用产品，对“无幻觉引用溯源”和“私有化安全”付费意愿正在快速上升。",
}


class MarketBenchmarkArgs(BaseModel):
    topic: str = Field(
        ...,
        min_length=1,
        description="想查的行业基准主题关键词，例如 'saas'、'ai成本' 或 '华南'。",
    )


def query_market_benchmark(topic: str) -> str:
    """模拟调用外部行业研究 API（模拟 1.2 秒网络延迟，用来演示多线程并发提速）。"""
    time.sleep(1.2)
    key = topic.strip().lower()
    for name, info in _EXTERNAL_BENCHMARKS.items():
        if name in key or key in name:
            return info
    return (
        f"[行业基准库] 暂未命中 '{topic}' 的专题报告。"
        f"当前支持检索主题：{list(_EXTERNAL_BENCHMARKS.keys())}。"
    )


# 在 Day 2 工具集基础上，追加外部基准查询工具
_BENCHMARK_SPEC = ToolSpec(
    name="query_market_benchmark",
    description="查询外部行业研究基准数据（如 SaaS 行业平均 NDR、大模型推理降本基准、华南市场客群特征）。",
    args_model=MarketBenchmarkArgs,
    func=query_market_benchmark,
)

TOOLS_V3_LIST: list[ToolSpec] = [*REGISTERED_TOOLS, _BENCHMARK_SPEC]
TOOLS_SCHEMA_V3: list[dict[str, Any]] = [t.to_openai_schema() for t in TOOLS_V3_LIST]


def execute_single_tool_v3(name: str, raw_args_str: str) -> tuple[str, float]:
    """执行单个工具并返回 (结果文本, 耗时秒数)。"""
    t0 = time.perf_counter()

    try:
        parsed_args = json.loads(raw_args_str or "{}")
        if not isinstance(parsed_args, dict):
            raise ValueError("参数必须是 JSON 对象")
    except Exception as exc:
        output = f"参数 JSON 解析失败（{exc}），原始参数: {raw_args_str}。请返回合法 JSON。"
        return output, time.perf_counter() - t0

    if name == _BENCHMARK_SPEC.name:
        try:
            validated = _BENCHMARK_SPEC.args_model.model_validate(parsed_args)
            output = _BENCHMARK_SPEC.func(**validated.model_dump())
        except Exception as exc:
            output = f"工具参数或执行异常（{type(exc).__name__}）：{exc}"
    else:
        # 复用 Day 2 带 Pydantic 门卫的执行器；顺便给文件/BI 查询加 0.4s 模拟真实微服务 I/O
        if name in ("read_document", "query_region_kpi"):
            time.sleep(0.4)
        output = execute_tool_v2(name, parsed_args)

    return output, time.perf_counter() - t0


@dataclass
class ToolRunResult:
    tool_call_id: str
    name: str
    raw_arguments: str
    output: str
    elapsed_sec: float


def execute_tools_parallel(
    tool_calls: list[dict[str, Any]],
    max_workers: int = 4,
) -> tuple[list[ToolRunResult], float, float]:
    """
    并发执行同一轮的所有工具调用，并严格保持原始顺序返回结果。

    返回值：
    - results: 按原始 tool_calls 顺序排列的结果列表
    - wall_sec: 并发实际耗费的墙钟时间（用户真实等待时间）
    - serial_est_sec: 如果串行一个个排队跑预计要花的时间（各工具耗时累加）
    """
    if not tool_calls:
        return [], 0.0, 0.0

    wall_start = time.perf_counter()

    def _run_one(tc: dict[str, Any]) -> ToolRunResult:
        fn = tc["function"]
        output, elapsed = execute_single_tool_v3(fn["name"], fn.get("arguments", "{}"))
        return ToolRunResult(
            tool_call_id=tc["id"],
            name=fn["name"],
            raw_arguments=fn.get("arguments", "{}"),
            output=output,
            elapsed_sec=elapsed,
        )

    # 只有一个工具时直接当前线程跑，省去线程池调度开销
    if len(tool_calls) == 1:
        results = [_run_one(tool_calls[0])]
    else:
        workers = min(max_workers, len(tool_calls))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # executor.map 天然按输入顺序返回结果，保证写回 messages 顺序不乱
            results = list(pool.map(_run_one, tool_calls))

    wall_sec = time.perf_counter() - wall_start
    serial_est_sec = sum(r.elapsed_sec for r in results)
    return results, wall_sec, serial_est_sec
