"""
Day 14: Enterprise Deep Research Agent V1 统一工具箱

将第 1–2 周核心能力合体为面向生产的 4 个正交工具（避免工具冗余导致 Tool Calling 准确率下降）：
1. hybrid_search_kb：Day 11-12 四层混合检索（BM25 + 3072维向量 + RRF + LLM Rerank），带精确行号溯源 [文件名:L起-L止]；
2. query_region_kpi：结构化企业 BI 实时数据库查询（带 Pydantic 严苛入参安检与自纠错提示）；
3. query_market_benchmark：外部行业基准数据库查询；
4. calculate：AST 白名单安全算术计算器（严禁 eval RCE）。

并发优化（来自 Day 3 实测结论）：
- I/O 密集型工具（检索/查库/行业基准）走 ThreadPoolExecutor 保序并发；
- 纯微秒级本地计算（calculate）直接同步执行，省去线程创建开销。
"""

from __future__ import annotations

import contextvars
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, field_validator

from day01_minimal_agent.tools import calculate
from day02_structured_and_retry.schemas import CalculateArgs
from day02_structured_and_retry.tools_v2 import query_region_kpi
from deep_research_v1.rag_engine import HybridRAGEngine
from deep_research_v1.tracing import default_tracer


class RegionKPIArgs(BaseModel):
    """V1 生产版 BI 入参模型：清晰描述减少无谓报错，同时保留严格后端校验护栏。"""

    region: str = Field(..., description="完整区域全称，必须为 '华东区'、'华北区'、'华南区' 或 '其他区域'。")
    quarter: str = Field(..., description="标准季度格式 YYYY-QN，例如 '2026-Q3'。")

    @field_validator("region")
    @classmethod
    def check_region_name(cls, v: str) -> str:
        valid_regions = ("华东区", "华北区", "华南区", "其他区域")
        if v not in valid_regions:
            raise ValueError(f"区域名称 '{v}' 不规范，请使用完整全称：{list(valid_regions)}。")
        return v

    @field_validator("quarter")
    @classmethod
    def check_quarter_format(cls, v: str) -> str:
        if not re.fullmatch(r"\d{4}-Q[1-4]", v):
            raise ValueError(f"季度格式 '{v}' 不规范，请使用 YYYY-QN 格式，例如 '2026-Q3'。")
        return v

_EXTERNAL_BENCHMARKS: dict[str, str] = {
    "saas": "[行业基准库 | 2026企业SaaS] 行业平均净留存率 NDR=105%，优秀水平 >=115%；中小客户价格敏感度极高，常见低价入门版定价在 2.5~3.2 万元/年。",
    "ai成本": "[行业基准库 | 2026大模型推理成本] 企业落地大小模型路由 + 语义缓存后，单次问答推理成本平均下降 42%~58%，毛利率可修复 2~4 个百分点。",
    "华南": "[行业基准库 | 2026华南区域市场] 华南跨境电商与中小 SaaS 客群偏好低门槛、即开即用产品，对“无幻觉引用溯源”和“私有化安全”付费意愿正在快速上升。",
}


class HybridSearchArgs(BaseModel):
    query: str = Field(
        ...,
        min_length=2,
        description="改写后的聚焦检索语句，例如 '华南区流失客户访谈痛点'、'竞品A 短板 护城河' 或 '合同审查 185万 前缀缓存'。",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
        description="返回精排切片条数，默认 3。",
    )


class MarketBenchmarkArgs(BaseModel):
    topic: str = Field(
        ...,
        min_length=1,
        description="外部行业基准主题关键词，支持 'saas'、'ai成本' 或 '华南'。",
    )


def _query_market_benchmark_fast(topic: str) -> str:
    time.sleep(0.25)
    key = topic.strip().lower()
    for name, info in _EXTERNAL_BENCHMARKS.items():
        if name in key or key in name:
            return info
    return (
        f"[行业基准库] 暂未命中 '{topic}' 的专题报告。"
        f"当前支持检索主题：{list(_EXTERNAL_BENCHMARKS.keys())}。"
    )


@dataclass
class V1ToolResult:
    tool_call_id: str
    name: str
    raw_arguments: str
    output: str
    elapsed_sec: float
    citations: list[str]


class ResearchToolkit:
    """V1 生产工具箱：结构化查库 + 非结构化混合检索 + AST 安全计算。"""

    def __init__(self, rag_engine: HybridRAGEngine) -> None:
        self.rag = rag_engine
        self._registry: dict[str, tuple[type[BaseModel], Any, str]] = {
            "hybrid_search_kb": (
                HybridSearchArgs,
                self._hybrid_search,
                (
                    "在企业内部文档库（销售简报、竞品情报、运营与算力账单日志）中执行四层混合检索"
                    "（BM25关键词 + 语义向量 + RRF融合 + Rerank精排），返回带精确行号 [文件名:L起-L止] 的原文片段。"
                    "复杂问题请拆成 2~3 个聚焦短查询并发调用。"
                ),
            ),
            "query_region_kpi": (
                RegionKPIArgs,
                query_region_kpi,
                "查询企业 BI 数据库中的分区域实时 KPI（营收、同比、NDR、流失客户数）。区域须传全称如'华南区'/'华东区'，季度须为 YYYY-QN 如 '2026-Q3'。",
            ),
            "query_market_benchmark": (
                MarketBenchmarkArgs,
                _query_market_benchmark_fast,
                "查询外部行业研究基准数据（SaaS 平均 NDR、大模型推理降本基准、华南市场客群特征）。",
            ),
            "calculate": (
                CalculateArgs,
                calculate,
                "执行精确数学算术计算（同比增速、溢价率、占比、费用节省合计等），严禁心算。",
            ),
        }

    def _hybrid_search(self, query: str, top_k: int = 3) -> tuple[str, list[str]]:
        res = self.rag.search_with_debug(query, top_k=top_k, use_rerank=True)
        hits = res["final"]
        citations = [h.chunk.citation for h in hits]
        return self.rag.format_hits_for_agent(hits), citations

    def openai_schemas(self) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        for name, (model_cls, _, desc) in self._registry.items():
            raw_schema = model_cls.model_json_schema()
            raw_schema.pop("title", None)
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": raw_schema,
                    },
                }
            )
        return schemas

    def execute_one(self, tool_call_id: str, name: str, raw_args: str) -> V1ToolResult:
        t0 = time.perf_counter()
        citations: list[str] = []

        with default_tracer.span(
            name=f"tool.{name}",
            span_type="tool",
            attributes={"arguments": raw_args[:300]},
        ) as sp:
            if name not in self._registry:
                msg = f"错误：未注册的工具 '{name}'，可用工具：{list(self._registry.keys())}"
                sp.mark_error("tool_validation_error", msg)
                return V1ToolResult(
                    tool_call_id=tool_call_id,
                    name=name,
                    raw_arguments=raw_args,
                    output=msg,
                    elapsed_sec=time.perf_counter() - t0,
                    citations=[],
                )

            try:
                parsed = json.loads(raw_args or "{}")
                if not isinstance(parsed, dict):
                    raise ValueError("参数必须是 JSON 对象")
            except Exception as exc:
                msg = f"参数 JSON 解析失败（{exc}），请修正后重试。"
                sp.mark_error("tool_validation_error", msg)
                return V1ToolResult(
                    tool_call_id=tool_call_id,
                    name=name,
                    raw_arguments=raw_args,
                    output=msg,
                    elapsed_sec=time.perf_counter() - t0,
                    citations=[],
                )

            args_model, fn, _ = self._registry[name]
            try:
                validated = args_model.model_validate(parsed)
            except Exception as exc:
                msg = f"参数校验未通过，请按提示修正参数后重试：\n{exc}"
                sp.mark_error("tool_validation_error", str(exc))
                return V1ToolResult(
                    tool_call_id=tool_call_id,
                    name=name,
                    raw_arguments=raw_args,
                    output=msg,
                    elapsed_sec=time.perf_counter() - t0,
                    citations=[],
                )

            try:
                res = fn(**validated.model_dump())
                if isinstance(res, tuple):
                    output, citations = res
                else:
                    output = str(res)
                    if name == "query_region_kpi":
                        citations = [f"BI数据库:{validated.region}/{validated.quarter}"]
                    elif name == "query_market_benchmark":
                        citations = [f"行业基准库:{validated.topic}"]
                sp.attributes["citations"] = citations
                sp.attributes["output_chars"] = len(output)
            except Exception as exc:
                output = f"工具 '{name}' 执行异常（{type(exc).__name__}）：{exc}"
                sp.mark_error("tool_runtime_error", output)

            return V1ToolResult(
                tool_call_id=tool_call_id,
                name=name,
                raw_arguments=raw_args,
                output=output,
                elapsed_sec=time.perf_counter() - t0,
                citations=citations,
            )

    def execute_parallel(
        self,
        tool_calls: list[dict[str, Any]],
        max_workers: int = 4,
    ) -> tuple[list[V1ToolResult], float]:
        """
        I/O 工具并发执行保序返回（V2 升级）：
        1. 同轮次重复调用去重（Dedup）：避免模型同一轮发两次相同检索浪费算力与 RPM；
        2. 使用 copy_context 跨线程透传 Trace 上下文防断链；
        3. 纯微秒级本地计算（calculate）直接同步执行，省去线程创建开销。
        """
        if not tool_calls:
            return [], 0.0

        t0 = time.perf_counter()

        # 按 (工具名, 归一化参数) 对本轮并发调用做去重分组
        def _sig(tc: dict[str, Any]) -> str:
            fn = tc["function"]
            raw_a = fn.get("arguments", "{}")
            try:
                norm_a = json.dumps(json.loads(raw_a), sort_keys=True, ensure_ascii=False)
            except Exception:
                norm_a = raw_a.strip()
            return f"{fn['name']}::{norm_a}"

        unique_calls: list[dict[str, Any]] = []
        sig_to_unique_idx: dict[str, int] = {}
        call_map: list[int] = []

        for tc in tool_calls:
            s = _sig(tc)
            if s not in sig_to_unique_idx:
                sig_to_unique_idx[s] = len(unique_calls)
                unique_calls.append(tc)
            call_map.append(sig_to_unique_idx[s])

        all_cpu_tiny = all(tc["function"]["name"] == "calculate" for tc in unique_calls)

        def _run(tc: dict[str, Any]) -> V1ToolResult:
            fn = tc["function"]
            return self.execute_one(tc["id"], fn["name"], fn.get("arguments", "{}"))

        if len(unique_calls) == 1 or all_cpu_tiny:
            unique_results = [_run(tc) for tc in unique_calls]
        else:
            contexts = [contextvars.copy_context() for _ in unique_calls]
            with ThreadPoolExecutor(max_workers=min(max_workers, len(unique_calls))) as pool:
                unique_results = list(
                    pool.map(lambda pair: pair[0].run(_run, pair[1]), zip(contexts, unique_calls))
                )

        # 按原始 tool_calls 顺序回填（命中去重项直接复用输出，绑定回对应的 tool_call_id）
        results: list[V1ToolResult] = []
        for orig_tc, uidx in zip(tool_calls, call_map):
            base = unique_results[uidx]
            if base.tool_call_id == orig_tc["id"]:
                results.append(base)
            else:
                results.append(
                    V1ToolResult(
                        tool_call_id=orig_tc["id"],
                        name=base.name,
                        raw_arguments=orig_tc["function"].get("arguments", "{}"),
                        output=base.output,
                        elapsed_sec=0.0,
                        citations=list(base.citations),
                    )
                )

        return results, time.perf_counter() - t0
