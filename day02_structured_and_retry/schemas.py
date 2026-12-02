"""
Day 2: 数据结构定义（Pydantic 填空表）

大白话理解 Pydantic：
它就像一份“带自动安检的表格模板”：
1. 用于【工具入参】：大模型传来的参数必须先过 Pydantic 安检，少字段、格式错直接打回并告诉它怎么改。
2. 用于【最终输出】：逼着大模型把研究报告按固定字段填好，后端存数据库、前端画卡片直接拿字段用，再也不怕它乱写格式。
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator


# =============================================================================
# 一、工具入参模板（代替 Day 1 手写一大坨容易出错的 JSON Schema 字典）
# =============================================================================


class EmptyArgs(BaseModel):
    """无参数工具的占位模型。"""


class SearchDocsArgs(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="搜索关键词，多个词用空格隔开，例如 '华南 竞品'。",
    )


class ReadDocArgs(BaseModel):
    doc_name: str = Field(
        ...,
        min_length=1,
        description="带扩展名的文档文件名，例如 'q3_sales_report.md'。",
    )


class CalculateArgs(BaseModel):
    expression: str = Field(
        ...,
        min_length=1,
        description="标准数学表达式，例如 '(4860 - 3920) / 3920 * 100'。",
    )


class QueryRegionKPIArgs(BaseModel):
    """
    模拟企业内部 BI 数据库查询接口的入参校验：
    故意设置严格格式规则，演示大模型传错参数时如何靠 Pydantic 报错提示自动纠错。
    """

    region: str = Field(
        ...,
        description="区域名称，如 华东、华北、华南。",
    )
    quarter: str = Field(
        ...,
        description="季度编号，例如 2026年Q3。",
    )

    @field_validator("region")
    @classmethod
    def check_region_name(cls, v: str) -> str:
        valid_regions = ("华东区", "华北区", "华南区", "其他区域")
        if v not in valid_regions:
            raise ValueError(
                f"区域名称 '{v}' 不规范！数据库只认完整全称：{list(valid_regions)}，请补全'区'字后重试。"
            )
        return v

    @field_validator("quarter")
    @classmethod
    def check_quarter_format(cls, v: str) -> str:
        if not re.fullmatch(r"\d{4}-Q[1-4]", v):
            raise ValueError(
                f"季度格式 '{v}' 不合法！必须严格符合 'YYYY-QN' 格式（例如 '2026-Q3'），请修正后重试。"
            )
        return v


# =============================================================================
# 二、最终研究报告的【结构化输出】模板（Structured Outputs）
# =============================================================================


class KeyMetric(BaseModel):
    name: str = Field(..., description="指标名称，例如 '2026 Q3 总营收同比增速'")
    value: str = Field(..., description="精确数值，例如 '23.98%' 或 '94%'")
    formula_or_detail: str = Field(..., description="计算过程或关键明细说明")
    source_doc: str = Field(..., description="数据来源文件名或数据源名称，禁止编造")


class ActionItem(BaseModel):
    priority: Literal["P0", "P1", "P2"] = Field(..., description="优先级，只能是 P0/P1/P2")
    owner_team: str = Field(..., description="建议负责部门，如 产品部 / 华南销售部 / 技术研发部")
    action: str = Field(..., description="具体可落地的行动措施")
    expected_impact: str = Field(..., description="预期达成的量化或业务效果")


class ResearchReport(BaseModel):
    """企业级深度研究报告（强类型结构化输出，可直接入库或给前端渲染卡片）。"""

    title: str = Field(..., description="简洁有力的报告标题")
    executive_summary: str = Field(..., description="2~3 句话说清核心结论，给老板 10 秒看懂")
    risk_level: Literal["low", "medium", "high"] = Field(
        ..., description="当前业务整体风险等级，只能从 low / medium / high 三选一"
    )
    key_metrics: list[KeyMetric] = Field(
        ..., min_length=1, description="报告中涉及的所有核心量化指标列表"
    )
    root_causes: list[str] = Field(
        ..., min_length=1, description="问题根因分析列表，每条需基于查证事实"
    )
    action_items: list[ActionItem] = Field(
        ..., min_length=1, description="按优先级排序的 Q4 改进建议清单"
    )
    cited_sources: list[str] = Field(
        ..., min_length=1, description="本次报告实际参考过的所有文档名或工具数据源"
    )
