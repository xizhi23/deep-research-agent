"""
Day 2: Pydantic 驱动的工具注册中心（自动生成 Schema + 入参安检 + 友好报错引导自纠错）

相比 Day 1 的两大工程升级：
1. 不用再手写几百行容易拼错的 TOOLS_SCHEMA 字典 —— 直接从 Pydantic 模型自动生成！
2. 调用真实函数前，先过一道 Pydantic 安检；大模型一旦传错格式，自动把“错在哪+怎么改”翻译成人话返给它。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from day01_minimal_agent.tools import (
    calculate,
    list_documents,
    read_document,
    search_documents,
)
from day02_structured_and_retry.schemas import (
    CalculateArgs,
    EmptyArgs,
    QueryRegionKPIArgs,
    ReadDocArgs,
    SearchDocsArgs,
)

# 模拟企业内部 BI 数据库（展示 Agent 既能读文档，也能查结构化业务系统）
_MOCK_BI_DATABASE: dict[tuple[str, str], dict[str, Any]] = {
    ("华东区", "2026-Q3"): {"revenue_wan": 2180, "yoy": "+31.2%", "ndr": "118%", "churn_customers": 2},
    ("华北区", "2026-Q3"): {"revenue_wan": 1350, "yoy": "+18.5%", "ndr": "106%", "churn_customers": 4},
    ("华南区", "2026-Q3"): {"revenue_wan": 910, "yoy": "+12.0%", "ndr": "94%", "churn_customers": 11},
    ("其他区域", "2026-Q3"): {"revenue_wan": 420, "yoy": "+22.4%", "ndr": "102%", "churn_customers": 1},
}


def query_region_kpi(region: str, quarter: str) -> str:
    """查询企业内部 BI 系统里指定区域、指定季度的精确经营指标（含流失客户数）。"""
    record = _MOCK_BI_DATABASE.get((region, quarter))
    if not record:
        return f"BI 数据库中未查到 ({region}, {quarter}) 的记录。目前仅包含 2026-Q3 季度数据。"
    return (
        f"[BI系统实时查询结果 | {region} | {quarter}] "
        f"营收={record['revenue_wan']}万元, 同比={record['yoy']}, "
        f"净留存率NDR={record['ndr']}, 本季度流失客户数={record['churn_customers']}家。"
    )


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[..., str]

    def to_openai_schema(self) -> dict[str, Any]:
        """自动把 Pydantic 模型转成 OpenAI Function Calling 要求的 JSON Schema。"""
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)  # 去掉多余字段，省 Token
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


# 统一在这里注册所有工具（增删工具只需改这一处，不会出现函数和 Schema 对不上的 Bug）
REGISTERED_TOOLS: list[ToolSpec] = [
    ToolSpec(
        name="list_documents",
        description="列出知识库中所有可查阅的文档文件名。不确定有哪些资料时优先调用。",
        args_model=EmptyArgs,
        func=list_documents,
    ),
    ToolSpec(
        name="search_documents",
        description="按关键词搜索文档片段并返回 [文件名:行号]，适合快速定位细节。",
        args_model=SearchDocsArgs,
        func=search_documents,
    ),
    ToolSpec(
        name="read_document",
        description="读取指定文档全文，适合需要全面掌握报告内容时使用。",
        args_model=ReadDocArgs,
        func=read_document,
    ),
    ToolSpec(
        name="calculate",
        description="安全计算数学表达式（同比增速、占比、价差等）。凡有计算务必调用，禁止口算。",
        args_model=CalculateArgs,
        func=calculate,
    ),
    ToolSpec(
        name="query_region_kpi",
        description="查询公司 BI 数据库中某区域某季度的实时 KPI（包含文档里没有的『本季度流失客户数』）。",
        args_model=QueryRegionKPIArgs,
        func=query_region_kpi,
    ),
]

TOOL_MAP: dict[str, ToolSpec] = {t.name: t for t in REGISTERED_TOOLS}
TOOLS_SCHEMA_V2: list[dict[str, Any]] = [t.to_openai_schema() for t in REGISTERED_TOOLS]


def execute_tool_v2(name: str, raw_arguments: dict[str, Any]) -> str:
    """
    带 Pydantic 安检的工具执行器：
    1. 先检查工具名存不存在
    2. 再用 Pydantic 校验入参类型和业务规则（如区域全称、YYYY-QN 格式）
    3. 校验不通过时，把清晰的人话修改建议返给大模型，触发自我纠错！
    """
    spec = TOOL_MAP.get(name)
    if spec is None:
        return f"错误：未知工具 '{name}'。可用工具清单：{list(TOOL_MAP.keys())}"

    try:
        validated_args = spec.args_model.model_validate(raw_arguments)
    except ValidationError as exc:
        # 把 Pydantic 报错整理成大模型一眼能看懂的纠错提示
        reasons = [f"- 字段 `{'.'.join(str(x) for x in err['loc'])}`: {err['msg']}" for err in exc.errors()]
        return "工具参数校验失败，请根据以下提示修正参数后重新调用：\n" + "\n".join(reasons)

    try:
        return spec.func(**validated_args.model_dump())
    except Exception as exc:
        return f"工具执行异常（{type(exc).__name__}）：{exc}"
