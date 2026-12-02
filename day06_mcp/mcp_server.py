"""
Day 6-7: 标准企业级 MCP Server（AI 世界的 USB-C 能力提供方）

大白话理解：
以前我们把工具函数写死在某个 Agent 代码里，换个项目或给 Cursor / Antigravity 用就得重写一遍。
现在用官方 MCP SDK（FastMCP）把企业知识库、BI 数据库、安全计算器打包成一个标准 MCP Server：
1. 对外暴露 Tools（能干活的函数）：任何支持 MCP 的 Agent 插上就能自动发现并调用。
2. 对外暴露 Resources（只读数据资源）：比如公司统一的《KPI 指标口径字典》。

Windows / Stdio 传输避坑铁律（面试常问）：
使用 transport="stdio" 时，标准输出 stdout 是 JSON-RPC 协议专用通信管道！
绝对禁止在 Server 代码里写 print(...)，否则会把通信包彻底搅乱报错；调试日志只能写到 sys.stderr。
"""

from __future__ import annotations

import re

try:
    # MCP Python SDK v2 标准入口
    from mcp.server.mcpserver import MCPServer
except ImportError:
    # 兼容旧版 MCP SDK v1
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from day01_minimal_agent.tools import (
    calculate as _safe_calculate,
    list_documents as _list_documents,
    read_document as _read_document,
    search_documents as _search_documents,
)
from day02_structured_and_retry.tools_v2 import query_region_kpi as _query_region_kpi

# 创建一个标准 MCP Server 实例
mcp = MCPServer("enterprise-research-server")


# =============================================================================
# 1. MCP Tools：把企业能力包装成标准工具（自动从类型注解和 docstring 生成 inputSchema）
# =============================================================================


@mcp.tool()
def list_documents() -> str:
    """列出企业本地知识库中所有可查阅的文档文件名。不确定有哪些资料时优先调用。"""
    return _list_documents()


@mcp.tool()
def search_documents(query: str) -> str:
    """按关键词搜索企业文档中的匹配片段并返回 [文件名:行号]，多个关键词用空格隔开。"""
    return _search_documents(query)


@mcp.tool()
def read_document(doc_name: str) -> str:
    """读取指定文档的完整内容（内置路径穿越安全校验，仅限 data/ 目录内文件）。"""
    return _read_document(doc_name)


@mcp.tool()
def query_region_kpi(region: str, quarter: str) -> str:
    """
    查询公司 BI 数据库中某区域某季度的实时经营 KPI（含流失客户数）。
    参数规范：
    - region：必须为完整区域全称，如 '华东区'、'华北区'、'华南区'、'其他区域'
    - quarter：必须为 'YYYY-QN' 格式，例如 '2026-Q3'
    """
    valid_regions = ("华东区", "华北区", "华南区", "其他区域")
    errors: list[str] = []
    if region not in valid_regions:
        errors.append(f"region='{region}' 不规范，必须是 {list(valid_regions)} 之一")
    if not re.fullmatch(r"\d{4}-Q[1-4]", quarter):
        errors.append(f"quarter='{quarter}' 格式非法，必须严格符合 'YYYY-QN'（如 '2026-Q3'）")
    if errors:
        return "工具参数校验失败，请按提示修正后重试：" + "；".join(errors)
    return _query_region_kpi(region, quarter)


@mcp.tool()
def calculate(expression: str) -> str:
    """安全计算标准数学表达式（如同比增速、价差占比等），基于 AST 白名单解析，禁止心算。"""
    return _safe_calculate(expression)


# =============================================================================
# 2. MCP Resources：对外暴露只读的企业静态数据资源（面试加分：MCP 不止有 Tools！）
# =============================================================================


@mcp.resource("enterprise://glossary/kpi")
def get_kpi_glossary() -> str:
    """企业内部经营分析统一指标口径字典（只读资源）。"""
    return (
        "【公司经营分析统一指标口径】\n"
        "1. 净留存率 (NDR)：>= 100% 为健康扩张，低于 100% 为高危流失红线。\n"
        "2. 价格溢价率公式：(我方定价 - 竞品定价) / 竞品定价 * 100%。\n"
        "3. 营收同比增速公式：(本期营收 - 去年同期营收) / 去年同期营收 * 100%。\n"
        "4. 所有对外汇报结论必须标注来源文件名或 BI 数据源。"
    )


if __name__ == "__main__":
    # 通过 Stdio 管道启动标准 MCP 服务（注意：千万不要在这里 print！）
    mcp.run(transport="stdio")
