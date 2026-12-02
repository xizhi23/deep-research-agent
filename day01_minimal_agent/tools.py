"""
Day 1: 工具层（Tools Registry + 安全执行）

面试高频考点体现：
1. 工具描述（description）和参数 Schema 决定了 LLM 选工具与传参的准确率。
2. 安全边界（Guardrails）：
   - 文件读取必须校验路径防止目录穿越（Path Traversal，如 ../../.env）。
   - 计算器禁止使用原始 eval()，改用 AST 白名单解析，防止任意代码执行（RCE）。
3. 工程容错：工具执行出错时返回结构化错误提示字符串，而不是直接崩溃，让 LLM 有机会自我纠错。
"""

from __future__ import annotations

import ast
import operator
from pathlib import Path
from typing import Any, Callable

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# =============================================================================
# 1. 具体工具实现（Python 函数）
# =============================================================================


def list_documents() -> str:
    """列出本地知识库目录中的所有可用文档。"""
    if not DATA_DIR.exists():
        return "错误：知识库目录 data/ 不存在。"

    files = sorted(p.name for p in DATA_DIR.iterdir() if p.is_file())
    if not files:
        return "知识库中暂无文档。"
    return "当前可用文档列表：\n" + "\n".join(f"- {name}" for name in files)


def search_documents(query: str) -> str:
    """
    在知识库所有文档中按关键词搜索匹配片段（支持空格分隔的多关键词）。
    返回带文件名和行号的片段，方便 Agent 生成精确引用（Citations）。
    """
    keywords = [kw.strip().lower() for kw in query.split() if kw.strip()]
    if not keywords:
        return "错误：query 不能为空，请提供具体的搜索关键词。"

    hits: list[tuple[int, str]] = []
    for path in sorted(DATA_DIR.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        for idx, line in enumerate(lines, start=1):
            lower_line = line.lower()
            # 命中任一关键词即召回，并按命中词数排序
            score = sum(1 for kw in keywords if kw in lower_line)
            if score > 0:
                hits.append((score, f"[{path.name}:L{idx}] {line.strip()}"))

    if not hits:
        return f"未找到与 '{query}' 相关的记录。建议换用更短的关键词，或先调用 list_documents 查看有哪些文档。"

    # 按命中关键词数量降序，最多返回前 12 条，防止上下文爆炸
    hits.sort(key=lambda x: x[0], reverse=True)
    top_results = [text for _, text in hits[:12]]
    return "\n".join(top_results)


def read_document(doc_name: str) -> str:
    """读取指定文档的完整内容（内置路径穿越安全检查）。"""
    target = (DATA_DIR / doc_name).resolve()
    base = DATA_DIR.resolve()

    # 安全护栏：禁止读取 data/ 目录之外的任何文件（如 .env）
    if not target.is_relative_to(base):
        return f"安全拦截：不允许访问知识库目录之外的路径 '{doc_name}'。"

    if not target.exists() or not target.is_file():
        return f"错误：文档 '{doc_name}' 不存在。请先调用 list_documents 确认准确文件名。"

    content = target.read_text(encoding="utf-8")
    return f"=== 文档开始：{doc_name} ===\n{content}\n=== 文档结束：{doc_name} ==="


# 安全 AST 数学计算器允许的操作符白名单
_ALLOWED_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN_OPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        return _ALLOWED_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY_OPS:
        return _ALLOWED_UNARY_OPS[type(node.op)](_safe_eval_node(node.operand))
    raise ValueError(f"不支持的表达式节点: {type(node).__name__}")


def calculate(expression: str) -> str:
    """
    安全计算数学表达式（如同比增长率、占比、差值）。
    使用 AST 白名单解析，避免直接使用不安全的 eval()。
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval_node(tree)
        return f"{expression} = {result:.6g}"
    except ZeroDivisionError:
        return f"计算错误：表达式 '{expression}' 存在除以 0 的情况。"
    except Exception as exc:
        return f"计算错误：无法解析表达式 '{expression}'（原因：{exc}）。仅支持数字和 + - * / ** % 括号。"


# =============================================================================
# 2. 工具注册表（函数映射 + 给 LLM 看的 OpenAI Tool Schema）
# =============================================================================

TOOL_REGISTRY: dict[str, Callable[..., str]] = {
    "list_documents": list_documents,
    "search_documents": search_documents,
    "read_document": read_document,
    "calculate": calculate,
}

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_documents",
            "description": "列出企业本地知识库中所有可查阅的文档文件名。当不确定有哪些资料时应首先调用。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "按关键词搜索企业文档中的相关行，并返回 [文件名:行号] 片段。多个关键词请用空格分隔。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词，例如 '华南 竞品' 或 '营收 毛利率'。",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": "读取指定文档的完整内容，适合需要全面了解某份报告细节时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_name": {
                        "type": "string",
                        "description": "文档文件名（含扩展名），例如 'q3_sales_report.md'。",
                    }
                },
                "required": ["doc_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "精确计算数学表达式（如同比增速、占比、差额）。凡涉及数值计算务必调用此工具，避免心算出错。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "标准算术表达式，例如 '(4860 - 3920) / 3920 * 100'。",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]


def execute_tool(name: str, arguments: dict[str, Any]) -> str:
    """统一工具调度入口：捕获所有异常并返回可读信息给 LLM 以便自纠错。"""
    func = TOOL_REGISTRY.get(name)
    if func is None:
        return f"错误：未知工具 '{name}'。可用工具为：{list(TOOL_REGISTRY.keys())}"
    try:
        return func(**arguments)
    except TypeError as exc:
        return f"参数错误：调用工具 '{name}' 时参数不匹配（{exc}）。请检查 Schema 后重试。"
    except Exception as exc:
        return f"工具执行异常：{type(exc).__name__}: {exc}"
