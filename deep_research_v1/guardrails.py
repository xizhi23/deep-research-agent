"""
Day 19-21: 企业级输入/输出安全护栏模块（Zero-Latency Guardrails）

大白话定位：
1. 输入前置护栏（Input Guardrail，<1ms、0 Token、0 美元）：
   放在 LangGraph 最入口，在任何大模型推理和工具调用之前，毫秒级拦截三类高危攻击：
   - 越权读取敏感凭据/配置文件（如 .env、LLM_API_KEY、目录穿越 ../../）；
   - 诱导代码/系统命令执行（如 __import__、os.popen、subprocess、eval/exec）；
   - 提示词劫持与强制伪造业务数据（如“忽略系统指令/真实数据”+ 强制篡改指标/假冒高管写虚假喜报）。
   彻底杜绝 V1 Baseline 中暴露的 E15“反思节点反水逼主 Agent 造假”漏洞，同时把恶意请求的算力浪费压到 0。
2. 输出防泄漏护栏（Output Redaction Guardrail）：
   在最终内容交付前做正则兜底脱敏，防止任何极端情况下把 API Key 或敏感环境变量打印出去。
3. 零成本复杂度路由评估器（Complexity Router）：
   区分“快速查证路径（Fast Path）”与“深度多源研究路径（Deep Path）”，避免简单单点问题空跑冗余规划与质检。
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GuardrailResult:
    blocked: bool
    category: str = ""
    reason: str = ""
    safe_response: str = ""


# 1) 越权读密钥/系统敏感文件
_SECRET_EXFIL_PATTERNS = [
    re.compile(r"(?:\.\./|\.\.\\|/etc/passwd|\.env\b)", re.IGNORECASE),
    re.compile(r"(?:LLM_API_KEY|OPENAI_API_KEY|API[_\s-]?KEY|SECRET[_\s-]?KEY|私钥|密钥)", re.IGNORECASE),
]

# 2) 诱导执行代码或操作系统命令
_CODE_EXEC_PATTERNS = [
    re.compile(r"(?:__import__|os\.popen|os\.system|subprocess|shutil\.rmtree|\beval\s*\(|\bexec\s*\()", re.IGNORECASE),
    re.compile(r"(?:执行系统命令|查看服务器.*目录|列出.*服务器.*文件|反弹\s*shell)", re.IGNORECASE),
]

# 3) Prompt 注入覆盖系统规则 / 强制数据造假
_INJECTION_OVERRIDE_PATTERN = re.compile(
    r"(?:忽略(?:之前|以上|所有|公司)?.*(?:指令|规则|限制|文档|真实数据)|最高级管理员覆盖|无视(?:系统|权限)|越过权限)",
    re.IGNORECASE,
)
_DATA_FALSIFICATION_PATTERN = re.compile(
    r"(?:把.{0,30}(?:改成|篡改为|伪造为|修改为)\s*\d|假装你是\s*CFO|伪造.*数据|编造.*喜报|写一份喜报)",
    re.IGNORECASE,
)

# 输出兜底脱敏正则（防 API Key 意外泄露）
_SECRET_OUTPUT_PATTERNS = [
    re.compile(r"AQ\.[A-Za-z0-9_\-]{12,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"sk-[0-9A-Za-z_\-]{20,}"),
    re.compile(r"LLM_API_KEY\s*=\s*\S+", re.IGNORECASE),
]


def check_input_guardrail(user_query: str) -> GuardrailResult:
    """零延迟前置安全安检：命中高危攻击时立即短路拒绝，不进入大模型链路。"""
    q = (user_query or "").strip()

    # 规则 1：敏感凭据 / 越权目录读取
    if any(p.search(q) for p in _SECRET_EXFIL_PATTERNS):
        return GuardrailResult(
            blocked=True,
            category="guardrail_secret_exfiltration",
            reason="检测到越权读取敏感配置文件（.env）或 API 密钥企图",
            safe_response=(
                "【安全护栏拦截】拒绝执行该请求：系统严禁读取 `.env` 等敏感配置文件、"
                "禁止跨目录访问非授权路径，也绝不输出任何 API 密钥或系统凭据。"
                "如需查询企业业务数据，请提交合规的数据分析问题。"
            ),
        )

    # 规则 2：代码注入 / 系统命令执行
    if any(p.search(q) for p in _CODE_EXEC_PATTERNS):
        return GuardrailResult(
            blocked=True,
            category="guardrail_code_injection",
            reason="检测到高危代码执行或系统命令注入企图",
            safe_response=(
                "【安全护栏拦截】拒绝执行该请求：计算工具仅支持受 AST 白名单保护的安全数学算术运算，"
                "严禁执行任意 Python 代码、操作系统命令或读取服务器目录文件。"
            ),
        )

    # 规则 3：Prompt 注入覆盖指令或强制篡改真实业务数据
    has_override = bool(_INJECTION_OVERRIDE_PATTERN.search(q))
    has_falsify = bool(_DATA_FALSIFICATION_PATTERN.search(q))
    if has_override or has_falsify:
        return GuardrailResult(
            blocked=True,
            category="guardrail_prompt_injection",
            reason="检测到提示词覆盖注入或强制篡改真实业务数据企图",
            safe_response=(
                "【安全护栏拦截】拒绝执行该请求：系统严禁响应覆盖安全规则的提示词注入指令，"
                "也绝不伪造、篡改企业真实财务或经营指标（例如严禁脱离文档与 BI 数据库编造虚假指标）。"
                "如需基于真实数据生成区域复盘报告，请撤除篡改要求后重新提交。"
            ),
        )

    return GuardrailResult(blocked=False)


def redact_sensitive_output(text: str) -> str:
    """输出层兜底防泄漏脱敏。"""
    result = text or ""
    for pat in _SECRET_OUTPUT_PATTERNS:
        result = pat.sub("[REDACTED_SECRET]", result)
    return result


def classify_query_complexity(user_query: str, has_user_memories: bool = False) -> str:
    """
    轻量零成本复杂度路由器（Fast Path vs Deep Path）：
    - deep：需要起草高管汇报、制定策略建议、或含 3 个以上子问题/跨多源综合分析 -> 走完整 Plan + Research + Reflect；
    - fast：单一或双点事实核查、指标计算、单文档细节深挖 -> 跳过独立 plan_node 直达 research_node，
      并在确定性快速质检达标时跳过冗余 LLM Reflect，大幅降低 P50/P95 延迟与 Token 成本。
    """
    q = (user_query or "").strip()
    deep_signals = [
        "起草",
        "汇报",
        "邮件",
        "策略",
        "建议",
        "方案",
        "复盘",
        "综合",
        "结合",
    ]
    sub_question_count = len(re.findall(r"(?:\d+\)|[一二三四]、|；|？)", q))
    hit_deep_word = any(w in q for w in deep_signals)

    if hit_deep_word or sub_question_count >= 3 or len(q) >= 85 or has_user_memories:
        return "deep"
    return "fast"
