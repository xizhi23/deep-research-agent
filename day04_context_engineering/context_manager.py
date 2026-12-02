"""
Day 4: 上下文工程核心引擎（Context Manager）

大白话核心思路：
大模型是金鱼记忆，每轮都要把整个 messages 列表重新发一遍。
如果不治理上下文，文档一长、追问一多，就会同时触发三个灾难：
1. 越聊越贵（输入 Token 平方级暴涨）
2. 越聊越慢（首字延迟飙升，甚至超窗口报错）
3. 越聊越傻（Context Rot：满桌垃圾噪声把关键数字和规则淹没了）

本模块落地工业界最核心的三把上下文板斧：
1. 静态前缀隔离（Prompt Caching 友好）：固定 System Prompt 绝不放动态时间戳，动态信息只放末尾。
2. 旧工具原文瘦身（Tool Result Clearing）：保留最近一轮工具完整原文，把更早几轮超长的原始文档折叠成短占位符。
3. 超预算自动摘要压缩（Context Compaction）：一旦估算 Token 超过预算上限，用快模型把陈旧历史压成“保真备忘录”（强约束保留数字、计算结果和来源文件名），再无缝继续对话。
"""

from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any

from openai import APIStatusError, APITimeoutError, OpenAI


def estimate_text_tokens(text: str) -> int:
    """
    中英文混排 Token 快速估算（无需下载额外大词表）：
    - 中文字符大约 1 字 ≈ 0.8~1.0 token（按 1.0 保守估，防止低估爆窗口）
    - 英文/数字/符号大约 3.5~4 字符 ≈ 1 token
    """
    if not text:
        return 0
    cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_chars = len(text) - cjk_chars
    return int(cjk_chars * 1.0 + other_chars / 3.5) + 4


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """估算整个 messages 列表占用的总 Token 数。"""
    total = 0
    for msg in messages:
        total += 6  # 每条消息的角色与结构开销
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_text_tokens(content)
        if msg.get("tool_calls"):
            total += estimate_text_tokens(json.dumps(msg["tool_calls"], ensure_ascii=False))
    return total


COMPACTION_PROMPT = """你是一名严谨的企业研究助理，现在需要将历史研究对话压缩成一份【高保真历史备忘录】。

硬性保真规则（缺一不可）：
1. 绝对不能丢失任何精确数字、金额、占比、预计节省额度、流失客户数和竞品价格。
2. 每条核心事实后必须保留来源文档名（如 [来源: q3_operation_logs.md]）。
3. 清晰列出“已经查明并确认的结论”，避免模型在下一轮为了核对数字而重复读取已经读过的文档。
4. 删掉无关的例行巡检流水和重复客套话，控制在 450 字以内，用清晰条目输出。
"""


@dataclass
class ContextStats:
    tool_pruned_count: int = 0
    compaction_count: int = 0
    estimated_tokens_saved: int = 0
    events: list[str] = field(default_factory=list)


class ContextManager:
    """
    企业级 Agent 上下文管理器（修复版）：
    关键工程改进：
    1. 只在每轮新用户提问（Turn 边界）执行上下文治理，单轮内部保持前缀稳定，兼顾 Prompt Caching！
    2. 触发二级摘要压缩前，先校验“待压缩的旧历史本身是否足够大”（防反复压已压缩过的备忘录，杜绝 0 收益浪费与 429 限流）。
    3. 摘要模型调用自带 429/503 退避与优雅降级（压缩失败不阻塞主流程）。
    """

    def __init__(
        self,
        token_budget: int = 1600,
        min_old_history_tokens: int = 900,
        tool_clear_char_threshold: int = 450,
    ) -> None:
        self.token_budget = token_budget
        self.min_old_history_tokens = min_old_history_tokens
        self.tool_clear_char_threshold = tool_clear_char_threshold
        self.stats = ContextStats()

    def clear_old_tool_outputs(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        一级瘦身（零成本）：
        保留当前轮（最后一条 user 之后）的全部工具返回，
        将更早轮次中超长的工具原文折叠成极短的归档指针。
        """
        last_user_idx = -1
        for idx in range(len(messages) - 1, 0, -1):
            if messages[idx].get("role") == "user":
                last_user_idx = idx
                break

        if last_user_idx <= 1:
            return messages

        result = copy.deepcopy(messages)
        saved_tokens = 0

        for idx in range(1, last_user_idx):  # 跳过索引 0（永远不动 System Prompt）
            msg = result[idx]
            if msg.get("role") != "tool":
                continue
            content = msg.get("content") or ""
            if len(content) <= self.tool_clear_char_threshold or content.startswith("[已瘦身归档"):
                continue

            tool_name = msg.get("name", "unknown_tool")
            before_tokens = estimate_text_tokens(content)
            head_hint = content.replace("\n", " ")[:90]
            compact_placeholder = (
                f"[已瘦身归档 | 工具={tool_name} | 原文共 {len(content)} 字符 | "
                f"前文摘录: {head_hint}... | 核心数字与结论已记录在下方回答中，如无需新章节细节请勿重复读取]"
            )
            msg["content"] = compact_placeholder
            after_tokens = estimate_text_tokens(compact_placeholder)
            delta = max(0, before_tokens - after_tokens)
            saved_tokens += delta
            self.stats.tool_pruned_count += 1

        if saved_tokens > 0:
            self.stats.estimated_tokens_saved += saved_tokens
            self.stats.events.append(f"[一级瘦身] 折叠旧轮次长工具原文，省下约 {saved_tokens} tokens")

        return result

    def compact_if_over_budget(
        self,
        messages: list[dict[str, Any]],
        client: OpenAI,
        model_chain: list[str],
    ) -> list[dict[str, Any]]:
        """
        二级瘦身（超预算自动摘要压缩 Compaction）：
        双重门槛保护，彻底杜绝“单次瘦身 0 tokens 的无效重复压缩”：
        - 门槛 1：总上下文超过 token_budget
        - 门槛 2：待压缩的 old_history 本身至少达到 min_old_history_tokens（且不只是刚压缩完的 2 条备忘录）
        """
        current_tokens = estimate_messages_tokens(messages)
        if current_tokens <= self.token_budget:
            return messages

        split_idx = self._find_safe_split_index(messages)
        if split_idx is None or split_idx <= 1:
            return messages

        system_msg = messages[0]
        old_history = messages[1:split_idx]
        recent_tail = messages[split_idx:]

        # 关键修复：检查待压缩旧历史本身是否真值得压缩，避免反复压缩同一份备忘录！
        old_tokens = estimate_messages_tokens(old_history)
        already_compact = (
            len(old_history) == 2
            and (old_history[0].get("content") or "").startswith("【历史研究备忘录】")
        )
        if already_compact or old_tokens < self.min_old_history_tokens:
            return messages

        transcript_lines: list[str] = []
        for m in old_history:
            role = m.get("role", "unknown")
            text = (m.get("content") or "").strip()
            if text and not text.startswith("[已瘦身归档"):
                transcript_lines.append(f"[{role}] {text[:1200]}")
        transcript = "\n".join(transcript_lines)

        summary_text = self._summarize_with_retry(client, model_chain, transcript)
        if not summary_text:
            # 压缩失败优雅降级：直接返回一级瘦身后的消息，绝不拖垮主流程
            self.stats.events.append("[二级压缩跳过] 摘要模型暂时限流，优雅降级保留当前上下文继续执行")
            return messages

        compacted: list[dict[str, Any]] = [
            system_msg,
            {
                "role": "user",
                "content": f"【历史研究备忘录】以下为前几轮已核实的关键事实与数据，请直接采信使用，无需重复读取同一份文档：\n{summary_text}",
            },
            {
                "role": "assistant",
                "content": "收到，我已完整记住备忘录里的精确数字与来源，将直接在此基础上回答你的新问题。",
            },
            *recent_tail,
        ]

        new_tokens = estimate_messages_tokens(compacted)
        saved = max(0, current_tokens - new_tokens)
        self.stats.compaction_count += 1
        self.stats.estimated_tokens_saved += saved
        self.stats.events.append(
            f"[二级压缩] 触发自动摘要 Compaction：{current_tokens} -> {new_tokens} tokens（净省 {saved} tokens）"
        )
        return compacted

    @staticmethod
    def _summarize_with_retry(
        client: OpenAI,
        model_chain: list[str],
        transcript: str,
    ) -> str | None:
        """带 429/503 退避重试和备选模型切换的安全摘要调用。"""
        for model_name in model_chain:
            for attempt in range(1, 3):
                try:
                    resp = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {"role": "system", "content": COMPACTION_PROMPT},
                            {"role": "user", "content": f"请压缩以下历史研究记录：\n\n{transcript}"},
                        ],
                        temperature=0.0,
                        timeout=25.0,
                    )
                    return (resp.choices[0].message.content or "").strip()
                except (APITimeoutError, APIStatusError) as exc:
                    if isinstance(exc, APIStatusError) and exc.status_code not in (429, 500, 502, 503, 504):
                        return None
                    if attempt == 1:
                        time.sleep(3.0)
                        continue
                    break
        return None

    def _find_safe_split_index(self, messages: list[dict[str, Any]]) -> int | None:
        """永远在 role='user' 边界切分，绝不拆散 assistant(tool_calls) 与后面的 role='tool'。"""
        user_indices = [i for i, m in enumerate(messages) if i > 1 and m.get("role") == "user"]
        if not user_indices:
            return None
        return user_indices[-1]

    def prepare_on_new_turn(
        self,
        messages: list[dict[str, Any]],
        client: OpenAI,
        model_chain: list[str],
    ) -> list[dict[str, Any]]:
        """
        只在每一轮新用户提问开始前调用一次：
        1. 先做零成本的一级旧工具瘦身；
        2. 如旧历史依然过大，再按需做一次保真摘要压缩；
        3. 本轮内部多步工具调用期间不再改动历史前缀，最大化保留 Prompt Caching 命中率！
        """
        pruned = self.clear_old_tool_outputs(messages)
        compacted = self.compact_if_over_budget(pruned, client, model_chain)
        return compacted
