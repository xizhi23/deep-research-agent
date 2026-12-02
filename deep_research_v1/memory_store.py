"""
Day 13: 跨会话长期记忆系统（Long-term Memory Store）

大白话核心机制（大厂 Agent 面试高频三板斧）：
1. 三类长期记忆分桶存储（按 user_id 严格多租户隔离，支持透明查看与遗忘删除）：
   - preference（用户偏好）：角色身份、汇报排版、字数与口径习惯；
   - rule（工作经验/审批规则）：从历史 HITL 人工打回意见中沉淀的长期红线；
   - episodic（历史研究结论）：过往跨会话已查证的事实与结论，方便下次衔接。
2. 写入前智能归并（Memory Consolidation：ADD / UPDATE / SKIP）：
   - 闲聊废话直接 SKIP 不污染库；
   - 新偏好与旧偏好冲突时执行 UPDATE 原地覆写，避免记忆库“精神分裂”；
   - 全新有效信息执行 ADD 并缓存语义向量。
3. 分层按需召回（防全量塞 Prompt 造成 Context Rot 噪声污染）：
   - 对历史事件记忆按“语义余弦相似度 + 关键词重合”混合打分并设相关度门槛，无关噪声直接挡在门外；
   - 对高优先级的输出偏好与审批规则优先召回，并严格控制总注入条数上限。
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APITimeoutError

from deep_research_v1.llm_client import ResilientLLMClient
from deep_research_v1.rag_engine import cosine_similarity, tokenize_mixed

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_MEMORY_FILE = DATA_DIR / ".long_term_memory.json"

VALID_CATEGORIES = {"preference", "rule", "episodic"}


@dataclass
class MemoryItem:
    memory_id: str
    user_id: str
    category: str  # preference | rule | episodic
    content: str
    importance: int = 3  # 1~5，5 为最高优先级约束
    source: str = "conversation"
    created_at: str = ""
    updated_at: str = ""
    hit_count: int = 0
    embedding: list[float] = field(default_factory=list)

    def to_brief_dict(self) -> dict[str, Any]:
        return {
            "id": self.memory_id,
            "category": self.category,
            "content": self.content,
            "importance": self.importance,
        }


class LongTermMemoryStore:
    def __init__(
        self,
        llm: ResilientLLMClient | None = None,
        store_path: Path = DEFAULT_MEMORY_FILE,
    ) -> None:
        self.llm = llm or ResilientLLMClient()
        self.store_path = store_path
        self.embed_model = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001"
        self._items: list[MemoryItem] = []
        self._load()

    # -------------------------------------------------------------------------
    # 持久化与多租户隔离管理
    # -------------------------------------------------------------------------

    def _load(self) -> None:
        if not self.store_path.exists():
            self._items = []
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            self._items = [MemoryItem(**item) for item in raw]
        except Exception:
            self._items = []

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        self.store_path.write_text(
            json.dumps([asdict(it) for it in self._items], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def list_memories(self, user_id: str) -> list[MemoryItem]:
        """仅返回指定 user_id 的记忆，严格实现多租户数据隔离。"""
        return [it for it in self._items if it.user_id == user_id]

    def delete_memory(self, user_id: str, memory_id: str) -> bool:
        """支持用户行使遗忘权，精准删除单条记忆。"""
        before = len(self._items)
        self._items = [
            it for it in self._items if not (it.user_id == user_id and it.memory_id == memory_id)
        ]
        changed = len(self._items) < before
        if changed:
            self._save()
        return changed

    def clear_user(self, user_id: str) -> int:
        before = len(self._items)
        self._items = [it for it in self._items if it.user_id != user_id]
        removed = before - len(self._items)
        if removed:
            self._save()
        return removed

    def add_manual_memory(
        self,
        user_id: str,
        category: str,
        content: str,
        importance: int = 3,
        source: str = "manual",
    ) -> MemoryItem:
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cat = category if category in VALID_CATEGORIES else "episodic"
        item = MemoryItem(
            memory_id=f"m_{uuid.uuid4().hex[:6]}",
            user_id=user_id,
            category=cat,
            content=content.strip(),
            importance=max(1, min(5, int(importance))),
            source=source,
            created_at=now,
            updated_at=now,
            embedding=self._try_embed(content.strip()),
        )
        self._items.append(item)
        self._save()
        return item

    # -------------------------------------------------------------------------
    # 轻量向量编码（失败时优雅降级为空向量，自动回退关键词匹配，绝不阻塞主流程）
    # -------------------------------------------------------------------------

    def _try_embed(self, text: str) -> list[float]:
        use_fresh = False
        for attempt in range(1, 3):
            temp_client = None
            try:
                if use_fresh:
                    temp_client = self.llm.new_client()
                    resp = temp_client.embeddings.create(
                        model=self.embed_model,
                        input=[text],
                        timeout=15.0,
                    )
                else:
                    resp = self.llm.client.embeddings.create(
                        model=self.embed_model,
                        input=[text],
                        timeout=15.0,
                    )
                return list(resp.data[0].embedding)
            except (APIConnectionError, APITimeoutError):
                use_fresh = True
                if attempt == 1:
                    time.sleep(1.2)
                    continue
                return []
            except Exception:
                return []
            finally:
                if temp_client is not None:
                    temp_client.close()
        return []

    # -------------------------------------------------------------------------
    # 写入治理：自动提炼 + 冲突归并（ADD / UPDATE / SKIP）
    # -------------------------------------------------------------------------

    def extract_and_consolidate(
        self,
        user_id: str,
        interaction_text: str,
        source: str = "conversation",
    ) -> list[dict[str, Any]]:
        """
        从对话记录或人工审批反馈中自动提取长期记忆，并与已有记忆做冲突归并。
        核心亮点：避免新旧偏好同时存在导致大模型无所适从，同时过滤无价值闲聊。
        """
        existing = self.list_memories(user_id)
        existing_json = json.dumps([m.to_brief_dict() for m in existing], ensure_ascii=False, indent=2)

        messages = [
            {
                "role": "system",
                "content": (
                    "你是企业级 Agent 长期记忆管理器（Memory Consolidator）。\n"
                    "请从用户最新交互或人工审批意见中，识别值得跨会话长期保留的事实、偏好与业务规则，并与【已有记忆】对比决定操作：\n"
                    "1. 类别（category）仅限三种：\n"
                    "   - preference：用户角色身份、汇报排版风格、字数/格式/单位习惯。\n"
                    "   - rule：工作分析规则、高管审批打回后沉淀的固定要求（如必须对比某区域）。\n"
                    "   - episodic：已查证的重要业务数据结论或项目事件，便于后续追问衔接。\n"
                    "2. 操作（action）仅限三种：\n"
                    "   - ADD：全新的、有长期工作价值的记忆。\n"
                    "   - UPDATE：新表述修改、补充或推翻了已有某条记忆（必须提供准确的 target_id，用整合后的最新完整表述覆写）。\n"
                    "   - SKIP：日常寒暄、吃喝闲聊、一次性琐事，或已被已有记忆完整覆盖无需重复保存。\n"
                    "3. 重要度（importance）为 1~5 整数（风格/汇报硬约束与审批规则一般为 4~5，普通历史事件为 3）。\n"
                    "严格输出 JSON 对象：\n"
                    "{\"operations\": [{\"action\": \"ADD|UPDATE|SKIP\", \"target_id\": \"仅UPDATE填写\", "
                    "\"category\": \"preference|rule|episodic\", \"content\": \"精炼的一句话记忆\", "
                    "\"importance\": 4, \"reason\": \"简短理由\"}]}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"【该用户已有记忆】\n{existing_json}\n\n"
                    f"【本轮最新交互 / 审批反馈】\n{interaction_text}"
                ),
            },
        ]

        resp, _ = self.llm.chat(messages, temperature=0.0, json_mode=True, span_name="llm.memory_consolidate")
        raw_content = resp.choices[0].message.content or "{}"
        parsed = json.loads(raw_content)
        ops = parsed.get("operations") or []

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        applied_logs: list[dict[str, Any]] = []
        id_map = {m.memory_id: m for m in existing}

        for op in ops:
            action = str(op.get("action", "SKIP")).upper().strip()
            reason = str(op.get("reason", "")).strip()
            content = str(op.get("content", "")).strip()
            category = str(op.get("category", "episodic")).strip()
            if category not in VALID_CATEGORIES:
                category = "episodic"
            importance = max(1, min(5, int(op.get("importance", 3) or 3)))

            if action == "SKIP" or not content:
                applied_logs.append({"action": "SKIP", "content": content, "reason": reason})
                continue

            if action == "UPDATE":
                target_id = str(op.get("target_id", "")).strip()
                target = id_map.get(target_id)
                if target is not None:
                    old_text = target.content
                    target.category = category
                    target.content = content
                    target.importance = importance
                    target.source = source
                    target.updated_at = now
                    target.embedding = self._try_embed(content)
                    applied_logs.append(
                        {
                            "action": "UPDATE",
                            "memory_id": target.memory_id,
                            "category": category,
                            "old_content": old_text,
                            "content": content,
                            "reason": reason,
                        }
                    )
                    continue
                # 若模型填错 target_id，安全回退为 ADD
                action = "ADD"

            if action == "ADD":
                new_item = MemoryItem(
                    memory_id=f"m_{uuid.uuid4().hex[:6]}",
                    user_id=user_id,
                    category=category,
                    content=content,
                    importance=importance,
                    source=source,
                    created_at=now,
                    updated_at=now,
                    embedding=self._try_embed(content),
                )
                self._items.append(new_item)
                id_map[new_item.memory_id] = new_item
                applied_logs.append(
                    {
                        "action": "ADD",
                        "memory_id": new_item.memory_id,
                        "category": category,
                        "content": content,
                        "reason": reason,
                    }
                )

        self._save()
        return applied_logs

    # -------------------------------------------------------------------------
    # 分层按需召回（防止把无关历史记忆全量塞进 Prompt 污染上下文）
    # -------------------------------------------------------------------------

    def _lexical_overlap(self, query: str, text: str) -> float:
        q_toks = set(tokenize_mixed(query))
        t_toks = set(tokenize_mixed(text))
        if not q_toks or not t_toks:
            return 0.0
        # 优先看双字以上词项，抑制单字偶合噪声
        q_rich = {t for t in q_toks if len(t) >= 2}
        t_rich = {t for t in t_toks if len(t) >= 2}
        if q_rich and t_rich:
            return len(q_rich & t_rich) / max(1, min(len(q_rich), 6))
        return len(q_toks & t_toks) / max(1, len(q_toks))

    def recall_with_debug(
        self,
        user_id: str,
        query: str,
        max_items: int = 5,
        episodic_threshold: float = 0.72,
    ) -> dict[str, Any]:
        """
        分层按需召回策略：
        - preference（重要度 >= 4 的全局身份与输出排版偏好）：直接高优保留，确保输出风格一致；
        - rule（工作规则）：与当前主题相关或重要度 >= 4 的通用审批规则优先保留；
        - episodic（历史事件结论）：严格按“语义相似度 + 关键词重合”设门槛，低于阈值直接拦截，
          防止无关陈年旧事污染当前任务的上下文！
        """
        user_items = self.list_memories(user_id)
        if not user_items:
            return {"recalled": [], "filtered_out": []}

        q_vec = self._try_embed(query)
        recalled: list[dict[str, Any]] = []
        filtered_out: list[dict[str, Any]] = []

        for item in user_items:
            sem_score = cosine_similarity(q_vec, item.embedding) if (q_vec and item.embedding) else 0.0
            lex_score = self._lexical_overlap(query, item.content)
            # 无向量降级时使用关键词得分；有向量时语义为主、关键词做强锚点加分
            if q_vec and item.embedding:
                combined = sem_score + 0.18 * min(lex_score, 1.0)
            else:
                combined = lex_score

            record = {
                "item": item,
                "sem_score": round(sem_score, 3),
                "lex_score": round(lex_score, 3),
                "combined": round(combined, 3),
            }

            if item.category == "preference" and item.importance >= 4:
                record["match_mode"] = "核心全局偏好直通"
                recalled.append(record)
            elif item.category == "rule" and (item.importance >= 4 or combined >= episodic_threshold):
                record["match_mode"] = "高优审批规则命中"
                recalled.append(record)
            else:
                # episodic 或低优先级偏好必须跨过相关度门槛，防噪声污染
                threshold = episodic_threshold if (q_vec and item.embedding) else 0.18
                if combined >= threshold:
                    record["match_mode"] = "语义/关键词按需召回"
                    recalled.append(record)
                else:
                    record["filter_reason"] = f"相关度 {combined:.3f} < 阈值 {threshold:.2f}，拦截防污染"
                    filtered_out.append(record)

        # 按“偏好/规则优先 + 综合分降序”排序并截断至 max_items
        priority = {"preference": 2, "rule": 1, "episodic": 0}
        recalled.sort(key=lambda r: (priority.get(r["item"].category, 0), r["combined"]), reverse=True)
        if len(recalled) > max_items:
            overflow = recalled[max_items:]
            for ov in overflow:
                ov["filter_reason"] = f"超出 Top-{max_items} 上限截断"
            filtered_out.extend(overflow)
            recalled = recalled[:max_items]

        # 记录命中次数，便于未来做冷热记忆淘汰（LRU / 衰减）
        if recalled:
            for r in recalled:
                r["item"].hit_count += 1
            self._save()

        return {"recalled": recalled, "filtered_out": filtered_out}

    def format_for_prompt(self, recalled_records: list[dict[str, Any]]) -> str:
        """将按需召回的记忆整理为紧凑、无冗余的系统上下文注入块。"""
        if not recalled_records:
            return ""
        lines = ["【跨会话按需召回的用户长期记忆（仅在相关时遵循，严禁捏造未查证数字）】"]
        cat_label = {"preference": "输出与身份偏好", "rule": "历史审批规则", "episodic": "历史已查证结论"}
        for rec in recalled_records:
            it: MemoryItem = rec["item"]
            lines.append(f"- [{cat_label.get(it.category, it.category)}] {it.content}")
        return "\n".join(lines)
