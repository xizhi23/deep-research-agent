"""
Day 11-12: 企业级混合检索引擎（Markdown 标题感知切片 + BM25 + 真实向量 + RRF 融合 + LLM Rerank）

大白话核心流水线（面试 RAG 必考四层漏斗）：
1. 切片（Chunking）：按 Markdown 章节切，保留父级标题和精确行号（Contextual Chunking），不把表格和句子拦腰砍断。
2. 双路召回（Hybrid Recall）：
   - BM25 关键词检索：专治“精确编号、数字、专有名词”（如 DOC-2026-Q3-OPS-LOG、NDR、185 万）。
   - 语义向量检索：专治“口语化同义表达”（比如问“为啥不好用”，原文写的是“界面太复杂、转圈 15 秒”）。
3. RRF 多路融合：两路分数刻度不同不能硬加，按各自排名用 1/(60 + rank) 公平合并出 Top-6 候选。
4. Rerank 精排：用轻量快模型把 Top-6 里最直击问题的 Top-3 精准挑出来，过滤掉巡检流水等噪声。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError

from deep_research_v1.llm_client import ResilientLLMClient

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_FILE = DATA_DIR / ".rag_embeddings_cache.json"


@dataclass
class DocChunk:
    chunk_id: str
    doc_name: str
    section_title: str
    line_start: int
    line_end: int
    text: str

    @property
    def citation(self) -> str:
        return f"{self.doc_name}:L{self.line_start}-L{self.line_end}"

    @property
    def contextual_text(self) -> str:
        """Contextual Chunking：把文档名和章节标题注入切片头部，防止脱离语境看不懂。"""
        return f"[文档: {self.doc_name} | 章节: {self.section_title} | 行号: L{self.line_start}-L{self.line_end}]\n{self.text}"


# =============================================================================
# 1. Markdown 标题感知切片器（保留父标题上下文 + 精确行号 + 超长重叠切分）
# =============================================================================


def chunk_markdown_file(path: Path, max_chars: int = 520, overlap_lines: int = 2) -> list[DocChunk]:
    lines = path.read_text(encoding="utf-8").splitlines()
    sections: list[tuple[str, int, int, list[str]]] = []

    current_title = "文档概览"
    current_start = 1
    current_lines: list[str] = []

    for idx, line in enumerate(lines, start=1):
        if re.match(r"^#{1,3}\s+", line.strip()):
            if any(x.strip() for x in current_lines):
                sections.append((current_title, current_start, idx - 1, current_lines))
            current_title = re.sub(r"^#{1,3}\s+", "", line.strip())
            current_start = idx
            current_lines = [line]
        else:
            current_lines.append(line)

    if any(x.strip() for x in current_lines):
        sections.append((current_title, current_start, len(lines), current_lines))

    chunks: list[DocChunk] = []
    seq = 1
    for title, start_line, end_line, sec_lines in sections:
        full_text = "\n".join(sec_lines).strip()
        if not full_text:
            continue

        if len(full_text) <= max_chars:
            chunks.append(
                DocChunk(
                    chunk_id=f"{path.stem}#c{seq}",
                    doc_name=path.name,
                    section_title=title,
                    line_start=start_line,
                    line_end=end_line,
                    text=full_text,
                )
            )
            seq += 1
        else:
            # 章节超长时，按行滑动窗口切分并保留 overlap_lines 行重叠，防止事实断在切口
            pos = 0
            while pos < len(sec_lines):
                buf: list[str] = []
                char_count = 0
                sub_start = pos
                while pos < len(sec_lines):
                    ln = sec_lines[pos]
                    if buf and char_count + len(ln) > max_chars:
                        break
                    buf.append(ln)
                    char_count += len(ln) + 1
                    pos += 1
                sub_text = "\n".join(buf).strip()
                if sub_text:
                    chunks.append(
                        DocChunk(
                            chunk_id=f"{path.stem}#c{seq}",
                            doc_name=path.name,
                            section_title=title,
                            line_start=start_line + sub_start,
                            line_end=start_line + pos - 1,
                            text=sub_text,
                        )
                    )
                    seq += 1
                if pos >= len(sec_lines):
                    break
                pos = max(sub_start + 1, pos - overlap_lines)

    return chunks


# =============================================================================
# 2. 中英文混合分词 + 纯 Python 标准 Okapi BM25 关键词检索
# =============================================================================


def tokenize_mixed(text: str) -> list[str]:
    """
    轻量零依赖中英文混合分词：
    - 保留完整英文/数字/编号 token（如 doc-2026-q3-ops-log、ndr、185、saas）
    - 中文生成单字 + 连续双字滑窗（bigram），对中文短语召回极稳
    """
    lower = text.lower()
    tokens: list[str] = []

    # 1) 英文、数字及带连字符编号（如 doc-2026-q3-ops-log）
    for m in re.findall(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*", lower):
        tokens.append(m)
        if "-" in m:
            tokens.extend(part for part in m.split("-") if part)

    # 2) 中文字符序列：单字 + 双字滑窗
    for seg in re.findall(r"[\u4e00-\u9fff]+", lower):
        tokens.extend(list(seg))
        for i in range(len(seg) - 1):
            tokens.append(seg[i : i + 2])

    return tokens


class BM25Index:
    """标准 Okapi BM25 实现（面试常考：TF 词频饱和 + IDF 稀有词加权 + 文档长度归一化）。"""

    def __init__(self, chunks: list[DocChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.idf: dict[str, float] = {}

        df_counter: Counter[str] = Counter()
        for ch in chunks:
            toks = tokenize_mixed(ch.contextual_text)
            tf = Counter(toks)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(toks))
            for term in tf:
                df_counter[term] += 1

        n_docs = len(chunks)
        self.avg_len = (sum(self.doc_lens) / n_docs) if n_docs else 1.0
        for term, df in df_counter.items():
            self.idf[term] = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 6) -> list[tuple[DocChunk, float]]:
        q_tokens = tokenize_mixed(query)
        scores: list[tuple[int, float]] = []

        for idx, tf in enumerate(self.doc_freqs):
            score = 0.0
            dl = self.doc_lens[idx]
            for term in q_tokens:
                if term not in tf:
                    continue
                freq = tf[term]
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avg_len)
                score += idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-9)
            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return [(self.chunks[i], s) for i, s in scores[:top_k]]


# =============================================================================
# 3. 语义向量检索（调用 Gemini Embedding API + 本地缓存 + 余弦相似度）
# =============================================================================


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class VectorIndex:
    """
    真实语义向量检索（支持本地磁盘缓存，文档未变更时秒级加载不重复烧 API）。
    默认尝试 gemini-embedding-001 -> gemini-embedding-2，可通过 .env 的 EMBEDDING_MODEL 覆写。
    """

    def __init__(self, chunks: list[DocChunk], llm: ResilientLLMClient) -> None:
        self.chunks = chunks
        self.llm = llm
        env_embed = os.getenv("EMBEDDING_MODEL", "").strip()
        self.embed_models = list(
            dict.fromkeys([m for m in [env_embed, "gemini-embedding-001", "gemini-embedding-2", "text-embedding-004"] if m])
        )
        self.active_model: str = ""
        self.vectors: list[list[float]] = []
        self._build_or_load_index()

    def _corpus_fingerprint(self) -> str:
        joined = "\n".join(f"{c.chunk_id}:{c.contextual_text}" for c in self.chunks)
        return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]

    def _embed_batch(self, texts: list[str]) -> tuple[list[list[float]], str]:
        candidates = [self.active_model] if self.active_model else self.embed_models
        last_exc: Exception | None = None

        for model_name in candidates:
            use_fresh_client = False
            for attempt in range(1, 4):
                temp_client = None
                try:
                    if use_fresh_client:
                        temp_client = self.llm.new_client()
                        resp = temp_client.embeddings.create(
                            model=model_name,
                            input=texts,
                            timeout=25.0,
                        )
                    else:
                        resp = self.llm.client.embeddings.create(
                            model=model_name,
                            input=texts,
                            timeout=25.0,
                        )
                    vecs = [item.embedding for item in resp.data]
                    return vecs, model_name
                except (APIConnectionError, APITimeoutError) as exc:
                    last_exc = exc
                    use_fresh_client = True
                    if attempt < 3:
                        wait = 1.5 * attempt
                        print(f"  [Embed Retry] 网络/SSL 握手瞬断（{model_name}），{wait:.1f}s 后重建连接重试（第 {attempt}/2 次）...")
                        time.sleep(wait)
                        continue
                    raise RuntimeError(
                        "Embedding 请求连续遭遇代理/SSL 连接中断（SSL: UNEXPECTED_EOF_WHILE_READING）。"
                        "请检查本地代理软件是否正常运行，或切换一个稳定的代理节点后重新运行。"
                    ) from exc
                except APIStatusError as exc:
                    last_exc = exc
                    if exc.status_code in (429, 500, 502, 503, 504):
                        if attempt < 3:
                            wait = 3.5 * attempt if exc.status_code == 429 else 1.5 * attempt
                            print(f"  [Embed Retry] {model_name} 返回 HTTP {exc.status_code}，{wait:.1f}s 后重试...")
                            time.sleep(wait)
                            continue
                        break
                    if exc.status_code in (400, 404):
                        print(f"  [Embed Fallback] 模型 {model_name} 不可用（HTTP {exc.status_code}），尝试下一个候选模型...")
                        break
                    raise
                finally:
                    if temp_client is not None:
                        temp_client.close()

        raise RuntimeError(f"Embedding 模型调用失败（尝试过 {candidates}）：{last_exc}") from last_exc

    def _embed_texts(self, texts: list[str], batch_size: int = 5) -> tuple[list[list[float]], str]:
        all_vecs: list[list[float]] = []
        used_model = self.active_model
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            vecs, used_model = self._embed_batch(batch)
            self.active_model = used_model
            all_vecs.extend(vecs)
            if start + batch_size < len(texts):
                time.sleep(0.3)
        return all_vecs, used_model

    def _build_or_load_index(self) -> None:
        fp = self._corpus_fingerprint()
        if CACHE_FILE.exists():
            try:
                cached = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
                if cached.get("fingerprint") == fp and len(cached.get("vectors", [])) == len(self.chunks):
                    self.active_model = cached["model"]
                    self.vectors = cached["vectors"]
                    print(f"[RAG 索引] 命中本地向量缓存（模型: {self.active_model}，共 {len(self.chunks)} 个切片）")
                    return
            except Exception:
                pass

        print(f"[RAG 索引] 首次构建语义向量索引（共 {len(self.chunks)} 个切片）...")
        texts = [c.contextual_text for c in self.chunks]
        self.vectors, self.active_model = self._embed_texts(texts)
        CACHE_FILE.write_text(
            json.dumps({"fingerprint": fp, "model": self.active_model, "vectors": self.vectors}),
            encoding="utf-8",
        )
        print(f"[RAG 索引] 向量建库完成并缓存至磁盘（模型: {self.active_model}，维度: {len(self.vectors[0])}）")

    def search(self, query: str, top_k: int = 6) -> list[tuple[DocChunk, float]]:
        q_vecs, _ = self._embed_texts([query])
        q_vec = q_vecs[0]
        scored = [
            (idx, cosine_similarity(q_vec, doc_vec))
            for idx, doc_vec in enumerate(self.vectors)
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [(self.chunks[i], s) for i, s in scored[:top_k]]


# =============================================================================
# 4. RRF 多路融合 + LLM Listwise Rerank 精排（完整四层漏斗）
# =============================================================================


@dataclass
class SearchHit:
    chunk: DocChunk
    rrf_score: float
    bm25_rank: int | None
    vector_rank: int | None
    rerank_reason: str = ""


class HybridRAGEngine:
    def __init__(self, data_dir: Path = DATA_DIR, llm: ResilientLLMClient | None = None) -> None:
        self.llm = llm or ResilientLLMClient()
        self.chunks: list[DocChunk] = []
        for md_file in sorted(data_dir.glob("*.md")):
            self.chunks.extend(chunk_markdown_file(md_file))

        self.bm25 = BM25Index(self.chunks)
        self.vector = VectorIndex(self.chunks, self.llm)
        self._query_cache: dict[str, dict[str, Any]] = {}
        self._cache_lock = threading.Lock()

    def rrf_fuse(
        self,
        bm25_hits: list[tuple[DocChunk, float]],
        vector_hits: list[tuple[DocChunk, float]],
        k: int = 60,
        top_n: int = 6,
    ) -> list[SearchHit]:
        """
        Reciprocal Rank Fusion (RRF 倒数排名融合)：
        不直接加不同量纲的原始分数，只按排名累加 1 / (k + rank)。
        """
        chunk_map: dict[str, DocChunk] = {}
        rrf_scores: dict[str, float] = {}
        bm25_ranks: dict[str, int] = {}
        vec_ranks: dict[str, int] = {}

        for rank, (ch, _) in enumerate(bm25_hits, start=1):
            chunk_map[ch.chunk_id] = ch
            bm25_ranks[ch.chunk_id] = rank
            rrf_scores[ch.chunk_id] = rrf_scores.get(ch.chunk_id, 0.0) + 1.0 / (k + rank)

        for rank, (ch, _) in enumerate(vector_hits, start=1):
            chunk_map[ch.chunk_id] = ch
            vec_ranks[ch.chunk_id] = rank
            rrf_scores[ch.chunk_id] = rrf_scores.get(ch.chunk_id, 0.0) + 1.0 / (k + rank)

        ordered_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_n]
        return [
            SearchHit(
                chunk=chunk_map[cid],
                rrf_score=rrf_scores[cid],
                bm25_rank=bm25_ranks.get(cid),
                vector_rank=vec_ranks.get(cid),
            )
            for cid in ordered_ids
        ]

    def rerank(self, query: str, candidates: list[SearchHit], top_k: int = 3) -> list[SearchHit]:
        """精排层（LLM Listwise Reranker）：过滤噪声切片，把最直击问题的片段排到最前。"""
        if len(candidates) <= 1:
            return candidates

        cand_lines: list[str] = []
        for idx, hit in enumerate(candidates):
            preview = hit.chunk.contextual_text.replace("\n", " ")[:360]
            cand_lines.append(f"[{idx}] ({hit.chunk.citation}) {preview}")

        messages = [
            {
                "role": "system",
                "content": (
                    "你是高精度检索重排器（Reranker）。请根据用户查询，从候选文档切片中挑出"
                    f"最能直接回答问题的前 {top_k} 个切片编号（从最相关到次相关排序），剔除无关巡检流水等噪声。\n"
                    "只输出 JSON 对象，格式为：{\"ranked\": [{\"idx\": 0, \"reason\": \"一句话理由\"}, ...]}。"
                ),
            },
            {
                "role": "user",
                "content": f"【用户查询】{query}\n\n【候选切片】\n" + "\n".join(cand_lines),
            },
        ]

        try:
            resp, _ = self.llm.chat(messages, temperature=0.0, json_mode=True, span_name="llm.rag_rerank")
            data = json.loads(resp.choices[0].message.content or "{}")
            ranked_items = data.get("ranked") or []
            picked: list[SearchHit] = []
            seen: set[int] = set()
            for item in ranked_items:
                i = int(item.get("idx", -1))
                if 0 <= i < len(candidates) and i not in seen:
                    seen.add(i)
                    hit = candidates[i]
                    hit.rerank_reason = str(item.get("reason", ""))
                    picked.append(hit)
                if len(picked) >= top_k:
                    break
            if picked:
                return picked
        except Exception:
            pass

        # 重排异常时优雅降级返回 RRF 粗排 Top-K
        return candidates[:top_k]

    def _should_skip_rerank(
        self,
        bm25_hits: list[tuple[DocChunk, float]],
        vector_hits: list[tuple[DocChunk, float]],
        fused: list[SearchHit],
        top_k: int,
    ) -> tuple[bool, str]:
        """
        V2 智能快速通道（Smart Rerank Skip）：
        - 若前 top_k 候选混入了明显背景巡检噪声，强制启用 LLM Rerank 过滤；
        - 若 BM25 与向量双路达成强共识（Top-1 一致或同在 Top-2），或单路极高置信锚点命中，
          直接放行 RRF 融合结果，省去约 1.6s 延迟与 1400 Token 并防止并发撞 429 限流。
        """
        if not fused:
            return True, "无候选"

        top_slice = fused[:top_k]
        # 含疑似巡检噪声标题时必须交给 LLM Rerank 严审剔除
        for h in top_slice:
            title = h.chunk.section_title
            if "噪声" in title or "例行巡检" in title:
                return False, "检测到疑似巡检噪声切片，触发 LLM Rerank 精排过滤"

        best = fused[0]
        # 1) 双路强共识：RRF 第 1 名同时被 BM25 与语义向量排进前 2
        if best.bm25_rank is not None and best.vector_rank is not None:
            if best.bm25_rank <= 2 and best.vector_rank <= 2:
                return True, f"双路强共识(BM25=#{best.bm25_rank}, 向量=#{best.vector_rank})免重排直通"

        # 2) 精确编号/强关键词锚点命中
        if bm25_hits and bm25_hits[0][1] >= 14.0 and best.chunk.chunk_id == bm25_hits[0][0].chunk_id:
            return True, f"高分关键词锚点(BM25={bm25_hits[0][1]:.1f})免重排直通"

        # 3) 语义向量高置信领先
        if len(vector_hits) >= 2 and vector_hits[0][1] >= 0.72 and (vector_hits[0][1] - vector_hits[1][1]) >= 0.03:
            if best.chunk.chunk_id == vector_hits[0][0].chunk_id:
                return True, f"高置信语义领先(cos={vector_hits[0][1]:.3f})免重排直通"

        return False, "双路存在分歧，启用 LLM Rerank 裁决"

    def search_with_debug(
        self,
        query: str,
        top_k: int = 3,
        use_rerank: bool = True,
        smart_rerank: bool = True,
    ) -> dict[str, Any]:
        """执行完整混合检索（内置归一化查询缓存 + 高置信智能免重排通道）。"""
        norm_key = re.sub(r"[\s,，。？?!！、:：]+", " ", query.strip().lower())
        cache_key = f"{norm_key}|k={top_k}|rr={use_rerank}|sr={smart_rerank}"

        with self._cache_lock:
            cached = self._query_cache.get(cache_key)
            if cached is not None:
                return {**cached, "cache_hit": True}

        bm25_hits = self.bm25.search(query, top_k=6)
        vector_hits = self.vector.search(query, top_k=6)
        fused = self.rrf_fuse(bm25_hits, vector_hits, top_n=6)

        rerank_skipped = False
        if use_rerank:
            if smart_rerank:
                skip, skip_reason = self._should_skip_rerank(bm25_hits, vector_hits, fused, top_k)
                if skip:
                    rerank_skipped = True
                    final_hits = fused[:top_k]
                    for h in final_hits:
                        if not h.rerank_reason:
                            h.rerank_reason = skip_reason
                else:
                    final_hits = self.rerank(query, fused, top_k=top_k)
            else:
                final_hits = self.rerank(query, fused, top_k=top_k)
        else:
            rerank_skipped = True
            final_hits = fused[:top_k]

        result = {
            "bm25": bm25_hits,
            "vector": vector_hits,
            "rrf": fused,
            "final": final_hits,
            "cache_hit": False,
            "rerank_skipped": rerank_skipped,
        }
        with self._cache_lock:
            if len(self._query_cache) > 128:
                self._query_cache.clear()
            self._query_cache[cache_key] = result
        return result

    def format_hits_for_agent(self, hits: list[SearchHit]) -> str:
        """格式化为 Agent 可直接引用的带精确行号片段。"""
        if not hits:
            return "知识库中未检索到高度相关的文档片段，建议改写关键词重试。"
        blocks: list[str] = []
        for rank, h in enumerate(hits, start=1):
            reason_str = f" | 重排依据: {h.rerank_reason}" if h.rerank_reason else ""
            blocks.append(
                f"--- 检索片段 #{rank} [{h.chunk.citation}]{reason_str} ---\n{h.chunk.text}"
            )
        return "\n\n".join(blocks)
