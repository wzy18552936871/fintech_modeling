"""RAG over the project knowledge base (risk rules + docs).

Design choices (see docs/PROMPT_ENGINEERING.md / EVALUATION.md):
- Chunking by markdown heading, then paragraph, so a chunk keeps its
  section title as citation context.
- Backends (RAG_BACKEND / RAG_EMBEDDING): "qdrant" = self-hosted
  Qdrant vector DB + Ollama bge-m3 embeddings over pure-stdlib HTTP
  (no qdrant-client dependency); "st" = sentence-transformers if
  installed; otherwise TF-IDF char n-grams (Chinese, fully offline).
  Qdrant failure falls back to TF-IDF automatically. Config via env:
  QDRANT_URL and OLLAMA_URL (both intentionally empty by default; set
  them in .env or the environment to your own service addresses),
  OLLAMA_EMBED_MODEL (empty = bge-m3), QDRANT_COLLECTION
  (empty = fintech_risk_kb). If either address is empty, the Qdrant
  backend is skipped and retrieval falls back to offline TF-IDF.
- Hybrid retrieval (default on, RAG_HYBRID=0 disables): the vector
  ranking (Qdrant bge-m3 / sentence-transformers / TF-IDF cosine) is
  fused with a BM25 keyword ranking via Reciprocal Rank Fusion (RRF),
  then a rerank stage re-scores the candidate pool. Rerank defaults to
  a transparent heuristic (fusion score + query-term coverage + title
  match + authoritative-source boost); set RAG_RERANK_MODEL to a
  cross-encoder name to use sentence-transformers CrossEncoder when
  installed, with automatic fallback to the heuristic. RAG_RERANK=0
  disables reranking (fusion order kept).
- Answering is extractive by default (quote + cite); with an LLM key the
  retrieved chunks are stuffed into RAG_PROMPT for synthesis.

中文对照：基于项目知识库（风控规则 + 文档）的 RAG。
设计取舍（见 docs/PROMPT_ENGINEERING.md / EVALUATION.md）：
- 按 Markdown 标题、再按段落切块，使每个块保留所属章节标题作为引用上下文。
- 后端（RAG_BACKEND / RAG_EMBEDDING）："qdrant" = 自托管 Qdrant 向量库
  + Ollama bge-m3 向量化，走纯标准库 HTTP（不依赖 qdrant-client）；
  "st" = 若已安装则用 sentence-transformers；否则用 TF-IDF 字符 n-gram
  （支持中文，完全离线）。Qdrant 失败时自动降级到 TF-IDF。环境变量配置：
  QDRANT_URL 与 OLLAMA_URL（两者默认刻意留空；请在 .env 或环境变量中
  填入你自己的服务地址）、OLLAMA_EMBED_MODEL（空表示 bge-m3）、
  QDRANT_COLLECTION（空表示 fintech_risk_kb）。任一地址为空时跳过
  Qdrant 后端，检索降级到离线 TF-IDF。
- 混合检索（默认开启，RAG_HYBRID=0 关闭）：向量排序（Qdrant bge-m3 /
  sentence-transformers / TF-IDF 余弦）与 BM25 关键词排序经 Reciprocal
  Rank Fusion（RRF）融合，再由重排阶段对候选池重新打分。重排默认为
  透明的启发式方法（融合分 + 查询词覆盖 + 标题匹配 + 权威来源加权）；
  把 RAG_RERANK_MODEL 设为 cross-encoder 名称可在已安装时使用
  sentence-transformers 的 CrossEncoder，失败自动降级到启发式。
  RAG_RERANK=0 关闭重排（保留融合顺序）。
- 回答默认是抽取式的（引用 + 出处）；配置了 LLM key 时，检索到的块
  会填入 RAG_PROMPT 做综合生成。
"""

from __future__ import annotations

import glob
import json
import logging
import math
import os
import re
import urllib.request
from collections import Counter
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_QDRANT_URL = ""  # intentionally empty: set QDRANT_URL yourself
# 刻意留空：请自行设置 QDRANT_URL
DEFAULT_OLLAMA_URL = ""  # intentionally empty: set OLLAMA_URL yourself
# 刻意留空：请自行设置 OLLAMA_URL


def _http_json(method: str, url: str, payload: Any = None, timeout: float = 60) -> Any:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
        return json.loads(body) if body else {}


def ollama_embed(texts: list[str], ollama_url: str, model: str) -> list[list[float]]:
    out = _http_json(
        "POST", f"{ollama_url.rstrip('/')}/api/embed", {"model": model, "input": texts}, timeout=300
    )
    return out["embeddings"]


def tokenize(text: str) -> list[str]:
    """Tokens for BM25: latin/digit words + Chinese character bigrams.

    中文：BM25 的分词：拉丁/数字词 + 中文字符二元组。
    """
    text = text.lower()
    toks = re.findall(r"[a-z0-9_]+", text)
    han = re.findall(r"[\u4e00-\u9fff]", text)
    toks += ["".join(han[i : i + 2]) for i in range(len(han) - 1)]
    toks += han  # unigrams keep single-char queries working
    # 加入一元组，使单字查询也能工作
    return toks


def rrf_fuse(
    rankings: list[list[int]], k: int = 60, weights: list[float] | None = None
) -> dict[int, float]:
    """Reciprocal Rank Fusion: score = sum(w / (k + rank)), rank 1-based.

    中文：倒数排名融合：score = sum(w / (k + rank))，rank 从 1 开始。
    """
    fused: dict[int, float] = {}
    weights = weights or [1.0] * len(rankings)
    for ranking, w in zip(rankings, weights, strict=False):
        for rank, idx in enumerate(ranking, start=1):
            fused[idx] = fused.get(idx, 0.0) + w / (k + rank)
    return fused


@dataclass
class Chunk:
    source: str
    title: str
    text: str


def chunk_markdown(text: str, source: str, max_chars: int = 800) -> list[Chunk]:
    chunks: list[Chunk] = []
    title = os.path.basename(source)
    buf: list[str] = []

    def flush():
        body = "\n".join(buf).strip()
        if body:
            for i in range(0, len(body), max_chars):
                chunks.append(Chunk(source, title, body[i : i + max_chars]))
        buf.clear()

    for line in text.splitlines():
        if re.match(r"^#{1,3}\s", line):
            flush()
            title = line.lstrip("# ").strip()
        else:
            buf.append(line)
    flush()
    return chunks


class KnowledgeBase:
    def __init__(self, roots: list[str] | None = None):
        roots = roots or [os.path.join(ROOT, "references"), os.path.join(ROOT, "docs")]
        self.chunks: list[Chunk] = []
        for root in roots:
            for path in sorted(glob.glob(os.path.join(root, "*.md"))):
                with open(path, encoding="utf-8") as f:
                    rel = os.path.relpath(path, ROOT)
                    self.chunks.extend(chunk_markdown(f.read(), rel))
        self.backend = "tfidf"
        self.hybrid = os.environ.get("RAG_HYBRID", "1") != "0"
        self.rerank_enabled = os.environ.get("RAG_RERANK", "1") != "0"
        self._reranker = None
        self._build_keyword_index()
        self._build_index()

    def _build_keyword_index(self) -> None:
        """BM25 index over all chunks (keyword half of hybrid search).

        中文：覆盖全部块的 BM25 索引（混合检索的关键词一半）。
        """
        self._doc_tokens = [tokenize(f"{c.title}\n{c.text}") for c in self.chunks]
        self._doc_tf = [Counter(t) for t in self._doc_tokens]
        n = max(len(self.chunks), 1)
        df: Counter = Counter()
        for toks in self._doc_tokens:
            df.update(set(toks))
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self._avg_len = (sum(len(t) for t in self._doc_tokens) / n) if self.chunks else 1.0

    def _keyword_ranking(self, query: str, pool: int) -> list[tuple[int, float]]:
        """BM25 ranking: [(chunk_index, score)] best first, score > 0.

        中文：BM25 排序：[(块索引, 分数)]，最优在前，分数 > 0。
        """
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []
        k1, b = 1.5, 0.75
        scores: list[tuple[int, float]] = []
        for i, tf in enumerate(self._doc_tf):
            dl = len(self._doc_tokens[i]) or 1
            score = 0.0
            for t in q_tokens:
                f = tf.get(t, 0)
                if f:
                    # latin/digit terms (PSI, IV, OOT...) are precise
                    # identifiers: weight them above Chinese bigrams
                    # 拉丁/数字词（PSI、IV、OOT……）是精确标识符：
                    # 权重高于中文二元组
                    w = 3.0 if t.isascii() else 1.0
                    score += (
                        w
                        * self._idf.get(t, 0.0)
                        * f
                        * (k1 + 1)
                        / (f + k1 * (1 - b + b * dl / self._avg_len))
                    )
            if score > 0:
                # authoritative risk rules outrank docs that merely mention it
                # 权威风控规则排在仅提及它的文档之前
                if self.chunks[i].source.replace("\\", "/").startswith("references/"):
                    score *= 2.5
                scores.append((i, score))
        scores.sort(key=lambda x: -x[1])
        return scores[:pool]

    def _rerank(self, query: str, cand: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Re-score candidate hits; sets rerank_score, sorts best first.

        Cross-encoder when RAG_RERANK_MODEL is set and importable,
        otherwise a transparent heuristic so behaviour is explainable
        in review and testable offline.

        中文对照：对候选命中重新打分；设置 rerank_score 并按最优在前排序。
        设置了 RAG_RERANK_MODEL 且可导入时用 cross-encoder，否则用透明的
        启发式方法，使行为在评审中可解释、可离线测试。
        """
        if not cand:
            return cand
        model_name = os.environ.get("RAG_RERANK_MODEL", "")
        if model_name:
            try:
                if self._reranker is None:
                    from sentence_transformers import CrossEncoder

                    self._reranker = CrossEncoder(model_name)
                scores = self._reranker.predict(
                    [(query, f"{h['title']}\n{h['text']}") for h in cand]
                )
                for h, sc in zip(cand, scores, strict=False):
                    h["rerank_score"] = round(float(sc), 4)
                    h["score"] = h["rerank_score"]
                return sorted(cand, key=lambda h: -h["rerank_score"])
            except Exception as exc:
                log.warning("cross-encoder rerank unavailable (%s); heuristic", exc)
                self._reranker = None
        q_terms = set(tokenize(query))
        max_fusion = max((h.get("fusion_score", 0.0) for h in cand), default=0.0) or 1.0
        for h in cand:
            body_terms = set(tokenize(f"{h['title']}\n{h['text']}"))
            title_terms = set(tokenize(h["title"]))
            coverage = len(q_terms & body_terms) / len(q_terms) if q_terms else 0.0
            title_cov = len(q_terms & title_terms) / len(q_terms) if q_terms else 0.0
            authority = 0.2 if h["source"].replace("\\", "/").startswith("references/") else 0.0
            # usage examples / code blocks mention the question verbatim
            # but do not answer it: penalise so rule text outranks them
            # 用法示例 / 代码块会原样提及问题却不回答它：
            # 对其降权，使规则正文排在它们之前
            code_penalty = 0.12 if ("```" in h["text"] or "python -m" in h["text"]) else 0.0
            h["rerank_score"] = round(
                0.45 * (h.get("fusion_score", 0.0) / max_fusion)
                + 0.35 * coverage
                + 0.1 * title_cov
                + authority
                - code_penalty,
                4,
            )
            h["score"] = h["rerank_score"]
        return sorted(cand, key=lambda h: -h["rerank_score"])

    def _build_index(self) -> None:
        texts = [f"{c.title}\n{c.text}" for c in self.chunks]
        backend = os.environ.get("RAG_BACKEND") or os.environ.get("RAG_EMBEDDING", "")
        if backend == "qdrant":
            try:
                self._build_qdrant(texts)
                return
            except Exception as exc:
                log.warning("Qdrant/bge-m3 unavailable (%s); TF-IDF fallback", exc)
        if backend == "st":
            try:
                from sentence_transformers import SentenceTransformer

                model_name = os.environ.get(
                    "RAG_ST_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
                )
                self._st = SentenceTransformer(model_name)
                self._emb = self._st.encode(texts, normalize_embeddings=True)
                self.backend = f"sentence-transformers:{model_name}"
                return
            except Exception as exc:
                log.warning("sentence-transformers unavailable (%s); TF-IDF fallback", exc)
        from sklearn.feature_extraction.text import TfidfVectorizer

        # char_wb n-grams: works for Chinese without word segmentation
        # char_wb n-gram：无需分词即可处理中文
        self._vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
        self._mat = self._vec.fit_transform(texts)

    def _build_qdrant(self, texts: list[str]) -> None:
        self.qdrant_url = os.environ.get("QDRANT_URL", DEFAULT_QDRANT_URL).strip().rstrip("/")
        self.ollama_url = os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL).strip().rstrip("/")
        if not self.qdrant_url or not self.ollama_url:
            raise ValueError(
                "QDRANT_URL/OLLAMA_URL not configured; set both in .env "
                "or environment to enable the Qdrant backend"
            )
        self.embed_model = os.environ.get("OLLAMA_EMBED_MODEL") or "bge-m3"
        self.collection = os.environ.get("QDRANT_COLLECTION") or "fintech_risk_kb"
        vectors: list[list[float]] = []
        for i in range(0, len(texts), 32):
            vectors.extend(ollama_embed(texts[i : i + 32], self.ollama_url, self.embed_model))
        dim = len(vectors[0])
        try:
            _http_json(
                "PUT",
                f"{self.qdrant_url}/collections/{self.collection}",
                {"vectors": {"size": dim, "distance": "Cosine"}},
            )
        except Exception:
            pass  # collection may already exist
            # 集合可能已经存在
        points = [
            {
                "id": i,
                "vector": v,
                "payload": {"source": c.source, "title": c.title, "text": c.text},
            }
            for i, (c, v) in enumerate(zip(self.chunks, vectors, strict=False))
        ]
        for i in range(0, len(points), 64):
            _http_json(
                "PUT",
                f"{self.qdrant_url}/collections/{self.collection}/points?wait=true",
                {"points": points[i : i + 64]},
            )
        self.backend = f"qdrant+bge-m3:{self.collection}"

    def _vector_ranking(self, query: str, pool: int) -> list[tuple[int, float]]:
        """Vector ranking as (chunk_index, score); Qdrant hits are mapped
        back to local chunks by (source, title, text) identity.

        中文对照：向量排序，形如 (块索引, 分数)；Qdrant 命中按
        (source, title, text) 标识映射回本地块。
        """
        if self.backend.startswith("qdrant"):
            q = ollama_embed([query], self.ollama_url, self.embed_model)[0]
            out = _http_json(
                "POST",
                f"{self.qdrant_url}/collections/{self.collection}/points/search",
                {"vector": q, "limit": pool, "with_payload": True},
            )
            index = {(c.source, c.title, c.text): i for i, c in enumerate(self.chunks)}
            pairs = []
            for r in out.get("result", []):
                pay = r.get("payload", {})
                i = index.get((pay.get("source"), pay.get("title"), pay.get("text")))
                if i is None:  # payload not in local corpus: keep as pseudo-hit
                    # 载荷不在本地语料中：保留为伪命中
                    i = -len(pairs) - 1
                    self._qdrant_extra = getattr(self, "_qdrant_extra", {})
                    self._qdrant_extra[i] = pay
                pairs.append((i, float(r["score"])))
            return pairs
        if self.backend.startswith("sentence-transformers"):
            import numpy as np

            q = self._st.encode([query], normalize_embeddings=True)[0]
            scores = self._emb @ q
            order = np.argsort(-scores)[:pool]
            return [(int(i), float(scores[i])) for i in order if scores[i] > 0]
        from sklearn.metrics.pairwise import cosine_similarity

        sims = cosine_similarity(self._vec.transform([query]), self._mat)[0]
        sims = sims * [
            2.0 if c.source.replace("\\", "/").startswith("references/") else 1.0
            for c in self.chunks
        ]
        order = sims.argsort()[::-1][:pool]
        return [(int(i), float(sims[i])) for i in order if sims[i] > 0]

    def search(self, query: str, top_k: int = 4) -> list[dict[str, Any]]:
        """Hybrid search: vector + BM25 keyword, RRF fusion, then rerank.

        Each hit carries score (= rerank_score when rerank on, else the
        fusion score), vector_score, keyword_score, fusion_score and
        rerank_score so retrieval quality is inspectable. With
        RAG_HYBRID=0 this degrades to the old vector-only ranking.

        中文对照：混合检索：向量 + BM25 关键词，RRF 融合，再重排。
        每条命中携带 score（开启重排时等于 rerank_score，否则为融合分）、
        vector_score、keyword_score、fusion_score 与 rerank_score，
        使检索质量可检查。RAG_HYBRID=0 时降级为旧的纯向量排序。
        """
        if not self.chunks:
            return []
        pool = max(top_k * 4, 20)
        vector = self._vector_ranking(query, pool)
        keyword = self._keyword_ranking(query, pool) if self.hybrid else []
        v_score = dict(vector)
        k_score = dict(keyword)
        if self.hybrid and keyword:
            # vector ranking is the primary signal, keyword corrects it
            # 向量排序是主信号，关键词排序负责纠偏
            fused = rrf_fuse([[i for i, _ in vector], [i for i, _ in keyword]], weights=[2.0, 1.0])
        else:
            fused = {i: sc for i, sc in vector}
        cand_idx = sorted(fused, key=lambda i: -fused[i])[:pool]
        cand: list[dict[str, Any]] = []
        for i in cand_idx:
            if i >= 0:
                c = self.chunks[i]
                source, title, text = c.source, c.title, c.text
            else:
                pay = getattr(self, "_qdrant_extra", {}).get(i, {})
                source = pay.get("source", "")
                title, text = pay.get("title", ""), pay.get("text", "")
            cand.append(
                {
                    "source": source,
                    "title": title,
                    "text": text,
                    "score": round(fused[i], 4),
                    "vector_score": round(v_score.get(i, 0.0), 4),
                    "keyword_score": round(k_score.get(i, 0.0), 4),
                    "fusion_score": round(fused[i], 4),
                    "rerank_score": None,
                }
            )
        if self.rerank_enabled and cand:
            cand = self._rerank(query, cand)
        return cand[:top_k]

    def answer(self, question: str, llm: Any = None, top_k: int = 4) -> dict[str, Any]:
        hits = self.search(question, top_k=top_k)
        if not hits:
            return {"answer": "知识库未覆盖该问题。", "hits": [], "backend": self.backend}
        if llm is not None and getattr(llm, "available", False):
            from .prompts import RAG_PROMPT

            context = "\n\n".join(f"[{h['source']} · {h['title']}]\n{h['text']}" for h in hits)
            text = llm.chat(
                [
                    {"role": "system", "content": RAG_PROMPT},
                    {"role": "user", "content": f"文档片段：\n{context}\n\n问题：{question}"},
                ]
            )
            return {"answer": text, "hits": hits, "backend": self.backend}
        # extractive fallback: quote the best chunk, cite all hits
        # 抽取式兜底：引用最优块，并列出全部命中的出处
        best = hits[0]
        lines = [f"根据《{best['title']}》（{best['source']}）：", best["text"].strip()]
        if len(hits) > 1:
            lines.append(
                "\n相关片段："
                + "；".join(f"{h['title']}（{h['source']}, score={h['score']}）" for h in hits[1:])
            )
        return {"answer": "\n".join(lines), "hits": hits, "backend": self.backend}
