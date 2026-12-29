"""Qdrant+bge-m3 backend logic tested with mocked HTTP.

中文：用模拟 HTTP 测试 Qdrant+bge-m3 后端逻辑。
"""

from agent_v2 import rag


def _fake_http_factory(calls):
    def fake(method, url, payload=None, timeout=60):
        calls.append((method, url, payload))
        if url.endswith("/api/embed"):
            # deterministic toy embedding: length-based 4-dim vector
            # 确定性玩具向量化：基于长度的 4 维向量
            return {"embeddings": [[1.0, 0.0, 0.0, float(len(t) % 7)] for t in payload["input"]]}
        if "/points/search" in url:
            return {
                "result": [
                    {
                        "score": 0.91,
                        "payload": {
                            "source": "references/risk_rules.md",
                            "title": "PSI 熔断",
                            "text": "PSI 超过 0.25 熔断",
                        },
                    }
                ]
            }
        return {"result": True, "status": "ok"}

    return fake


def test_qdrant_backend_mock(monkeypatch):
    calls = []
    monkeypatch.setenv("RAG_BACKEND", "qdrant")
    monkeypatch.setenv("QDRANT_URL", "qdrant-service")
    monkeypatch.setenv("OLLAMA_URL", "ollama-service")
    monkeypatch.setattr(rag, "_http_json", _fake_http_factory(calls))
    kb = rag.KnowledgeBase()
    assert kb.backend.startswith("qdrant+bge-m3")
    assert kb.qdrant_url == "qdrant-service"
    assert kb.ollama_url == "ollama-service"
    hits = kb.search("PSI 阈值", top_k=3)
    assert hits[0]["source"] == "references/risk_rules.md"
    # hybrid search: raw Qdrant cosine kept as vector_score, final
    # score is the rerank score after BM25 fusion + rerank
    # 混合检索：Qdrant 原始余弦保留为 vector_score，最终 score 是
    # BM25 融合 + 重排后的重排分数
    assert hits[0]["vector_score"] == 0.91
    assert hits[0]["rerank_score"] is not None
    assert hits[0]["score"] == hits[0]["rerank_score"]
    methods = {(m, u.split("/")[-1]) for m, u, _ in calls}
    assert ("PUT", "fintech_risk_kb") in methods


def test_qdrant_failure_falls_back_tfidf(monkeypatch):
    def boom(method, url, payload=None, timeout=60):
        raise OSError("vector service unreachable")

    monkeypatch.setenv("RAG_BACKEND", "qdrant")
    monkeypatch.setenv("QDRANT_URL", "qdrant-service")
    monkeypatch.setenv("OLLAMA_URL", "ollama-service")
    monkeypatch.setattr(rag, "_http_json", boom)
    kb = rag.KnowledgeBase()
    assert kb.backend == "tfidf"
    hits = kb.search("PSI 超过多少要熔断", top_k=3)
    assert hits and hits[0]["source"] == "references/risk_rules.md"


def test_qdrant_empty_addresses_fall_back_tfidf(monkeypatch):
    monkeypatch.setenv("RAG_BACKEND", "qdrant")
    monkeypatch.setenv("QDRANT_URL", "")
    monkeypatch.setenv("OLLAMA_URL", "")
    kb = rag.KnowledgeBase()
    assert kb.backend == "tfidf"
