"""Hybrid retrieval + rerank and human-confirmation node (offline).

中文：混合检索 + 重排与人工确认节点（离线）。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent_v2.graph import SIDE_EFFECT_TOOLS, RiskAgentGraph
from agent_v2.llm import LLMClient, LLMConfig
from agent_v2.rag import KnowledgeBase, rrf_fuse, tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "synthetic_credit.csv")


def _no_llm():
    return LLMClient(LLMConfig(api_key=""))


def test_rrf_fuse_rewards_agreement():
    fused = rrf_fuse([[1, 2, 3], [2, 1, 4]])
    assert fused[1] > fused[3] and fused[2] > fused[4]
    assert abs(fused[1] - fused[2]) < 1e-9  # symmetric ranks
    # 排名对称


def test_tokenize_mixed_language():
    toks = tokenize("PSI 阈值熔断")
    assert "psi" in toks and "阈值" in toks


def test_hybrid_search_scores_and_top_hit():
    kb = KnowledgeBase()
    assert kb.hybrid and kb.rerank_enabled
    hits = kb.search("PSI 超过多少要熔断暂停建模", top_k=3)
    assert hits[0]["source"] == "references/risk_rules.md"
    for h in hits:
        assert h["rerank_score"] is not None
        assert h["score"] == h["rerank_score"]
        assert "vector_score" in h and "keyword_score" in h
        assert "fusion_score" in h
    # keyword-precise identifier query also lands on the rule text
    # 关键词精确的标识符查询同样命中规则正文
    assert kb.search("PSI 阈值是多少", top_k=1)[0]["source"] == "references/risk_rules.md"


def test_hybrid_can_be_disabled(monkeypatch):
    monkeypatch.setenv("RAG_HYBRID", "0")
    monkeypatch.setenv("RAG_RERANK", "0")
    kb = KnowledgeBase()
    assert not kb.hybrid and not kb.rerank_enabled
    hits = kb.search("PSI 熔断", top_k=2)
    assert hits and hits[0]["rerank_score"] is None


def test_confirmation_callback_approve_and_reject():
    seen = []
    g = RiskAgentGraph(llm=_no_llm(), confirm_callback=lambda t, a: seen.append(t) or True)
    state = g.run(
        DATA,
        label_cols=["target"],
        month_col="app_date",
        params={
            "require_confirmation": True,
            "report_path": "examples/output/model_report_v2_test.md",
        },
    )
    assert state["decision"] == "done"
    assert seen == ["train_model", "generate_report"]
    assert set(seen) <= SIDE_EFFECT_TOOLS
    assert all(e["approved"] for e in state["confirmation_log"])

    g = RiskAgentGraph(llm=_no_llm(), confirm_callback=lambda t, a: False)
    state = g.run(
        DATA, label_cols=["target"], month_col="app_date", params={"require_confirmation": True}
    )
    assert state["decision"] == "fail"
    assert "human rejected" in state["error"]
    assert "train_model" not in [c["name"] for c in state["tool_calls"]]


def test_confirmation_interrupt_resume():
    g = RiskAgentGraph(llm=_no_llm())
    state = g.run(
        DATA,
        label_cols=["target"],
        month_col="app_date",
        params={
            "require_confirmation": True,
            "report_path": "examples/output/model_report_v2_test.md",
        },
        thread_id="test-interrupt",
    )
    assert state.get("__interrupt__")  # paused before train_model
    # 在 train_model 之前暂停
    assert "train_model" not in [c["name"] for c in state["tool_calls"]]
    state = g.resume(True, thread_id="test-interrupt")
    assert state.get("__interrupt__")  # paused again before generate_report
    # 在 generate_report 之前再次暂停
    state = g.resume(False, thread_id="test-interrupt")
    assert state["decision"] == "fail"
    assert [e["via"] for e in state["confirmation_log"]] == ["interrupt", "interrupt"]


def test_confirmation_off_by_default():
    g = RiskAgentGraph(llm=_no_llm())
    state = g.run(
        DATA,
        label_cols=["target"],
        month_col="app_date",
        params={"report_path": "examples/output/model_report_v2_test.md"},
    )
    assert state["decision"] == "done"
    assert state["confirmation_log"] == []
    assert "human_confirm" in g.mermaid()
