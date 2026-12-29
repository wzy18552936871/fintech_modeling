"""Tests for v2 tool schemas, LLM fallback, graph, RAG, reviewer and prompts.

中文：v2 工具模式、无 key 时 LLM 兜底、图、RAG、评审员与提示词的测试。
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent_v2.graph import STAGE_ORDER, RiskAgentGraph
from agent_v2.llm import LLMClient, LLMConfig
from agent_v2.multi_agent import ROLES, review
from agent_v2.prompts import PROMPT_VERSION, PROMPTS
from agent_v2.rag import KnowledgeBase, chunk_markdown
from agent_v2.tools_fc import ToolContext, ToolRegistry
from eval.run_eval import lcs_len, tool_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_tool_schemas():
    reg = ToolRegistry()
    assert reg.names() == STAGE_ORDER
    for tool in reg.openai_tools():
        fn = tool["function"]
        assert tool["type"] == "function"
        assert fn["parameters"]["type"] == "object"
        assert fn["description"]
    assert reg.call("no_such_tool")["ok"] is False
    assert reg.call("train_model")["ok"] is False  # ordering guard
    # 顺序守卫


def test_llm_fallback_without_key():
    client = LLMClient(LLMConfig(api_key=None))
    assert client.available is False
    try:
        client.chat([{"role": "user", "content": "hi"}])
        raise AssertionError("should raise without key")
    except RuntimeError:
        pass


def test_rag_retrieval():
    kb = KnowledgeBase()
    assert kb.chunks
    hits = kb.search("PSI 超过多少要熔断暂停建模", top_k=3)
    assert hits and hits[0]["source"] == "references/risk_rules.md"
    assert "0.25" in kb.answer("PSI 阈值是多少")["answer"]
    chunks = chunk_markdown("# A\nhello\n## B\nworld", "x.md")
    assert [c.title for c in chunks] == ["A", "B"]


def test_graph_compiles_and_mermaid():
    g = RiskAgentGraph(llm=LLMClient(LLMConfig(api_key=None)))
    mermaid = g.mermaid()
    for node in ("planner", "tool_executor", "self_check", "reviewer"):
        assert node in mermaid


def test_graph_end_to_end_small():
    g = RiskAgentGraph(llm=LLMClient(LLMConfig(api_key=None)))
    state = g.run(
        os.path.join(ROOT, "data", "synthetic_credit.csv"),
        label_cols=["target"],
        month_col="app_date",
        params={"report_path": "examples/output/model_report_v2_test.md"},
    )
    assert state["decision"] == "done"
    assert [c["name"] for c in state["tool_calls"]] == STAGE_ORDER
    assert state["observations"]["evaluate_model"]["oot"]["auc"] > 0.65
    assert state["review_issues"]  # reviewer always reports
    # 评审员总会报告问题


def test_reviewer_flags_leakage():
    ctx = ToolContext(features=["target", "age"], label="target")
    codes = {i["code"] for i in review(ctx)}
    assert "label_in_features" in codes
    assert set(ROLES) == {"analyst", "modeler", "reviewer"}


def test_prompts_versioned():
    assert PROMPT_VERSION
    assert set(PROMPTS) == {"planner", "analyst", "modeler", "reviewer", "rag", "chat"}
    assert all("红线" in PROMPTS[k] for k in ("planner", "analyst", "modeler", "reviewer"))


def test_eval_cases_load():
    with open(os.path.join(ROOT, "eval", "cases.json"), encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    assert len(cases) == 20
    assert {c["type"] for c in cases} == {"modeling", "rag", "chat"}
    assert lcs_len(["a", "b", "c"], ["a", "c"]) == 2
    assert tool_score(STAGE_ORDER, STAGE_ORDER) == 1.0
    assert tool_score(["run_eda"], STAGE_ORDER) < 0.5
