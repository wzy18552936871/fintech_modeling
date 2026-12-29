"""Explicit label_cols/month_col: no guessing, multi-label isolation.

中文：明确指定 label_cols/month_col：不猜测，多标签隔离。
"""

import numpy as np
import pandas as pd
import pytest

from agent.planner import infer_plan
from agent.report_writer import write_report
from agent.tools import quick_model_multi


def _df(n=1200, seed=3):
    rng = np.random.default_rng(seed)
    months = np.repeat([f"2026-{m:02d}" for m in range(1, 13)], n // 12)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    y1 = (rng.random(n) < 1 / (1 + np.exp(-x1))).astype(int)
    y2 = (rng.random(n) < 1 / (1 + np.exp(-x2))).astype(int)
    data = {"app_date": months, "y_a": y1, "y_b": y2, "x1": x1, "x2": x2}
    for i in range(8):
        data[f"f{i}"] = rng.normal(size=n)
    return pd.DataFrame(data)


def test_unspecified_label_month_raises_with_candidates():
    df = _df()
    with pytest.raises(ValueError, match="label_cols 未指定"):
        infer_plan(df)
    with pytest.raises(ValueError, match="month_col 未指定"):
        infer_plan(df, label_cols=["y_a"])
    with pytest.raises(ValueError, match="candidate"):
        infer_plan(df, label_cols=["nope"], month_col="app_date")


def test_month_must_parse():
    df = _df()
    df["bad_month"] = "not-a-month"
    with pytest.raises(ValueError, match="unparseable|distinct"):
        infer_plan(df, label_cols=["y_a"], month_col="bad_month")


def test_single_label_explicit():
    df = _df()
    plan = infer_plan(df, label_cols=["y_a"], month_col="app_date")
    assert plan.label_cols == ["y_a"] and plan.month_col == "app_date"
    assert "y_a" not in plan.feature_cols and "y_b" in plan.feature_cols
    # legacy explicit aliases still work
    # 旧版明确别名仍然可用
    plan2 = infer_plan(df, label="y_a", month="app_date")
    assert plan2.label_cols == ["y_a"]


def test_multi_label_isolated_and_report(tmp_path):
    df = _df()
    plan = infer_plan(df, label_cols=["y_a", "y_b"], month_col="app_date")
    assert "y_a" not in plan.feature_cols and "y_b" not in plan.feature_cols
    result = quick_model_multi(df, plan.label_cols, plan.month_col, plan.feature_cols)
    assert set(result["labels"]) == {"y_a", "y_b"}
    for _lab, r in result["labels"].items():
        assert "y_a" not in r["features"] and "y_b" not in r["features"]
        assert r["selection"]["target_min"] == 225  # target per label
        # 目标逐标签生效
        assert "oot" in r
    text = write_report(result, plan.notes, str(tmp_path / "r.md"))
    assert "label_cols（明确指定）：['y_a', 'y_b']" in text
    assert "month_col（明确指定" in text
    assert "## Label：y_a" in text and "## Label：y_b" in text


def test_graph_requires_explicit_label_month():
    from agent_v2.graph import RiskAgentGraph
    from agent_v2.llm import LLMClient, LLMConfig

    g = RiskAgentGraph(llm=LLMClient(LLMConfig(api_key="")))
    with pytest.raises(ValueError, match="必须明确指定"):
        g.run("data/synthetic_credit.csv")


def test_graph_multi_label_end_to_end(tmp_path):
    from agent_v2.graph import RiskAgentGraph
    from agent_v2.llm import LLMClient, LLMConfig

    df = _df()
    path = tmp_path / "multi.csv"
    df.to_csv(path, index=False)
    g = RiskAgentGraph(llm=LLMClient(LLMConfig(api_key="")))
    state = g.run(
        str(path),
        label_cols=["y_a", "y_b"],
        month_col="app_date",
        params={"report_path": str(tmp_path / "rep.md")},
    )
    assert state["decision"] == "done"
    names = [c["name"] for c in state["tool_calls"] if c["ok"]]
    assert names.count("compute_iv_psi") == 2
    assert names.count("select_features") == 2
    assert names.count("train_model") == 2
    ctx = g.registry.ctx
    assert set(ctx.result["labels"]) == {"y_a", "y_b"}
    for r in ctx.result["labels"].values():
        assert "y_a" not in r["features"] and "y_b" not in r["features"]
    text = (tmp_path / "rep.md").read_text(encoding="utf-8")
    assert "## Label：y_a" in text and "## Label：y_b" in text


def test_chat_asks_when_unspecified():
    from agent_v2.chat import ChatSession

    s = ChatSession("data/synthetic_credit.csv")
    reply = s.handle("用 data/synthetic_credit.csv 建模")
    assert "必须明确指定" in reply and "候选 label 列" in reply
