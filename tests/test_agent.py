"""Tests for v1 synthetic data, IV/PSI, planner, goal parsing and quick model.

中文：v1 合成数据、IV/PSI、规划器、目标解析与快速模型的测试。
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agent.cli import parse_goal
from agent.planner import check_stage, infer_plan, relax_thresholds
from agent.tools import iv_psi, psi, quick_model
from data.make_synthetic import make


def test_synthetic():
    df = make(2000)
    assert len(df) == 2000 and df.shape[1] >= 20
    assert 0.01 < df.target.mean() < 0.5
    assert df.app_date.nunique() == 12


def test_iv_psi():
    df = make(5000)
    assert iv_psi(df.debt_ratio, df.target) > iv_psi(df.feat_11, df.target)
    assert psi(df.income, df.income) < 0.01
    assert psi(df.income, df.income * 2) > 0.1


def test_planner():
    df = make(1000)
    plan = infer_plan(df, "target", "app_date")
    assert "debt_ratio" in plan.feature_cols and "target" not in plan.feature_cols
    before = plan.thresholds["iv_min"]
    relax_thresholds(plan, "test")
    assert plan.thresholds["iv_min"] < before
    assert check_stage("feature_select", {"features": []})[0] is False


def test_parse_goal():
    g = parse_goal("建逾期模型 label=target month=app_date data=x.csv")
    assert g == {"label": "target", "month": "app_date", "data": "x.csv"}


def test_quick_model_oot():
    df = make(8000)
    plan = infer_plan(df, "target", "app_date")
    r = quick_model(df, "target", "app_date", plan.feature_cols)
    assert r["oot"]["auc"] > 0.6 and r["oot"]["ks"] > 0.15
    assert len(r["features"]) >= 3
