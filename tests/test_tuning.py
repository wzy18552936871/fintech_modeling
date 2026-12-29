import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest

from agent.planner import infer_plan
from agent.tools import quick_model
from agent.tuning import load_tune_config
from data.make_synthetic import make

TINY = {"n_runs": 1, "init_points": 2, "n_iter": 2}


def test_load_tune_config_from_yaml():
    cfg = load_tune_config()
    assert (cfg["n_runs"], cfg["init_points"], cfg["n_iter"]) == (5, 10, 30)
    assert cfg["search_space"]["num_leaves"] == (2.0, 31.0)
    assert load_tune_config(TINY)["n_runs"] == 1
    assert load_tune_config({"n_runs": None})["n_runs"] == 5


def test_quick_model_tune_tiny_budget():
    pytest.importorskip("bayes_opt")
    df = make(8000)
    plan = infer_plan(df, "target", "app_date")
    r = quick_model(
        df,
        "target",
        "app_date",
        plan.feature_cols,
        segment_col=plan.segment_col,
        tune=True,
        tune_overrides=TINY,
    )
    t = r["tuning"]
    assert t["enabled"] and t["total_trials"] == 4
    assert len(t["rounds"]) == 1 and t["best_round"] == 1
    for k in (
        "num_leaves",
        "learning_rate",
        "n_estimators",
        "colsample_bytree",
        "subsample",
        "min_child_samples",
        "reg_alpha",
        "reg_lambda",
    ):
        assert k in t["best_params"] and k in r["params"]
    assert 2 <= t["best_params"]["num_leaves"] <= 31
    assert 500 <= t["best_params"]["n_estimators"] <= 1000
    assert r["n_trees"] >= 1 and 0.5 < r["oot"]["auc"] <= 1.0


def test_quick_model_no_tune_default():
    df = make(8000)
    plan = infer_plan(df, "target", "app_date")
    r = quick_model(df, "target", "app_date", plan.feature_cols, segment_col=plan.segment_col)
    assert r["tuning"] == {"enabled": False}
    assert r["params"]["n_estimators"] == 400 and r["n_trees"] >= 1
