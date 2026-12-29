"""Bayesian hyperparameter tuning for the agent quick-model path.

Reuses config/model_param_thresholds.yaml (same search space and budget
as scripts/step3_modeling): n_runs rounds, each init_points random
points + n_iter Bayesian iterations.  The objective trains on the
train split with early stopping on the valid split and scores
valid AUC minus an overfitting penalty on the Train-Valid KS gap
(config overfitting_penalty).  OOT is never touched during tuning,
so it stays an honest holdout.  Unlike Step3 this is a single
train/valid evaluation per trial (no 5-fold CV), which keeps the
quick path usable; the budget can be shrunk via overrides.

中文对照：agent 快速建模路径的贝叶斯调参，复用
config/model_param_thresholds.yaml 的搜索空间与预算
（5 轮 ×（随机 10 + 贝叶斯 30））；目标为 Valid AUC 减
Train-Valid KS 差惩罚，OOT 不参与调参。
"""

from __future__ import annotations

import logging
import os
import time

import numpy as np

log = logging.getLogger("agent.tuning")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT, "config", "model_param_thresholds.yaml")

# Fallbacks mirror config/model_param_thresholds.yaml; the YAML wins
# when present, explicit overrides win over both.
_DEFAULTS = {
    "n_runs": 5,
    "init_points": 10,
    "n_iter": 30,
    "random_state": 42,
    "early_stopping_patience": 100,
    "ks_threshold": 0.02,
    "penalty_factor": 300,
    "search_space": {
        "num_leaves": (2, 31),
        "learning_rate": (0.01, 0.5),
        "n_estimators": (500, 1000),
        "feature_fraction": (0.4, 0.9),
        "bagging_fraction": (0.4, 0.95),
        "min_child_samples": (100, 256),
        "reg_alpha": (0.1, 10.0),
        "reg_lambda": (0.1, 10.0),
    },
}
_INT_PARAMS = ("num_leaves", "n_estimators", "min_child_samples")


def load_tune_config(overrides: dict | None = None, config_path: str = CONFIG_PATH) -> dict:
    """Merge YAML config + overrides over built-in defaults."""
    cfg = {**_DEFAULTS, "search_space": dict(_DEFAULTS["search_space"])}
    try:
        import yaml

        with open(config_path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception as e:  # missing file / bad YAML -> defaults
        log.warning("tune config %s unreadable (%s); using defaults", config_path, e)
        raw = {}
    bo = raw.get("bayesian_optimization") or {}
    for k in ("n_runs", "init_points", "n_iter", "random_state"):
        if bo.get(k) is not None:
            cfg[k] = bo[k]
    es = raw.get("early_stopping") or {}
    if es.get("patience") is not None:
        cfg["early_stopping_patience"] = es["patience"]
    op = raw.get("overfitting_penalty") or {}
    if op.get("ks_threshold") is not None:
        cfg["ks_threshold"] = op["ks_threshold"]
    if op.get("penalty_factor") is not None:
        cfg["penalty_factor"] = op["penalty_factor"]
    for name, rng in (raw.get("lgbm_search_space") or {}).items():
        if isinstance(rng, dict) and "min" in rng and "max" in rng:
            cfg["search_space"][name] = (float(rng["min"]), float(rng["max"]))
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v
    return cfg


def _to_lgbm_params(raw: dict, seed: int) -> dict:
    """Map search-space names to LGBMClassifier kwargs."""
    p = {
        "num_leaves": int(round(raw["num_leaves"])),
        "learning_rate": float(raw["learning_rate"]),
        "n_estimators": int(round(raw["n_estimators"])),
        "colsample_bytree": float(raw["feature_fraction"]),
        "subsample": float(raw["bagging_fraction"]),
        "subsample_freq": 1,  # required for subsample to take effect
        "min_child_samples": int(round(raw["min_child_samples"])),
        "reg_alpha": float(raw["reg_alpha"]),
        "reg_lambda": float(raw["reg_lambda"]),
        "random_state": seed,
        "verbose": -1,
        "n_jobs": 1,
    }
    return p


def bayesian_tune(
    X_train, y_train, X_valid, y_valid, overrides: dict | None = None, label: str = ""
) -> dict:
    """Run the configured Bayesian search; return best params + audit.

    X/y are array-like (float32 features).  Returns dict with
    best_params (LGBMClassifier kwargs), best_score, per-round
    records and trial counts.  Raises ImportError with a clear
    message if bayesian-optimization is not installed.
    """
    try:
        from bayes_opt import BayesianOptimization
    except ImportError as e:
        raise ImportError(
            "贝叶斯调参需要 bayesian-optimization 包"
            "（requirements.txt 已包含，请 pip install -r requirements.txt）；"
            "或用 --no-tune 跳过调参"
        ) from e
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, roc_curve

    cfg = load_tune_config(overrides)
    Xtr = np.asarray(X_train, dtype=np.float32)
    Xva = np.asarray(X_valid, dtype=np.float32)
    ytr, yva = np.asarray(y_train), np.asarray(y_valid)
    patience = int(cfg["early_stopping_patience"])

    def ks(y, p):
        fpr, tpr, _ = roc_curve(y, p)
        return float(np.max(tpr - fpr))

    trial_no = [0]

    def objective(**raw):
        trial_no[0] += 1
        params = _to_lgbm_params(raw, int(cfg["random_state"]))
        model = lgb.LGBMClassifier(**params)
        model.fit(
            Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(patience, verbose=False)]
        )
        p_va = model.predict_proba(Xva)[:, 1]
        auc_va = float(roc_auc_score(yva, p_va))
        ks_gap = abs(ks(ytr, model.predict_proba(Xtr)[:, 1]) - ks(yva, p_va))
        # Config penalty_factor=300 is applied per-mille so the
        # penalty stays on the AUC scale (Step3's raw *300 would
        # swamp AUC entirely and optimise only the KS gap).
        penalty = (
            max(0.0, ks_gap - float(cfg["ks_threshold"])) * float(cfg["penalty_factor"]) / 1000.0
        )
        score = auc_va - penalty
        log.info(
            "tune[%s] trial %d score=%.4f valid_auc=%.4f ks_gap=%.4f trees=%s",
            label,
            trial_no[0],
            score,
            auc_va,
            ks_gap,
            model.best_iteration_,
        )
        return score

    rounds, best = [], None
    t0 = time.time()
    for run in range(int(cfg["n_runs"])):
        seed = int(cfg["random_state"]) + run
        opt = BayesianOptimization(
            f=objective, pbounds=cfg["search_space"], random_state=seed, verbose=0
        )
        opt.maximize(init_points=int(cfg["init_points"]), n_iter=int(cfg["n_iter"]))
        rec = {
            "round": run + 1,
            "seed": seed,
            "trials": int(cfg["init_points"]) + int(cfg["n_iter"]),
            "best_score": float(opt.max["target"]),
            "best_params": _to_lgbm_params(opt.max["params"], seed),
        }
        rounds.append(rec)
        log.info(
            "tune[%s] round %d/%d best_score=%.4f", label, run + 1, cfg["n_runs"], rec["best_score"]
        )
        if best is None or rec["best_score"] > best["best_score"]:
            best = rec
    return {
        "enabled": True,
        "method": "bayesian",
        "config": {
            k: cfg[k]
            for k in ("n_runs", "init_points", "n_iter", "random_state", "early_stopping_patience")
        },
        "rounds": rounds,
        "total_trials": trial_no[0],
        "best_round": best["round"],
        "best_score": best["best_score"],
        "best_params": best["best_params"],
        "elapsed_sec": round(time.time() - t0, 1),
    }
