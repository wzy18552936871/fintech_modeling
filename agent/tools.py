"""Tool layer: wrap pipeline stages + IV/PSI utilities as callable tools.

中文：工具层：把流水线各阶段与 IV/PSI 工具函数封装为可调用工具。
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def iv_psi(series, target, bins=10):
    """Information Value of one feature vs binary target.

    中文：单个特征相对二值目标的信息价值（IV）。
    """
    s = pd.Series(series)
    y = pd.Series(target)
    try:
        binned = pd.qcut(s, bins, duplicates="drop")
    except Exception:
        binned = s.astype(str)
    df = pd.DataFrame({"b": binned.astype(str), "y": y})
    g = df.groupby("b")["y"].agg(["count", "sum"])
    bad = (g["sum"] + 0.5) / (y.sum() + 0.5 * len(g))
    good = (g["count"] - g["sum"] + 0.5) / ((len(y) - y.sum()) + 0.5 * len(g))
    woe = np.log(bad / good)
    return float(((bad - good) * woe).sum())


def psi(expected, actual, bins=10):
    """Population Stability Index between two samples.

    中文：两个样本之间的群体稳定性指数（PSI）。
    """
    qs = np.quantile(expected.dropna(), np.linspace(0, 1, bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    e = np.histogram(expected.dropna(), qs)[0] / max(len(expected.dropna()), 1)
    a = np.histogram(actual.dropna(), qs)[0] / max(len(actual.dropna()), 1)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(((a - e) * np.log(a / e)).sum())


def run_driver(project_dir, raw_data=None, label=None, month=None, steps="all", extra=None):
    """Call original scripts/driver.py as a subprocess tool.

    中文：以子进程工具方式调用原 scripts/driver.py。
    """
    cmd = [
        sys.executable,
        os.path.join(ROOT, "scripts", "driver.py"),
        "--project-dir",
        project_dir,
        "--steps",
        steps,
    ]
    if raw_data:
        cmd += ["--raw-data", raw_data]
    if label:
        cmd += ["--label-col", label]
    if month:
        cmd += ["--month-col", month]
    if extra:
        cmd += extra
    r = subprocess.run(cmd, capture_output=True, text=True)
    return {"returncode": r.returncode, "stdout": r.stdout[-4000:], "stderr": r.stderr[-4000:]}


def quick_model(
    df,
    label,
    month,
    feature_cols,
    oot_months=3,
    thresholds=None,
    target_count=250,
    tolerance=0.10,
    segment_col=None,
    tune=False,
    tune_overrides=None,
):
    """Fallback end-to-end tool: IV filter + LightGBM + OOT KS/AUC.
    Used when driver pipeline cannot run (recorded in TEST_REPORT).

    中文对照：兜底端到端工具：IV 筛选 + LightGBM + OOT KS/AUC。
    当 driver 流水线无法运行时使用（会记录在 TEST_REPORT 中）。
    tune=True 先做贝叶斯调参（agent.tuning，配置预算）再用最优
    参数训练；此处默认关以保持库/测试调用快速，CLI 默认开启。
    """
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score, roc_curve

    from .excel_report import compute_breakdowns, detect_segment_col

    if segment_col is None:
        segment_col = detect_segment_col(df, exclude=[label, month])
    if segment_col:
        feature_cols = [c for c in feature_cols if c != segment_col]
    months = sorted(df[month].astype(str).unique())
    oot_m, tr_m = months[-oot_months:], months[:-oot_months]
    tr, oot = df[df[month].astype(str).isin(tr_m)], df[df[month].astype(str).isin(oot_m)]
    ivs = {c: iv_psi(tr[c], tr[label]) for c in feature_cols}
    months_sorted = sorted(tr[month].astype(str).unique())
    head = tr[tr[month].astype(str).isin(months_sorted[:3])]
    tail = tr[tr[month].astype(str).isin(months_sorted[-3:])]
    psis = {}
    for c in feature_cols:
        try:
            psis[c] = float(psi(head[c], tail[c]))
        except Exception:
            psis[c] = 0.0
    from .feature_select import select_features_adaptive

    th = {
        "iv_min": 0.02,
        "psi_max": 0.25,
        "missing_max": 0.6,
        "corr_max": 0.9,
        **(thresholds or {}),
    }
    keep, selection = select_features_adaptive(
        tr,
        feature_cols,
        ivs,
        psis,
        label=tr[label],
        target_count=target_count,
        tolerance=tolerance,
        **th,
    )
    if not keep:
        keep = sorted(ivs, key=ivs.get, reverse=True)[:5]
    cut = tr_m[-2] if len(tr_m) > 2 else tr_m[-1]
    train, valid = tr[tr[month].astype(str) < cut], tr[tr[month].astype(str) >= cut]
    tuning = {"enabled": False}
    if tune:
        from .tuning import bayesian_tune

        tuning = bayesian_tune(
            train[keep],
            train[label],
            valid[keep],
            valid[label],
            overrides=tune_overrides,
            label=label,
        )
        params = dict(tuning["best_params"])
        patience = tuning["config"]["early_stopping_patience"]
    else:
        params = dict(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            random_state=42,
            verbose=-1,
        )
        patience = 50
    model = lgb.LGBMClassifier(**params)
    model.fit(
        train[keep],
        train[label],
        eval_set=[(valid[keep], valid[label])],
        callbacks=[lgb.early_stopping(patience, verbose=False)],
    )

    def metrics(d):
        p = model.predict_proba(d[keep])[:, 1]
        fpr, tpr, _ = roc_curve(d[label], p)
        return {
            "auc": float(roc_auc_score(d[label], p)),
            "ks": float(np.max(tpr - fpr)),
            "n": int(len(d)),
            "bad": int(d[label].sum()),
            "bad_rate": float(d[label].mean()),
        }

    imp = sorted(zip(keep, model.feature_importances_, strict=False), key=lambda x: -x[1])
    # Scored rows for the multi-sheet Excel report: Test = valid period.
    scored = pd.concat(
        [
            d.assign(split=name, score=model.predict_proba(d[keep])[:, 1])
            for name, d in (("Train", train), ("Test", valid), ("OOT", oot))
        ]
    )
    breakdowns = compute_breakdowns(scored, label, month, segment_col)
    m_tr, m_va, m_oot = metrics(train), metrics(valid), metrics(oot)
    return {
        "features": keep,
        "iv": ivs,
        "psi": psis,
        "selection": selection,
        "train": m_tr,
        "valid": m_va,
        "test": m_va,
        "oot": m_oot,
        "importance": imp,
        "model": model,
        "params": params,
        "tuning": tuning,
        "n_trees": int(model.best_iteration_ or params["n_estimators"]),
        "oot_months": oot_m,
        "segment_col": segment_col,
        "breakdowns": breakdowns,
    }


def quick_model_multi(
    df,
    label_cols,
    month_col,
    feature_cols,
    oot_months=3,
    thresholds=None,
    target_count=250,
    tolerance=0.10,
    segment_col=None,
    tune=False,
    tune_overrides=None,
):
    """One independent model per label: own selection (target control
    applies per label), training and evaluation.  Other label columns
    are stripped from the candidate features so labels never pollute
    each other.  Top level mirrors the first label for back-compat.

    中文对照：每个标签一个独立模型：各自筛选（目标控制逐标签生效）、
    训练与评估。其他标签列会从候选特征中剔除，标签之间互不污染。
    顶层结果镜像第一个标签，以保持向后兼容。
    """
    labels = [label_cols] if isinstance(label_cols, str) else list(label_cols)
    if not labels:
        raise ValueError("label_cols 未指定：必须明确指定 label 列（可多列）")
    if not month_col:
        raise ValueError("month_col 未指定：必须明确指定 month 列")
    feats = [c for c in feature_cols if c not in labels and c != month_col and c != segment_col]
    per_label = {}
    for lab in labels:
        r = quick_model(
            df,
            lab,
            month_col,
            feats,
            oot_months=oot_months,
            thresholds=thresholds,
            target_count=target_count,
            tolerance=tolerance,
            segment_col=segment_col,
            tune=tune,
            tune_overrides=tune_overrides,
        )
        r["label_col"] = lab
        r["month_col"] = month_col
        per_label[lab] = r
    first = dict(per_label[labels[0]])
    first["labels"] = per_label
    first["label_cols"] = labels
    first["month_col"] = month_col
    first["segment_col"] = per_label[labels[0]].get("segment_col")
    return first
