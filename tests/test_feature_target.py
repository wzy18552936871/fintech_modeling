"""Feature-count target control: 250 +/- 10% via threshold adaptation.

中文：特征数量目标控制：通过阈值自适应达到 250 +/- 10%。
"""

import numpy as np
import pandas as pd

from agent.feature_select import select_features_adaptive, target_range
from agent.report_writer import write_report


def _wide(n_feats=340, n_rows=800, seed=7):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n_rows)
    data = {}
    iv, psi = {}, {}
    for i in range(n_feats):
        name = f"f{i:03d}"
        strength = rng.uniform(0, 1)
        data[name] = rng.normal(strength * y, 1.0, n_rows)
        # IV spread: only ~120 above the strict 0.02 initial threshold,
        # most of the rest above the relaxed 0.001 floor.
        # IV 分布：只有约 120 个高于严格的 0.02 初始阈值，
        # 其余大多数高于放宽后的 0.001 底线。
        iv[name] = float(0.03 * strength**2 + rng.uniform(0, 0.004))
        psi[name] = float(rng.uniform(0, 0.2))
    df = pd.DataFrame(data)
    return df, list(data), iv, psi, pd.Series(y)


def test_target_range():
    assert target_range(250, 0.10) == (225, 275)
    assert target_range(100, 0.10) == (90, 110)


def test_wide_table_lands_in_range():
    df, cols, iv, psi, y = _wide()
    selected, info = select_features_adaptive(df, cols, iv, psi, label=y)
    assert info["target_met"] is True
    assert 225 <= len(selected) <= 275
    assert len(info["rounds"]) > 1  # thresholds actually adapted
    # 阈值确实自适应调整了
    assert info["final_thresholds"]["iv_min"] < info["initial_thresholds"]["iv_min"]


def test_insufficient_pool_reports_not_met():
    df, cols, iv, psi, y = _wide(n_feats=300)
    psi = {c: 0.6 for c in cols[100:]} | {c: 0.1 for c in cols[:100]}
    selected, info = select_features_adaptive(df, cols, iv, psi, label=y)
    assert info["target_met"] is False
    assert info["relaxation_exhausted"] is True
    assert len(selected) <= 100  # PSI>0.5 hard floor never relaxed
    # PSI>0.5 硬底线永不放宽
    assert info["hard_floor_dropped"]["psi>0.5"] == 200


def test_over_max_truncates_by_iv():
    df, cols, iv, psi, y = _wide(n_feats=340)
    iv = {c: 0.05 for c in cols}  # everything passes initial thresholds
    # 全部通过初始阈值
    selected, info = select_features_adaptive(df, cols, iv, psi, label=y)
    assert info["target_met"] is True
    assert len(selected) <= 275


def test_small_pool_degrades_without_forcing():
    df, cols, iv, psi, y = _wide(n_feats=22)
    selected, info = select_features_adaptive(df, cols, iv, psi, label=y, iv_min=0.65)
    assert info["degraded"] is True
    assert info["target_met"] is False
    assert selected == []  # initial thresholds kept exactly
    # 初始阈值原样保留
    assert info["final_thresholds"] == info["initial_thresholds"]


def test_hard_floor_constant_and_leakage():
    df, cols, iv, psi, y = _wide(n_feats=300)
    df["const"] = 1.0
    df["leak"] = y.astype(float)
    cols = cols + ["const", "leak"]
    iv = {**iv, "const": 0.5, "leak": 0.5}
    psi = {**psi, "const": 0.0, "leak": 0.0}
    selected, info = select_features_adaptive(df, cols, iv, psi, label=y)
    assert "const" not in selected and "leak" not in selected
    assert info["hard_floor_dropped"]["constant"] == 1
    assert info["hard_floor_dropped"]["leakage"] == 1


def test_report_has_adjustment_section(tmp_path):
    df, cols, iv, psi, y = _wide()
    selected, info = select_features_adaptive(df, cols, iv, psi, label=y)
    m = {"n": 100, "bad_rate": 0.1, "auc": 0.8, "ks": 0.45}
    result = {
        "train": m,
        "valid": m,
        "oot": m,
        "oot_months": ["2026-01"],
        "importance": [(selected[0], 10)],
        "iv": iv,
        "selection": info,
    }
    text = write_report(result, ["note"], str(tmp_path / "r.md"))
    assert "特征数量目标调节" in text
    assert "[225, 275]" in text and "目标达成：**是**" in text
    assert "relax iv_min" in text
