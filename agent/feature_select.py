"""Adaptive feature-count target control (shared by v1 / v2 / report).

Goal: land the selected-feature count inside
``target_count * (1 +/- tolerance)`` (default 250 +/- 10% -> 225-275)
by adjusting iv_min / psi_max / missing_max / corr_max in a fixed,
auditable order -- deterministic code, never the LLM.

Method ("hard floor + ranking + threshold adaptation"):
  1. Hard floor (never relaxed): label leakage (|corr with label| >= 0.99
     or IV >= 2.0), constant columns, missing rate > 0.8, PSI > 0.5.
  2. Initial thresholds iv_min=0.02, psi_max=0.25, missing_max=0.6,
     corr_max=0.9; survivors ranked by IV, correlation de-duplicated.
  3. Below the lower bound: relax stepwise, in order
     iv 0.02->0.01->0.005->0.002->0.001, then psi 0.25->0.3->0.4->0.5,
     then corr 0.9->0.95, then missing 0.6->0.8.  Every round re-runs the
     real selection function and counts the real result (no proxy estimate).
  4. Above the upper bound: tighten thresholds stepwise; if tightening
     would undershoot the lower bound, revert and truncate by IV rank.
  5. Candidate pool smaller than the lower bound (e.g. the 22-feature
     synthetic set): target control degrades gracefully -- initial
     thresholds are used unchanged, ``target_met=False`` and
     ``degraded=True`` are reported instead of forcing the count.
     Same when the pool survives the hard floor but still cannot reach
     the lower bound after full relaxation: report, don't fabricate.

Every round is recorded so the modeling report can show the target range,
initial/final thresholds, each adjustment, per-stage eliminations, the
final count and whether the target was met.

中文对照：自适应特征数量目标控制（v1 / v2 / 报告共用）。
目标：按固定、可审计的顺序调整 iv_min / psi_max / missing_max / corr_max，
使入选特征数落入 ``target_count * (1 +/- tolerance)``（默认 250 +/- 10%，
即 225-275）；全程为确定性代码，绝不交给 LLM。
方法（“硬底线 + 排序 + 阈值自适应”）：
  1. 硬底线（永不放宽）：标签泄漏（与标签 |corr| >= 0.99 或 IV >= 2.0）、
     常量列、缺失率 > 0.8、PSI > 0.5。
  2. 初始阈值 iv_min=0.02、psi_max=0.25、missing_max=0.6、corr_max=0.9；
     存活特征按 IV 排序，并做相关性去重。
  3. 低于下限时依次逐步放宽：iv 0.02->0.01->0.005->0.002->0.001，
     再 psi 0.25->0.3->0.4->0.5，再 corr 0.9->0.95，再 missing 0.6->0.8。
     每轮都重跑真实筛选函数并统计真实结果（不用代理估计）。
  4. 高于上限时逐步收紧阈值；若收紧会跌破下限，则回退并按 IV 排名截断。
  5. 候选池小于下限时（如 22 个特征的合成集）：目标控制优雅降级——
     原样使用初始阈值，报告 ``target_met=False`` 与 ``degraded=True``，
     而不是强行凑数。候选池通过硬底线但完全放宽后仍达不到下限时同理：
     如实报告，不造假。
每轮调整都会记录下来，供建模报告展示目标区间、初始/最终阈值、每次调整、
各阶段淘汰数、最终数量以及是否达标。
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

DEFAULT_TARGET_COUNT = 250
DEFAULT_TOLERANCE = 0.10
DEFAULT_THRESHOLDS = {"iv_min": 0.02, "psi_max": 0.25, "missing_max": 0.6, "corr_max": 0.9}
# Relaxation ladders (most-relaxed last); hard floor caps psi/missing.
# 放宽阶梯（最宽松的排在最后）；硬底线封顶 psi/missing。
RELAX_LADDERS = {
    "iv_min": [0.02, 0.01, 0.005, 0.002, 0.001],
    "psi_max": [0.25, 0.3, 0.4, 0.5],
    "corr_max": [0.9, 0.95],
    "missing_max": [0.6, 0.8],
}
RELAX_ORDER = ["iv_min", "psi_max", "corr_max", "missing_max"]
HARD_MISSING_MAX = 0.8
HARD_PSI_MAX = 0.5
LEAKAGE_CORR = 0.99
LEAKAGE_IV = 2.0


def target_range(
    target_count: int = DEFAULT_TARGET_COUNT, tolerance: float = DEFAULT_TOLERANCE
) -> tuple[int, int]:
    lo = int(math.ceil(target_count * (1 - tolerance)))
    hi = int(math.floor(target_count * (1 + tolerance)))
    return lo, max(hi, lo)


class _Selector:
    """One real selection pass at given thresholds (cached corr matrix).

    中文：在给定阈值下做一轮真实筛选（相关矩阵有缓存）。
    """

    def __init__(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        iv: dict[str, float],
        psi: dict[str, float],
        label: pd.Series | None = None,
    ):
        self.df, self.cols, self.iv, self.psi = df, list(feature_cols), iv, psi
        self.miss = df[self.cols].isna().mean().to_dict() if self.cols else {}
        self.hard_dropped: dict[str, list[str]] = {
            "leakage": [],
            "constant": [],
            "missing>0.8": [],
            "psi>0.5": [],
        }
        self.eligible: list[str] = []
        for c in self.cols:
            if df[c].nunique(dropna=True) <= 1:
                self.hard_dropped["constant"].append(c)
            elif self.miss.get(c, 0) > HARD_MISSING_MAX:
                self.hard_dropped["missing>0.8"].append(c)
            elif psi.get(c, 0) > HARD_PSI_MAX:
                self.hard_dropped["psi>0.5"].append(c)
            elif iv.get(c, 0) >= LEAKAGE_IV or (
                label is not None and self._label_corr(c, label) >= LEAKAGE_CORR
            ):
                self.hard_dropped["leakage"].append(c)
            else:
                self.eligible.append(c)
        self._corr: pd.DataFrame | None = None

    def _label_corr(self, c: str, label: pd.Series) -> float:
        try:
            v = self.df[c].corr(label)
            return abs(float(v)) if v is not None and np.isfinite(v) else 0.0
        except Exception:
            return 0.0

    def run(self, th: dict[str, float]) -> tuple[list[str], dict[str, int]]:
        """Return (selected ranked by IV, per-stage elimination counts).

        中文：返回（按 IV 排序的入选特征，各阶段淘汰数量）。
        """
        elim = {
            "candidates": len(self.cols),
            "hard_floor": sum(len(v) for v in self.hard_dropped.values()),
            "iv": 0,
            "psi": 0,
            "missing": 0,
            "corr_dedup": 0,
            "truncated": 0,
        }
        keep = []
        for c in self.eligible:
            if self.iv.get(c, 0) < th["iv_min"]:
                elim["iv"] += 1
            elif self.psi.get(c, 0) > th["psi_max"]:
                elim["psi"] += 1
            elif self.miss.get(c, 0) > th["missing_max"]:
                elim["missing"] += 1
            else:
                keep.append(c)
        keep.sort(key=lambda c: -self.iv.get(c, 0))
        dedup: list[str] = []
        if keep:
            if self._corr is None:
                self._corr = self.df[self.eligible].corr().abs()
            corr = self._corr
            for c in keep:
                if all(not (corr.loc[c, k] >= th["corr_max"]) for k in dedup):
                    dedup.append(c)
                else:
                    elim["corr_dedup"] += 1
        return dedup, elim


def _relax_steps(th: dict[str, float]):
    """Yield (key, new_value) relaxation steps beyond current thresholds.

    中文：依次产出超出当前阈值的放宽步骤 (key, new_value)。
    """
    for key in RELAX_ORDER:
        for v in RELAX_LADDERS[key]:
            more_relaxed = v < th[key] if key == "iv_min" else v > th[key]
            if more_relaxed:
                yield key, v


def _tighten_steps(th: dict[str, float]):
    """Yield (key, new_value) tightening steps beyond current thresholds.

    中文：依次产出超出当前阈值的收紧步骤 (key, new_value)。
    """
    ladders = {
        "iv_min": [0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2],
        "psi_max": [0.25, 0.2, 0.15, 0.1],
        "corr_max": [0.9, 0.85, 0.8],
        "missing_max": [0.6, 0.5, 0.4, 0.3],
    }
    for key in RELAX_ORDER:
        for v in ladders[key]:
            tighter = v > th[key] if key == "iv_min" else v < th[key]
            if tighter:
                yield key, v


def select_features_adaptive(
    df: pd.DataFrame,
    feature_cols: list[str],
    iv: dict[str, float],
    psi: dict[str, float],
    label: pd.Series | None = None,
    iv_min: float = 0.02,
    psi_max: float = 0.25,
    missing_max: float = 0.6,
    corr_max: float = 0.9,
    target_count: int = DEFAULT_TARGET_COUNT,
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[list[str], dict[str, Any]]:
    """Select features aiming at target_count +/- tolerance.

    Returns (selected, info) where info carries the full adjustment audit
    trail for the report.  Deterministic; safe on tiny candidate pools.

    中文对照：以 target_count +/- tolerance 为目标筛选特征。返回
    (selected, info)，其中 info 携带供报告使用的完整调整审计轨迹。
    结果确定；候选池很小时也安全。
    """
    lo, hi = target_range(target_count, tolerance)
    th = {
        "iv_min": float(iv_min),
        "psi_max": float(psi_max),
        "missing_max": float(missing_max),
        "corr_max": float(corr_max),
    }
    initial = dict(th)
    sel = _Selector(df, feature_cols, iv, psi, label)
    rounds: list[dict[str, Any]] = []

    def record(action: str, th_: dict, n: int, elim: dict) -> None:
        rounds.append(
            {
                "round": len(rounds),
                "action": action,
                "thresholds": dict(th_),
                "n_selected": n,
                "eliminated": dict(elim),
            }
        )

    selected, elim = sel.run(th)
    record("initial thresholds", th, len(selected), elim)
    degraded = len(feature_cols) < lo
    exhausted = False

    if degraded:
        # Pool cannot reach the lower bound by construction: keep the
        # caller's thresholds exactly (preserves small-data behaviour).
        # 候选池结构上就达不到下限：原样保留调用方阈值（保持小数据行为）。
        log.info("feature target degraded: pool=%d < lower bound=%d", len(feature_cols), lo)
    elif len(selected) < lo:
        for key, value in _relax_steps(initial):
            th = {**th, key: value}
            selected, elim = sel.run(th)
            record(f"relax {key} -> {value}", th, len(selected), elim)
            if len(selected) >= lo:
                break
        exhausted = len(selected) < lo
        if len(selected) > hi:  # a relaxation step overshot: truncate by IV
            # 某步放宽冲过头了：按 IV 截断
            elim = {**elim, "truncated": len(selected) - hi}
            selected = selected[:hi]
            record(f"truncate by IV rank to {hi}", th, len(selected), elim)
    elif len(selected) > hi:
        prev_sel, prev_th, prev_elim = selected, dict(th), elim
        for key, value in _tighten_steps(initial):
            trial_th = {**th, key: value}
            trial, trial_elim = sel.run(trial_th)
            record(f"tighten {key} -> {value}", trial_th, len(trial), trial_elim)
            if len(trial) < lo:
                # Undershot: revert to previous thresholds and truncate.
                # 收紧过头跌破下限：回退到上一组阈值并截断。
                th, selected, elim = prev_th, prev_sel, prev_elim
                elim = {**elim, "truncated": len(selected) - hi}
                selected = selected[:hi]
                record(f"revert + truncate by IV rank to {hi}", th, len(selected), elim)
                break
            th, selected, elim = trial_th, trial, trial_elim
            prev_sel, prev_th, prev_elim = selected, dict(th), elim
            if len(selected) <= hi:
                break
        else:
            if len(selected) > hi:
                elim = {**elim, "truncated": len(selected) - hi}
                selected = selected[:hi]
                record(f"truncate by IV rank to {hi}", th, len(selected), elim)

    target_met = lo <= len(selected) <= hi
    info: dict[str, Any] = {
        "target_count": int(target_count),
        "tolerance": float(tolerance),
        "target_min": lo,
        "target_max": hi,
        "n_candidates": len(feature_cols),
        "n_eligible_after_hard_floor": len(sel.eligible),
        "hard_floor_dropped": {k: len(v) for k, v in sel.hard_dropped.items()},
        "initial_thresholds": initial,
        "final_thresholds": dict(th),
        "rounds": rounds,
        "eliminated": elim,
        "n_selected": len(selected),
        "target_met": bool(target_met),
        "degraded": bool(degraded),
        "relaxation_exhausted": bool(exhausted),
        "note": (
            "candidate pool below target lower bound; initial thresholds kept, target not forced"
            if degraded
            else "target met"
            if target_met
            else "pool insufficient after full relaxation; quality floor kept, target not forced"
        ),
    }
    log.info(
        "feature selection: %d selected (target %d-%d, met=%s)", len(selected), lo, hi, target_met
    )
    return selected, info
