"""Rule-based planner: explicit label/month validation, self-check, retry.

Label and month columns must be specified explicitly (``label_cols`` may
hold several labels; ``month_col`` drives the OOT time split).  Nothing
here guesses: a missing specification raises with candidate columns so
the user can choose.  All label columns are excluded from features, so
multi-label runs never leak one label into another label's model.

中文对照：规则型规划器：明确的标签/月份校验、自检与重试。
标签列和月份列必须明确指定（``label_cols`` 可含多个标签；``month_col``
决定 OOT 时间切分）。这里绝不猜测：未指定时抛错并列出候选列供用户选择。
所有标签列都会从特征中排除，因此多标签运行时绝不会把一个标签泄漏进
另一个标签的模型。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)


def _parse_month_value(v: Any) -> bool:
    """True if a single month value is parseable (202601 / 2026-01 / date).

    中文：单个月份值可解析时为 True（202601 / 2026-01 / 日期）。
    """
    s = str(v).strip()
    m = re.fullmatch(r"(\d{4})(\d{2})", s)
    if m:
        return 1 <= int(m.group(2)) <= 12
    m = re.fullmatch(r"(\d{4})[-/](\d{1,2})(?:[-/]\d{1,2})?", s)
    if m:
        return 1 <= int(m.group(2)) <= 12
    try:
        return not pd.isna(pd.to_datetime(s))
    except Exception:
        return False


def validate_month_col(df: pd.DataFrame, month_col: str) -> list[str]:
    """Validate month column exists, non-null, >=2 parseable months.

    Returns sorted month values as strings (OOT split order).

    中文对照：校验月份列存在、无空值、至少有 2 个可解析月份。
    返回排序后的月份字符串（即 OOT 切分顺序）。
    """
    if month_col not in df.columns:
        raise ValueError(
            f"month column {month_col!r} not in data; "
            f"candidate month columns: {month_candidates(df)}"
        )
    s = df[month_col]
    if s.isna().any():
        raise ValueError(f"month column {month_col!r} contains nulls")
    months = sorted(s.astype(str).unique().tolist())
    if len(months) < 2:
        raise ValueError(
            f"month column {month_col!r} needs >=2 distinct months for OOT split, got {months}"
        )
    bad = [m for m in months if not _parse_month_value(m)]
    if bad:
        raise ValueError(
            f"month column {month_col!r} has unparseable values {bad[:5]}; "
            "expected YYYYMM / YYYY-MM / date"
        )
    return months


def label_candidates(df: pd.DataFrame) -> list[str]:
    """Binary 0/1 columns that could be labels (for the error message).

    中文：可能是标签的二值 0/1 列（用于错误提示）。
    """
    out = []
    for c in df.columns:
        vals = set(df[c].dropna().unique().tolist())
        if vals and vals <= {0, 1}:
            out.append(c)
    return out


def month_candidates(df: pd.DataFrame) -> list[str]:
    out = []
    for c in df.columns:
        uniq = df[c].dropna().astype(str).unique().tolist()
        if 2 <= len(uniq) <= 120 and all(_parse_month_value(v) for v in uniq):
            out.append(c)
    return out


def resolve_label_month(
    df: pd.DataFrame,
    label: str | None = None,
    month: str | None = None,
    label_cols: str | Sequence[str] | None = None,
    month_col: str | None = None,
) -> tuple[list[str], str]:
    """Resolve explicit label_cols/month_col; never guess.

    ``label``/``month`` are legacy single-column aliases, still explicit.
    Raises ValueError listing candidate columns when unspecified/invalid.

    中文对照：解析明确指定的 label_cols/month_col；绝不猜测。
    ``label``/``month`` 是旧版单列别名，同样必须明确指定。
    未指定或不合法时抛 ValueError 并列出候选列。
    """
    labels: list[str] = []
    if label_cols:
        labels = [label_cols] if isinstance(label_cols, str) else list(label_cols)
        # allow comma-separated string from CLI/chat
        # 允许来自 CLI/对话的逗号分隔字符串
        if len(labels) == 1 and "," in labels[0]:
            labels = [x.strip() for x in labels[0].split(",") if x.strip()]
    if label and label not in labels:
        labels.append(label)
    month_resolved = month_col or month
    if not labels:
        raise ValueError(
            "label_cols 未指定：必须明确指定 label 列（可多列），不做猜测。"
            f"候选 label 列（二值列）: {label_candidates(df)}；"
            "例如 label_cols=['target'] 或 --label-cols target,p3m2"
        )
    if not month_resolved:
        raise ValueError(
            "month_col 未指定：必须明确指定 month 列（OOT 时间切分），不做猜测。"
            f"候选 month 列: {month_candidates(df)}；"
            "例如 month_col='app_date' 或 --month-col app_date"
        )
    missing = [c for c in labels if c not in df.columns]
    if missing:
        raise ValueError(
            f"label columns {missing} not in data; candidate label columns: {label_candidates(df)}"
        )
    if month_resolved in labels:
        raise ValueError(f"month column {month_resolved!r} cannot also be a label")
    validate_month_col(df, month_resolved)
    return labels, month_resolved


@dataclass
class Plan:
    label: str  # first label (back-compat)
    # 第一个标签（向后兼容）
    month: str  # month_col (back-compat)
    # month_col（向后兼容）
    feature_cols: list[str]
    label_cols: list[str] = field(default_factory=list)
    id_cols: list[str] = field(default_factory=list)
    thresholds: dict[str, float] = field(
        default_factory=lambda: {
            "iv_min": 0.02,
            "psi_max": 0.25,
            "missing_max": 0.6,
            "corr_max": 0.9,
        }
    )
    # Feature-count target: default 250 +/- 10% (225-275), same calibre as
    # config/feature_select_thresholds.yaml feat_count_min/max.  Selection
    # adapts thresholds to land inside the range (agent.feature_select).
    # 特征数量目标：默认 250 +/- 10%（225-275），与
    # config/feature_select_thresholds.yaml 的 feat_count_min/max 同口径。
    # 筛选会自适应调整阈值以落入该区间（见 agent.feature_select）。
    target_count: int = 250
    tolerance: float = 0.10
    segment_col: str | None = None  # 客群列 (explicit or detected by name)
    notes: list[str] = field(default_factory=list)

    @property
    def month_col(self) -> str:
        return self.month

    def to_config(self) -> dict[str, Any]:
        return {
            "label_cols": self.label_cols or [self.label],
            "label_col": self.label,
            "month_col": self.month,
            "feature_cols": self.feature_cols,
            "thresholds": self.thresholds,
            "target_count": self.target_count,
            "tolerance": self.tolerance,
            "notes": self.notes,
        }


def infer_plan(
    df: pd.DataFrame,
    label: str | None = None,
    month: str | None = None,
    target_count: int = 250,
    tolerance: float = 0.10,
    label_cols: str | Sequence[str] | None = None,
    month_col: str | None = None,
    segment_col: str | None = None,
) -> Plan:
    labels, month_resolved = resolve_label_month(
        df, label=label, month=month, label_cols=label_cols, month_col=month_col
    )
    if segment_col is not None and segment_col not in df.columns:
        raise ValueError(f"segment column {segment_col!r} not in data; columns: {list(df.columns)}")
    if segment_col is None:
        from .excel_report import detect_segment_col

        segment_col = detect_segment_col(df, exclude=labels + [month_resolved])
    excluded = set(labels) | {month_resolved} | ({segment_col} if segment_col else set())
    feats, ids = [], []
    for c in df.columns:
        if c in excluded:
            continue  # every label column stays out of the features
            # 每个标签列都不得进入特征
        if df[c].nunique() > 0.98 * len(df) and not pd.api.types.is_numeric_dtype(df[c]):
            ids.append(c)
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            feats.append(c)
    plan = Plan(
        label=labels[0],
        month=month_resolved,
        feature_cols=feats,
        label_cols=labels,
        id_cols=ids,
        target_count=target_count,
        tolerance=tolerance,
        segment_col=segment_col,
    )
    bad_rates = {c: round(float(df[c].mean()), 4) for c in labels}
    plan.notes.append(
        f"rows={len(df)} label_cols={labels} month_col={month_resolved} "
        f"bad_rates={bad_rates} features={len(feats)} "
        f"segment_col={segment_col}"
    )
    for c, bad in bad_rates.items():
        if bad < 0.005 or bad > 0.5:
            plan.notes.append(
                f"WARN: label {c} extreme imbalance bad_rate={bad}, "
                "consider scale_pos_weight / sampling"
            )
    miss = df[feats].isna().mean() if feats else pd.Series(dtype=float)
    high = miss[miss > plan.thresholds["missing_max"]].index.tolist()
    if high:
        plan.notes.append(f"WARN: high-missing features {high}")
    log.info("plan inferred: %s", plan.notes)
    return plan


def relax_thresholds(plan: Plan, reason: str) -> Plan:
    """Retry policy: when feature selection keeps nothing, relax IV first.

    中文：重试策略：特征筛选一个不剩时，先放宽 IV。
    """
    plan.thresholds["iv_min"] = max(plan.thresholds["iv_min"] / 2, 0.005)
    plan.thresholds["psi_max"] = min(plan.thresholds["psi_max"] + 0.1, 0.5)
    plan.notes.append(f"relaxed thresholds ({reason}): {plan.thresholds}")
    log.warning("thresholds relaxed: %s", reason)
    return plan


def check_stage(name: str, result: dict[str, Any]) -> tuple[bool, str]:
    if name == "feature_select":
        if not result.get("features"):
            return False, "no features survived selection"
        sel = result.get("selection") or {}
        if sel and not sel.get("target_met"):
            # Adaptive selection already exhausted relaxation / degraded
            # gracefully; a non-empty result is usable, just report it.
            # 自适应筛选已用尽放宽空间 / 已优雅降级；结果非空即可用，
            # 如实报告即可。
            return True, (
                f"features={len(result['features'])} outside target "
                f"[{sel.get('target_min')}, {sel.get('target_max')}] "
                f"({sel.get('note', '')})"
            )
    if name == "eval":
        oot = result.get("oot", {})
        if oot.get("ks", 0) < 0.15:
            return False, f"OOT KS too low: {oot.get('ks')}"
    return True, "ok"
