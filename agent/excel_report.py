"""Multi-sheet Excel KS/AUC report / 多 sheet Excel KS/AUC 报告.

One workbook, several sheets / 一张表多个 sheet:
  - 总览 Overview            : Train / Test / OOT overall / 整体
  - 分月KS_AUC               : by month / 分月
  - 分客群KS_AUC             : by customer segment / 分客群
  - 分月分客群KS_AUC         : by month x segment / 分月分客群
Every sheet contains all three splits (Train / Test / OOT), each with a
subtotal row.  "Test" is the validation period (the last months before
OOT, used for early stopping); it is named Test in the workbook to match
the Train/Test/OOT reporting convention.
每个 sheet 都含 Train / Test / OOT 三段及各段合计行；Test 即 Valid 期
（OOT 前最后几个月，早停用），报表中按 Train/Test/OOT 惯例命名。

Multi-label runs get one set of sheets per label, prefixed with the label
name.  When no segment column is available the segment sheets are still
created, with a single "未指定客群列" row per split carrying the overall
metrics, so the workbook structure never silently changes.
多 label 时每个 label 一组 sheet（label 名作前缀）；无客群列时客群
sheet 仍生成，每段一行"未指定客群列"（整体指标），结构不悄悄变化。
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

SPLITS = ("Train", "Test", "OOT")
SEGMENT_CANDIDATES = (
    "segment",
    "客群",
    "customer_segment",
    "cust_segment",
    "segment_col",
    "customer_type",
    "客户类型",
    "channel",
    "渠道",
    "group",
    "分组",
)
NO_SEGMENT = "未指定客群列 (segment_col 未指定)"


def detect_segment_col(df: pd.DataFrame, exclude: Sequence[str] = ()) -> str | None:
    """First known segment-like column, or None / 识别客群列，无则 None。"""
    for c in SEGMENT_CANDIDATES:
        if c in df.columns and c not in exclude:
            return c
    return None


def ks_auc_metrics(y, p) -> dict[str, Any]:
    """n / bad / bad_rate / AUC / KS; AUC/KS None for single-class slices.

    单类别切片（全好或全坏）AUC/KS 无定义，记 None，Excel 中留空。
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    n = int(len(y))
    bad = int(np.nansum(y)) if n else 0
    out: dict[str, Any] = {
        "n": n,
        "bad": bad,
        "bad_rate": (bad / n) if n else None,
        "auc": None,
        "ks": None,
    }
    if n and 0 < bad < n:
        from sklearn.metrics import roc_auc_score, roc_curve

        fpr, tpr, _ = roc_curve(y, p)
        out["auc"] = float(roc_auc_score(y, p))
        out["ks"] = float(np.max(tpr - fpr))
    return out


def _rows(
    scored: pd.DataFrame, label_col: str, keys: list[str], key_names: list[str]
) -> list[dict[str, Any]]:
    """Breakdown rows per split, each split ending with a 合计 subtotal."""
    rows: list[dict[str, Any]] = []
    for split in SPLITS:
        d = scored[scored["split"] == split]
        if keys:
            grouped = d.groupby(keys, dropna=False, sort=True)
            for key, g in grouped:
                key = key if isinstance(key, tuple) else (key,)
                row = {"split": split}
                row.update({name: str(v) for name, v in zip(key_names, key, strict=False)})
                row.update(ks_auc_metrics(g[label_col], g["score"]))
                rows.append(row)
        total = {"split": split}
        total.update({name: "合计" for name in key_names})
        total.update(ks_auc_metrics(d[label_col], d["score"]))
        rows.append(total)
    return rows


def compute_breakdowns(
    scored: pd.DataFrame, label_col: str, month_col: str, segment_col: str | None = None
) -> dict[str, Any]:
    """By-month / by-segment / by-month-x-segment KS/AUC tables.

    ``scored`` needs columns: split (Train/Test/OOT), score, the label,
    the month column and (optionally) the segment column.
    """
    d = scored.copy()
    d["_month"] = d[month_col].astype(str)
    if segment_col and segment_col in d.columns:
        d["_segment"] = d[segment_col].astype(str)
        seg_note = segment_col
    else:
        d["_segment"] = NO_SEGMENT
        seg_note = None
    return {
        "segment_col": seg_note,
        "by_month": _rows(d, label_col, ["_month"], ["month"]),
        "by_segment": _rows(d, label_col, ["_segment"], ["segment"]),
        "by_month_segment": _rows(d, label_col, ["_month", "_segment"], ["month", "segment"]),
    }


# ---------------------------------------------------------------- Excel --
_HEADERS = {
    "label": "Label",
    "split": "样本集 Split",
    "month": "月份 Month",
    "segment": "客群 Segment",
    "n": "样本量 n",
    "bad": "坏样本 Bad",
    "bad_rate": "坏率 Bad Rate",
    "auc": "AUC",
    "ks": "KS",
}
_WIDTHS = {
    "label": 16,
    "split": 14,
    "month": 14,
    "segment": 30,
    "n": 12,
    "bad": 12,
    "bad_rate": 14,
    "auc": 10,
    "ks": 10,
}


def _sheet_name(prefix: str, base: str, used: set) -> str:
    name = f"{prefix}_{base}" if prefix else base
    name = name[:31]
    i = 2
    while name in used:
        name = f"{name[:28]}_{i}"
        i += 1
    used.add(name)
    return name


def _write_sheet(ws, rows: list[dict[str, Any]], columns: list[str]) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    head_fill = PatternFill("solid", fgColor="1F4E79")
    head_font = Font(bold=True, color="FFFFFF")
    total_fill = PatternFill("solid", fgColor="DDEBF7")
    for j, col in enumerate(columns, start=1):
        c = ws.cell(row=1, column=j, value=_HEADERS[col])
        c.fill, c.font = head_fill, head_font
        c.alignment = Alignment(horizontal="center", vertical="center")
        ws.column_dimensions[get_column_letter(j)].width = _WIDTHS[col]
    for i, row in enumerate(rows, start=2):
        is_total = any(row.get(k) == "合计" for k in ("month", "segment")) or row.get("_total")
        for j, col in enumerate(columns, start=1):
            v = row.get(col)
            c = ws.cell(row=i, column=j, value=v)
            if col in ("bad_rate", "auc", "ks") and isinstance(v, float):
                c.number_format = "0.0000"
            if col in ("n", "bad") and isinstance(v, (int, float)):
                c.number_format = "#,##0"
            if is_total:
                c.fill = total_fill
                c.font = Font(bold=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def write_excel_report(result: dict[str, Any], path: str) -> str:
    """Write the multi-sheet workbook for one label or a multi-label result.

    ``result`` is either a single-label result (with ``breakdowns`` from
    :func:`compute_breakdowns`) or the multi-label wrapper with
    ``labels={label: result}``.  Returns the path written.
    """
    from openpyxl import Workbook

    labels: dict[str, dict[str, Any]] = result.get("labels") or {
        result.get("label_col") or "target": result
    }
    multi = len(labels) > 1
    wb = Workbook()
    wb.remove(wb.active)
    used: set = set()

    # 总览 Overview: one row per label x split.
    overview = []
    for lab, r in labels.items():
        for split, key in (("Train", "train"), ("Test", "valid"), ("OOT", "oot")):
            m = r.get(key) or {}
            overview.append(
                {
                    "label": lab,
                    "split": split,
                    "n": m.get("n"),
                    "bad": m.get("bad"),
                    "bad_rate": m.get("bad_rate"),
                    "auc": m.get("auc"),
                    "ks": m.get("ks"),
                }
            )
    ws = wb.create_sheet(_sheet_name("", "总览Overview", used))
    _write_sheet(ws, overview, ["label", "split", "n", "bad", "bad_rate", "auc", "ks"])
    note_row = len(overview) + 3
    ws.cell(
        row=note_row,
        column=1,
        value="注：Test 为 Valid 期（OOT 前最后几个月，早停用）；"
        "客群列 segment_col 明确指定或按 segment/客群/channel "
        "等列名识别，未指定时客群 sheet 以整体指标占位。",
    )
    ws.cell(
        row=note_row + 1,
        column=1,
        value="Note: Test is the validation period before OOT; "
        "segment_col is explicit or detected by column name.",
    )

    sheet_specs = (
        ("分月KS_AUC", "by_month", ["split", "month", "n", "bad", "bad_rate", "auc", "ks"]),
        ("分客群KS_AUC", "by_segment", ["split", "segment", "n", "bad", "bad_rate", "auc", "ks"]),
        (
            "分月分客群KS_AUC",
            "by_month_segment",
            ["split", "month", "segment", "n", "bad", "bad_rate", "auc", "ks"],
        ),
    )
    for lab, r in labels.items():
        bd = r.get("breakdowns") or {}
        prefix = lab if multi else ""
        for base, key, cols in sheet_specs:
            ws = wb.create_sheet(_sheet_name(prefix, base, used))
            _write_sheet(ws, bd.get(key) or [], cols)

    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    wb.save(path)
    return path
