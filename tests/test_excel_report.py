import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openpyxl import load_workbook

from agent.excel_report import write_excel_report
from agent.planner import infer_plan
from agent.tools import quick_model, quick_model_multi
from data.make_synthetic import make

SHEETS = ["总览Overview", "分月KS_AUC", "分客群KS_AUC", "分月分客群KS_AUC"]


def _splits(ws):
    return [ws.cell(row=i, column=1).value for i in range(2, ws.max_row + 1)]


def test_excel_sheets_train_test_oot(tmp_path):
    df = make(12000)
    assert "segment" in df.columns and df.segment.nunique() >= 2
    plan = infer_plan(df, "target", "app_date")
    assert plan.segment_col == "segment"
    assert "segment" not in plan.feature_cols
    r = quick_model(df, "target", "app_date", plan.feature_cols, segment_col=plan.segment_col)
    assert r["test"] == r["valid"] and r["segment_col"] == "segment"
    out = write_excel_report(r, str(tmp_path / "r.xlsx"))
    wb = load_workbook(out)
    assert wb.sheetnames == SHEETS
    for name in SHEETS[1:]:
        splits = _splits(wb[name])
        for s in ("Train", "Test", "OOT"):
            assert s in splits, (name, s)
    # 分月: 12 months + 3 subtotals; 分客群: segments x splits + subtotals
    assert wb["分月KS_AUC"].max_row == 1 + 12 + 3
    nseg = df.segment.nunique()
    assert wb["分客群KS_AUC"].max_row == 1 + 3 * (nseg + 1)
    assert wb["分月分客群KS_AUC"].max_row > wb["分月KS_AUC"].max_row
    # header + a KS value present in OOT rows
    assert wb["分月KS_AUC"].cell(row=1, column=7).value == "KS"


def test_excel_no_segment_column(tmp_path):
    df = make(8000).drop(columns=["segment"])
    plan = infer_plan(df, "target", "app_date")
    assert plan.segment_col is None
    r = quick_model(df, "target", "app_date", plan.feature_cols)
    wb = load_workbook(write_excel_report(r, str(tmp_path / "r.xlsx")))
    assert wb.sheetnames == SHEETS  # structure kept, placeholder rows
    seg = wb["分客群KS_AUC"]
    vals = [seg.cell(row=i, column=2).value for i in range(2, seg.max_row + 1)]
    assert any("未指定客群列" in str(v) for v in vals)


def test_excel_multi_label_prefix(tmp_path):
    df = make(8000)
    df["target2"] = df["target"]
    r = quick_model_multi(
        df,
        ["target", "target2"],
        "app_date",
        [c for c in df.columns if c not in ("app_date", "target", "target2", "segment")],
        segment_col="segment",
    )
    wb = load_workbook(write_excel_report(r, str(tmp_path / "r.xlsx")))
    assert wb.sheetnames[0] == "总览Overview"
    assert "target_分月KS_AUC" in wb.sheetnames
    assert "target2_分月分客群KS_AUC" in wb.sheetnames
    assert len(wb.sheetnames) == 1 + 2 * 3
