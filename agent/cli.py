"""CLI entry (label/month must be specified explicitly, never guessed):

  python -m agent.cli --data x.csv --label-cols target --month-col app_date
  python -m agent.cli --data x.csv --label-cols p3m2,p4m2 --month-col app_date
  python -m agent.cli --goal "建模 data=x.csv label_cols=target,p3m2 month_col=app_date"

--label/--month remain as explicit single-column aliases.  Without an
explicit specification the CLI exits with candidate columns to choose from.
Multi-label runs train one independent model per label.

中文对照：命令行入口（标签列/月份列必须明确指定，绝不猜测）。用法示例见
上方英文段。--label/--month 仍保留为明确指定的单列别名；若未明确指定，
CLI 会退出并列出候选列供选择。多标签运行时，每个标签各训练一个独立模型。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time

import pandas as pd

from .excel_report import write_excel_report
from .planner import check_stage, infer_plan, relax_thresholds
from .report_writer import write_report
from .tools import quick_model_multi, run_driver

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("agent.cli")


def parse_goal(goal: str) -> dict[str, str]:
    out = {}
    for k in ("label_cols", "month_col", "label", "month", "data"):
        m = re.search(rf"{k}\s*=\s*([\w.,/\\-]+)", goal)
        if m:
            out[k] = m.group(1)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fintech-risk-agent")
    ap.add_argument("--data")
    ap.add_argument(
        "--label-cols",
        default=None,
        help="comma-separated label columns, e.g. target or p3m2,p4m2 (required, explicit)",
    )
    ap.add_argument(
        "--month-col", default=None, help="month column for OOT time split (required, explicit)"
    )
    ap.add_argument("--label", default=None, help="explicit single-label alias")
    ap.add_argument("--month", default=None, help="explicit month alias")
    ap.add_argument(
        "--segment-col",
        default=None,
        help="customer segment column for 分客群 KS/AUC sheets "
        "(default: detect segment/客群/channel by name)",
    )
    ap.add_argument("--goal", default="")
    ap.add_argument("--target-count", type=int, default=250)
    ap.add_argument("--tolerance", type=float, default=0.10)
    ap.add_argument(
        "--tune",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bayesian hyperparameter tuning per label "
        "(config/model_param_thresholds.yaml; "
        "default on, --no-tune for fixed params)",
    )
    ap.add_argument(
        "--tune-runs", type=int, default=None, help="override tuning n_runs (default: config)"
    )
    ap.add_argument(
        "--tune-init", type=int, default=None, help="override tuning init_points (default: config)"
    )
    ap.add_argument(
        "--tune-iter", type=int, default=None, help="override tuning n_iter (default: config)"
    )
    ap.add_argument("--out", default="examples/output")
    ap.add_argument(
        "--use-driver",
        action="store_true",
        help="run original scripts/driver.py pipeline instead of agent quick path",
    )
    a = ap.parse_args(argv)
    g = parse_goal(a.goal)
    data = a.data or g.get("data")
    if not data:
        ap.error("--data is required (or goal with data=...)")
    label_cols = a.label_cols or g.get("label_cols")
    month_col = a.month_col or g.get("month_col")
    label = a.label or g.get("label")
    month = a.month or g.get("month")
    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(data) if data.endswith(".csv") else pd.read_parquet(data)
    try:
        plan = infer_plan(
            df,
            label=label,
            month=month,
            label_cols=label_cols,
            month_col=month_col,
            target_count=a.target_count,
            tolerance=a.tolerance,
            segment_col=a.segment_col,
        )
    except ValueError as e:
        print(f"错误：{e}", file=sys.stderr)
        return 2
    log.info("plan: %s", json.dumps(plan.to_config(), ensure_ascii=False))
    if a.use_driver:
        # Original pipeline is single-label; run it once per label.
        # 原流水线是单标签的；每个标签各运行一次。
        rc = 0
        for lab in plan.label_cols:
            r = run_driver(os.path.join(a.out, f"driver_project_{lab}"), data, lab, plan.month_col)
            log.info("driver label=%s rc=%s", lab, r["returncode"])
            print(r["stdout"])
            print(r["stderr"], file=sys.stderr)
            rc = rc or r["returncode"]
        return rc
    tune_overrides = {"n_runs": a.tune_runs, "init_points": a.tune_init, "n_iter": a.tune_iter}
    result = quick_model_multi(
        df,
        plan.label_cols,
        plan.month_col,
        plan.feature_cols,
        thresholds=plan.thresholds,
        target_count=plan.target_count,
        tolerance=plan.tolerance,
        segment_col=plan.segment_col,
        tune=a.tune,
        tune_overrides=tune_overrides,
    )
    ok, msg = check_stage("feature_select", result)
    if not ok:
        relax_thresholds(plan, msg)
        result = quick_model_multi(
            df,
            plan.label_cols,
            plan.month_col,
            plan.feature_cols,
            thresholds=plan.thresholds,
            target_count=plan.target_count,
            tolerance=plan.tolerance,
            segment_col=plan.segment_col,
            tune=a.tune,
            tune_overrides=tune_overrides,
        )
    ok, msg = check_stage("eval", result)
    if not ok:
        log.warning("stage check: %s", msg)
    report = os.path.join(a.out, "model_report.md")
    write_report(result, plan.notes, report)
    excel = os.path.join(a.out, "model_report.xlsx")
    write_excel_report(result, excel)
    metrics = {
        "label_cols": plan.label_cols,
        "month_col": plan.month_col,
        "labels": {
            lab: {
                k: r[k]
                for k in (
                    "train",
                    "valid",
                    "oot",
                    "features",
                    "oot_months",
                    "selection",
                    "params",
                    "tuning",
                    "n_trees",
                )
            }
            for lab, r in result["labels"].items()
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    for lab, r in result["labels"].items():
        try:
            r["model"].booster_.save_model(os.path.join(a.out, f"model_{lab}.txt"))
        except Exception as e:
            log.warning("model save failed (%s): %s", lab, e)
        with open(os.path.join(a.out, f"best_params_{lab}.json"), "w") as f:
            json.dump(
                {"params": r["params"], "n_trees": r["n_trees"], "tuning": r["tuning"]},
                f,
                indent=2,
                ensure_ascii=False,
            )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("report:", report)
    print("excel:", excel)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
