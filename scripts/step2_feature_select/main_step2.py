"""
第二步主入口：投票式特征筛选 (Vote-based Feature Selection)

职责（薄编排层）：
  1. CLI 参数解析
  2. 加载配置/阈值（含 var_keep_list / var_drop_list 人工干预）
  3. Step2 计算 IV
  4. 复用 Step1 PSI / 相关性矩阵结果
  5. 投票筛选：缺失率 + IV + PSI + 相关性，通过票数门槛保留特征
  6. 人工干预：var_keep_list 强制保留、var_drop_list 强制删除
  7. 输出 selected_features.csv + 投票详情表

用法：
    python main_step2.py --data-file raw.csv --base-data-file base.csv ...

Step 2 main entry: vote-based feature selection.

Responsibilities (thin orchestration layer):
  1. CLI argument parsing
  2. Load config/thresholds (including var_keep_list / var_drop_list manual intervention)
  3. Step 2 computes IV
  4. Reuse Step 1 PSI / correlation-matrix results
  5. Vote filtering: missing rate + IV + PSI + correlation; keep features meeting the vote threshold
  6. Manual intervention: var_keep_list forces keep, var_drop_list forces drop
  7. Output selected_features.csv + the vote-detail table

Usage: run main_step2.py with the data file and base-data file as arguments.
"""

import argparse
import os
import sys

# ---- 自动切换到 pypc 环境 ---- / Auto-switch to the pypc environment
_pypc_exe = os.environ.get(
    "PYPC_PYTHON", ""
)  # optional: set PYPC_PYTHON to an alternate interpreter with pyarrow / 可选：将 PYPC_PYTHON 设为带 pyarrow 的备用解释器
if __name__ == "__main__":
    _have_pyarrow = False
    try:
        import pyarrow  # noqa: F401

        _have_pyarrow = True
    except ImportError:
        pass
    if not _have_pyarrow and os.path.exists(_pypc_exe):
        print(f"[Env] Switching to pypc: {_pypc_exe}")
        os.execl(_pypc_exe, _pypc_exe, __file__, *sys.argv[1:])

from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))  # for common_utils / 供 common_utils 使用

from outputs import is_function_enabled, load_output_config
from pipeline_config import collect_gc, load_feature_select_thresholds, make_safe_task_id

# ---- IV 计算模块（Step2 自己计算） ---- / IV computation module (Step 2 computes it itself)
try:
    from iv_calc import calculate_iv_with_bins
except ImportError:
    calculate_iv_with_bins = None

# ---- 投票筛选模块 ---- / Vote-filtering module
from vote_filter import vote_filter

# ============================================================
# 核心入口 / Core entry point
# ============================================================


def run_feature_selection(
    df: pd.DataFrame,
    df_base: pd.DataFrame,
    label_col: str,
    feature_cols: list[str] | None = None,
    month_col: str | None = "month",
    project_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
    task_id: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    """
    投票式特征筛选。

    Parameters
    ----------
    df : pd.DataFrame       待筛选数据（wide table）
    df_base : pd.DataFrame  基准数据集（当前未使用，保留签名兼容性）
    label_col : str         标签列
    feature_cols : list     候选特征（None=自动推断）
    month_col : str         月份分组列
    project_dir : str       项目输出目录
    base_dir : str          skill 根目录（加载配置）
    task_id : str           任务 ID（用于文件名后缀）

    Returns
    -------
    selected_features : list[str]
    artifacts : dict

    Vote-based feature selection.

    Parameters
    ----------
    df : pd.DataFrame, data to screen (wide table)
    df_base : pd.DataFrame, baseline dataset (currently unused; kept for signature compatibility)
    label_col : str, label column
    feature_cols : list, candidate features (None means auto-infer)
    month_col : str, month grouping column
    project_dir : str, project output directory
    base_dir : str, skill root directory (for loading config)
    task_id : str, task ID (used as filename suffix)

    Returns
    -------
    selected_features : list[str]
    artifacts : dict
    """
    safe_task_id = make_safe_task_id(task_id)
    project_dir = Path(project_dir) if project_dir else SCRIPT_DIR.parent / "output"
    processed = project_dir / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)

    # ================================================================
    # 0. 加载阈值配置（含投票参数 + 人工干预列表） / 0. Load threshold config (including vote parameters + manual-intervention lists)
    # ================================================================
    base_dir = base_dir or SCRIPT_DIR.parent.parent

    thresholds = load_feature_select_thresholds(project_dir=project_dir, skill_dir=base_dir)
    full_yaml = thresholds

    # 重新加载完整 YAML 以读取人工干预列表等顶层字段 / Reload the full YAML to read top-level fields such as the manual-intervention lists
    from pipeline_config import _load_yaml_file as _ylf

    _yaml_candidates = []
    if project_dir is not None:
        _yaml_candidates.append(Path(project_dir) / "config" / "feature_select_thresholds.yaml")
    if base_dir is not None:
        _yaml_candidates.append(Path(base_dir) / "config" / "feature_select_thresholds.yaml")
    for _yc in _yaml_candidates:
        if _yc.exists():
            full_yaml = _ylf(_yc, {})
            break
    else:
        full_yaml = {}

    # 加载 result 开关配置 / Load the result toggle config
    try:
        out_cfg = load_output_config(project_dir=project_dir, skill_dir=base_dir)
    except Exception:
        out_cfg = None

    missing_rate_max = thresholds.get("missing_rate_max", 0.85)
    iv_min = thresholds.get("iv_min", 0.01)
    psi_max = thresholds.get("psi_max", 0.25)
    corr_threshold_val = thresholds.get("corr_threshold", 0.80)

    feat_min = thresholds.get("feat_count_min", 200)
    feat_max = thresholds.get("feat_count_max", 250)
    vote_pass_count = thresholds.get("vote_pass_count", 3)

    # ---- 人工干预列表（从顶层 YAML 读取） ---- / Manual-intervention lists (read from top-level YAML)
    var_keep_list_raw = full_yaml.get("var_keep_list", [])
    var_drop_list_raw = full_yaml.get("var_drop_list", [])

    # 兼容字符串格式（用户可能写 "a,b,c"） / Support the string format (users may write a comma-separated string)
    def _parse_list(raw):
        if isinstance(raw, str):
            return [x.strip() for x in raw.split(",") if x.strip()]
        elif isinstance(raw, list):
            return raw if raw else []
        return []

    var_keep_list = _parse_list(var_keep_list_raw)
    var_drop_list = _parse_list(var_drop_list_raw)

    # ================================================================
    # 确定特征列 / Determine the feature columns
    # ================================================================
    if feature_cols is None:
        exclude = {label_col}
        if month_col:
            exclude.add(month_col)
        feature_cols = [c for c in df.select_dtypes(include=np.number).columns if c not in exclude]

    # -- Iron Rule 2: driver.py 已经传入 wide_table_sampled.parquet 的数据 -- / 铁律二：driver.py 已传入 wide_table_sampled.parquet 的数据
    # Step2 不再在内部做二次采样，直接使用传入的 sampled 数据 / Step 2 does no second sampling internally; it uses the passed-in sampled data directly
    print(f"  [IronRule2] Using sampled data from driver: {len(df)} rows")

    # -- 只保留当前任务需要的列（内存优化） -- / Keep only the columns this task needs (memory optimization)
    keep_cols = list(feature_cols) + [label_col]
    if month_col and month_col not in keep_cols:
        keep_cols.append(month_col)
    keep_cols = [c for c in keep_cols if c in df.columns]
    df = df[keep_cols].copy()
    df_base = df_base[keep_cols] if df_base is not None else df

    print("=" * 60)
    print("第二步：投票式特征筛选 (Vote-based Feature Selection)")
    print("=" * 60)
    print("Candidate features: %d" % len(feature_cols))
    print("Vote pass threshold: >= %d conditions" % vote_pass_count)
    if var_keep_list:
        print("var_keep_list (force keep): %d features" % len(var_keep_list))
    if var_drop_list:
        print("var_drop_list (force drop): %d features" % len(var_drop_list))

    artifacts = {}

    # ================================================================
    # 1. Step2 计算 IV（全量、不分label，文件存在则跳过） / 1. Step 2 computes IV (full data, not split by label; skip if the file exists)
    # ================================================================
    iv_base_path = processed / "iv_summary.xlsx"
    iv_done = iv_base_path.exists() and iv_base_path.stat().st_size > 0

    iv_df = None
    if iv_done:
        print("\n[Step 2-1] IV already computed, loading cached result.")
        try:
            iv_df = pd.read_excel(str(iv_base_path))
            artifacts["iv"] = str(iv_base_path)
            print(f"  [OK] Loaded cached IV from {iv_base_path}")
        except Exception as e:
            print(f"  [WARN] Failed to load cached iv_summary.xlsx: {e}")
    else:
        iv_path = str(processed / "iv_summary.xlsx")
        print("\n" + "=" * 50)
        print("[Step 2-1] IV Calculation")
        print("=" * 50)
        try:
            if calculate_iv_with_bins is not None:
                iv_result = calculate_iv_with_bins(
                    data=df,
                    label_col=label_col,
                    features=feature_cols,
                    positive=1,
                    group_cols=None,  # 全量计算，不分组 / Compute on the full data, no grouping
                    bin_method="chimerge",
                    output_excel=iv_path,
                )
                if iv_result is not None:
                    if isinstance(iv_result, tuple):
                        iv_df = iv_result[0]
                    else:
                        iv_df = iv_result
                    artifacts["iv"] = iv_path
                    print(f"  [OK] IV calculated and saved to {iv_path}")
                collect_gc()
            else:
                print("  [WARN] iv_calc module not available, skipping IV calculation")
        except Exception as e:
            import traceback

            print(f"IV calculation failed: {e}")
            traceback.print_exc()

    # ================================================================
    # 2. 加载 Step1 缺失率结果（全量、不分label） / 2. Load Step 1 missing-rate results (full data, not split by label)
    # ================================================================
    missing_rate_path = str(processed / "missing_rate.xlsx")

    missing_rate_df = None
    if Path(missing_rate_path).exists():
        try:
            missing_rate_df = pd.read_excel(missing_rate_path)
            print("\n[OK] Reused missing_rate.xlsx from Step1")
        except Exception:
            print("\n[WARN] Failed to read missing_rate.xlsx, skipping MR vote")

    # ================================================================
    # 3. 加载 Step1 逐月 PSI 结果（可选，受 psi_filter 开关控制） / 3. Load Step 1 monthly PSI results (optional, controlled by the psi_filter toggle)
    # ================================================================
    psi_enabled = is_function_enabled("step2_feature_select", "psi_filter", out_cfg)
    psi_path = str(processed / "psi_monthly.xlsx")

    psi_df = None
    if psi_enabled and Path(psi_path).exists():
        try:
            psi_raw = pd.read_excel(psi_path, sheet_name="Monthly_PSI")
            # 兼容两种 PSI 格式： / Support two PSI formats:
            # 1) 长表: feature + psi_value / 1) Long table: feature + psi_value
            # 2) 宽表: feature + 月份列 (202509, 202510, ...) → 取每月最大PSI / 2) Wide table: feature + month columns (202509, 202510, ...); take the max PSI across months
            if "psi_value" in psi_raw.columns:
                psi_df = psi_raw.groupby("feature")["psi_value"].max().reset_index()
            else:
                # 宽表格式：第一列是 feature，其余都是月份 PSI 值 / Wide-table format: first column is feature, the rest are monthly PSI values
                feat_col = [c for c in psi_raw.columns if c in ("feature", "variable")][0]
                month_cols = [c for c in psi_raw.columns if c != feat_col]
                psi_vals = psi_raw[month_cols].apply(lambda row: row.dropna().max(), axis=1)
                psi_df = pd.DataFrame({feat_col: psi_raw[feat_col], "psi_value": psi_vals})
            artifacts["psi"] = psi_path
            print("[OK] Reused psi_monthly.xlsx from Step1 for PSI vote")
            collect_gc()
        except Exception as e:
            print(f"[WARN] Failed to read psi_monthly.xlsx: {str(e)}")
    elif not psi_enabled:
        print("[Step 2-3] PSI filter disabled by config, skipping.")

    # ================================================================
    # 4. 加载 Step1 相关性矩阵（可选，受 corr_filter 开关控制） / 4. Load the Step 1 correlation matrix (optional, controlled by the corr_filter toggle)
    # ================================================================
    corr_enabled = is_function_enabled("step2_feature_select", "corr_filter", out_cfg)

    corr_path = str(processed / ("correlation_matrix" + safe_task_id + ".xlsx"))
    if not Path(corr_path).exists():
        corr_path = str(processed / "correlation_matrix.xlsx")

    corr_matrix_df = None
    if corr_enabled and Path(corr_path).exists():
        try:
            corr_matrix_df = pd.read_excel(
                corr_path, sheet_name="Correlation_Matrix", header=0, index_col=0
            )
            artifacts["correlation"] = corr_path
            print("[OK] Reused correlation_matrix.xlsx from Step1 for Corr vote")
        except Exception as e:
            print(f"[WARN] Failed to read correlation_matrix.xlsx: {str(e)}")
    elif not corr_enabled:
        print("[Step 2-4] Correlation filter disabled by config, skipping.")

    # ================================================================
    # 5. 投票筛选 / 5. Vote filtering
    # ================================================================
    print("\n" + "=" * 50)
    print("[Step 2-2] Vote-based Feature Filtering")
    print("=" * 50)

    try:
        selected, vote_detail_df = vote_filter(
            feature_list=feature_cols,
            missing_rate_df=missing_rate_df,
            psi_df=psi_df,
            iv_df=iv_df,
            corr_matrix_df=corr_matrix_df,
            missing_rate_max=missing_rate_max,
            psi_threshold=psi_max,
            iv_min=iv_min,
            corr_threshold=corr_threshold_val,
            vote_pass_count=vote_pass_count,
            var_keep_list=var_keep_list,
            var_drop_list=var_drop_list,
        )
    except Exception as e:
        import traceback

        print(f"Vote filter failed: {str(e)}")
        traceback.print_exc()
        # Fallback: 全部保留 / 兜底：全部保留
        selected = list(feature_cols)
        vote_detail_df = None

    # ================================================================
    # 5. Auto-Tune: 自适应调节阈值使选中数量落入 [feat_min, feat_max] / 5. Auto-Tune: adaptively adjust thresholds so the selected count falls within [feat_min, feat_max]
    #    口径：target_count=250 ± tolerance=10% -> [225, 275]（yaml 配置）。 / Definition: target_count=250, tolerance=10 percent, giving [225, 275] (yaml config).
    #    每轮都用真实 vote_filter 计数迭代验证，不再用只数 IV+PSI 的 / Each round iterates with real vote_filter counts for validation, no longer using an IV+PSI-only
    #    代理估算（旧 count_at 忽略缺失/相关性/投票规则，调了个寂寞）。 / proxy estimate (the old count_at ignored missing-rate/correlation/vote rules, so tuning did nothing).
    # ================================================================
    adjustment_log = []
    if vote_detail_df is not None and iv_df is not None:
        feat_min = min(feat_min, len(feature_cols))  # small pool: degrade / 候选池太小：降级处理
        print()
        print(
            "[Auto-Tune] Checking selection count vs target range [%d, %d]..."
            % (feat_min, feat_max)
        )
        adjustment_log.append(
            {
                "round": 0,
                "action": "initial thresholds",
                "iv_min": iv_min,
                "psi_max": psi_max,
                "missing_rate_max": missing_rate_max,
                "corr_threshold": corr_threshold_val,
                "vote_pass_count": vote_pass_count,
                "n_selected": len(selected),
            }
        )

        def _real_vote(iv_t, psi_t, miss_t, corr_t, vote_t):
            """One real vote_filter pass; returns (selected, detail).

            执行一轮真实的 vote_filter；返回 (selected, detail)。
            """
            return vote_filter(
                feature_list=feature_cols,
                missing_rate_df=missing_rate_df,
                psi_df=psi_df,
                iv_df=iv_df,
                corr_matrix_df=corr_matrix_df,
                missing_rate_max=miss_t,
                psi_threshold=psi_t,
                iv_min=iv_t,
                corr_threshold=corr_t,
                vote_pass_count=vote_t,
                var_keep_list=var_keep_list,
                var_drop_list=var_drop_list,
            )

        if len(selected) < feat_min:
            # Relax stepwise, real count each round, stop inside range. / 逐步放宽，每轮真实计数，进入区间即停。
            relax_steps = (
                [("iv_min", v) for v in (0.01, 0.005, 0.002, 0.001, 0.0005) if v < iv_min]
                + [("psi_max", v) for v in (0.3, 0.4, 0.5) if v > psi_max]
                + [("corr_threshold", v) for v in (0.85, 0.9, 0.95) if v > corr_threshold_val]
                + [("missing_rate_max", v) for v in (0.85, 0.9) if v > missing_rate_max]
                + [("vote_pass_count", vote_pass_count - 1)]
                if vote_pass_count > 1
                else [("iv_min", v) for v in (0.01, 0.005, 0.002, 0.001, 0.0005) if v < iv_min]
                + [("psi_max", v) for v in (0.3, 0.4, 0.5) if v > psi_max]
                + [("corr_threshold", v) for v in (0.85, 0.9, 0.95) if v > corr_threshold_val]
                + [("missing_rate_max", v) for v in (0.85, 0.9) if v > missing_rate_max]
            )
            cur = {
                "iv_min": iv_min,
                "psi_max": psi_max,
                "missing_rate_max": missing_rate_max,
                "corr_threshold": corr_threshold_val,
                "vote_pass_count": vote_pass_count,
            }
            for key, value in relax_steps:
                cur = {**cur, key: value}
                selected, vote_detail_df = _real_vote(
                    cur["iv_min"],
                    cur["psi_max"],
                    cur["missing_rate_max"],
                    cur["corr_threshold"],
                    cur["vote_pass_count"],
                )
                adjustment_log.append(
                    {
                        "round": len(adjustment_log),
                        "action": f"relax {key} -> {value}",
                        **cur,
                        "n_selected": len(selected),
                    }
                )
                print("[Auto-Tune] relax %s -> %s : %d features" % (key, value, len(selected)))
                if len(selected) >= feat_min:
                    break
            iv_min, psi_max = cur["iv_min"], cur["psi_max"]
            missing_rate_max = cur["missing_rate_max"]
            corr_threshold_val = cur["corr_threshold"]
            vote_pass_count = cur["vote_pass_count"]
            if len(selected) > feat_max:  # overshot: truncate by IV rank / 超选：按 IV 排名截断
                iv_lookup = (
                    iv_df.groupby("variable" if "variable" in iv_df.columns else "feature")[
                        "info_value"
                    ]
                    .max()
                    .to_dict()
                )
                selected = sorted(selected, key=lambda f: -iv_lookup.get(f, 0))[:feat_max]
                adjustment_log.append(
                    {
                        "round": len(adjustment_log),
                        "action": "truncate by IV rank to %d" % feat_max,
                        **cur,
                        "n_selected": len(selected),
                    }
                )
            if len(selected) < feat_min:
                print(
                    "[Auto-Tune] Pool insufficient after full relaxation: "
                    "%d < %d, target_met=False (not forced)." % (len(selected), feat_min)
                )
        elif len(selected) > feat_max:
            # Tighten IV stepwise with real counts; undershoot -> truncate. / 逐步收紧 IV 并真实计数；不足则截断。
            iv_lookup = (
                iv_df.groupby("variable" if "variable" in iv_df.columns else "feature")[
                    "info_value"
                ]
                .max()
                .to_dict()
            )
            prev_selected, prev_iv = selected, iv_min
            for iv_t in (0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1):
                if iv_t <= iv_min:
                    continue
                trial, trial_detail = _real_vote(
                    iv_t, psi_max, missing_rate_max, corr_threshold_val, vote_pass_count
                )
                adjustment_log.append(
                    {
                        "round": len(adjustment_log),
                        "action": f"tighten iv_min -> {iv_t}",
                        "iv_min": iv_t,
                        "psi_max": psi_max,
                        "missing_rate_max": missing_rate_max,
                        "corr_threshold": corr_threshold_val,
                        "vote_pass_count": vote_pass_count,
                        "n_selected": len(trial),
                    }
                )
                print("[Auto-Tune] tighten iv_min -> %s : %d features" % (iv_t, len(trial)))
                if len(trial) < feat_min:
                    selected = sorted(prev_selected, key=lambda f: -iv_lookup.get(f, 0))[:feat_max]
                    adjustment_log.append(
                        {
                            "round": len(adjustment_log),
                            "action": "revert + truncate by IV rank to %d" % feat_max,
                            "iv_min": prev_iv,
                            "n_selected": len(selected),
                        }
                    )
                    break
                selected, vote_detail_df, prev_selected, prev_iv = trial, trial_detail, trial, iv_t
                iv_min = iv_t
                if len(selected) <= feat_max:
                    break
            else:
                if len(selected) > feat_max:
                    selected = sorted(selected, key=lambda f: -iv_lookup.get(f, 0))[:feat_max]
                    adjustment_log.append(
                        {
                            "round": len(adjustment_log),
                            "action": "truncate by IV rank to %d" % feat_max,
                            "iv_min": iv_min,
                            "n_selected": len(selected),
                        }
                    )
        else:
            print("[Auto-Tune] Already within target. No adjustment needed.")
        print(
            "[Auto-Tune] Final selected: %d features (target [%d, %d], met=%s)"
            % (len(selected), feat_min, feat_max, feat_min <= len(selected) <= feat_max)
        )
        # Adjustment audit trail for the report / manual review. / 调整审计轨迹，供报告 / 人工审核。
        import json as _json

        adj_path = processed / ("feature_count_adjustment" + safe_task_id + ".json")
        with open(adj_path, "w", encoding="utf-8") as _f:
            _json.dump(
                {
                    "target_min": feat_min,
                    "target_max": feat_max,
                    "target_count": thresholds.get("target_count", 250),
                    "tolerance": thresholds.get("tolerance", 0.10),
                    "n_selected": len(selected),
                    "target_met": bool(feat_min <= len(selected) <= feat_max),
                    "rounds": adjustment_log,
                },
                _f,
                ensure_ascii=False,
                indent=2,
            )
        artifacts["feature_count_adjustment"] = str(adj_path)

    # ================================================================
    # 6. 保存投票详情表（供人工审核） / 6. Save the vote-detail table (for manual review)
    # ================================================================
    if vote_detail_df is not None:
        vote_detail_path = str(processed / ("vote_detail" + safe_task_id + ".xlsx"))
        try:
            import openpyxl  # noqa: F401

            engine = "openpyxl"
        except ImportError:
            engine = None
        with pd.ExcelWriter(vote_detail_path, engine=engine) as writer:
            vote_detail_df.to_excel(writer, sheet_name="Vote_Detail")
        artifacts["vote_detail"] = vote_detail_path
        print(f"\n[OK] Vote detail saved to {vote_detail_path}")

    # ================================================================
    # 7. 保存最终名单 / 7. Save the final list
    # ================================================================
    selected_path = str(processed / ("selected_features" + safe_task_id + ".csv"))
    pd.DataFrame({"feature": selected}).to_csv(selected_path, index=False)
    artifacts["selected_features"] = selected_path

    collect_gc()

    print("\n" + "=" * 60)
    print(
        "Step 2 Complete! Final selected features: %d (target: [%d, %d])"
        % (len(selected), feat_min, feat_max)
    )
    if not (feat_min <= len(selected) <= feat_max):
        print(
            "NOTE: Selected count outside target range; consider adjusting vote_pass_count or thresholds."
        )
    print("=" * 60)

    return selected, artifacts


# ============================================================
# CLI 入口 / CLI entry point
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 2: Vote-based Feature Selection")
    parser.add_argument("--data-file", type=str, required=True)
    parser.add_argument("--base-data-file", type=str, required=True)
    parser.add_argument("--label-col", type=str, default="target")
    parser.add_argument("--month-col", type=str, default="month")
    parser.add_argument("--feature-cols", type=str, nargs="+")
    parser.add_argument("--project-dir", type=str)

    args = parser.parse_args()

    df = pd.read_csv(args.data_file)
    df_base = pd.read_csv(args.base_data_file)

    selected, artifacts = run_feature_selection(
        df=df,
        df_base=df_base,
        label_col=args.label_col,
        feature_cols=args.feature_cols,
        month_col=args.month_col,
        project_dir=args.project_dir,
    )

    print("\nArtifacts saved:")
    for k, v in artifacts.items():
        print(f"  {k}: {v}")
