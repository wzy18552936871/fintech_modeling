"""Generate a markdown modeling report interpreting KS/AUC.

中文：生成解读 KS/AUC 的 Markdown 建模报告。
"""

from __future__ import annotations

from typing import Any


def _grade(ks: float) -> str:
    return "优秀" if ks >= 0.4 else "良好" if ks >= 0.3 else "可用" if ks >= 0.2 else "偏弱，需迭代"


def _selection_section(sel: dict[str, Any]) -> list[str]:
    """Feature-count target adjustment audit trail for the report.

    中文：供报告使用的特征数量目标调整审计轨迹。
    """
    if not sel:
        return []
    lines = [
        "",
        "## 特征数量目标调节",
        "",
        f"- 目标：{sel['target_count']} 个 ± {sel['tolerance']:.0%}，"
        f"区间 [{sel['target_min']}, {sel['target_max']}]；"
        f"候选 {sel['n_candidates']} 个，硬底线后 {sel['n_eligible_after_hard_floor']} 个，"
        f"最终入选 **{sel['n_selected']}** 个，"
        f"目标达成：**{'是' if sel['target_met'] else '否'}**（{sel['note']}）。",
        f"- 硬底线淘汰（不可放松）：{sel['hard_floor_dropped']}。",
        f"- 初始阈值：{sel['initial_thresholds']}；最终阈值：{sel['final_thresholds']}。",
        "",
        "| 轮次 | 调节动作 | iv_min | psi_max | missing_max | corr_max | 入选数 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in sel["rounds"]:
        t = r["thresholds"]
        lines.append(
            f"| {r['round']} | {r['action']} | {t['iv_min']} | "
            f"{t['psi_max']} | {t['missing_max']} | {t['corr_max']} | "
            f"{r['n_selected']} |"
        )
    e = sel["eliminated"]
    lines += [
        "",
        f"最终各环节淘汰：硬底线 {e['hard_floor']}、IV {e['iv']}、"
        f"PSI {e['psi']}、缺失率 {e['missing']}、相关性去重 {e['corr_dedup']}、"
        f"排名截断 {e['truncated']}（候选共 {e['candidates']}）。",
        "- 说明：数量为软目标，硬底线（泄露/常数/缺失>0.8/PSI>0.5）"
        "不为凑数突破；候选不足时如实报告 target_met=False。",
    ]
    return lines


def _tuning_section(result: dict[str, Any]) -> list[str]:
    """Bayesian tuning audit trail (rounds, best params, trees)."""
    t = result.get("tuning") or {}
    if not t.get("enabled"):
        return ["", "### 贝叶斯调参", "", "- 未启用（固定参数训练，--tune 可开启）。"]
    cfg = t["config"]
    lines = [
        "",
        "### 贝叶斯调参",
        "",
        f"- 配置：{cfg['n_runs']} 轮 × (随机 {cfg['init_points']} + "
        f"贝叶斯 {cfg['n_iter']}) = {t['total_trials']} 次试验，"
        f"早停耐心 {cfg['early_stopping_patience']}，"
        f"耗时 {t['elapsed_sec']}s；目标为 Valid AUC 减 "
        "Train-Valid KS 差惩罚，OOT 不参与调参。",
        f"- 最优轮次：第 {t['best_round']} 轮，"
        f"score {t['best_score']:.4f}；最终模型树数 "
        f"**{result.get('n_trees')}**（早停）。",
        f"- 最优参数：{t['best_params']}",
        "",
        "| 轮次 | 试验数 | 最优 score |",
        "|---|---|---|",
    ]
    for r in t["rounds"]:
        lines.append(f"| {r['round']} | {r['trials']} | {r['best_score']:.4f} |")
    return lines


def _label_section(label: str, result: dict[str, Any]) -> list[str]:
    tr, va, oot = result["train"], result["valid"], result["oot"]
    lines = [
        "",
        f"## Label：{label}",
        "",
        "| 样本 | n | 坏率 | AUC | KS |",
        "|---|---|---|---|---|",
        f"| Train | {tr['n']} | {tr['bad_rate']:.3f} | {tr['auc']:.4f} | {tr['ks']:.4f} |",
        f"| Valid | {va['n']} | {va['bad_rate']:.3f} | {va['auc']:.4f} | {va['ks']:.4f} |",
        f"| OOT {result.get('oot_months')} | {oot['n']} | {oot['bad_rate']:.3f} "
        f"| {oot['auc']:.4f} | {oot['ks']:.4f} |",
        "",
        f"OOT KS 评级：**{_grade(oot['ks'])}**，入模特征 {len(result.get('features', []))} 个。",
        *_tuning_section(result),
        *_selection_section(result.get("selection") or {}),
        "",
        f"### 入模特征（{label}，按重要性）",
        "",
        "| 特征 | IV | 重要性 |",
        "|---|---|---|",
    ]
    for name, imp in result["importance"]:
        lines.append(f"| {name} | {result['iv'].get(name, 0):.4f} | {imp} |")
    return lines


def write_report(result: dict[str, Any], plan_notes: list[str], path: str) -> str:
    label_cols = result.get("label_cols") or (
        [result["label_col"]] if result.get("label_col") else []
    )
    month_col = result.get("month_col")
    if result.get("labels"):
        lines = [
            "# 风控建模报告 (Agent 自动生成)",
            "",
            "## 数据与计划",
            *[f"- {n}" for n in plan_notes],
            f"- label_cols（明确指定）：{label_cols}；"
            f"month_col（明确指定，OOT 时间切分）：{month_col}。",
            "- 多 label 分组：每个 label 独立筛选（数量目标各自生效）、"
            "训练与评估，其他 label 列不进特征，互不污染。",
        ]
        for lab in label_cols:
            lines += _label_section(lab, result["labels"][lab])
        lines += [
            "",
            "## 建议",
            "",
            "- 上线前做 PSI 稳定性监控与分月 KS 跟踪。",
            "- 对高重要性特征做单调性与业务合理性复核。",
            "- 阈值切分结合业务通过率与坏账成本联合优化。",
            "",
        ]
        text = "\n".join(lines)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return text
    tr, va, oot = result["train"], result["valid"], result["oot"]
    lines = [
        "# 风控建模报告 (Agent 自动生成)",
        "",
        "## 数据与计划",
        *[f"- {n}" for n in plan_notes],
        *(
            [
                f"- label_cols（明确指定）：{label_cols}；"
                f"month_col（明确指定，OOT 时间切分）：{month_col}."
            ]
            if label_cols or month_col
            else []
        ),
        "",
        "## 模型效果",
        "",
        "| 样本 | n | 坏率 | AUC | KS |",
        "|---|---|---|---|---|",
        f"| Train | {tr['n']} | {tr['bad_rate']:.3f} | {tr['auc']:.4f} | {tr['ks']:.4f} |",
        f"| Valid | {va['n']} | {va['bad_rate']:.3f} | {va['auc']:.4f} | {va['ks']:.4f} |",
        f"| OOT {result.get('oot_months')} | {oot['n']} | {oot['bad_rate']:.3f} "
        f"| {oot['auc']:.4f} | {oot['ks']:.4f} |",
        *_tuning_section(result),
        *_selection_section(result.get("selection") or {}),
        "",
        f"OOT KS 评级：**{_grade(oot['ks'])}**。"
        f"Train 与 OOT 的 KS 差为 {tr['ks'] - oot['ks']:.4f}，"
        + (
            "差距可控，泛化稳定。"
            if tr["ks"] - oot["ks"] < 0.1
            else "差距偏大，警惕过拟合或样本漂移。"
        ),
        "",
        "## 入模特征（按重要性）",
        "",
        "| 特征 | IV | 重要性 |",
        "|---|---|---|",
    ]
    for name, imp in result["importance"]:
        lines.append(f"| {name} | {result['iv'].get(name, 0):.4f} | {imp} |")
    lines += [
        "",
        "## 建议",
        "",
        "- 上线前做 PSI 稳定性监控与分月 KS 跟踪。",
        "- 对高重要性特征做单调性与业务合理性复核。",
        "- 阈值切分结合业务通过率与坏账成本联合优化。",
        "",
    ]
    text = "\n".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text
