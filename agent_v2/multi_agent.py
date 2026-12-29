"""Multi-agent roles: analyst / modeler / reviewer.

Each role owns a system prompt (prompts.py) and a deterministic
implementation used when no LLM key is configured; with a key, the same
role boundaries drive LLM turns in graph.py. The reviewer is deliberately
independent of the modeler: it re-checks leakage, stability and
generalisation from raw context numbers, mirroring a model-risk review.

中文对照：多智能体角色：分析师 / 建模师 / 评审员。
每个角色拥有自己的系统提示词（prompts.py）和未配置 LLM key 时使用的
确定性实现；配置了 key 时，同样的角色边界在 graph.py 中驱动 LLM 轮次。
评审员刻意独立于建模师：它基于原始上下文数字复核泄漏、稳定性与泛化，
模拟模型风险评审。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .prompts import ANALYST_PROMPT, MODELER_PROMPT, REVIEWER_PROMPT
from .tools_fc import ToolContext

# Names that suggest label leakage / future information (risk_rules.md §1).
# 暗示标签泄漏 / 未来信息的名称（见 risk_rules.md 第 1 节）。
LEAKAGE_HINTS = ("target", "label", "overdue", "default", "collection", "催收", "贷后")


@dataclass
class AgentRole:
    name: str
    title: str
    system_prompt: str
    responsibility: str


ROLES = {
    "analyst": AgentRole("analyst", "数据分析 Agent", ANALYST_PROMPT, "EDA、缺失/IV/PSI 诊断"),
    "modeler": AgentRole("modeler", "建模 Agent", MODELER_PROMPT, "特征筛选、训练、OOT 评估"),
    "reviewer": AgentRole("reviewer", "评审 Agent", REVIEWER_PROMPT, "穿越/稳定性/泛化独立审查"),
}


def analyst_summary(ctx: ToolContext) -> str:
    if ctx.df is None or not ctx.label_cols:
        return "尚无可用数据（未加载或 label_cols 未指定）。"
    top_iv = sorted(ctx.iv.items(), key=lambda kv: -kv[1])[:5]
    alerts = [k for k, v in ctx.psi.items() if v > 0.25]
    bad = {c: round(float(ctx.df[c].mean()), 3) for c in ctx.label_cols}
    return (
        f"样本 {len(ctx.df)} 行，label_cols={ctx.label_cols} 坏率 {bad}，"
        f"month_col={ctx.month}；"
        f"IV 前五：{[(k, round(v, 3)) for k, v in top_iv]}；"
        f"PSI 飘红(>0.25)：{alerts or '无'}。"
    )


def modeler_summary(ctx: ToolContext) -> str:
    labels = ctx.result.get("labels") or {}
    if labels:
        parts = [
            f"{lab}: 入模 {len(r.get('features', []))} 特征，"
            f"OOT AUC={r['oot']['auc']:.3f} KS={r['oot']['ks']:.3f}"
            for lab, r in labels.items()
            if "oot" in r
        ]
        return "；".join(parts) or "模型尚未评估。"
    r = ctx.result
    if "oot" not in r:
        return "模型尚未评估。"
    return (
        f"入模 {len(ctx.features)} 特征；OOT AUC={r['oot']['auc']:.3f} "
        f"KS={r['oot']['ks']:.3f}；Train-OOT KS 差 "
        f"{r['train']['ks'] - r['oot']['ks']:.3f}。"
    )


def review(ctx: ToolContext) -> list[dict[str, Any]]:
    """Independent review; returns issues with severity + evidence.

    中文：独立评审；返回带严重程度与证据的问题清单。
    """
    issues: list[dict[str, Any]] = []

    def add(sev: str, code: str, msg: str):
        issues.append({"severity": sev, "code": code, "message": msg})

    all_labels = set(ctx.label_cols or ([ctx.label] if ctx.label else []))
    # per-label feature lists (multi-label) + active list
    # 逐标签的特征列表（多标签）+ 当前活动列表
    feature_lists = {
        lab: (v.get("features") or []) for lab, v in (ctx.results_by_label or {}).items()
    }
    if ctx.label:
        feature_lists[ctx.label] = ctx.features
    for lab, feats in feature_lists.items():
        for f in feats:
            if f in all_labels:
                add(
                    "blocker", "label_in_features", f"label {lab} 的特征含标签列 {f}，严重泄露/污染"
                )
    for f in ctx.features:
        if f in all_labels:
            continue  # already reported above
            # 上面已经报告过了
        elif any(h in f.lower() for h in LEAKAGE_HINTS):
            add(
                "warning",
                "possible_leakage",
                f"特征 {f} 名称含逾期/贷后语义，需确认取数时点在申请之前",
            )
    for f in ctx.features:
        if ctx.psi.get(f, 0) > 0.25:
            add("warning", "psi_alert", f"{f} PSI={ctx.psi[f]:.3f}>0.25，分布漂移")
    r = ctx.result
    if "oot" in r:
        gap = r["train"]["ks"] - r["oot"]["ks"]
        if gap > 0.1:
            add("warning", "overfit_gap", f"Train-OOT KS 差 {gap:.3f}>0.1，警惕过拟合/漂移")
        if r["oot"]["ks"] < 0.2:
            add("warning", "weak_oot", f"OOT KS={r['oot']['ks']:.3f}<0.2，区分度偏弱")
        imp = r.get("importance") or []
        total = sum(v for _, v in imp) or 1
        if imp and imp[0][1] / total > 0.5:
            add(
                "warning",
                "importance_concentration",
                f"特征 {imp[0][0]} 重要性占比 {imp[0][1] / total:.0%}>50%，单点依赖",
            )
    if ctx.df is not None:
        for lab in ctx.label_cols or []:
            if lab in ctx.df.columns:
                bad = float(ctx.df[lab].mean())
                if bad < 0.0005 or bad > 0.3:
                    add(
                        "blocker",
                        "label_pollution",
                        f"label {lab} 坏率 {bad:.4f} 超出 (0.05%, 30%]，按规范应熔断检查标签定义",
                    )
    if not issues:
        add("info", "pass", "审查通过：无泄露嫌疑、PSI 正常、Train-OOT 差距可控")
    return issues
