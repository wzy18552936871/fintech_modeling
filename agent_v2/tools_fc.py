"""Function-Calling tool layer (v2).

Each pipeline stage is registered once with a JSON-Schema signature; the
same registry serves three consumers:
  1. LLM function calling  -> ``registry.openai_tools()``
  2. LangChain             -> ``registry.langchain_tools()``
  3. Rule fallback / eval  -> ``registry.call(name, args)`` directly

State (dataframe, plan, selected features, model, metrics) lives in a
ToolContext so tool arguments stay small and JSON-serialisable, which is
what an LLM can reliably produce. Implementations reuse v1 ``agent.tools``
(IV/PSI) and ``agent.planner`` (config inference) instead of duplicating.

中文对照：Function Calling 工具层（v2）。
每个流水线阶段只注册一次，带 JSON Schema 签名；同一注册表服务三类
消费者：
  1. LLM function calling  -> ``registry.openai_tools()``
  2. LangChain             -> ``registry.langchain_tools()``
  3. 规则兜底 / 评测        -> 直接 ``registry.call(name, args)``
状态（数据框、计划、入选特征、模型、指标）存放在 ToolContext 中，
使工具参数保持小巧且可 JSON 序列化——这正是 LLM 能可靠生成的形态。
实现复用 v1 的 ``agent.tools``（IV/PSI）与 ``agent.planner``（配置推断），
而不是重复造轮子。
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from agent.excel_report import compute_breakdowns, detect_segment_col, write_excel_report
from agent.feature_select import select_features_adaptive
from agent.planner import infer_plan
from agent.report_writer import write_report
from agent.tools import iv_psi, psi

log = logging.getLogger(__name__)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class ToolContext:
    df: pd.DataFrame | None = None
    # Explicitly specified by the caller; never guessed.  ``label`` is the
    # active label (multi-label runs switch it per group), ``label_cols``
    # holds every label, ``month`` is the month_col for OOT splitting.
    # 由调用方明确指定；绝不猜测。``label`` 是当前活动标签（多标签运行
    # 按组切换），``label_cols`` 保存全部标签，``month`` 是用于 OOT
    # 切分的 month_col。
    label: str | None = None
    month: str | None = None
    label_cols: list[str] = field(default_factory=list)
    segment_col: str | None = None  # 客群列 for 分客群 sheets
    results_by_label: dict[str, dict[str, Any]] = field(default_factory=dict)
    plan: Any = None
    iv: dict[str, float] = field(default_factory=dict)
    psi: dict[str, float] = field(default_factory=dict)
    features: list[str] = field(default_factory=list)
    selection: dict[str, Any] = field(default_factory=dict)
    model: Any = None
    result: dict[str, Any] = field(default_factory=dict)
    report_path: str | None = None


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema (object)
    # JSON Schema（对象类型）
    func: Callable[..., dict[str, Any]]


def _num(x: Any) -> float:
    return float(x) if x is not None and np.isfinite(x) else 0.0


class ToolRegistry:
    def __init__(self, ctx: ToolContext | None = None):
        self.ctx = ctx or ToolContext()
        self._tools: dict[str, ToolSpec] = {}
        for spec in self._builtin_specs():
            self._tools[spec.name] = spec

    # ---------- registry plumbing ----------
    # ---------- 注册表基础机制 ----------
    def names(self) -> list[str]:
        return list(self._tools)

    def openai_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": s.name,
                    "description": s.description,
                    "parameters": s.parameters,
                },
            }
            for s in self._tools.values()
        ]

    def langchain_tools(self) -> list[Any]:
        from langchain_core.tools import StructuredTool

        tools = []
        for spec in self._tools.values():
            tools.append(
                StructuredTool.from_function(
                    func=lambda _n=spec.name, **kw: self.call(_n, kw),
                    name=spec.name,
                    description=spec.description,
                )
            )
        return tools

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        if name not in self._tools:
            return {"ok": False, "error": f"unknown tool {name!r}", "available": self.names()}
        args = {k: v for k, v in (arguments or {}).items() if not k.startswith("_")}
        try:
            out = self._tools[name].func(**args)
            out.setdefault("ok", True)
            return out
        except Exception as exc:  # tool errors are observations, not crashes
            # 工具错误是观察结果，不是崩溃
            log.exception("tool %s failed", name)
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    # ---------- tool implementations ----------
    # ---------- 工具实现 ----------
    def _builtin_specs(self) -> list[ToolSpec]:
        return [
            ToolSpec(
                "run_eda",
                "Load a dataset and run EDA. label_cols (one or more) and "
                "month_col MUST be specified explicitly by the user; never "
                "guess them. Call this first.",
                {
                    "type": "object",
                    "properties": {
                        "data_path": {"type": "string", "description": "CSV/Parquet path"},
                        "label_cols": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "explicit label columns",
                        },
                        "month_col": {
                            "type": "string",
                            "description": "explicit month column (OOT split)",
                        },
                        "label": {"type": "string", "description": "single-label alias"},
                        "month": {"type": "string", "description": "month alias"},
                        "segment_col": {
                            "type": "string",
                            "description": "customer segment column "
                            "for 分客群 KS/AUC sheets "
                            "(default: detect by name)",
                        },
                    },
                    "required": ["data_path", "label_cols", "month_col"],
                },
                self._run_eda,
            ),
            ToolSpec(
                "compute_iv_psi",
                "Compute IV/PSI for one label (multi-label: call once per "
                "label). Requires run_eda first.",
                {
                    "type": "object",
                    "properties": {
                        "top_k": {"type": "integer", "default": 15},
                        "label": {
                            "type": "string",
                            "description": "which label column (default: first)",
                        },
                    },
                },
                self._compute_iv_psi,
            ),
            ToolSpec(
                "select_features",
                "Select features aiming at target_count +/- tolerance "
                "(default 250 +/- 10%): hard floor (leakage/constant/"
                "missing>0.8/PSI>0.5) never relaxed, IV/PSI/missing/corr "
                "thresholds adapt stepwise with a recorded audit trail. "
                "Requires compute_iv_psi first.",
                {
                    "type": "object",
                    "properties": {
                        "iv_min": {"type": "number", "default": 0.02},
                        "psi_max": {"type": "number", "default": 0.25},
                        "missing_max": {"type": "number", "default": 0.6},
                        "corr_max": {"type": "number", "default": 0.9},
                        "target_count": {"type": "integer", "default": 250},
                        "tolerance": {"type": "number", "default": 0.10},
                        "label": {"type": "string"},
                    },
                },
                self._select_features,
            ),
            ToolSpec(
                "train_model",
                "Train LightGBM on selected features with month-based "
                "Train/Valid/OOT split. Requires select_features first.",
                {
                    "type": "object",
                    "properties": {
                        "n_estimators": {"type": "integer", "default": 400},
                        "learning_rate": {"type": "number", "default": 0.05},
                        "num_leaves": {"type": "integer", "default": 31},
                        "oot_months": {"type": "integer", "default": 3},
                        "label": {"type": "string"},
                    },
                },
                self._train_model,
            ),
            ToolSpec(
                "evaluate_model",
                "Evaluate trained model for the active label: AUC/KS on "
                "Train/Valid/OOT plus feature importance.",
                {"type": "object", "properties": {"label": {"type": "string"}}},
                self._evaluate_model,
            ),
            ToolSpec(
                "generate_report",
                "Write the markdown modeling report interpreting KS/AUC, "
                "plus a multi-sheet Excel workbook (总览/分月/分客群/"
                "分月分客群 KS/AUC, each with Train/Test/OOT) next to it. "
                "Requires evaluate_model first.",
                {
                    "type": "object",
                    "properties": {
                        "out_path": {
                            "type": "string",
                            "default": "examples/output/model_report_v2.md",
                        }
                    },
                },
                self._generate_report,
            ),
        ]

    def _require_df(self) -> pd.DataFrame:
        if self.ctx.df is None:
            raise ValueError("no dataset loaded; call run_eda first")
        return self.ctx.df

    def _activate(self, label: str | None = None) -> str:
        """Switch active label, isolating per-label state (no pollution).

        中文：切换活动标签，隔离逐标签状态（互不污染）。
        """
        ctx = self.ctx
        if not ctx.label_cols:
            raise ValueError(
                "label_cols 未指定：先 call run_eda 并明确指定 label_cols/month_col，不做猜测"
            )
        target = label or ctx.label or ctx.label_cols[0]
        if target not in ctx.label_cols:
            raise ValueError(f"label {target!r} not in specified label_cols={ctx.label_cols}")
        if ctx.label and ctx.label != target:
            ctx.results_by_label[ctx.label] = {
                "iv": ctx.iv,
                "psi": ctx.psi,
                "features": ctx.features,
                "selection": ctx.selection,
                "model": ctx.model,
                "result": ctx.result,
            }
            saved = ctx.results_by_label.get(target, {})
            ctx.iv = saved.get("iv", {})
            ctx.psi = saved.get("psi", {})
            ctx.features = saved.get("features", [])
            ctx.selection = saved.get("selection", {})
            ctx.model = saved.get("model")
            ctx.result = saved.get("result", {})
        ctx.label = target
        return target

    def _run_eda(
        self,
        data_path: str,
        label: str | None = None,
        month: str | None = None,
        label_cols: list | None = None,
        month_col: str | None = None,
        segment_col: str | None = None,
    ):
        path = data_path if os.path.isabs(data_path) else os.path.join(ROOT, data_path)
        df = pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)
        # infer_plan raises with candidate columns when label/month are
        # not explicitly specified -- never guessed here.
        # label/month 未明确指定时 infer_plan 会抛错并列出候选列——
        # 这里绝不猜测。
        plan = infer_plan(
            df,
            label=label,
            month=month,
            label_cols=label_cols,
            month_col=month_col,
            segment_col=segment_col,
        )
        ctx = self.ctx
        ctx.df, ctx.plan = df, plan
        ctx.label_cols, ctx.month = plan.label_cols, plan.month_col
        ctx.segment_col = plan.segment_col
        ctx.label = plan.label_cols[0]
        ctx.iv, ctx.psi, ctx.features, ctx.selection = {}, {}, [], {}
        ctx.model, ctx.result, ctx.results_by_label = None, {}, {}
        miss = df[plan.feature_cols].isna().mean()
        return {
            "rows": int(len(df)),
            "cols": int(df.shape[1]),
            "label_cols": plan.label_cols,
            "month_col": plan.month_col,
            "segment_col": plan.segment_col,
            "bad_rate": _num(df[ctx.label].mean()),
            "bad_rates": {c: _num(df[c].mean()) for c in plan.label_cols},
            "months": sorted(df[plan.month_col].astype(str).unique().tolist()),
            "feature_cols": plan.feature_cols,
            "id_cols": plan.id_cols,
            "high_missing": miss[miss > 0.2].round(4).to_dict(),
            "notes": plan.notes,
        }

    def _compute_iv_psi(self, top_k: int = 15, label: str | None = None):
        self._activate(label)
        df, ctx = self._require_df(), self.ctx
        months = sorted(df[ctx.month].astype(str).unique())
        head = df[df[ctx.month].astype(str).isin(months[:3])]
        tail = df[df[ctx.month].astype(str).isin(months[-3:])]
        ctx.iv, ctx.psi = {}, {}
        for c in ctx.plan.feature_cols:
            ctx.iv[c] = _num(iv_psi(df[c].fillna(df[c].median()), df[ctx.label]))
            try:
                ctx.psi[c] = _num(psi(head[c], tail[c]))
            except Exception:
                ctx.psi[c] = 0.0
        ranked = sorted(ctx.iv.items(), key=lambda kv: -kv[1])
        return {
            "label": ctx.label,
            "iv_top": {k: round(v, 4) for k, v in ranked[:top_k]},
            "psi_alert": {k: round(v, 4) for k, v in ctx.psi.items() if v > 0.25},
            "n_features": len(ctx.iv),
        }

    def _select_features(
        self,
        iv_min: float = 0.02,
        psi_max: float = 0.25,
        missing_max: float = 0.6,
        corr_max: float = 0.9,
        target_count: int = 250,
        tolerance: float = 0.10,
        label: str | None = None,
    ):
        self._activate(label)
        df, ctx = self._require_df(), self.ctx
        if not ctx.iv:
            raise ValueError("call compute_iv_psi before select_features")
        dedup, info = select_features_adaptive(
            df,
            ctx.plan.feature_cols,
            ctx.iv,
            ctx.psi,
            label=df[ctx.label],
            iv_min=iv_min,
            psi_max=psi_max,
            missing_max=missing_max,
            corr_max=corr_max,
            target_count=int(target_count),
            tolerance=float(tolerance),
        )
        ctx.features, ctx.selection = dedup, info
        return {
            "label": ctx.label,
            "features": dedup,
            "n_selected": len(dedup),
            "thresholds": info["final_thresholds"],
            "initial_thresholds": info["initial_thresholds"],
            "target_count": info["target_count"],
            "target_min": info["target_min"],
            "target_max": info["target_max"],
            "target_met": info["target_met"],
            "degraded": info["degraded"],
            "relaxation_exhausted": info["relaxation_exhausted"],
            "adjustment_rounds": len(info["rounds"]),
            "selection_note": info["note"],
        }

    def _split(self, oot_months: int):
        df, ctx = self._require_df(), self.ctx
        months = sorted(df[ctx.month].astype(str).unique())
        if len(months) <= oot_months + 1:
            raise ValueError(f"need >{oot_months + 1} months, got {len(months)}")
        oot_m, tr_m = months[-oot_months:], months[:-oot_months]
        cut = tr_m[-2] if len(tr_m) > 2 else tr_m[-1]
        m = df[ctx.month].astype(str)
        return (df[m < cut], df[(m >= cut) & (m.isin(tr_m))], df[m.isin(oot_m)], oot_m)

    def _train_model(
        self,
        n_estimators: int = 400,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        oot_months: int = 3,
        label: str | None = None,
    ):
        self._activate(label)
        import lightgbm as lgb

        ctx = self.ctx
        if not ctx.features:
            raise ValueError("no selected features; call select_features first")
        train, valid, oot, oot_m = self._split(oot_months)
        model = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbose=-1,
        )
        model.fit(
            train[ctx.features],
            train[ctx.label],
            eval_set=[(valid[ctx.features], valid[ctx.label])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        ctx.model = model
        ctx.result = {
            "features": ctx.features,
            "iv": ctx.iv,
            "selection": ctx.selection,
            "label_col": ctx.label,
            "month_col": ctx.month,
            "oot_months": oot_m,
            "_splits": (train, valid, oot),
        }
        return {
            "label": ctx.label,
            "features": ctx.features,
            "best_iteration": int(model.best_iteration_ or 0),
            "train_rows": int(len(train)),
            "oot_months": oot_m,
        }

    def _evaluate_model(self, label: str | None = None):
        self._activate(label)
        from sklearn.metrics import roc_auc_score, roc_curve

        ctx = self.ctx
        if ctx.model is None:
            raise ValueError("call train_model before evaluate_model")
        train, valid, oot = ctx.result["_splits"]

        def metrics(d: pd.DataFrame) -> dict[str, Any]:
            p = ctx.model.predict_proba(d[ctx.features])[:, 1]
            fpr, tpr, _ = roc_curve(d[ctx.label], p)
            return {
                "auc": _num(roc_auc_score(d[ctx.label], p)),
                "ks": _num(np.max(tpr - fpr)),
                "n": int(len(d)),
                "bad": int(d[ctx.label].sum()),
                "bad_rate": _num(d[ctx.label].mean()),
            }

        imp = sorted(
            zip(ctx.features, ctx.model.feature_importances_, strict=False), key=lambda x: -x[1]
        )
        # Scored rows for Excel sheets; Test = valid period.
        scored = pd.concat(
            [
                d.assign(split=name, score=ctx.model.predict_proba(d[ctx.features])[:, 1])
                for name, d in (("Train", train), ("Test", valid), ("OOT", oot))
            ]
        )
        seg = ctx.segment_col or detect_segment_col(
            ctx.df, exclude=list(ctx.label_cols) + [ctx.month]
        )
        m_va = metrics(valid)
        ctx.result.update(
            {
                "train": metrics(train),
                "valid": m_va,
                "test": m_va,
                "oot": metrics(oot),
                "importance": [(k, int(v)) for k, v in imp],
                "segment_col": seg,
                "breakdowns": compute_breakdowns(scored, ctx.label, ctx.month, seg),
            }
        )
        ctx.results_by_label[ctx.label] = {
            "iv": ctx.iv,
            "psi": ctx.psi,
            "features": ctx.features,
            "selection": ctx.selection,
            "model": ctx.model,
            "result": ctx.result,
        }
        return {
            "label": ctx.label,
            **{k: ctx.result[k] for k in ("train", "valid", "oot", "importance")},
        }

    def _generate_report(self, out_path: str = "examples/output/model_report_v2.md"):
        ctx = self.ctx
        # Snapshot active label, then assemble one section per label.
        # 快照当前活动标签，然后每个标签组装一节。
        if ctx.label:
            ctx.results_by_label[ctx.label] = {
                "iv": ctx.iv,
                "psi": ctx.psi,
                "features": ctx.features,
                "selection": ctx.selection,
                "model": ctx.model,
                "result": ctx.result,
            }
        labels = {}
        for lab in ctx.label_cols:
            r = (ctx.results_by_label.get(lab) or {}).get("result") or {}
            if "oot" in r:
                labels[lab] = r
        if not labels:
            raise ValueError("call evaluate_model before generate_report")
        first = (
            dict(labels[ctx.label_cols[0]])
            if ctx.label_cols[0] in labels
            else dict(next(iter(labels.values())))
        )
        result = {**first, "labels": labels, "label_cols": list(labels), "month_col": ctx.month}
        path = out_path if os.path.isabs(out_path) else os.path.join(ROOT, out_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_report(result, ctx.plan.notes if ctx.plan else [], path)
        excel_path = os.path.splitext(path)[0] + ".xlsx"
        write_excel_report(result, excel_path)
        ctx.report_path = path
        ctx.result = result
        return {
            "report_path": path,
            "excel_path": excel_path,
            "label_cols": list(labels),
            "month_col": ctx.month,
            "oot": {lab: r["oot"] for lab, r in labels.items()},
        }


def summarize_observation(obs: dict[str, Any], limit: int = 600) -> str:
    """Compact JSON for feeding tool results back into an LLM context.

    中文：紧凑 JSON，用于把工具结果喂回 LLM 上下文。
    """
    text = json.dumps(obs, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "...(truncated)"
