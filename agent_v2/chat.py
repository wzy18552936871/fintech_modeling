"""Multi-turn chat CLI (v2).

Session memory keeps the last dataset / model context so follow-ups work:
  > 用 data/synthetic_credit.csv 建模 label_cols=target month_col=app_date
    (label_cols 可多列逗号分隔，如 label_cols=p3m2,p4m2；必须明确指定，不猜测)
  > 特征重要性前五是啥
  > OOT 指标怎么样
  > iv_min 放宽到 0.01 重跑
  > PSI 阈值一般设多少        (answered by RAG over risk rules + docs)

Intent routing is deterministic (keywords/regex) so it self-tests offline;
with LLM_API_KEY set, free-form questions fall through to the LLM with
CHAT_PROMPT + session context.

中文对照：多轮对话 CLI（v2）。
会话记忆保存最近的数据集 / 模型上下文，因此可以追问（示例见上方英文段，
其中含中文示例问法）。
意图路由是确定性的（关键词/正则），可离线自测；配置了 LLM_API_KEY 时，
自由形式的问题会带上 CHAT_PROMPT 与会话上下文交给 LLM 处理。
"""

from __future__ import annotations

import argparse
import logging
import re
from typing import Any

from .graph import RiskAgentGraph
from .llm import get_client
from .prompts import CHAT_PROMPT
from .rag import KnowledgeBase

log = logging.getLogger(__name__)
RAG_HINTS = (
    "psi",
    "iv",
    "阈值",
    "规则",
    "红线",
    "穿越",
    "泄露",
    "单调",
    "熔断",
    "为什么",
    "是什么",
    "怎么设",
    "规范",
)


class ChatSession:
    def __init__(
        self,
        data_path: str | None = None,
        label: str | None = None,
        month: str | None = None,
        label_cols: list | None = None,
        month_col: str | None = None,
    ):
        self.llm = get_client()
        self.agent = RiskAgentGraph(llm=self.llm)
        self.kb: KnowledgeBase | None = None
        self.history: list[dict[str, str]] = []
        self.data_path = data_path
        labels = [label_cols] if isinstance(label_cols, str) else list(label_cols or [])
        if len(labels) == 1 and "," in labels[0]:
            labels = [x.strip() for x in labels[0].split(",") if x.strip()]
        if label and label not in labels:
            labels.append(label)
        self.label_cols = labels
        self.label = labels[0] if labels else None
        self.month = month_col or month
        self.params: dict[str, Any] = {}
        self.last_state: dict[str, Any] | None = None

    # ---------- helpers ----------
    # ---------- 辅助函数 ----------
    def _ctx(self):
        return self.agent.registry.ctx

    def _knowledge(self) -> KnowledgeBase:
        if self.kb is None:
            self.kb = KnowledgeBase()
        return self.kb

    def _run_modeling(self) -> str:
        if not self.data_path:
            return "请先给数据路径，例如：用 data/synthetic_credit.csv 建模"
        if not self.label_cols or not self.month:
            hint = ""
            try:
                import os as _os

                import pandas as _pd

                from agent.planner import label_candidates, month_candidates

                _p = (
                    self.data_path
                    if _os.path.isabs(self.data_path)
                    else _os.path.join(
                        _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))),
                        self.data_path,
                    )
                )
                _df = _pd.read_csv(_p, nrows=2000)
                hint = (
                    f"候选 label 列: {label_candidates(_df)}；"
                    f"候选 month 列: {month_candidates(_df)}。"
                )
            except Exception:
                pass
            return (
                "label_cols/month_col 必须明确指定，不做猜测。"
                "例如：建模 label_cols=target month_col=app_date。" + hint
            )
        state = self.agent.run(
            self.data_path,
            label_cols=self.label_cols,
            month_col=self.month,
            params=dict(self.params),
        )
        self.last_state = state
        ctx = self._ctx()
        if state.get("decision") == "fail":
            return f"建模失败：{state.get('error')}"
        issues = state.get("review_issues", [])
        warn = [i["message"] for i in issues if i["severity"] != "info"]
        labels = ctx.result.get("labels") or {}
        if labels:
            per = "\n".join(
                f"label {lab}：入模 {len(r.get('features', []))} 特征，"
                f"OOT AUC={r['oot']['auc']:.3f} KS={r['oot']['ks']:.3f}"
                for lab, r in labels.items()
            )
            return (
                f"建模完成（label_cols={self.label_cols}，"
                f"month_col={self.month}）。\n{per}\n"
                f"报告：{ctx.report_path}\n"
                f"评审意见：{'；'.join(warn) if warn else '无警告'}"
            )
        oot = ctx.result.get("oot", {})
        return (
            f"建模完成。入模特征 {len(ctx.features)} 个：{ctx.features}\n"
            f"OOT AUC={oot.get('auc', 0):.3f} KS={oot.get('ks', 0):.3f}\n"
            f"报告：{ctx.report_path}\n"
            f"评审意见：{'；'.join(warn) if warn else '无警告'}"
        )

    # ---------- main entry ----------
    # ---------- 主入口 ----------
    def handle(self, text: str) -> str:
        text = text.strip()
        self.history.append({"role": "user", "content": text})
        reply = self._dispatch(text)
        self.history.append({"role": "assistant", "content": reply})
        return reply

    def _dispatch(self, text: str) -> str:
        low = text.lower()
        # parameter update + rerun: iv_min=0.01 / 放宽到0.01 / oot_months=2
        # 改参数并重跑（中英说法均可，示例见上一行）
        m = re.search(
            r"(iv_min|psi_max|oot_months|target_count|tolerance)\s*[=＝到]?\s*([0-9.]+)", low
        )
        if m and ("重跑" in text or "放宽" in text or "=" in text or "＝" in text):
            key = m.group(1)
            self.params[key] = (
                int(float(m.group(2)))
                if key in ("oot_months", "target_count")
                else float(m.group(2))
            )
            return f"已更新 {key}={self.params[key]}，重新建模。\n" + self._run_modeling()
        # start modeling (optionally with inline data/label/month)
        # 开始建模（可选地在同一句里给出 data/label/month）
        if any(k in text for k in ("建模", "训练", "跑模型")):
            dm = re.search(r"([\w./\\-]+\.(?:csv|parquet))", text)
            if dm:
                self.data_path = dm.group(1)
            lm = re.search(r"label_cols\s*=\s*([\w,]+)", text)
            if lm:
                self.label_cols = [x for x in lm.group(1).split(",") if x]
                self.label = self.label_cols[0]
            mm = re.search(r"month_col\s*=\s*([\w]+)", text)
            if mm:
                self.month = mm.group(1)
            for key in ("label", "month"):
                km = re.search(rf"(?<!_)\b{key}\s*=\s*([\w]+)", text)
                if km:
                    setattr(self, key, km.group(1))
                    if key == "label" and km.group(1) not in self.label_cols:
                        self.label_cols = [km.group(1)]
            return self._run_modeling()
        ctx = self._ctx()
        if "重要性" in text or "前五" in text or "top" in low:
            imp = ctx.result.get("importance")
            if not imp:
                return "还没有模型，先建模。"
            return "特征重要性：" + "，".join(f"{k}({v})" for k, v in imp[:5])
        if any(k in low for k in ("oot", "auc", "ks", "指标", "效果")) and ctx.result.get("oot"):
            r = ctx.result
            return (
                f"Train AUC={r['train']['auc']:.3f}/KS={r['train']['ks']:.3f}；"
                f"Valid AUC={r['valid']['auc']:.3f}/KS={r['valid']['ks']:.3f}；"
                f"OOT AUC={r['oot']['auc']:.3f}/KS={r['oot']['ks']:.3f}"
            )
        if "特征" in text and ctx.features:
            return f"入模特征 {len(ctx.features)} 个：{ctx.features}"
        if any(h in low for h in RAG_HINTS):
            return self._knowledge().answer(text, llm=self.llm)["answer"]
        if self.llm.available:
            context = ""
            if ctx.result.get("oot"):
                context = (
                    f"\n[会话上下文] 数据={self.data_path} 特征={ctx.features} "
                    f"OOT={ctx.result['oot']}"
                )
            return self.llm.chat(
                [{"role": "system", "content": CHAT_PROMPT + context}] + self.history[-6:]
            )
        return (
            "我可以：建模（给数据路径）、查特征重要性/OOT 指标、"
            "改参数重跑（iv_min=0.01 重跑）、查风控规则（PSI 阈值怎么设）。"
        )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fintech-risk-agent-chat")
    ap.add_argument("--data", default=None)
    ap.add_argument(
        "--label-cols",
        default=None,
        help="comma-separated label columns (explicit, required to model)",
    )
    ap.add_argument(
        "--month-col", default=None, help="month column for OOT split (explicit, required to model)"
    )
    ap.add_argument("--label", default=None)
    ap.add_argument("--month", default=None)
    ap.add_argument(
        "--script", default="", help="semicolon-separated scripted turns (for self-test/CI)"
    )
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    session = ChatSession(a.data, a.label, a.month, label_cols=a.label_cols, month_col=a.month_col)
    if a.script:
        for turn in [t for t in a.script.split(";") if t.strip()]:
            print(f"> {turn.strip()}")
            print(session.handle(turn))
        return 0
    print("风控建模 Agent（输入 exit 退出）")
    while True:
        try:
            text = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("exit", "quit", "退出"):
            break
        if text:
            print(session.handle(text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
