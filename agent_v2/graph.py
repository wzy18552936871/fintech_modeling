"""LangGraph orchestration (v2).

Graph shape:
    planner -> human_confirm -> tool_executor -> self_check --retry--> planner
                    |                                  |
                    +--rejected--> reviewer            +--continue--> planner
                                                       +--done/fail-> reviewer -> END

Human confirmation (human-in-the-loop): tools with side effects
(train_model writes a model, generate_report writes a file) can require
approval before execution. Off by default so eval/CI stay deterministic;
enable via params={"require_confirmation": True} or env
AGENT_REQUIRE_CONFIRMATION=1 (params win). With a confirm_callback the
decision is synchronous (CLI/tests); without one the node calls
LangGraph interrupt() and the caller resumes with
graph.resume(thread_id, approved) -- state is checkpointed (MemorySaver).
Every decision is recorded in state["confirmation_log"] for audit.

The planner node is the only place an LLM may decide: with LLM_API_KEY set
it uses function calling to pick the next tool; without a key it follows
the deterministic stage skeleton. Tool execution, self-check and review
are identical either way, so behaviour is auditable and eval-comparable.

中文对照：LangGraph 编排（v2）。
图结构见上方英文段的示意图。
人工确认（human-in-the-loop）：有副作用的工具（train_model 写模型、
generate_report 写文件）可要求执行前审批。默认关闭，使评测/CI 保持确定性；
可通过 params={"require_confirmation": True} 或环境变量
AGENT_REQUIRE_CONFIRMATION=1 开启（params 优先）。有 confirm_callback 时
决策是同步的（CLI/测试）；没有时节点调用 LangGraph 的 interrupt()，
调用方用 graph.resume(thread_id, approved) 恢复——状态由 MemorySaver
做检查点保存。每个决策都记录在 state["confirmation_log"] 中以便审计。
planner 节点是唯一可能由 LLM 决策的地方：配置了 LLM_API_KEY 时用
function calling 选择下一个工具；没有 key 时走确定性阶段骨架。两种情况下
工具执行、自检与评审完全一致，因此行为可审计、评测结果可比。
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

from .llm import LLMClient, get_client
from .multi_agent import analyst_summary, modeler_summary, review
from .prompts import PLANNER_PROMPT
from .tools_fc import ToolRegistry, summarize_observation

log = logging.getLogger(__name__)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STAGE_ORDER = [
    "run_eda",
    "compute_iv_psi",
    "select_features",
    "train_model",
    "evaluate_model",
    "generate_report",
]
MAX_STEPS = 12
MAX_RETRIES = 2
# Tools that change the outside world (train/write files): these are the
# ones gated by human confirmation. Read-only analysis runs freely.
# 会改变外部世界的工具（训练/写文件）：正是被人工确认把关的那些。
# 只读分析可自由运行。
SIDE_EFFECT_TOOLS = {"train_model", "generate_report"}


class AgentState(TypedDict, total=False):
    goal: str
    data_path: str
    label: str
    month: str
    label_cols: list[str]  # explicitly specified, may hold several labels
    # 明确指定，可含多个标签
    month_col: str  # explicitly specified OOT month column
    # 明确指定的 OOT 月份列
    params: dict[str, Any]  # e.g. {"iv_min": 0.02, "oot_months": 3}
    # 例如上一行注释中的参数字典
    next_tool: str | None
    next_args: dict[str, Any]
    tool_calls: list[dict[str, Any]]  # audit trail: name/args/ok
    # 审计轨迹：名称/参数/是否成功
    observations: dict[str, Any]
    retries: int
    decision: str  # continue | retry | done | fail
    # 继续 | 重试 | 完成 | 失败
    review_issues: list[dict[str, Any]]
    summaries: dict[str, str]
    error: str | None
    confirmation_log: list[dict[str, Any]]  # audit: tool/approved/via
    # 审计：工具/是否批准/经由何种方式
    pending_confirmation: dict[str, Any] | None
    confirmation_decision: str  # approved | rejected | not_required
    # 已批准 | 已拒绝 | 无需确认


class RiskAgentGraph:
    def __init__(
        self,
        llm: LLMClient | None = None,
        registry: ToolRegistry | None = None,
        confirm_callback: Callable[[str, dict], bool] | None = None,
        require_confirmation: bool | None = None,
        confirm_tools: set | None = None,
    ):
        self.llm = llm or get_client()
        self.registry = registry or ToolRegistry()
        # None -> per-run params / env decide; explicit bool forces it.
        # None 表示由本次 params / 环境变量决定；显式布尔值则强制生效。
        self.require_confirmation = require_confirmation
        self.confirm_callback = confirm_callback
        self.confirm_tools = confirm_tools or set(SIDE_EFFECT_TOOLS)
        self.graph = self._build()

    def _confirmation_required(self, state: AgentState) -> bool:
        if self.require_confirmation is not None:
            return self.require_confirmation
        params = state.get("params", {})
        if "require_confirmation" in params:
            return bool(params["require_confirmation"])
        return os.environ.get("AGENT_REQUIRE_CONFIRMATION", "0") == "1"

    # ---------------- nodes ----------------
    # ---------------- 节点 ----------------
    def _planner(self, state: AgentState) -> AgentState:
        done = [c["name"] for c in state.get("tool_calls", []) if c["ok"]]
        params = state.get("params", {})
        if self.llm.available and state.get("decision") != "retry":
            picked = self._llm_pick(state, done)
            if picked:
                return picked
        # deterministic skeleton (also the retry path)
        # 确定性骨架（同时也是重试路径）
        if state.get("decision") == "retry":
            # Adaptive selection normally exhausts relaxation itself; a
            # graph retry only happens when it did not (e.g. LLM called
            # select_features with strict args) -- relax iv and re-run
            # with the full target params, bounded by MAX_RETRIES.
            # 自适应筛选通常会自己用尽放宽空间；只有它没用尽时才需要
            # 图层重试（例如 LLM 用严格参数调用了 select_features）——
            # 此时放宽 iv 并带完整目标参数重跑，受 MAX_RETRIES 限制。
            iv_min = max(params.get("iv_min", 0.02) / 2, 0.005)
            params = {**params, "iv_min": iv_min}
            log.info("retry: relax iv_min -> %s", iv_min)
            return {
                "params": params,
                "next_tool": "select_features",
                "next_args": self._default_args(
                    "select_features", {**state, "params": params}, self.registry.ctx.label
                ),
            }
        # Deterministic skeleton: run_eda once, then one full
        # compute/select/train/evaluate group per label, report last.
        # 确定性骨架：run_eda 跑一次，然后每个标签各跑一整组
        # 计算/筛选/训练/评估，最后生成报告。
        labels = state.get("label_cols") or [state.get("label")]
        sequence: list[tuple[str, str | None]] = [("run_eda", None)]
        for lab in labels:
            sequence += [
                ("compute_iv_psi", lab),
                ("select_features", lab),
                ("train_model", lab),
                ("evaluate_model", lab),
            ]
        sequence.append(("generate_report", None))
        done_pairs = [
            (c["name"], c.get("args", {}).get("label"))
            for c in state.get("tool_calls", [])
            if c["ok"]
        ]

        # run_eda/generate_report carry no label arg; per-label tools do
        # (legacy single-label calls without label count for that label).
        # run_eda/generate_report 不带 label 参数；逐标签工具带
        # （旧版不带 label 的单标签调用计入该标签）。
        def _done(tool: str, lab: str | None) -> bool:
            if lab is None:
                return any(n == tool for n, _ in done_pairs)
            return any(n == tool and (a == lab or a is None) for n, a in done_pairs)

        for tool, lab in sequence:
            if not _done(tool, lab):
                return {"next_tool": tool, "next_args": self._default_args(tool, state, lab)}
        return {"next_tool": None, "next_args": {}}

    def _default_args(
        self, tool: str, state: AgentState, label: str | None = None
    ) -> dict[str, Any]:
        p = state.get("params", {})
        lab = label or state.get("label")
        if tool == "run_eda":
            return {
                "data_path": state["data_path"],
                "label_cols": state.get("label_cols") or [lab],
                "month_col": state.get("month_col") or state.get("month"),
            }
        if tool == "compute_iv_psi":
            return {"label": lab}
        if tool == "select_features":
            return {
                "iv_min": p.get("iv_min", 0.02),
                "psi_max": p.get("psi_max", 0.25),
                "missing_max": p.get("missing_max", 0.6),
                "corr_max": p.get("corr_max", 0.9),
                "target_count": p.get("target_count", 250),
                "tolerance": p.get("tolerance", 0.10),
                "label": lab,
            }
        if tool == "train_model":
            return {"oot_months": p.get("oot_months", 3), "label": lab}
        if tool == "evaluate_model":
            return {"label": lab}
        if tool == "generate_report":
            return {"out_path": p.get("report_path", "examples/output/model_report_v2.md")}
        return {}

    def _llm_pick(self, state: AgentState, done: list[str]) -> AgentState | None:
        try:
            obs = {k: summarize_observation(v) for k, v in state.get("observations", {}).items()}
            resp = self.llm.chat_with_tools(
                [
                    {"role": "system", "content": PLANNER_PROMPT},
                    {
                        "role": "user",
                        "content": f"目标：{state.get('goal', '建模')}\n数据：{state['data_path']} "
                        f"label_cols={state.get('label_cols')} "
                        f"month_col={state.get('month_col')}\n"
                        f"已完成：{done}\n观察：{json.dumps(obs, ensure_ascii=False)}",
                    },
                ],
                self.registry.openai_tools(),
            )
            if resp["tool_calls"]:
                call = resp["tool_calls"][0]
                if call["name"] in self.registry.names():
                    return {"next_tool": call["name"], "next_args": call["arguments"]}
        except Exception as exc:
            log.warning("LLM planner failed (%s); rule fallback", exc)
        return None

    def _human_confirm(self, state: AgentState) -> AgentState:
        """Gate side-effect tools behind human approval (when enabled).

        中文：启用时，有副作用的工具须经人工批准才能执行。
        """
        tool, args = state.get("next_tool"), state.get("next_args", {})
        log_entries = list(state.get("confirmation_log", []))
        if not tool or tool not in self.confirm_tools or not self._confirmation_required(state):
            return {"confirmation_decision": "not_required", "pending_confirmation": None}
        pending = {"tool": tool, "args": args, "reason": "side-effect tool requires human approval"}
        if self.confirm_callback is not None:
            approved = bool(self.confirm_callback(tool, args))
            via = "callback"
        else:
            # Pauses the graph; resume(thread_id, approved) continues here
            # with the human's decision as interrupt()'s return value.
            # 在此暂停图执行；resume(thread_id, approved) 从这里继续，
            # 人工决策作为 interrupt() 的返回值传入。
            decision = interrupt(pending)
            approved = (
                bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
            )
            via = "interrupt"
        log_entries.append({"tool": tool, "args": args, "approved": approved, "via": via})
        if approved:
            return {
                "confirmation_decision": "approved",
                "pending_confirmation": None,
                "confirmation_log": log_entries,
            }
        return {
            "confirmation_decision": "rejected",
            "pending_confirmation": pending,
            "confirmation_log": log_entries,
            "decision": "fail",
            "error": f"human rejected side-effect tool {tool}",
        }

    def _route_after_confirm(self, state: AgentState) -> str:
        return "reviewer" if state.get("confirmation_decision") == "rejected" else "tool_executor"

    def _tool_executor(self, state: AgentState) -> AgentState:
        tool, args = state.get("next_tool"), state.get("next_args", {})
        if not tool:
            return {"decision": "done"}
        obs = self.registry.call(tool, args)
        calls = state.get("tool_calls", []) + [
            {"name": tool, "args": args, "ok": bool(obs.get("ok"))}
        ]
        obs_key = f"{tool}:{args.get('label')}" if args.get("label") else tool
        observations = {**state.get("observations", {}), obs_key: obs, tool: obs}
        return {
            "tool_calls": calls,
            "observations": observations,
            "error": None if obs.get("ok") else obs.get("error"),
        }

    def _self_check(self, state: AgentState) -> AgentState:
        calls = state.get("tool_calls", [])
        max_steps = max(MAX_STEPS, 2 + 4 * len(state.get("label_cols") or [1]) + MAX_RETRIES)
        if len(calls) >= max_steps:
            return {"decision": "fail", "error": f"max steps {max_steps} exceeded"}
        last = calls[-1] if calls else {}
        obs = state.get("observations", {}).get(last.get("name"), {})
        if not last.get("ok"):
            return {"decision": "fail", "error": obs.get("error", "tool failed")}
        if last["name"] == "select_features":
            n = obs.get("n_selected", 0)
            below_target = n < obs.get("target_min", 225)
            # Retry only when adaptive relaxation was not exhausted and
            # the pool is not degraded (small data): otherwise the tool
            # already did everything deterministic code can, and a graph
            # retry would just repeat it (double-retry guard).
            # 仅当自适应放宽未用尽且候选池未降级（小数据）时才重试：
            # 否则工具已做完确定性代码能做的一切，图层重试只是重复
            # 一遍（防双重重试）。
            can_retry = (
                below_target and not obs.get("degraded") and not obs.get("relaxation_exhausted")
            )
            if can_retry and state.get("retries", 0) < MAX_RETRIES:
                return {"decision": "retry", "retries": state.get("retries", 0) + 1}
            if n == 0:
                if state.get("retries", 0) < MAX_RETRIES:
                    return {"decision": "retry", "retries": state.get("retries", 0) + 1}
                return {"decision": "fail", "error": "no features after retries"}
            if below_target:
                log.warning(
                    "selected %d below target_min %s (%s); continuing",
                    n,
                    obs.get("target_min"),
                    obs.get("selection_note"),
                )
        if last["name"] == "generate_report":
            return {"decision": "done"}
        return {"decision": "continue"}

    def _reviewer(self, state: AgentState) -> AgentState:
        ctx = self.registry.ctx
        return {
            "review_issues": review(ctx),
            "summaries": {"analyst": analyst_summary(ctx), "modeler": modeler_summary(ctx)},
        }

    # ---------------- wiring ----------------
    # ---------------- 连线（图结构组装） ----------------
    def _route_after_check(self, state: AgentState) -> str:
        return {
            "continue": "planner",
            "retry": "planner",
            "done": "reviewer",
            "fail": "reviewer",
        }.get(state.get("decision", "fail"), "reviewer")

    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("planner", self._planner)
        g.add_node("human_confirm", self._human_confirm)
        g.add_node("tool_executor", self._tool_executor)
        g.add_node("self_check", self._self_check)
        g.add_node("reviewer", self._reviewer)
        g.set_entry_point("planner")
        g.add_edge("planner", "human_confirm")
        g.add_conditional_edges(
            "human_confirm",
            self._route_after_confirm,
            {"tool_executor": "tool_executor", "reviewer": "reviewer"},
        )
        g.add_edge("tool_executor", "self_check")
        g.add_conditional_edges(
            "self_check", self._route_after_check, {"planner": "planner", "reviewer": "reviewer"}
        )
        g.add_edge("reviewer", END)
        # checkpointer enables interrupt()/resume for human confirmation
        # 检查点保存器使人工确认的 interrupt()/resume 成为可能
        return g.compile(checkpointer=MemorySaver())

    def run(
        self,
        data_path: str,
        label: str | None = None,
        month: str | None = None,
        goal: str = "端到端风控建模",
        params: dict | None = None,
        thread_id: str = "default",
        label_cols: list | None = None,
        month_col: str | None = None,
    ) -> AgentState:
        """Run the graph. If confirmation is on and no callback is set,
        the returned state contains "__interrupt__" with the pending
        approval request; call resume(thread_id, approved) to continue.

        中文对照：运行图。若开启了确认且未设置回调，返回状态中包含
        "__interrupt__" 及待审批请求；调用 resume(thread_id, approved)
        继续执行。
        """
        labels = [label_cols] if isinstance(label_cols, str) else list(label_cols or [])
        if len(labels) == 1 and "," in labels[0]:
            labels = [x.strip() for x in labels[0].split(",") if x.strip()]
        if label and label not in labels:
            labels.append(label)
        month_resolved = month_col or month
        if not labels or not month_resolved:
            raise ValueError(
                "label_cols/month_col 必须明确指定，不做猜测："
                "run(data, label_cols=['target'], month_col='app_date')；"
                f"当前 label_cols={labels or None} month_col={month_resolved}"
            )
        state: AgentState = {
            "goal": goal,
            "data_path": data_path,
            "label": labels[0],
            "month": month_resolved,
            "label_cols": labels,
            "month_col": month_resolved,
            "params": params or {},
            "tool_calls": [],
            "observations": {},
            "retries": 0,
            "decision": "continue",
            "confirmation_log": [],
        }
        return self.graph.invoke(
            state, config={"recursion_limit": 50, "configurable": {"thread_id": thread_id}}
        )

    def resume(self, approved: bool, thread_id: str = "default") -> AgentState:
        """Resume a graph paused at human_confirm with the decision.

        中文：带着决策恢复在 human_confirm 处暂停的图。
        """
        return self.graph.invoke(
            Command(resume={"approved": approved}),
            config={"recursion_limit": 50, "configurable": {"thread_id": thread_id}},
        )

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()

    def export_mermaid(self, path: str = "docs/graph.mmd") -> str:
        full = path if os.path.isabs(path) else os.path.join(ROOT, path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8") as f:
            f.write(self.mermaid())
        return full
