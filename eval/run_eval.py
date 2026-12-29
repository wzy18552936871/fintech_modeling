"""Agent effect evaluation runner.

Metrics (JD: 效果评测 / 执行准确率):
- execution_accuracy: fraction of cases whose end state matches expectation
  (modeling success + metric thresholds, expected failure, RAG hit, chat).
- tool_call_accuracy: per modeling case, LCS-based match between actual and
  expected tool sequences, averaged. LCS (not exact match) so an extra
  legitimate retry does not zero the score, but wrong order still penalises.

Runs with the rule fallback by default (offline, reproducible). Set
LLM_API_KEY / LLM_BASE_URL / LLM_MODEL to evaluate a real LLM planner
through the exact same cases; the report records which mode ran.

中文对照：智能体效果评测运行器。
指标（对应 JD 的效果评测 / 执行准确率）：
- execution_accuracy：最终状态与预期一致的用例占比
  （建模成功 + 指标阈值、预期失败、RAG 命中、对话）。
- tool_call_accuracy：对每个建模用例，用 LCS 度量实际与预期工具序列的
  匹配程度再取平均。用 LCS（而非完全一致）使一次额外但合理的重试不至于
  把分数清零，但顺序错误仍会扣分。
默认用规则兜底运行（离线、可复现）。设置 LLM_API_KEY / LLM_BASE_URL /
LLM_MODEL 后，可用完全相同的用例评测真实 LLM 规划器；报告会记录实际
运行的模式。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# Imports below follow sys.path setup; noqa: E402 suppresses the lint warning.
# 下方导入在 sys.path 设置之后；noqa: E402 表示忽略该 lint 警告。
from agent_v2 import llm as llm_mod  # noqa: E402
from agent_v2.chat import ChatSession  # noqa: E402
from agent_v2.graph import RiskAgentGraph  # noqa: E402
from agent_v2.llm import get_client  # noqa: E402
from agent_v2.rag import KnowledgeBase  # noqa: E402
from data.make_synthetic import make  # noqa: E402


def lcs_len(a: list[str], b: list[str]) -> int:
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def tool_score(actual: list[str], expected: list[str]) -> float:
    if not expected:
        return 1.0
    return lcs_len(actual, expected) / max(len(actual), len(expected))


def run_case(case: dict, kb: KnowledgeBase) -> dict:
    t0 = time.time()
    snap = llm_mod.stats_snapshot()
    log_mark = llm_mod.call_log_mark()
    out: dict = {"id": case["id"], "type": case["type"], "goal": case["goal"]}
    try:
        if case["type"] == "modeling":
            df = make(case["data"]["n"], seed=case["data"]["seed"])
            # No dir= argument: let tempfile pick the OS temp dir.
            # (Hard-coding "/tmp" breaks on Windows, where it resolves to
            # a non-existent temp path on Windows and every case FileNotFounds.)
            # 不传 dir= 参数：让 tempfile 选择操作系统的临时目录。
            # （写死该路径在 Windows 上会失效：它会解析到不存在的临时
            # 路径，导致每个用例都报 FileNotFound。）
            with tempfile.NamedTemporaryFile(
                "w", suffix=".csv", delete=False, newline="", encoding="utf-8"
            ) as f:
                df.to_csv(f, index=False)
                path = f.name
            try:
                agent = RiskAgentGraph()
                state = agent.run(
                    path,
                    case["label"],
                    case["month"],
                    goal=case["goal"],
                    params=dict(case.get("params", {})),
                )
            finally:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            actual = [c["name"] for c in state.get("tool_calls", [])]
            out["actual_tools"] = actual
            out["tool_score"] = round(tool_score(actual, case["expected_tools"]), 4)
            if case.get("expect_fail"):
                out["passed"] = state.get("decision") == "fail"
                out["detail"] = f"decision={state.get('decision')} error={state.get('error')}"
            else:
                oot = state["observations"]["evaluate_model"]["oot"]
                out["oot_auc"], out["oot_ks"] = round(oot["auc"], 4), round(oot["ks"], 4)
                out["passed"] = (
                    state.get("decision") == "done"
                    and oot["auc"] >= case["min_oot_auc"]
                    and oot["ks"] >= case["min_oot_ks"]
                    and out["tool_score"] >= 0.99
                )
                out["detail"] = f"retries={state.get('retries', 0)}"
        elif case["type"] == "rag":
            res = kb.answer(case["goal"])
            # Normalise path separators: on Windows sources come back as
            # "references\risk_rules.md" while cases.json expects
            # "references/risk_rules.md" -- that mismatch alone made every
            # RAG case FAIL on Windows despite a correct top hit.
            # 统一路径分隔符：在 Windows 上来源路径用反斜杠返回，而
            # cases.json 期望正斜杠——仅这一处不一致就曾让每个 RAG
            # 用例在 Windows 上 FAIL，尽管第一名命中是正确的。
            norm = lambda s: s.replace("\\", "/")  # noqa: E731
            # 上一行 noqa: E731 表示忽略 lambda 赋值警告
            sources = [norm(h["source"]) for h in res["hits"]]
            source_hit = norm(case["expected_source"]) in sources
            # Keyword may live in any retrieved chunk, not only in the
            # extractive answer (which quotes just the best chunk).
            # 关键词可能出现在任一检索块中，不只在抽取式回答里
            # （抽取式回答只引用最优块）。
            haystack = (
                res["answer"] + "\n" + "\n".join(f"{h['title']}\n{h['text']}" for h in res["hits"])
            )
            keyword_hit = case["expected_keyword"] in haystack
            out["passed"] = source_hit or keyword_hit
            out["detail"] = (
                f"top={sources[0] if sources else None} "
                f"source_hit={source_hit} keyword_hit={keyword_hit} "
                f"backend={res['backend']}"
            )
        elif case["type"] == "chat":
            session = ChatSession()
            replies = [session.handle(t) for t in case["turns"]]
            joined = "\n".join(replies)
            out["passed"] = all(s in joined for s in case["expected_substrings"])
            out["detail"] = f"turns={len(replies)}"
        else:
            out["passed"] = False
            out["detail"] = f"unknown type {case['type']}"
    except Exception as exc:
        out["passed"] = False
        out["detail"] = f"{type(exc).__name__}: {exc}"
    out["elapsed_sec"] = round(time.time() - t0, 2)
    delta = llm_mod.stats_delta(snap)
    out["prompt_tokens"] = delta["prompt_tokens"]
    out["completion_tokens"] = delta["completion_tokens"]
    out["total_tokens"] = delta["total_tokens"]
    out["usage_missing"] = delta["usage_missing"]
    out["call_log"] = llm_mod.call_log_since(log_mark)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="run_eval")
    ap.add_argument("--cases", default=os.path.join(ROOT, "eval", "cases.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "eval", "eval_report.md"))
    a = ap.parse_args(argv)
    with open(a.cases, encoding="utf-8") as f:
        cases = json.load(f)["cases"]
    llm = get_client()
    llm_mod.reset_stats()
    kb = KnowledgeBase()
    results = [run_case(c, kb) for c in cases]
    # Report the mode that ACTUALLY ran: if every LLM call failed, the
    # scores are rule-fallback scores and must not be labelled LLM results.
    # 报告实际运行的模式：若每次 LLM 调用都失败，分数就是规则兜底的
    # 分数，绝不能标成 LLM 结果。
    s = llm_mod.STATS
    if not llm.available:
        mode = "rule fallback (LLM_API_KEY unset)"
    elif s["successes"] == 0:
        mode = (
            f"rule fallback 实际运行（LLM {llm.config.model} 共 {s['calls']} 次调用"
            f"全部失败/超时，planner failed {s['failures']} 次；"
            f"以下成绩不是 LLM 成绩）"
        )
    elif s["failures"]:
        mode = (
            f"LLM planner ({llm.config.model} @ {llm.config.base_url})，"
            f"其中 {s['failures']}/{s['calls']} 次调用失败后回退规则"
            f"（重试 {s['retries']} 次）"
        )
    else:
        mode = (
            f"LLM planner ({llm.config.model} @ {llm.config.base_url})，"
            f"{s['calls']} 次调用全部成功（重试 {s['retries']} 次）"
        )
    passed = sum(r["passed"] for r in results)
    tool_scores = [r["tool_score"] for r in results if "tool_score" in r]
    exec_acc = passed / len(results)
    tool_acc = sum(tool_scores) / len(tool_scores) if tool_scores else 0.0
    # Token usage (from response.usage; 0 in rule mode / no usage field)
    # Token 用量（来自 response.usage；规则模式 / 无 usage 字段时为 0）
    tot_prompt = sum(r.get("prompt_tokens", 0) for r in results)
    tot_completion = sum(r.get("completion_tokens", 0) for r in results)
    tot_tokens = sum(r.get("total_tokens", 0) for r in results)
    usage_missing = sum(r.get("usage_missing", 0) for r in results)
    modeling = [r for r in results if r["type"] == "modeling"]
    avg_case = tot_tokens / len(results) if results else 0
    avg_modeling = (
        (sum(r.get("total_tokens", 0) for r in modeling) / len(modeling)) if modeling else 0
    )
    token_line = (
        f"- Token 用量：总 {tot_tokens:,}（输入 {tot_prompt:,} / "
        f"输出 {tot_completion:,}），单用例平均 {avg_case:,.0f}，"
        f"建模用例平均 {avg_modeling:,.0f}"
        + (f"；{usage_missing} 次调用响应无 usage 字段，按 0 计" if usage_missing else "")
        + ("（规则模式无 LLM 调用，token 为 0）" if not llm.available else "")
    )

    lines = [
        "# Agent 效果评测报告",
        "",
        f"- 模式：{mode}",
        f"- 用例：{len(results)} 条，通过 {passed} 条",
        f"- **执行准确率：{exec_acc:.1%}**（{passed}/{len(results)}）",
        f"- **工具调用正确率：{tool_acc:.1%}**（建模类 {len(tool_scores)} 条，LCS 序列匹配）",
        token_line,
        f"- RAG 后端：{kb.backend}，知识块 {len(kb.chunks)} 个",
        "",
        "| 用例 | 类型 | 结果 | 工具分 | OOT AUC | OOT KS | 耗时s | Token(入/出/总) | 说明 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['id']} | {r['type']} | {'PASS' if r['passed'] else 'FAIL'} | "
            f"{r.get('tool_score', '-')} | {r.get('oot_auc', '-')} | "
            f"{r.get('oot_ks', '-')} | {r['elapsed_sec']} | "
            f"{r.get('prompt_tokens', 0):,}/{r.get('completion_tokens', 0):,}/"
            f"{r.get('total_tokens', 0):,} | {r.get('detail', '')} |"
        )
    # Per-step token detail: one row per LLM call, grouped by case.
    # Case subtotals sum to the header token line by construction
    # (both derive from the same response.usage records).
    # 逐步 token 明细：每次 LLM 调用一行，按用例分组。
    # 用例小计之和按构造必然等于表头 token 行
    # （两者源自同一批 response.usage 记录）。
    lines += ["", "## 每步 Token 明细", ""]
    detail_total = 0
    any_calls = False
    for r in results:
        entries = r.get("call_log", [])
        if not entries:
            continue
        any_calls = True
        subtotal = sum(e["total_tokens"] for e in entries)
        detail_total += subtotal
        lines += [
            f"### {r['id']}（{len(entries)} 次调用，小计 {subtotal:,} token）",
            "",
            "| 轮次 | 工具 | 入 | 出 | 总 | 耗时s | 状态 |",
            "|---|---|---|---|---|---|---|",
        ]
        for i, e in enumerate(entries, 1):
            tools = ", ".join(e["tool_names"]) if e["tool_names"] else "（无工具调用）"
            status = e["status"] if e["status"] == "ok" else f"error:{e.get('error')}"
            if e.get("usage_missing") and e["status"] == "ok":
                status += "（无 usage，按 0 计）"
            lines.append(
                f"| {i} | {tools} | {e['prompt_tokens']:,} | "
                f"{e['completion_tokens']:,} | {e['total_tokens']:,} | "
                f"{e['elapsed_sec']} | {status} |"
            )
        lines.append("")
    if any_calls:
        lines.append(
            f"明细总计 {detail_total:,} token，与头部汇总 "
            f"{tot_tokens:,} 一致：{detail_total == tot_tokens}。"
        )
    else:
        lines.append("无 LLM 调用记录（规则模式），每步 token 为 0。")
    lines += [
        "",
        "复现：`python eval/run_eval.py`；设置 LLM_API_KEY 后同一评测集"
        "自动切换为真 LLM Planner 评测。",
        "",
    ]
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
