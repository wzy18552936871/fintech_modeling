# 效果评测 / Evaluation

## 方法 / Method

评测集 eval/cases.json 共 20 条，覆盖四类能力：

The evaluation set eval/cases.json has 20 cases covering four kinds of capability:

| 类型 / Type | 条数 / Count | 测什么 / What It Tests |
|---|---|---|
| modeling | 12 | 不同 seed/规模/IV 阈值/OOT 月数下端到端建模终态与指标 / End-to-end modeling final state and metrics under different seeds/scales/IV thresholds/OOT month counts |
| retry/fail | 2 | IV 阈值过高自检放宽重试；标签不存在时明确失败不编造 / Self-check relaxation and retry when the IV threshold is too high; explicit failure without fabrication when the label does not exist |
| rag | 4 | 风控规则问答的来源命中与关键词正确 / Source hits and keyword correctness for risk-rule question answering |
| chat | 2 | 多轮追问、改参数重跑、规则问答的上下文保持 / Context retention across multi-turn follow-ups, parameter-change reruns, and rule questions |

指标：

Metrics:

- **执行准确率** = 终态符合期望的用例占比（建模成功且 OOT AUC≥0.65、KS≥0.22，
  或期望失败时确实失败）。
  **Execution accuracy** = the share of cases whose final state matches expectations (modeling succeeds with OOT AUC≥0.65 and KS≥0.22, or an expected failure actually fails).
- **工具调用正确率** = 建模类用例实际工具序列与期望序列的 LCS 匹配率均值。
  用 LCS 而非精确匹配：容忍合法重试（多一次 select_features），惩罚乱序/缺步。
  **Tool-call accuracy** = the mean LCS match rate between the actual and expected tool sequences for modeling cases. LCS is used instead of exact matching: it tolerates legitimate retries (one extra select_features) and penalizes out-of-order or missing steps.

## 规则模式结果（离线可复现） / Rule-Mode Results (Reproducible Offline)

- 执行准确率 **100%（20/20）**，工具调用正确率 **100%（14 条建模类）**。
  Execution accuracy **100% (20/20)**; tool-call accuracy **100% (14 modeling cases)**.
- 12 条建模用例 OOT AUC 0.726–0.781、KS 0.339–0.445。
  The 12 modeling cases have OOT AUC 0.726–0.781 and KS 0.339–0.445.
- retry-01：iv_min=0.65 首次选出 0 特征，自检放宽 1 次后成功（OOT AUC 0.766）。
  retry-01: with iv_min=0.65, the first selection yields 0 features; after one self-check relaxation it succeeds (OOT AUC 0.766).
- fail-01：标签列不存在，Agent 明确失败并报出原因，未编造结果。
  fail-01: the label column does not exist; the agent fails explicitly with the reason and does not fabricate results.
- RAG 4/4 命中 references/risk_rules.md；chat 2/2 多轮上下文正确。
  RAG hits references/risk_rules.md in 4/4 cases; chat context is correct in 2/2 multi-turn cases.
- 明细见 eval/eval_report.md（每次运行自动生成）。
  See eval/eval_report.md for details (generated automatically on each run).

诚实说明：上面 100% 是**规则 Planner** 的结果，证明工具层/编排/自检可靠，
不能冒充 LLM 成绩。真 LLM 结果见下一节，两组数字分开讲。

Honest note: the 100% figures above are results of the **rule planner**, proving the tool layer, orchestration, and self-check are reliable; they must not be passed off as LLM results. Real LLM results are in the next section, and the two sets of numbers are reported separately.

## 真实 LLM 结果 / Real LLM Results

环境：OpenAI 兼容接口的大模型（模型与接口由配置指定，仓库不预置）；
RAG 后端 qdrant+bge-m3（122 知识块）；20 条同一评测集。

Environment: a large model behind an OpenAI-compatible interface (model and interface specified by configuration; the repository presets neither); RAG backend qdrant+bge-m3 (122 knowledge chunks); the same 20-case evaluation set.

- 执行准确率 **95%（19/20）**，工具调用正确率 **99%（14 条建模类）**；
  98 次 LLM 调用全部成功，重试 0 次（无规则回退冒充）。
  Execution accuracy **95% (19/20)**; tool-call accuracy **99% (14 modeling cases)**; all 98 LLM calls succeeded with 0 retries (no rule fallback passed off as LLM output).
- model-01~12 全 PASS，OOT AUC 0.739–0.779、KS 0.349–0.434。
  model-01~12 all PASS, with OOT AUC 0.739–0.779 and KS 0.349–0.434.
- retry-01 FAIL（工具分 0.857）：建模本身完成（OOT AUC 0.764 / KS 0.420），
  但自检重试场景未触发预期重试路径——这是 Prompt/编排的下一个优化点，
  如实保留不藏。
  retry-01 FAILs (tool score 0.857): modeling itself completes (OOT AUC 0.764 / KS 0.420), but the self-check retry scenario does not trigger the expected retry path — this is the next optimization point for the prompt/orchestration, kept visible rather than hidden.
- fail-01 正确明确失败（标签列不存在，未编造）；RAG 4/4 命中
  references/risk_rules.md；chat 2/2 多轮正确。
  fail-01 fails correctly and explicitly (label column does not exist, nothing fabricated); RAG hits references/risk_rules.md in 4/4 cases; chat is correct in 2/2 multi-turn cases.

两组数字对照：规则模式 20/20（100%/100%，离线可复现）证明工具层可靠；
真实 LLM 19/20（95%/99%）证明 LLM Planner 可用且差距可定位。
两组口径分开报告，避免把规则成绩误报为 LLM 成绩。

Comparing the two sets: rule mode at 20/20 (100%/100%, reproducible offline) proves the tool layer is reliable; the real LLM at 19/20 (95%/99%) proves the LLM planner works and that the gap can be located. The two calibers are reported separately to avoid misreporting rule results as LLM results.

## 复现与扩展 / Reproduction and Extension

```bash
python eval/run_eval.py                     # 规则模式
LLM_API_KEY=... LLM_MODEL=... python eval/run_eval.py   # 真 LLM 模式
```

扩展方向：加对抗用例（脏数据、极端坏率、月份不足）、
把评测接进 CI 做回归门禁（准确率跌破阈值不合并）。

Extension directions: add adversarial cases (dirty data, extreme bad rates, insufficient months) and wire the evaluation into CI as a regression gate (do not merge if accuracy falls below the threshold).

## Token 成本（怎么看） / Token Cost (How to Read It)

每次 LLM 调用从响应 `usage` 记录 prompt/completion/total tokens，
进程级累计（`agent_v2/llm.py` 的 `STATS`），eval 按用例快照差值归属。
报告 `eval/eval_report.md` 里：

Each LLM call records prompt/completion/total tokens from the response `usage`, accumulated at process level (`STATS` in `agent_v2/llm.py`); eval attributes usage to cases by snapshot differences. In the report `eval/eval_report.md`:

- 头部一行汇总：总 token（输入/输出分开）、单用例平均、建模用例平均；
  A one-line header summary: total tokens (input/output separately), average per case, and average per modeling case;
- 表格每行 `Token(入/出/总)` 列，看哪个用例最烧；
  A `Token(入/出/总)` column in each table row, showing which case burns the most;
- 响应无 usage 字段时按 0 计并在汇总行标注次数，不编造；
  When a response has no usage field, it counts as 0 and the count of such responses is noted in the summary line, without fabrication;
- 规则模式无 LLM 调用，token 为 0。
  Rule mode makes no LLM calls, so tokens are 0.

成本估算：使用商用 API 时按
`输入token/1e6 × 输入单价 + 输出token/1e6 × 输出单价` 估算
（单价查所用模型官方定价页，输入通常远便宜于输出）。
优化抓手：缩短 system prompt 与工具 schema（输入大头）、
限制 max_tokens、简单意图走规则引擎不调 LLM（双引擎的成本理由）。

Cost estimation: with a commercial API, estimate as `输入token/1e6 × 输入单价 + 输出token/1e6 × 输出单价` (check unit prices on the official pricing page of the model used; input is usually far cheaper than output). Optimization levers: shorten the system prompt and tool schemas (the bulk of the input), cap max_tokens, and route simple intents through the rule engine without calling the LLM (the cost rationale for the dual engine).

### 每步 Token 明细（哪一步最贵） / Per-Step Token Breakdown (Which Step Costs Most)

`agent_v2/llm.py` 进程级 `CALL_LOG` 记录每次 LLM 调用的序号、时间、
模型、入/出/总 token、产生的工具调用名、耗时与状态（chat/CLI 与
eval 共用同一日志）。eval 报告末尾「每步 Token 明细」按用例分组
逐轮列出（轮次/工具/入/出/总/耗时/状态），用例小计之和与头部
汇总一致，报告里有对账行。

The process-level `CALL_LOG` in `agent_v2/llm.py` records each LLM call's sequence number, time, model, input/output/total tokens, resulting tool-call names, elapsed time, and status (chat/CLI and eval share the same log). The per-step token breakdown at the end of the eval report lists, grouped by case and round by round (round/tool/input/output/total/elapsed/status), with case subtotals summing to the header summary and a reconciliation line in the report.

怎么看哪步最贵：建模用例通常每轮对应一步（run_eda →
select_features → train_model → evaluate_model → write_report），
输入 token 随对话历史累积，后面的轮次天然更贵；若某轮输出
token 异常大，多半是模型在长篇解释，限制 max_tokens 或在
prompt 里要求简短；若第一轮输入就很大，是 system prompt +
工具 schema 太长，精简 schema 描述收益最大。失败/超时调用也
记录（token 按 0、状态标 error），重试不重复计 token。

How to see which step costs most: in modeling cases each round usually corresponds to one step (run_eda → select_features → train_model → evaluate_model → write_report), and input tokens accumulate with conversation history, so later rounds are naturally more expensive; if one round's output tokens are abnormally large, the model is most likely explaining at length — cap max_tokens or ask for brevity in the prompt; if the first round's input is already large, the system prompt plus tool schemas are too long, and trimming schema descriptions gives the biggest gain. Failed/timed-out calls are also recorded (tokens counted as 0, status marked error), and retries do not double-count tokens.

## 特征数量目标 / label-month 显式化 / Feature-Count Target / Explicit label-month

新增测试：合成宽表（340 候选）筛选落入 225–275、候选不足报告
target_met=False 且硬底线不放松、超上限截断、小池降级不报错；
单/多 label、未指定报错列候选、label 列不进特征、month 可解析
校验、graph 多 label 端到端。pytest 48 passed；规则 eval 仍
20/20、执行/工具调用 100%/100%（chat 用例改为显式
label_cols/month_col）。真实 LLM 数字为 19/20、95%/99%；上述新功能未在真实 LLM 模式下重跑，不宣称新数字。

New tests: selection on a synthetic wide table (340 candidates) lands within 225–275; insufficient candidates report target_met=False with hard floors not relaxed; truncation above the upper bound; small-pool degradation without errors; single/multiple labels; unspecified labels erroring with candidate columns listed; label columns kept out of features; month parseability validation; and graph multi-label end to end. pytest: 48 passed; rule eval remains 20/20 with execution/tool-call at 100%/100% (chat cases switched to explicit label_cols/month_col). The real-LLM figures are 19/20 and 95%/99%; the new features above have not been rerun in real-LLM mode, and no new figures are claimed.
