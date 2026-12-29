# Agent 效果评测报告 Agent Evaluation Report

- 模式：rule fallback (LLM_API_KEY unset)
  Mode: rule fallback (LLM_API_KEY unset)
- 用例：20 条，通过 20 条
  Cases: 20 in total, 20 passed
- **执行准确率：100.0%**（20/20）
  **Execution accuracy: 100.0%** (20/20)
- **工具调用正确率：100.0%**（建模类 14 条，LCS 序列匹配）
  **Tool-call accuracy: 100.0%** (14 modeling cases, LCS sequence matching)
- Token 用量：总 0（输入 0 / 输出 0），单用例平均 0，建模用例平均 0（规则模式无 LLM 调用，token 为 0）
  Token usage: 0 in total (0 input / 0 output), 0 per case on average, and 0 per modeling case on average (rule mode makes no LLM calls, so token usage is 0)
- RAG 后端：tfidf，知识块 148 个
  RAG backend: tfidf, with 148 knowledge chunks

| 用例 Case | 类型 Type | 结果 Result | 工具分 Tool Score | OOT AUC | OOT KS | 耗时（秒） Duration (s) | Token（入/出/总） Token (in/out/total) | 说明 Notes |
|---|---|---|---|---|---|---|---|---|
| model-01 | 建模 modeling | 通过 PASS | 1.0 | 0.7752 | 0.4155 | 2.39 | 0/0/0 | retries=0 |
| model-02 | 建模 modeling | 通过 PASS | 1.0 | 0.7788 | 0.4259 | 1.22 | 0/0/0 | retries=0 |
| model-03 | 建模 modeling | 通过 PASS | 1.0 | 0.7686 | 0.4073 | 1.18 | 0/0/0 | retries=0 |
| model-04 | 建模 modeling | 通过 PASS | 1.0 | 0.7813 | 0.4448 | 1.29 | 0/0/0 | retries=0 |
| model-05 | 建模 modeling | 通过 PASS | 1.0 | 0.7258 | 0.3392 | 0.81 | 0/0/0 | retries=0 |
| model-06 | 建模 modeling | 通过 PASS | 1.0 | 0.7539 | 0.381 | 1.5 | 0/0/0 | retries=0 |
| model-07 | 建模 modeling | 通过 PASS | 1.0 | 0.7778 | 0.4167 | 0.79 | 0/0/0 | retries=0 |
| model-08 | 建模 modeling | 通过 PASS | 1.0 | 0.7634 | 0.403 | 0.92 | 0/0/0 | retries=0 |
| model-09 | 建模 modeling | 通过 PASS | 1.0 | 0.7594 | 0.3964 | 1.1 | 0/0/0 | retries=0 |
| model-10 | 建模 modeling | 通过 PASS | 1.0 | 0.7674 | 0.4032 | 1.57 | 0/0/0 | retries=0 |
| model-11 | 建模 modeling | 通过 PASS | 1.0 | 0.7517 | 0.4048 | 0.92 | 0/0/0 | retries=0 |
| model-12 | 建模 modeling | 通过 PASS | 1.0 | 0.7627 | 0.4185 | 1.09 | 0/0/0 | retries=0 |
| retry-01 | 建模 modeling | 通过 PASS | 1.0 | 0.7664 | 0.4103 | 1.38 | 0/0/0 | retries=1 |
| fail-01 | 建模 modeling | 通过 PASS | 1.0 | - | - | 0.12 | 0/0/0 | decision=fail error=ValueError: label column 'nonexistent_label' not in data |
| rag-01 | 检索问答 rag | 通过 PASS | - | - | - | 0.01 | 0/0/0 | top=references/risk_rules.md source_hit=True keyword_hit=True backend=tfidf |
| rag-02 | 检索问答 rag | 通过 PASS | - | - | - | 0.01 | 0/0/0 | top=references/risk_rules.md source_hit=True keyword_hit=True backend=tfidf |
| rag-03 | 检索问答 rag | 通过 PASS | - | - | - | 0.01 | 0/0/0 | top=references/risk_rules.md source_hit=True keyword_hit=True backend=tfidf |
| rag-04 | 检索问答 rag | 通过 PASS | - | - | - | 0.01 | 0/0/0 | top=references/risk_rules.md source_hit=True keyword_hit=True backend=tfidf |
| chat-01 | 对话 chat | 通过 PASS | - | - | - | 2.46 | 0/0/0 | turns=3 |
| chat-02 | 对话 chat | 通过 PASS | - | - | - | 2.7 | 0/0/0 | turns=3 |

## 每步 Token 明细 Per-Step Token Details

无 LLM 调用记录（规则模式），每步 token 为 0。
No LLM calls were recorded (rule mode), so the token count for every step is 0.

复现：`python eval/run_eval.py`；设置 LLM_API_KEY 后同一评测集自动切换为真 LLM Planner 评测。
Reproduce with `python eval/run_eval.py`; after LLM_API_KEY is set, the same evaluation set automatically switches to real-LLM planner evaluation.
