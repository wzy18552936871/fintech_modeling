# 测试报告 / Test Report

## 环境 / Environment
venv 依赖：pandas/numpy/scikit-learn/lightgbm 4.7.0/PyYAML/pyarrow/openpyxl/
bayesian-optimization/tqdm/matplotlib/seaborn/scipy/xlsxwriter/scorecardpy/pytest。

venv dependencies: pandas/numpy/scikit-learn/lightgbm 4.7.0/PyYAML/pyarrow/openpyxl/bayesian-optimization/tqdm/matplotlib/seaborn/scipy/xlsxwriter/scorecardpy/pytest.

## 合成数据 / Synthetic Data
`python data/make_synthetic.py` → 20,000 行 × 24 列，坏率 0.1628，12 个月份。

`python data/make_synthetic.py` → 20,000 rows × 24 columns, bad rate 0.1628, 12 months.

## Agent 快速路径 / Agent Fast Path
`python -m agent.cli --data data/synthetic_credit.csv --label target --month app_date`
耗时 4.91s。Train AUC 0.905/KS 0.647（训练集内评估，偏乐观）；
Valid AUC 0.772/KS 0.421；**OOT(2025-10~12) AUC 0.773 / KS 0.407**，n=6624。
IV 筛选入模 10 特征。产出 model_report.md / metrics.json / model.txt。

`python -m agent.cli --data data/synthetic_credit.csv --label target --month app_date` takes 4.91s. Train AUC 0.905/KS 0.647 (evaluated on the training set, optimistic); Valid AUC 0.772/KS 0.421; **OOT(2025-10~12) AUC 0.773 / KS 0.407**, n=6624. IV selection puts 10 features into the model. Outputs: model_report.md / metrics.json / model.txt.

## 原五阶段流水线 (driver.py) / Original Five-Stage Pipeline (driver.py)
- 默认贝叶斯配置 n_runs=5 × (init 10 + iter 30) × 5 折 CV ≈ 1000 次训练，
  默认配置下 900s 超时未完成 Step3（调参中 OOT KS 约 0.43）。
  The default Bayesian configuration, n_runs=5 × (init 10 + iter 30) × 5-fold CV ≈ 1000 training runs, times out at 900s under the default configuration without finishing Step3 (OOT KS during tuning is about 0.43).
- 将项目级配置调小为 n_runs=1/init=3/iter=5 后断点续跑，
  **五阶段全部完成，43.5s**：Train AUC 0.804/KS 0.455，Valid 0.779/0.429，
  **OOT AUC 0.776 / KS 0.423**，Train-OOT KS gap 0.032（阈值 0.05 内）。
  Step4 全量评分 AUC 0.787/KS 0.430。Step5 生成 Excel 结案报告。
  After reducing the project-level configuration to n_runs=1/init=3/iter=5 and resuming from the checkpoint, **all five stages complete in 43.5s**: Train AUC 0.804/KS 0.455, Valid 0.779/0.429, **OOT AUC 0.776 / KS 0.423**, Train-OOT KS gap 0.032 (within the 0.05 threshold). Step4 full scoring gives AUC 0.787/KS 0.430. Step5 generates the Excel closing report.
- 产出：双宽表、EDA/PSI/投票详情 Excel、selected_features、Train/Valid/OOT
  数据集、模型 pkl 与 best_params.json、特征重要性、月度分箱坏率、final_report.xlsx。
  Outputs: two wide tables, EDA/PSI/voting-detail Excel files, selected_features, Train/Valid/OOT datasets, model pkl and best_params.json, feature importance, monthly binned bad rates, and final_report.xlsx.

## 单元测试 / Unit Tests
pytest：**5 passed**（合成数据、IV/PSI、planner、goal 解析、快速建模 OOT）。

pytest: **5 passed** (synthetic data, IV/PSI, planner, goal parsing, fast-modeling OOT).

## 原代码最小修复记录 / Minimal Fixes to the Original Code
1. driver 特征推断以 dtype=str 读样本，数值列全变 category，推断为空 → 去掉 dtype=str 并排除标签。
   driver feature inference read the sample with dtype=str, turning all numeric columns into category and inferring nothing → removed dtype=str and excluded the label.
2. CLI --label-col 未传播到任务构建（任务变 default_y）→ manifest 标签优先（无 data_sources 时）。
   CLI --label-col was not propagated to task construction (the task became default_y) → the manifest label takes priority (when there is no data_sources).
3. build_wide_table 以 dtype=str 读原始数据且未保留 CLI 标签列 → 修复读取类型并加入 label_col。
   build_wide_table read the raw data with dtype=str and did not keep the CLI label column → fixed the read types and added label_col.
4. Step2 特征推断包含标签列（标签入模）→ 排除 label/month。
   Step2 feature inference included the label column (label leakage into the model) → excluded label/month.
5. Step2 Auto-Tune 在 iv_df 为 None 时崩溃、目标特征数 200 对小特征集不合理 → 加守卫并封顶。
   Step2 Auto-Tune crashed when iv_df was None, and a target of 200 features was unreasonable for small feature sets → added a guard and a cap.

另：requirements 补齐原流水线实际依赖 tqdm/matplotlib/seaborn/scipy/xlsxwriter/scorecardpy。

Also: requirements was completed with the original pipeline's actual dependencies: tqdm/matplotlib/seaborn/scipy/xlsxwriter/scorecardpy.

## 已知遗留 / Known Leftovers
- Step5 报告任务名仍显示 default_y（报告层未同步 CLI 标签），不影响指标与文件生成。
  The Step5 report task name still shows default_y (the reporting layer does not sync the CLI label); this does not affect metrics or file generation.
- Step1 数据集切分有 non-blocking 报错（data_sources 为 list 时 .values()），不阻断流程。
  Step1 dataset splitting has a non-blocking error (.values() when data_sources is a list); it does not block the flow.
- 默认贝叶斯配置很重，生产使用建议按数据量调 n_runs/n_iter。
  The default Bayesian configuration is heavy; for production use, tune n_runs/n_iter to the data volume.

## v2 自测（规则降级模式，无 LLM key） / v2 Self-Test (Rule Fallback Mode, No LLM Key)

环境：venv 新增 langgraph 0.6.11、langchain-core 0.3.86、openai 1.109.1；
embedding 用 TF-IDF fallback（sentence-transformers 下载重，默认关闭，接口已预留）。

Environment: the venv adds langgraph 0.6.11, langchain-core 0.3.86, and openai 1.109.1; embedding uses the TF-IDF fallback (sentence-transformers is a heavy download and is off by default, with the interface reserved).

- LangGraph 端到端：planner→tool_executor→self_check→reviewer 全流程 done，
  工具序列与骨架一致，OOT AUC 0.775 / KS 0.415（n=6624），入模 10 特征。
  评审 Agent 正确报出 overdue_hist 穿越嫌疑与 Train-OOT KS 差 0.222 警告。
  LangGraph end to end: the full planner→tool_executor→self_check→reviewer flow completes, the tool sequence matches the skeleton, OOT AUC 0.775 / KS 0.415 (n=6624), with 10 features in the model. The reviewer agent correctly flags the overdue_hist leakage suspicion and a Train-OOT KS difference warning of 0.222.
- RAG：知识块 51 个；“PSI 超过多少熔断”命中 risk_rules.md 熔断章节并引用 0.25。
  RAG: 51 knowledge chunks; the question “PSI 超过多少熔断” hits the circuit-breaker section of risk_rules.md and cites 0.25.
- 多轮对话脚本化 5 轮：建模→重要性追问→指标追问→iv_min=0.1 改参重跑
  （特征 10→5，OOT AUC 0.775）→规则问答，全部正确引用会话上下文。
  Scripted multi-turn conversation, 5 rounds: modeling → importance follow-up → metric follow-up → iv_min=0.1 parameter-change rerun (features 10→5, OOT AUC 0.775) → rule question; all correctly reference the session context.
- 效果评测：20/20 通过，执行准确率 100%，工具调用正确率 100%（14 条建模类）；
  12 条建模 OOT AUC 0.726–0.781。明细 eval/eval_report.md。
  Evaluation: 20/20 pass, execution accuracy 100%, tool-call accuracy 100% (14 modeling cases); the 12 modeling cases have OOT AUC 0.726–0.781. Details in eval/eval_report.md.
- pytest：13 passed（v1 5 + v2 8：工具 Schema、无 key 降级、RAG 检索、
  graph 编译/mermaid、端到端、评审泄露、prompt 版本、评测集加载）。
  pytest: 13 passed (v1 5 + v2 8: tool schema, no-key fallback, RAG retrieval, graph compilation/mermaid, end to end, reviewer leakage, prompt versions, evaluation-set loading).
- 评测中发现并修复 1 个真 bug：标签列不存在时评审节点因 df[label] 崩溃，
  已加守卫，fail-01 用例现正确明确失败。
  One real bug found and fixed during evaluation: when the label column did not exist, the reviewer node crashed on df[label]; a guard was added, and the fail-01 case now fails correctly and explicitly.

## 真实 LLM eval / Real LLM Eval

环境：OpenAI 兼容接口的大模型（模型与接口由配置指定）；
RAG 为 Qdrant + bge-m3（122 知识块）。20 用例通过 19，执行准确率 95%，
工具调用正确率 99%（建模 14 条），98 次 LLM 调用全成功、重试 0。
model-01~12 全 PASS（OOT AUC 0.739–0.779、KS 0.349–0.434）；
retry-01 FAIL（工具分 0.857，建模完成 AUC 0.764/KS 0.420，未触发预期
自检重试路径）；fail-01 正确失败；RAG 4/4 命中 risk_rules；chat 2/2。
与规则模式 20/20（100%/100%）分开记录，详见 docs/EVALUATION.md。

Environment: a large model behind an OpenAI-compatible interface (model and interface specified by configuration); RAG is Qdrant + bge-m3 (122 knowledge chunks). 19 of 20 cases pass, execution accuracy 95%, tool-call accuracy 99% (14 modeling cases), all 98 LLM calls succeed with 0 retries. model-01~12 all PASS (OOT AUC 0.739–0.779, KS 0.349–0.434); retry-01 FAILs (tool score 0.857; modeling completes with AUC 0.764/KS 0.420, without triggering the expected self-check retry path); fail-01 fails correctly; RAG hits risk_rules in 4/4 cases; chat 2/2. Recorded separately from rule mode's 20/20 (100%/100%); see docs/EVALUATION.md for details.

## v2 已知遗留 / v2 Known Leftovers
- retry-01 自检重试路径在 LLM 模式下未触发，待 Prompt/编排优化后回归。
  The retry-01 self-check retry path does not trigger in LLM mode; to be regressed after prompt/orchestration optimization.
- RAG 默认 TF-IDF，语义检索需配置 Qdrant 后端或 sentence-transformers。
  RAG defaults to TF-IDF; semantic retrieval requires configuring the Qdrant backend or sentence-transformers.
- Train 指标为训练集内评估偏乐观，评审已自动提示 Train-OOT 差距。
  Train metrics are evaluated on the training set and are optimistic; the reviewer already flags the Train-OOT gap automatically.

## 向量库 RAG 接入 / Vector-Store RAG Integration

- `agent_v2/rag.py` 提供 Qdrant + bge-m3 后端：纯标准库 HTTP（无新依赖），
  `RAG_BACKEND=qdrant` 启用，`QDRANT_URL`/`OLLAMA_URL` 环境变量配置
  服务地址（两个地址变量默认留空，必须在 .env 或环境变量中自行填写；
  任一为空或服务不可达时自动回退 TF-IDF 离线检索）。
  `agent_v2/rag.py` provides a Qdrant + bge-m3 backend: standard-library HTTP only (no new dependencies), enabled with `RAG_BACKEND=qdrant`, with service addresses configured through the `QDRANT_URL`/`OLLAMA_URL` environment variables (both address variables are empty by default and must be filled in yourself in .env or environment variables; if either is empty or the service is unreachable, it automatically falls back to offline TF-IDF retrieval).
- 后端逻辑有 mock HTTP 单元测试覆盖入库/检索/回退路径
  （`tests/test_rag_qdrant.py`）；可用项目根 `verify_rag.py`
  对自托管的 Qdrant/Ollama 服务做入库与检索验证。
  The backend logic has mock HTTP unit tests covering the ingestion/retrieval/fallback paths (`tests/test_rag_qdrant.py`); the project-root `verify_rag.py` can verify ingestion and retrieval against a self-hosted Qdrant/Ollama service.
- 部署提示：无密码的 Qdrant 端口不要映射到公网，仅在可信网络内访问。
  Deployment note: do not map a passwordless Qdrant port to the public internet; access it only within a trusted network.
