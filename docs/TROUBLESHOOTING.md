# 排查手册 / Troubleshooting

## 依赖问题 / Dependency Problems
- 症状：ModuleNotFoundError: lightgbm/tqdm/scorecardpy。原因：未装全依赖（原流水线依赖多于 README 所列）。排查：`pip list | grep -i lightgbm`。修复：`pip install -r requirements.txt`，用 venv 隔离。
  Symptom: ModuleNotFoundError: lightgbm/tqdm/scorecardpy. Cause: dependencies are not fully installed (the original pipeline has more dependencies than the README lists). Diagnosis: `pip list | grep -i lightgbm`. Fix: `pip install -r requirements.txt`, isolated with a venv.

## 标签列找不到 / 任务变成 default_y / Label Column Not Found / Task Becomes default_y
- 症状：Label column 'y' not found。原因：旧版 driver 的 --label-col 未传播到任务构建，配置模板标签池覆盖。修复：已在 driver._build_tasks 修复（manifest 标签优先）；或在 data_config.yaml 登记真实标签。
  Symptom: Label column 'y' not found. Cause: the old driver's --label-col was not propagated to task building, and the configuration template's label pool overrode it. Fix: already fixed in driver._build_tasks (the manifest label takes priority); or register the real label in data_config.yaml.

## 特征数为 0 / No features for task
- 症状：Step2 跳过、Step3 缺 selected_features.csv。原因：数据以 dtype=str 读取，数值列变 category，特征推断为空；或阈值过严全被刷。排查：看宽表 dtypes 与 vote_detail。修复：已修复读取类型；阈值过严时调低 iv_min、放宽 psi_max，Agent 会自动放宽重试。
  Symptom: Step2 is skipped and Step3 is missing selected_features.csv. Cause: data was read with dtype=str, turning numeric columns into category and leaving feature inference empty; or the thresholds were so strict that everything was filtered out. Diagnosis: check the wide table's dtypes and vote_detail. Fix: the read type has been fixed; when thresholds are too strict, lower iv_min and relax psi_max, and the Agent will automatically relax and retry.

## OOT 指标明显低于 Train / OOT Metrics Markedly Below Train
- 原因：样本漂移、标签延迟、特征穿越。排查：分月 KS/AUC、PSI 报告、高重要性特征的时间稳定性。修复：缩短训练窗口、剔除高 PSI 特征、检查特征是否含未来信息。
  Cause: sample drift, label delay, feature leakage. Diagnosis: monthly KS/AUC, the PSI report, and the time stability of high-importance features. Fix: shorten the training window, drop high-PSI features, and check whether features contain future information.

## 内存不足 / Out of Memory
- 原因：宽表全量载入。排查：数据行列数与内存占用。修复：Step2 用采样宽表（已内置）、降低 sample_size、分块读取、关相关性矩阵。
  Cause: the wide table is loaded in full. Diagnosis: the data's row/column counts and memory usage. Fix: Step2 uses a sampled wide table (already built in), lower sample_size, read in chunks, and turn off the correlation matrix.

## 断点续跑不生效 / Resume from Breakpoint Not Taking Effect
- 症状：resume 重跑已完成阶段或跳过未完成。原因：manifest 状态与产物不一致。排查：manifest.json 各 step 状态与 data/processed 产物。修复：删对应阶段产物并把状态改 pending，或删 manifest 全量重跑。
  Symptom: resume reruns completed stages or skips unfinished ones. Cause: the manifest state is inconsistent with the artifacts. Diagnosis: each step's state in manifest.json and the artifacts in data/processed. Fix: delete the corresponding stage's artifacts and set its state to pending, or delete the manifest and rerun everything.

## 贝叶斯调参太慢 / Bayesian Tuning Too Slow
- 原因：搜索轮次多、数据大。修复：调小 model_param_thresholds 的迭代数，先用 Agent 快速路径验证再跑全流程。
  Cause: many search rounds and large data. Fix: reduce the iteration count in model_param_thresholds, and validate with the Agent fast path before running the full pipeline.

## Excel 报告生成失败 / Excel Report Generation Fails
- 原因：模板缺失或 openpyxl/xlsxwriter 版本问题。排查：templates/report_template.xlsx 是否存在。修复：重装依赖，确认模板路径。
  Cause: a missing template or an openpyxl/xlsxwriter version problem. Diagnosis: check whether templates/report_template.xlsx exists. Fix: reinstall the dependencies and confirm the template path.

## LLM 接口不通 / 一直走规则降级 / LLM Endpoint Unreachable / Always Falling Back to Rules
- 症状：日志出现 LLM_API_KEY unset -> rule-based fallback。原因：环境变量没设或设错 shell。
  Symptom: the log shows LLM_API_KEY unset -> rule-based fallback. Cause: the environment variable is not set, or was set in the wrong shell.
- 排查：`echo $LLM_BASE_URL $LLM_MODEL`（不要打印 key 全文）；确认 base_url 以 /v1 结尾、
  模型名与供应商控制台一致。修复：按 USER_GUIDE 的 v2 章节设置后重启进程。
  Diagnosis: `echo $LLM_BASE_URL $LLM_MODEL` (do not print the full key); confirm that base_url ends with /v1 and
  the model name matches the provider console. Fix: configure it as described in the v2 chapter of USER_GUIDE, then restart the process.

## LLM 选错工具 / 参数编造列名 / LLM Picks the Wrong Tool / Invented Column Names in Parameters
- 排查：看 state.tool_calls 审计轨迹与 observations；确认 planner prompt 里工具骨架顺序。
  Diagnosis: check the state.tool_calls audit trail and observations; confirm the tool skeleton order in the planner prompt.
- 修复：收紧 prompts.PLANNER_PROMPT、给工具 description 加前置条件、或在 self_check 增加参数校验后重试。
  Fix: tighten prompts.PLANNER_PROMPT, add preconditions to tool descriptions, or add parameter validation in self_check followed by a retry.

## RAG 答非所问 / 检索不到 / RAG Answers Off-Topic / Nothing Retrieved
- 排查：打印 kb.search(question) 的 top 命中与 score；确认文档在 references/ 或 docs/ 下且为 .md。
  Diagnosis: print the top hits and score from kb.search(question); confirm the documents are under references/ or docs/ and are .md files.
- 修复：问题里带关键词（PSI/熔断/单调）；文档切分太碎时调 chunk_markdown 的 max_chars；
  需要语义检索时装 sentence-transformers 并设 RAG_EMBEDDING=st。
  Fix: include keywords in the question (PSI/circuit-breaker/monotonicity); when document chunks are too fragmented, adjust max_chars in chunk_markdown;
  when semantic retrieval is needed, install sentence-transformers and set RAG_EMBEDDING=st.

## LangGraph 递归超限 / 死循环 / LangGraph Recursion Limit Exceeded / Infinite Loop
- 症状：GraphRecursionError。原因：self_check 一直 retry 或 planner 反复选同一工具。
  Symptom: GraphRecursionError. Cause: self_check keeps retrying, or the planner repeatedly picks the same tool.
- 排查：tool_calls 轨迹看重复模式。修复：MAX_STEPS/MAX_RETRIES 已封顶；
  新增条件边时保证每条路径最终到 reviewer/END。
  Diagnosis: look for repetition patterns in the tool_calls trail. Fix: MAX_STEPS/MAX_RETRIES are already capped;
  when adding conditional edges, ensure every path eventually reaches reviewer/END.

## 评测某条突然 FAIL / An Evaluation Case Suddenly FAILs
- 先单独复现：看 eval_report.md 该行 detail；建模类查 OOT 指标是否贴线（阈值 0.65/0.22），
  贴线失败多为数据/阈值问题而非 Agent 问题，记录在 EVALUATION.md 不要直接改用例掩盖。
  Reproduce it in isolation first: check that row's detail in eval_report.md; for modeling cases, check whether the OOT metrics are near the line (thresholds 0.65/0.22);
  near-the-line failures are usually data/threshold problems rather than Agent problems—record them in EVALUATION.md instead of directly changing the case to cover them up.
