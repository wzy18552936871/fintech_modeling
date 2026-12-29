# 使用文档 / User Guide

## 安装 / Installation

```bash
git clone <repo> && cd fintech-risk-agent
python -m venv .venv
.venv/bin/pip install -r requirements.txt   # Windows: .venv\Scripts\pip
```
或 Docker：`docker build -t fintech-risk-agent . && docker run fintech-risk-agent`

Or with Docker: `docker build -t fintech-risk-agent . && docker run fintech-risk-agent`

## 快速开始（合成数据，1 分钟） / Quick Start (Synthetic Data, 1 Minute)

```bash
python data/make_synthetic.py
python -m agent.cli --data data/synthetic_credit.csv --label target --month app_date
```
产出在 examples/output/：model_report.md（解读报告）、metrics.json、model.txt（LightGBM 模型）。

Outputs are in examples/output/: model_report.md (interpretation report), metrics.json, and model.txt (the LightGBM model).

## 用自己的数据 / Using Your Own Data

数据需含：二分类标签列、月份列（YYYY-MM）、数值特征列。CSV 或 Parquet。

The data must contain a binary label column, a month column (YYYY-MM), and numeric feature columns. CSV or Parquet.

```bash
python -m agent.cli --data your.csv --label bad_flag --month app_month --out runs/exp1
# 自然语言式：
python -m agent.cli --goal "建逾期模型 data=your.csv label=bad_flag month=app_month"
# 完整五阶段流水线（EDA/筛选/贝叶斯调参/OOT/Excel报告）：
python -m agent.cli --data your.csv --label bad_flag --month app_month --use-driver
# 或直接调 driver，支持单步与断点续跑：
python scripts/driver.py --project-dir runs/exp1 --raw-data your.csv --label-col bad_flag --month-col app_month --steps all
python scripts/driver.py --project-dir runs/exp1 --resume
```

## 配置说明 / Configuration

- config/data_config.yaml：标签池、数据源、月份列、分组列、丢弃列。
  config/data_config.yaml: label pool, data sources, month column, group column, and columns to drop.
- config/feature_select_thresholds.yaml：IV/PSI/缺失率/相关性阈值、目标特征数。
  config/feature_select_thresholds.yaml: IV/PSI/missing-rate/correlation thresholds and the target feature count.
- config/model_param_thresholds.yaml：LightGBM 与贝叶斯调参范围。
  config/model_param_thresholds.yaml: LightGBM and Bayesian tuning ranges.
- config/result_thresholds.yaml / report_thresholds.yaml：评估与报告阈值。
  config/result_thresholds.yaml / report_thresholds.yaml: evaluation and reporting thresholds.

## 常见问题 / FAQ

- 特征全被刷掉？Agent 会自动放宽 IV 阈值重试；也可调低 feature_select_thresholds 的 iv_min。
  All features filtered out? The agent automatically relaxes the IV threshold and retries; you can also lower iv_min in feature_select_thresholds.
- OOT 指标差？检查月份漂移与 PSI，见 docs/TROUBLESHOOTING.md。
  Poor OOT metrics? Check month drift and PSI; see docs/TROUBLESHOOTING.md.
- 数据安全：本项目不含真实客户数据；请勿把真实数据提交到仓库。
  Data safety: this project contains no real customer data; do not commit real data to the repository.

## v2：多轮对话 Agent / v2: Multi-Turn Conversational Agent

```bash
# 离线规则模式（无需任何 key）：
python -m agent_v2.chat
# 脚本化多轮（自测/演示）：
python -m agent_v2.chat --script "用 data/synthetic_credit.csv 建模;特征重要性前五是啥;OOT 指标怎么样;iv_min=0.1 重跑;PSI 阈值一般设多少"
```

接真大模型（任意 OpenAI 兼容接口；仓库不预置接口地址、模型名或密钥，
全部由你填写）。配置有两种方式，
**系统环境变量优先，项目 `.env` 备选**，两边都填时以系统环境变量为准：

Connect a real large model (any OpenAI-compatible interface; the repository does not preset any interface address, model name, or key — you fill in all of them). There are two ways to configure this, and **system environment variables take priority, with the project `.env` as a fallback**; if both are set, the system environment variables win:

方式一（优先）：系统环境变量，或 PyCharm 运行配置里的环境变量：

Option 1 (preferred): system environment variables, or environment variables in a PyCharm run configuration:

```bash
export LLM_BASE_URL=      # 填你所用接口的地址（等号后不要留空格）
export LLM_API_KEY=       # 填你的 key        # 只放环境变量，不要写进代码
export LLM_MODEL=         # 填你的模型名（建议选支持工具调用的模型）
export LLM_TIMEOUT=       # 可选，单次超时秒数；留空为 300，失败自动重试一次
python -m agent_v2.chat
```

方式二（备选）：项目根 `.env` 文件。把模板 `.env.example` 复制为 `.env`，
在里面填 `LLM_API_KEY` 等值即可，启动时自动读取（纯标准库解析，无需
python-dotenv）。`.env` 已被 `.gitignore` 忽略，不会提交到仓库；key 只填
在你自己电脑的 `.env` 里，不要发给任何人、不要截图外传。

Option 2 (fallback): a `.env` file in the project root. Copy the template `.env.example` to `.env` and fill in values such as `LLM_API_KEY` there; it is read automatically at startup (parsed with the standard library only, no python-dotenv needed). `.env` is already ignored by `.gitignore` and will not be committed to the repository; put the key only in the `.env` on your own computer, do not send it to anyone, and do not share screenshots of it.

```bash
cp .env.example .env   # Windows: copy .env.example .env，然后编辑 .env 填 key
python -m agent_v2.chat
```

设置后 planner 自动切换为 LLM Function Calling 选工具，RAG 问答切换为
检索+LLM 合成；不设置则全程规则降级，功能不缺失。

Once configured, the planner automatically switches to LLM Function Calling for tool selection, and RAG question answering switches to retrieval plus LLM synthesis; if not configured, the whole flow falls back to rules with no loss of functionality.

## v2：效果评测 / v2: Evaluation

```bash
python eval/run_eval.py   # 输出 eval/eval_report.md
```

报告含 token 用量：头部汇总总 token（输入/输出）、单用例与建模用例
平均，表格每行有 `Token(入/出/总)` 列。数据来自每次响应的 usage 字段；
规则模式为 0。报告末尾还有「每步 Token 明细」：按用例逐轮列每次
LLM 调用的工具名与入/出/总 token、耗时，看哪一步最贵；小计与
头部汇总对账。chat/CLI 同样记录在 `agent_v2.llm.CALL_LOG`。
是否扣费取决于你所用接口的计费方式；商用成本估算与优化方法见
docs/EVALUATION.md 的 Token 成本小节。

The report includes token usage: the header summarizes total tokens (input/output) and averages per case and per modeling case, and each table row has a `Token(入/出/总)` column. The data comes from the usage field of each response; it is 0 in rule mode. At the end of the report there is also a per-step token breakdown: for each case, round by round, it lists the tool name of each LLM call with its input/output/total tokens and elapsed time, so you can see which step is most expensive; subtotals reconcile with the header summary. chat/CLI record the same in `agent_v2.llm.CALL_LOG`. Whether you are charged depends on the billing of the interface you use; for commercial cost estimation and optimization, see the Token Cost section of docs/EVALUATION.md.

## 向量库 RAG（Qdrant + bge-m3，可选） / Vector-Store RAG (Qdrant + bge-m3, Optional)

自托管部署 Qdrant + Ollama embedding 服务（如用 Docker）；仓库不预置
任何服务地址，地址由你填写。
启用方式同上：系统环境变量优先，
或直接写进项目根 `.env`（模板 `.env.example` 里已含下面三项）：

Self-host Qdrant plus an Ollama embedding service (for example with Docker); the repository does not preset any service address — you fill in the addresses. Enable it the same way as above: system environment variables take priority, or write them directly into the project-root `.env` (the `.env.example` template already contains the three items below):

```bash
export RAG_BACKEND=qdrant
export QDRANT_URL=        # 填你自己的 Qdrant 服务地址
export OLLAMA_URL=        # 填你自己的 Ollama 服务地址
python -m agent_v2.chat
```
首次验证运行项目根 `verify_rag.py`：入库知识块并检索 4 个测试
问题，最后一行 `RAG OK` 即通。向量服务不可达时自动回退 TF-IDF。
两个地址任一留空时不启用向量后端、自动用离线 TF-IDF。切勿把无密码
的 Qdrant 服务映射到公网。

For first-time verification, run `verify_rag.py` in the project root: it ingests knowledge chunks and retrieves for 4 test questions; a final line of `RAG OK` means it works. If the vector service is unreachable, it automatically falls back to TF-IDF. If either address is left empty, the vector backend is not enabled and offline TF-IDF is used automatically. Never expose a passwordless Qdrant service to the public internet.

## 混合检索与重排（默认开） / Hybrid Retrieval and Reranking (On by Default)

检索 = 向量排名（Qdrant bge-m3 / TF-IDF）+ BM25 关键词排名，RRF
加权融合后对候选池重排（默认可解释启发式：融合分+词覆盖+标题
匹配+权威源加权）。命中结果带 vector_score/keyword_score/
fusion_score/rerank_score，可查每条为什么排前面。开关（.env 或
系统变量）：`RAG_HYBRID=0` 纯向量，`RAG_RERANK=0` 关重排，
`RAG_RERANK_MODEL=<cross-encoder 模型名>` 切模型重排（需
sentence-transformers，失败自动回退启发式）。

Retrieval = vector ranking (Qdrant bge-m3 / TF-IDF) + BM25 keyword ranking; after weighted RRF fusion, the candidate pool is reranked (by default an explainable heuristic: fusion score + term coverage + title match + authoritative-source weighting). Hits carry vector_score/keyword_score/fusion_score/rerank_score, so you can check why each result ranks where it does. Switches (.env or system variables): `RAG_HYBRID=0` for pure vector retrieval, `RAG_RERANK=0` to turn reranking off, and `RAG_RERANK_MODEL=<cross-encoder 模型名>` to switch to model reranking (requires sentence-transformers; on failure it automatically falls back to the heuristic).

## 人工确认（默认关） / Human Confirmation (Off by Default)

训练模型、写报告文件属于副作用工具。开启后执行前需人工批准：
`.env` 设 `AGENT_REQUIRE_CONFIRMATION=1`，或代码
`run(..., params={"require_confirmation": True})`。无回调时图在
`human_confirm` 节点 interrupt 暂停，`graph.resume(True/False)`
恢复；也可传 `confirm_callback=lambda tool, args: True/False`
同步确认。决策记入 `state["confirmation_log"]` 审计。默认关，
eval/CI 保持确定性。

Training a model and writing report files are side-effect tools. When this is enabled, human approval is required before execution: set `AGENT_REQUIRE_CONFIRMATION=1` in `.env`, or in code use `run(..., params={"require_confirmation": True})`. Without a callback, the graph pauses with an interrupt at the `human_confirm` node and resumes via `graph.resume(True/False)`; you can also pass `confirm_callback=lambda tool, args: True/False` for synchronous confirmation. Decisions are recorded in `state["confirmation_log"]` for auditing. It is off by default, keeping eval/CI deterministic.

## label/month 必须明确指定（可多 label） / label/month Must Be Specified Explicitly (Multiple Labels Supported)

label 列与 month 列不靠猜：未指定直接报错并列出候选列（二值列 /
可解析月份列）让你选。CLI：`--label-cols target --month-col app_date`，
多 label 逗号分隔 `--label-cols p3m2,p4m2`；chat 里写
`建模 label_cols=p3m2,p4m2 month_col=app_date`；代码
`graph.run(data, label_cols=[...], month_col=...)`；工具 `run_eda`
schema 必填 label_cols/month_col。`--label/--month` 是显式单列别名，
也没有默认值。month_col 校验存在、无空值、至少 2 个可解析月份
（YYYYMM / YYYY-MM / 日期），用于 OOT 时间切分。

The label and month columns are never guessed: if unspecified, it errors immediately and lists candidate columns (binary columns / parseable month columns) for you to choose from. CLI: `--label-cols target --month-col app_date`, with multiple labels comma-separated as `--label-cols p3m2,p4m2`; in chat, write `建模 label_cols=p3m2,p4m2 month_col=app_date`; in code, `graph.run(data, label_cols=[...], month_col=...)`; the `run_eda` tool schema requires label_cols/month_col. `--label/--month` are explicit single-column aliases and likewise have no defaults. month_col is validated to exist, contain no nulls, and have at least 2 parseable months (YYYYMM / YYYY-MM / dates), for OOT time-based splitting.

多 label 时每个 label 一组：独立 IV/PSI、特征筛选（数量目标各自
生效）、训练、评估，报告按 label 分章节；其他 label 列不进特征，
互不污染。

With multiple labels, each label forms its own group: independent IV/PSI, feature selection (the count target applies to each separately), training, and evaluation, with the report split into sections by label; other label columns do not enter the features, so groups do not contaminate each other.

## 特征数量目标控制（默认 250 ±10%） / Feature-Count Target Control (Default 250 ±10%)

`select_features` 默认目标 250 个、上下浮动 10%（225–275），可传
`target_count/tolerance`（CLI `--target-count/--tolerance`，chat 可
`target_count=200 重跑`）。逻辑：硬底线（标签泄露/常数列/缺失>0.8/
PSI>0.5）不可放松；初始阈值 iv_min=0.02、psi_max=0.25、
missing_max=0.6、corr_max=0.9；不足下限按 iv→psi→corr→missing
顺序阶梯放松，每轮用真实筛选计数迭代；超上限先收紧阈值、会跌破
下限则按 IV 排名截断。候选池不足下限（如合成数据 22 个特征）时
自动降级保留初始阈值，报告 `target_met=False`，不硬凑。
调节全过程写进建模报告「特征数量目标调节」章节：目标区间、
初始/最终阈值、每轮动作、各环节淘汰数、最终入选数。
流水线 Step2 同口径（yaml `target_count/tolerance`、
`feat_count_min=225/feat_count_max=275`），Auto-Tune 每轮用真实
`vote_filter` 计数，审计日志落 `feature_count_adjustment.json`。

`select_features` defaults to a target of 250 features with a 10% tolerance (225–275); you can pass `target_count/tolerance` (CLI `--target-count/--tolerance`; in chat, `target_count=200 重跑`). The logic: hard floors (label leakage / constant columns / missing rate >0.8 / PSI >0.5) are never relaxed; initial thresholds are iv_min=0.02, psi_max=0.25, missing_max=0.6, corr_max=0.9; if below the lower bound, thresholds are relaxed stepwise in iv→psi→corr→missing order, iterating each round with the real selection count; if above the upper bound, thresholds are first tightened, and if that would fall below the lower bound, features are truncated by IV ranking. When the candidate pool is smaller than the lower bound (for example, 22 features in the synthetic data), it automatically degrades to keeping the initial thresholds, reports `target_met=False`, and does not pad the count. The whole adjustment process is written into the modeling report's feature-count adjustment section: target range, initial/final thresholds, each round's action, eliminations at each stage, and the final selected count. Pipeline Step2 uses the same caliber (yaml `target_count/tolerance`, `feat_count_min=225/feat_count_max=275`); Auto-Tune counts with the real `vote_filter` each round, and the audit log is written to `feature_count_adjustment.json`.
