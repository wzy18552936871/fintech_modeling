# 代码逐模块讲解 / Code Walkthrough

## agent/cli.py

入口层。解析参数与自然语言 goal（label=/month=/data=），串联 planner→tools→report。
为什么：让用户一句话启动建模，同时保留参数式精确控制。关键取舍：goal 解析用正则而非 LLM，
零依赖、可复现；LLM 版可同接口替换。

Entry layer. It parses arguments and the natural-language goal
(label=/month=/data=) and chains planner→tools→report. Why: it lets the user
start modeling in one sentence while keeping precise parameter-based control.
Key trade-off: goal parsing uses regular expressions rather than an LLM, so
it is zero-dependency and reproducible; an LLM version can replace it behind
the same interface.

## agent/planner.py

决策层。infer_plan 从数据推断特征列（数值列，排除标签/月份/ID）、坏率与缺失率体检；
check_stage 做阶段自检；relax_thresholds 是重试策略（特征全被刷时先放宽 IV）。
为什么规则版先行：风控场景要求可审计，规则决策可解释、可回放。

Decision layer. infer_plan infers feature columns from the data (numeric
columns, excluding label/month/ID) and checks the bad rate and missing rate;
check_stage performs stage self-checks; relax_thresholds is the retry
strategy (relax IV first when all features are filtered out). Why the rule
version comes first: risk-control scenarios require auditability, and rule
decisions are explainable and replayable.

## agent/tools.py

工具层。iv_psi/psi 是纯函数统计工具；quick_model 是快速端到端建模（IV 筛选→
LightGBM 早停→OOT KS/AUC）；run_driver 以子进程调用原五阶段流水线。
为什么子进程：原流水线有 manifest 与全局状态，进程隔离避免污染 Agent 进程，
也便于超时与资源控制。

Tool layer. iv_psi/psi are pure-function statistical tools; quick_model is
fast end-to-end modeling (IV selection → LightGBM early stopping → OOT
KS/AUC); run_driver invokes the original five-stage pipeline as a subprocess.
Why a subprocess: the original pipeline has a manifest and global state, so
process isolation avoids polluting the Agent process and also makes timeout
and resource control easier.

## agent/report_writer.py

解读层。把 KS/AUC 翻译成评级、过拟合判断与上线建议，输出 Markdown。
为什么：指标本身不产生决策，报告必须给出结论与下一步动作。

Interpretation layer. It translates KS/AUC into a rating, an overfitting
judgment, and go-live recommendations, and outputs Markdown. Why: metrics by
themselves do not produce decisions; the report must give conclusions and
next actions.

## scripts/driver.py（原代码，最小修复 / Original code, minimal fixes）

编排层。manifest 契约驱动五阶段，支持全流程/单步/断点续跑，多标签多数据源。
修复记录见 TEST_REPORT：CLI 标签传播、dtype=str 导致数值列变 category、
标签被当特征、IV 为空时 Auto-Tune 崩溃。

Orchestration layer. The manifest contract drives the five stages and
supports the full flow, single steps, and resume from a breakpoint, with
multiple labels and multiple data sources. See TEST_REPORT for the fix log:
CLI label propagation, dtype=str turning numeric columns into category,
labels being treated as features, and Auto-Tune crashing when IV is empty.

## scripts/pipeline_config.py

配置层。YAML 加载、任务构建（get_modeling_tasks）、特征推断、宽表读写。
设计：配置与代码分离，同一流水线适配不同产品线只改 YAML。

Configuration layer. YAML loading, task building (get_modeling_tasks),
feature inference, and wide-table reading/writing. Design: configuration is
separate from code, so adapting the same pipeline to a different product
line only requires changing the YAML.

## scripts/step1_eda

双宽表构建（full 全量 / sampled 采样）+ 缺失率、PSI、相关性、变量画像。
铁律二：统计筛选在采样表上做，速度快且结论稳定。

Dual wide-table construction (full / sampled) plus missing rate, PSI,
correlation, and variable profiles. Iron rule two: statistical selection is
done on the sampled table, which is fast and gives stable conclusions.

## scripts/step2_feature_select

IV 计算 + 投票式筛选（缺失率/PSI/IV/相关性多票通过）+ Auto-Tune 自适应阈值
使入模特征数落入目标区间。为什么投票：单一指标易误杀，多指标共识更稳健。

IV computation + voting-based selection (passing multiple votes across
missing rate/PSI/IV/correlation) + Auto-Tune adaptive thresholds so the
number of modeled features falls within the target range. Why voting: a
single metric easily kills good features by mistake, while multi-metric
consensus is more robust.

## scripts/step3_modeling

按月份切 Train/Valid/OOT，LightGBM + 贝叶斯优化调参。为什么 OOT：
风控模型上线面对的是未来样本，随机切分会高估效果。

Train/Valid/OOT are split by month, with LightGBM + Bayesian optimization
for tuning. Why OOT: a risk model in production faces future samples, and a
random split would overestimate performance.

## scripts/step4_eval / step5_report

分月 KS/AUC、特征重要性、稳定性分析；按模板生成 Excel 结案报告。
为什么 Excel：风控评审与审计的通用交付格式。

Monthly KS/AUC, feature importance, and stability analysis; the Excel
closing report is generated from a template. Why Excel: it is the standard
delivery format for risk review and audit.

## data/make_synthetic.py

合成数据生成器：潜变量 logit 构造真实信号 + 月份漂移，seed 固定可复现。
为什么：无真实数据也能完整演示与回归测试，且不涉及数据合规。

Synthetic data generator: a latent-variable logit constructs real signal
plus month drift, with a fixed seed for reproducibility. Why: it enables a
complete demo and regression testing without real data, and raises no data
compliance issues.

## agent_v2/tools_fc.py（Function Calling 工具层 / Function Calling tool layer）

6 个阶段工具各注册一份 JSON Schema，同一注册表生成 OpenAI FC 格式、
LangChain StructuredTool 与规则直调。为什么：工具定义只写一遍，
换框架/换模型不改工具；状态放 ToolContext，工具参数保持小而可 JSON 化，
这是 LLM 能稳定产出的前提。实现复用 v1 的 IV/PSI 与 planner，不重复造轮子。

Each of the 6 stage tools registers one JSON Schema, and the same registry
generates the OpenAI FC format, LangChain StructuredTools, and direct rule
calls. Why: tool definitions are written only once, so switching frameworks
or models does not change the tools; state lives in ToolContext and tool
parameters stay small and JSON-serializable, which is the precondition for an
LLM to produce them reliably. The implementation reuses the v1 IV/PSI and
planner instead of reinventing the wheel.

## agent_v2/graph.py（LangGraph 编排 / LangGraph orchestration）

planner→tool_executor→self_check 条件边（continue/retry/done/fail）→reviewer。
为什么用状态图而非 while 循环：流程可视化（docs/graph.mmd）、节点可单独测试、
重试路径显式。为什么只让 planner 用 LLM：决策点收敛，执行与审查确定性，
出问题能定位是模型选错工具还是工具本身错。

planner→tool_executor→self_check conditional edges (continue/retry/done/fail)
→reviewer. Why a state graph rather than a while loop: the flow is
visualizable (docs/graph.mmd), nodes can be tested individually, and retry
paths are explicit. Why only the planner uses the LLM: decision points are
concentrated while execution and review stay deterministic, so when
something goes wrong you can tell whether the model picked the wrong tool or
the tool itself is at fault.

## agent_v2/rag.py（RAG）

按 Markdown 标题切分保留引用上下文；默认 TF-IDF 字符 n-gram（中文免分词、
离线可跑），RAG_EMBEDDING=st 时切 sentence-transformers。
为什么默认不用向量模型：自测环境下载重、不可复现；接口隔离后换向量库只改此文件。
回答默认抽取式引用原文，有 LLM 时才合成，防幻觉编造阈值。

It chunks by Markdown headings to preserve citation context; the default is
TF-IDF character n-grams (no Chinese word segmentation needed, runs offline),
and RAG_EMBEDDING=st switches to sentence-transformers. Why no vector model
by default: downloads are heavy in a self-test environment and not
reproducible; with the interface isolated, switching vector stores only
changes this file. Answers quote the original text extractively by default
and are synthesized only when an LLM is present, preventing hallucinated
thresholds.

## agent_v2/multi_agent.py（多智能体 / Multi-agent）

分析/建模/评审三角色各有 system prompt 与确定性实现。评审独立于建模：
查标签泄露嫌疑、PSI 飘红、Train-OOT 差距、重要性集中、标签污染熔断。
为什么要评审 Agent：对应风控的模型风险管理（MRM）二道防线，
也是多智能体在本项目里的真实价值，不是为拆而拆。

The analysis/modeling/review roles each have a system prompt and a
deterministic implementation. Review is independent of modeling: it checks
suspected label leakage, PSI red flags, the Train-OOT gap, importance
concentration, and label-contamination circuit-breaking. Why a reviewer
Agent: it corresponds to the second line of defense in risk model risk
management (MRM), and it is where multi-agent design has real value in this
project, rather than splitting for its own sake.

## agent_v2/chat.py（多轮对话 / Multi-turn dialogue）

会话记忆保存数据/参数/上次结果；意图路由确定性（建模/追问/改参重跑/RAG 问答），
自由问题在有 key 时交 LLM 并注入上下文。为什么先规则路由：高频意图零成本、
可测；LLM 只兜底长尾。

Session memory keeps the data, parameters, and last result; intent routing
is deterministic (modeling/follow-up/change-parameters-and-rerun/RAG Q&A),
and free-form questions go to the LLM with context injected when a key is
present. Why rule routing first: frequent intents are zero-cost and
testable; the LLM only covers the long tail.

## agent_v2/llm.py + prompts.py

OpenAI 兼容客户端，base_url/key/model 全走环境变量，无 key 自动降级规则 Planner。
Prompt 集中管理带版本号，改动必须跑 eval 对比（见 PROMPT_ENGINEERING.md）。

An OpenAI-compatible client; base_url/key/model all come from environment
variables, and without a key it automatically degrades to the rule Planner.
Prompts are managed centrally with version numbers, and any change must be
compared by running eval (see PROMPT_ENGINEERING.md).

## eval/run_eval.py（效果评测 / Effectiveness evaluation）

20 条用例覆盖建模/重试/失败/RAG/多轮；执行准确率看终态，工具调用正确率用
LCS 序列匹配（容忍合法重试、惩罚乱序）。同一评测集可测规则版与真 LLM 版。

The 20 cases cover modeling/retry/failure/RAG/multi-turn; execution accuracy
looks at the final state, and tool-call accuracy uses LCS sequence matching
(tolerating legitimate retries and penalizing out-of-order calls). The same
evaluation set can test both the rule version and the real-LLM version.
