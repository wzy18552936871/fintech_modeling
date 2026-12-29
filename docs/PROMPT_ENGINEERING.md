# 提示词工程设计与迭代记录 / Prompt Engineering Design and Iteration Log

Prompt 集中在 agent_v2/prompts.py，版本 PROMPT_VERSION=2.1.0。
改 Prompt 的规矩：改 prompts.py → bump 版本 → 跑 `python eval/run_eval.py`
对比执行准确率/工具调用正确率 → 在本文记录。没有评测对比的 Prompt 改动不合并。

Prompts are centralized in agent_v2/prompts.py, version PROMPT_VERSION=2.1.0.
The rule for changing a Prompt: edit prompts.py → bump the version → run `python eval/run_eval.py`
to compare execution accuracy/tool-call correctness rate → record it in this document. Prompt changes without an evaluation comparison are not merged.

## 设计原则 / Design Principles

1. **角色+职责边界**：每个 Agent 只写自己负责什么、不负责什么
   （分析 Agent 只陈述事实不做建模决策；评审 Agent 只挑毛病不附和）。
   **Role + responsibility boundaries**: each Agent states only what it is responsible for and what it is not responsible for
   (the analysis Agent only states facts and makes no modeling decisions; the review Agent only finds faults and does not go along with others).
2. **骨架顺序写死、偏离要理由**：planner prompt 给出工具默认顺序，
   降低 LLM 乱序调用概率；自检失败重试是唯一常规偏离。
   **Fixed skeleton order, deviations require a reason**: the planner prompt gives the default tool order,
   reducing the chance of the LLM calling tools out of order; retrying after a failed self-check is the only routine deviation.
3. **红线短而硬**：GUARDRAILS 只保留 4 条业务红线并注入每个 Agent。
   护栏写太长会稀释角色指令，模型反而抓不住重点。
   **Short, hard red lines**: GUARDRAILS keeps only 4 business red lines and injects them into every Agent.
   Guardrails that are too long dilute the role instructions, and the model ends up missing the key points.
4. **输出可核查**：要求评审给出严重程度+依据数值、RAG 回答标注来源、
   查不到明说“知识库未覆盖”，把幻觉变成可检测的失败。
   **Verifiable output**: reviews must give severity plus supporting numbers, RAG answers must cite sources, and
   when nothing is found it must say explicitly that the knowledge base does not cover it, turning hallucination into a detectable failure.
5. **参数来源约束**：planner 明确“参数必须来自数据概况或用户要求，
   不得编造列名”，配合工具层参数校验双保险。
   **Parameter-source constraints**: the planner states explicitly that parameters must come from the data profile or the user's requirements and
   column names must not be invented, backed up by parameter validation at the tool layer as a double safeguard.

## 各 Agent Prompt 要点 / Prompt Highlights by Agent

| 智能体 / Agent | 关键设计 / Key Design |
|---|---|
| planner | 工具骨架顺序、一次一个工具、参数不编造<br>Tool skeleton order, one tool at a time, no invented parameters |
| analyst | 只报事实：样本/坏率/IV 前列/PSI 飘红<br>Reports facts only: samples/bad rate/top IV/PSI flags |
| modeler | IV 管区分度、PSI 管稳定、禁止随机切分冒充 OOT、Train/OOT 同报<br>IV for discrimination, PSI for stability, no random splits passed off as OOT, Train/OOT reported together |
| reviewer | 穿越/漂移/过拟合/重要性集中/反常识五查，severity+数值<br>Five checks—leakage/drift/overfitting/importance concentration/counterintuitive direction—with severity plus numbers |
| rag | 只依据检索片段、标来源、未覆盖明说<br>Based only on retrieved passages, cites sources, says explicitly when not covered |
| chat | 引用会话上下文、改参先复述再执行<br>References session context; restates parameter changes before executing them |

## 迭代记录 / Iteration Log

- 2.0.0：v2 初版。五角色 prompt + GUARDRAILS。
  2.0.0: initial v2 release. Five-role prompts + GUARDRAILS.
- 2.1.0：reviewer 增加“反常识方向”审查项与 severity 分级；
  planner 增加参数来源约束。规则降级模式评测 20/20（见 EVALUATION.md）；
  真 LLM 模式待配置 key 后同集对比，记录工具调用正确率变化。
  2.1.0: reviewer gains a "counterintuitive direction" review item and severity grading;
  planner gains parameter-source constraints. Rule-fallback mode evaluation 20/20 (see EVALUATION.md);
  real-LLM mode will be compared on the same set once a key is configured, recording the change in tool-call correctness rate.

## 常见调优手段 / Common Tuning Techniques

- Few-shot：给 1-2 个正确工具调用示例，显著降低参数格式错误。
  Few-shot: giving 1-2 correct tool-call examples markedly reduces parameter format errors.
- 结构化输出：Function Calling 的 JSON Schema 本身就是最强的格式约束，
  比在 prompt 里写“请输出 JSON”可靠。
  Structured output: Function Calling's JSON Schema is itself the strongest format constraint,
  more reliable than writing "please output JSON" in the prompt.
- 温度：决策类任务 temperature=0.1（llm.py 默认），创意类才调高。
  Temperature: temperature=0.1 for decision tasks (the llm.py default), raised only for creative tasks.
- 上下文裁剪：工具观察结果用 summarize_observation 截断后回喂，防上下文爆炸。
  Context trimming: tool observations are truncated with summarize_observation before being fed back, preventing context explosion.
- 失败回喂：工具报错作为 observation 返回给 planner，而不是抛异常终止。
  Failure feedback: tool errors are returned to the planner as an observation rather than raising an exception and terminating.
