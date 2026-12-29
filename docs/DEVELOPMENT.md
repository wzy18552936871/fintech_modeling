# 一级开发文档 / Development

## 模块说明 / Module Overview

| 模块 / Module | 职责 / Responsibility |
|---|---|
| agent/cli.py | 入口、goal 解析、日志、串联 planner/tools/report<br>Entry point, goal parsing, logging, and wiring planner/tools/report together |
| agent/planner.py | 配置推断、阈值管理、阶段自检、重试放宽策略<br>Configuration inference, threshold management, stage self-checks, and retry-relaxation policy |
| agent/tools.py | IV/PSI 计算、快速建模工具、driver 调用<br>IV/PSI calculation, quick modeling tools, and driver invocation |
| agent/report_writer.py | 指标解读与 Markdown 报告<br>Metric interpretation and Markdown reporting |
| scripts/driver.py | 五阶段编排、manifest、断点续跑<br>Five-stage orchestration, manifest, and resume from breakpoints |
| scripts/pipeline_config.py | 配置加载、任务构建、特征推断<br>Configuration loading, task building, and feature inference |
| scripts/step1..5 | EDA / 特征筛选 / 建模 / 评估 / 报告<br>EDA / feature selection / modeling / evaluation / reporting |
| data/make_synthetic.py | 合成信贷数据（可复现 seed）<br>Synthetic credit data (reproducible seed) |

## 开发规范 / Development Standards

- Python >= 3.10，类型注解覆盖 agent/ 新代码；原 scripts 保持最小修复。
  Python >= 3.10; type annotations cover new code in agent/, while the original scripts receive only minimal fixes.
- 格式化 black (line-length 100)，lint ruff (E,F,I,UP,B)，配置在 pyproject.toml。
  Formatting with black (line-length 100) and linting with ruff (E,F,I,UP,B), configured in pyproject.toml.
- 日志用 logging，禁止 print 调试残留在 agent/；异常要带上下文信息。
  Use logging for logs; no leftover print debugging in agent/, and exceptions must carry contextual information.
- 配置与代码分离：阈值进 config/*.yaml，密钥只走环境变量，禁止入库。
  Separate configuration from code: thresholds go in config/*.yaml, secrets come only from environment variables, and secrets must never be committed to the repository.
- 提交规范：Conventional Commits (feat/fix/docs/test/chore)，一事一提交。
  Commit convention: Conventional Commits (feat/fix/docs/test/chore), one concern per commit.
- 版本：语义化版本 SemVer，CHANGELOG 记录破坏性变更。
  Versioning: Semantic Versioning (SemVer), with breaking changes recorded in CHANGELOG.

## 扩展指南 / Extension Guide

1. 新工具：在 agent/tools.py 加函数，签名 (输入数据/配置) -> dict 结果，补单元测试。
   New tool: add a function in agent/tools.py with the signature (input data/configuration) -> dict result, and add unit tests.
2. 新阶段：在 scripts/ 下建 step 目录，在 driver 的 STEP_ORDER 与 _import_step_module 注册。
   New stage: create a step directory under scripts/ and register it in the driver's STEP_ORDER and _import_step_module.
3. LLM Planner：实现与 planner.infer_plan 相同签名的函数，cli 切换注入。
   LLM Planner: implement a function with the same signature as planner.infer_plan and switch the injection in cli.
4. 新数据源：data_config.yaml 的 data_sources 增加一项，labels 池登记标签。
   New data source: add an entry to data_sources in data_config.yaml and register the label in the labels pool.

## 本地开发 / Local Development

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt pytest ruff black
python data/make_synthetic.py
pytest -q && ruff check agent/ data/ tests/
```

## v2 模块说明 / v2 Module Overview

| 模块 / Module | 职责 / Responsibility |
|---|---|
| agent_v2/llm.py | OpenAI 兼容客户端，环境变量配置，无 key 降级<br>OpenAI-compatible client, configured via environment variables, with fallback when no key is set |
| agent_v2/tools_fc.py | FC 工具注册表（Schema+实现，复用 v1 tools/planner）<br>FC tool registry (Schema plus implementation, reusing v1 tools/planner) |
| agent_v2/graph.py | LangGraph 编排：planner/tool_executor/self_check/reviewer<br>LangGraph orchestration: planner/tool_executor/self_check/reviewer |
| agent_v2/rag.py | 知识库切分/向量化/检索问答（TF-IDF 默认，ST 可选）<br>Knowledge-base chunking/vectorization/retrieval QA (TF-IDF by default, ST optional) |
| agent_v2/multi_agent.py | 分析/建模/评审三角色与独立审查规则<br>Three roles—analysis/modeling/review—and independent review rules |
| agent_v2/chat.py | 多轮对话 CLI 与会话记忆<br>Multi-turn chat CLI and session memory |
| agent_v2/prompts.py | Prompt 集中管理与版本<br>Centralized Prompt management and versioning |
| eval/run_eval.py | 效果评测：执行准确率、工具调用正确率<br>Effectiveness evaluation: execution accuracy and tool-call correctness rate |

## v2 开发规范补充 / Additional v2 Development Standards

- 新工具：在 tools_fc._builtin_specs 注册 ToolSpec（Schema+实现），补测试与评测用例。
  New tool: register a ToolSpec (Schema plus implementation) in tools_fc._builtin_specs, and add tests and evaluation cases.
- 改 Prompt：改 prompts.py 并 bump PROMPT_VERSION，在 PROMPT_ENGINEERING.md 记录，跑 eval 对比。
  Changing a Prompt: edit prompts.py, bump PROMPT_VERSION, record the change in PROMPT_ENGINEERING.md, and run eval for comparison.
- 密钥只走环境变量 LLM_API_KEY，禁止写入代码/文档/提交历史。
  Secrets come only from the LLM_API_KEY environment variable and must never be written into code, documentation, or commit history.
- LLM 相关代码必须有无 key 降级路径，保证离线 CI 可跑。
  LLM-related code must have a no-key fallback path so that offline CI can run.
