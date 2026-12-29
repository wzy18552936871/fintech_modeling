<div align="center">

# FinTech Risk Agent

**Dual-engine credit risk modeling agent: rules guarantee the floor, the LLM raises the ceiling.**

[English](#english) | [简体中文](#简体中文) | [繁體中文](#繁體中文)

</div>

---

## English

### Highlights

- **Dual engine**: v1 deterministic rule engine (`agent/`) for auditable, offline, zero-cost runs; v2 LLM engine (`agent_v2/`) for natural-language planning, knowledge-base Q&A, and multi-turn dialogue. No LLM key set → automatic fallback to v1, no interruption.
- **End-to-end pipeline**: EDA → IV/PSI feature selection → LightGBM with Bayesian tuning → strict out-of-time (OOT) validation by month → Markdown interpretation report + multi-sheet Excel workbook (overview / by-month / by-segment / by-month-x-segment KS/AUC, each sheet with Train/Test/OOT; segment column via --segment-col or detected by name), with self-check, failure retry, and an independent reviewer.
- **Feature-count target control**: default target 250 features ±10% (225–275), configurable via `--target-count/--tolerance`. Thresholds relax in ladder order IV → PSI → correlation → missing rate with a real recount each round; hard floors never relax (label leakage, constant columns, missing rate > 0.8, PSI > 0.5); if the candidate pool is too small the report states `target_met=False` instead of padding. Deterministic code, not an LLM.
- **Explicit label/month**: `label_cols` (multiple allowed) and `month_col` must be specified; otherwise an error lists candidates — never silently guessed. Each label independently selects features, trains, and evaluates; other label columns are excluded from features.
- **Hybrid-retrieval RAG**: documents chunked by heading, embedded with bge-m3 into Qdrant (self-hostable); vector + BM25 rankings fused by weighted RRF (2:1, 20 candidates each), reranked, top_k=4 answers with citations; unreachable vector store → offline TF-IDF fallback.
- **Human-in-the-loop**: side-effect tools (`train_model`, `generate_report`) can require approval before execution (callback or LangGraph `interrupt()`/`resume()`), decisions kept in an audit log. Off by default.
- **Multi-agent orchestration**: serial analysis → modeling → review; the reviewer checks label leakage, PSI stability, Train–OOT gap, importance concentration, and label contamination with deterministic rules.
- **Token accounting**: prompt/completion/total tokens recorded per case and per step for cost reconciliation.

Design principle: **the LLM only handles intent, planning, and explanation; execution and threshold adjustment are deterministic code** — reproducible and auditable.

### Quick Start

```bash
pip install -r requirements.txt
python data/make_synthetic.py        # synthetic data, fixed seed

# v1 rule engine: label/month must be explicit
python -m agent.cli --data data/synthetic_credit.csv \
    --label-cols target --month-col app_date

# multi-label example (each label modeled independently)
python -m agent.cli --data your_data.csv \
    --label-cols p3m2,p4m2 --month-col app_date \
    --target-count 250 --tolerance 0.10

# Bayesian tuning runs by default per label (config/model_param_thresholds.yaml:
# 5 rounds x (10 random + 30 Bayesian) trials; --no-tune for fixed params,
# --tune-runs/--tune-init/--tune-iter to shrink the budget)

# v2 multi-turn chat (rule fallback without a key)
python -m agent_v2.chat

# evaluation
python eval/run_eval.py
```

Docker: `docker build -t fintech-risk-agent . && docker run fintech-risk-agent`

### Architecture

```
CLI / multi-turn chat
      │
      ▼
LangGraph state graph (AgentState passed between nodes)
  planner ──► human_confirm ──► tool_executor ──► self_check ──► reviewer
     ▲                              │                  │
     └──────── retry loop (conditional edge) ◄───────┘
      │
      ▼
Tool layer (Function Calling JSON Schema registry)
  EDA · IV/PSI · feature selection · training · evaluation · reporting
      │
      ▼
Five-stage pipeline scripts/ (manifest contract, resumable)
  Step1 EDA → Step2 Selection → Step3 Modeling → Step4 Evaluation → Step5 Report
```

| | v1 Rule engine `agent/` | v2 LLM engine `agent_v2/` |
|---|---|---|
| Positioning | Deterministic, auditable, offline, zero-cost | Natural-language planning, RAG Q&A, multi-turn dialogue |
| Decision | Rule planner + threshold self-check/retry | LangGraph: planner → human confirmation → tools → self-check → review |
| Fallback | — | Falls back to v1 when no LLM key is set |

Layout: `agent/` v1 engine · `agent_v2/` v2 engine · `scripts/` five-stage pipeline · `config/` thresholds · `references/` RAG knowledge base · `eval/` 20 evaluation cases · `tests/` pytest (runs with zero credentials) · `data/` synthetic data generator · `docs/` documentation.

### Configuration

This repository presets **no endpoint address, service address, model name, or key**: every default in code is empty, and every variable in `.env.example` is empty after the equals sign. It runs unfilled (rule engine + offline TF-IDF). To connect a real LLM or vector store, copy `.env.example` to `.env` in the project root and fill values after the equals signs (no spaces), or set system / PyCharm environment variables (they take precedence over `.env`). `.env` is gitignored — never share a filled-in copy.

| Variable | What to write | When empty |
|---|---|---|
| `LLM_BASE_URL` | Address of your LLM interface (OpenAI-compatible, given by the provider) | LLM off, rule fallback |
| `LLM_API_KEY` | Your key for that interface | LLM off, rule fallback |
| `LLM_MODEL` | Model name available to your account (tool calling recommended) | LLM off, rule fallback |
| `LLM_TIMEOUT` | Per-request timeout, seconds | 300 |
| `LLM_TEMPERATURE` | Sampling temperature | 0.1 |
| `RAG_BACKEND` | Set `qdrant` to enable vector-store retrieval | Offline TF-IDF |
| `QDRANT_URL` | Your own Qdrant service address | TF-IDF fallback |
| `OLLAMA_URL` | Your own Ollama service address | TF-IDF fallback |
| `OLLAMA_EMBED_MODEL` | Embedding model name | `bge-m3` |
| `QDRANT_COLLECTION` | Qdrant collection name | `fintech_risk_kb` |
| `RAG_HYBRID` | `1` on (vector + BM25 fusion), `0` off | On |
| `RAG_RERANK` | `1` on, `0` off | On |
| `RAG_RERANK_MODEL` | Optional cross-encoder reranking model | Explainable heuristic reranking |
| `RAG_ST_MODEL` | Optional sentence-transformers model for `RAG_BACKEND=st` | Built-in default |
| `AGENT_REQUIRE_CONFIRMATION` | `1` requires approval before side-effect tools | Off |
| `PYPC_PYTHON` | Optional fallback Python interpreter path with pyarrow | Not switched |

All three LLM variables must be filled to enable the LLM; any empty one means v1 rules. The vector backend needs `RAG_BACKEND=qdrant` plus both addresses; otherwise TF-IDF fallback. `verify_rag.py` checks reachability without printing addresses. Never expose a passwordless Qdrant service to the public internet.

### Evaluation

20 cases: 12 modeling + 1 retry + 1 failure handling + 4 RAG + 2 multi-turn. Two bases, reported separately:

| Basis | Result | Notes |
|---|---|---|
| Rule mode (offline self-test) | **20/20**, execution/tool calls 100%/100% | Reproducible without a key |
| Real LLM | **19/20**, execution accuracy **95%**, tool-call accuracy **99%** | OpenAI-compatible LLM + Qdrant/bge-m3 RAG (122 chunks); all 98 LLM calls succeeded |

The only real-LLM failure is `retry-01`: modeling completed (OOT AUC 0.7641 / KS 0.4196) but the expected self-check retry did not trigger. Hybrid retrieval has no quantitative Recall@k comparison yet; no improvement percentage is claimed.

### Docs

[Architecture](docs/ARCHITECTURE.md) · [Development](docs/DEVELOPMENT.md) · [User Guide](docs/USER_GUIDE.md) · [Code Walkthrough](docs/CODE_WALKTHROUGH.md) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Evaluation](docs/EVALUATION.md) · [Test Report](docs/TEST_REPORT.md) · [Prompt Engineering](docs/PROMPT_ENGINEERING.md)

No real customer data is included; demo data is synthetic (20,000 rows × 24 columns, fixed seed) and metrics on it are self-test results only. License: MIT.

---

## 简体中文

### 亮点

- **双引擎**：v1 规则引擎（`agent/`）确定性、可审计、离线、零成本；v2 LLM 引擎（`agent_v2/`）自然语言规划、知识库问答、多轮对话。无 LLM key 时自动回退 v1，不中断。
- **端到端流水线**：EDA → IV/PSI 特征筛选 → LightGBM + 贝叶斯调参 → 严格按月份 OOT 验证 → Markdown 解读报告 + 多 sheet Excel（总览/分月/分客群/分月分客群 KS/AUC，每 sheet 含 Train/Test/OOT；客群列 --segment-col 指定或按列名识别），带自检、失败重试与独立评审。
- **特征数量目标控制**：默认目标 250 个 ±10%（225–275），`--target-count/--tolerance` 可配置。阈值按 IV → PSI → 相关性 → 缺失率阶梯放松、每轮真实计数；硬底线永不放松（标签泄露、常数列、缺失率 > 0.8、PSI > 0.5）；候选池不足时报告明确写 `target_met=False`，不硬凑。确定性代码，不用 LLM。
- **label/month 显式指定**：`label_cols`（可多列）与 `month_col` 必须明确指定，未指定报错并列候选，绝不静默猜测。多 label 每组独立筛选、训练、评估，其他 label 列排除出特征。
- **混合检索 RAG**：文档按标题切块，bge-m3 向量化存入 Qdrant（可自托管）；向量 + BM25 排名经 RRF 加权融合（2:1，双路候选池各 20）后重排，top_k=4 带出处回答；向量库不可达自动降级离线 TF-IDF。
- **人工确认**：副作用工具（`train_model`、`generate_report`）执行前可要求批准（回调或 LangGraph `interrupt()`/`resume()`），决策留审计日志。默认关。
- **多智能体编排**：数据分析 → 建模 → 评审串行；评审以确定性规则检查标签泄露、PSI 稳定性、Train–OOT 差距、重要性集中与标签污染。
- **Token 统计**：逐 case、逐 step 记录 prompt/completion/total tokens，便于成本对账。

设计原则：**LLM 只做意图理解、规划与解释；执行与阈值调节由确定性代码完成**，结果可复现、可审计。

### 快速开始

```bash
pip install -r requirements.txt
python data/make_synthetic.py        # 生成合成数据（固定 seed）

# v1 规则引擎：label/month 必须显式指定
python -m agent.cli --data data/synthetic_credit.csv \
    --label-cols target --month-col app_date

# 多 label 示例（每组独立建模）
python -m agent.cli --data your_data.csv \
    --label-cols p3m2,p4m2 --month-col app_date \
    --target-count 250 --tolerance 0.10

# 默认每 label 跑贝叶斯调参（config/model_param_thresholds.yaml：
# 5 轮 ×（随机 10 + 贝叶斯 30）次；--no-tune 用固定参数，
# --tune-runs/--tune-init/--tune-iter 可缩小预算）

# v2 多轮对话（无 key 自动规则降级）
python -m agent_v2.chat

# 效果评测
python eval/run_eval.py
```

Docker：`docker build -t fintech-risk-agent . && docker run fintech-risk-agent`

### 架构

```
CLI / 多轮对话
      │
      ▼
LangGraph 状态图（AgentState 工单在节点间传递）
  planner ──► human_confirm ──► tool_executor ──► self_check ──► reviewer
     ▲                              │                  │
     └──────── 失败重试（条件边回路）◄──────────────────┘
      │
      ▼
工具层（Function Calling JSON Schema 注册表）
  EDA · IV/PSI 计算 · 特征筛选 · 训练 · 评估 · 报告
      │
      ▼
五阶段流水线 scripts/（manifest 契约、断点续跑）
  Step1 EDA → Step2 筛选 → Step3 建模 → Step4 评估 → Step5 报告
```

| | v1 规则引擎 `agent/` | v2 LLM 引擎 `agent_v2/` |
|---|---|---|
| 定位 | 确定性、可审计、离线、零成本 | 自然语言规划、RAG 问答、多轮对话 |
| 决策 | 规则规划器 + 阈值自检重试 | LangGraph：规划 → 人工确认 → 工具执行 → 自检 → 评审 |
| 降级 | — | 无 LLM key 时自动回退 v1 |

目录：`agent/` v1 引擎 · `agent_v2/` v2 引擎 · `scripts/` 五阶段流水线 · `config/` 阈值配置 · `references/` RAG 知识库 · `eval/` 20 条评测集 · `tests/` pytest（零凭证可跑）· `data/` 合成数据生成器 · `docs/` 文档。

### 配置

本仓库**不预置任何接口地址、服务地址、模型名或密钥**：代码默认值全部为空，`.env.example` 每个变量等号后面也都是空的。不填也能跑（规则引擎 + 离线 TF-IDF）。要接真实大模型或向量库，把项目根 `.env.example` 复制为 `.env`，在等号后面填值（不要留空格）；或用系统 / PyCharm 环境变量（优先于 `.env`）。`.env` 已被 gitignore 忽略，填好的不要外传。

| 变量 | 写什么 | 留空时 |
|---|---|---|
| `LLM_BASE_URL` | 你所用大模型接口的地址（OpenAI 兼容，由接口提供方给出） | 不启用 LLM，规则降级 |
| `LLM_API_KEY` | 你在该接口的密钥 | 不启用 LLM，规则降级 |
| `LLM_MODEL` | 你的账号可用的模型名（建议支持工具调用） | 不启用 LLM，规则降级 |
| `LLM_TIMEOUT` | 单次请求超时秒数 | 300 |
| `LLM_TEMPERATURE` | 采样温度 | 0.1 |
| `RAG_BACKEND` | 填 `qdrant` 启用向量库检索 | 离线 TF-IDF |
| `QDRANT_URL` | 你自己的 Qdrant 服务地址 | TF-IDF 回退 |
| `OLLAMA_URL` | 你自己的 Ollama 服务地址 | TF-IDF 回退 |
| `OLLAMA_EMBED_MODEL` | 向量化模型名 | `bge-m3` |
| `QDRANT_COLLECTION` | Qdrant 集合名 | `fintech_risk_kb` |
| `RAG_HYBRID` | `1` 开（向量+BM25 融合）、`0` 关 | 开 |
| `RAG_RERANK` | `1` 开、`0` 关 | 开 |
| `RAG_RERANK_MODEL` | 可选 cross-encoder 重排模型名 | 可解释启发式重排 |
| `RAG_ST_MODEL` | 可选，`RAG_BACKEND=st` 时的模型名 | 内置默认 |
| `AGENT_REQUIRE_CONFIRMATION` | `1` 开（副作用工具执行前需批准） | 关 |
| `PYPC_PYTHON` | 可选，带 pyarrow 的备用 Python 解释器路径 | 不切换 |

LLM 三项必须都填才启用大模型，任一为空自动用 v1 规则。向量后端需 `RAG_BACKEND=qdrant` 且两个地址都填，否则 TF-IDF 回退。`verify_rag.py` 可验证地址可达（不打印地址）。无密码的 Qdrant 切勿映射到公网。

### 评测口径

评测集 20 条：12 建模 + 1 重试 + 1 失败处理 + 4 RAG + 2 多轮对话。两个口径分开报：

| 口径 | 结果 | 说明 |
|---|---|---|
| 规则模式（离线自测） | **20/20**，执行/工具调用 100%/100% | 无 key 可复现 |
| 真实 LLM | **19/20**，执行准确率 **95%**，工具调用正确率 **99%** | OpenAI 兼容大模型 + Qdrant/bge-m3 RAG（122 知识块），98 次 LLM 调用全成功 |

真实 LLM 唯一失败 `retry-01`：建模完成（OOT AUC 0.7641 / KS 0.4196），但预期的自检重试未触发。混合检索目前无 Recall@k 量化对比，不宣称提升百分比。

### 文档索引

[架构设计](docs/ARCHITECTURE.md) · [开发文档](docs/DEVELOPMENT.md) · [使用文档](docs/USER_GUIDE.md) · [代码讲解](docs/CODE_WALKTHROUGH.md) · [排查手册](docs/TROUBLESHOOTING.md) · [评测体系](docs/EVALUATION.md) · [测试报告](docs/TEST_REPORT.md) · [Prompt 工程](docs/PROMPT_ENGINEERING.md)

不含真实客户数据；演示数据为合成数据（20,000 行 × 24 列，固定种子），其上指标仅为自测结果。许可证：MIT。

---

## 繁體中文

### 亮點

- **雙引擎**：v1 規則引擎（`agent/`）確定性、可稽核、離線、零成本；v2 LLM 引擎（`agent_v2/`）自然語言規劃、知識庫問答、多輪對話。無 LLM key 時自動回退 v1，不中斷。
- **端到端流水線**：EDA → IV/PSI 特徵篩選 → LightGBM + 貝葉斯調參 → 嚴格按月份 OOT 驗證 → Markdown 解讀報告 + 多 sheet Excel（總覽/分月/分客群/分月分客群 KS/AUC，每 sheet 含 Train/Test/OOT；客群列 --segment-col 指定或按列名識別），帶自檢、失敗重試與獨立評審。
- **特徵數量目標控制**：預設目標 250 個 ±10%（225–275），`--target-count/--tolerance` 可設定。閾值按 IV → PSI → 相關性 → 缺失率階梯放寬、每輪真實計數；硬底線永不放寬（標籤洩漏、常數欄、缺失率 > 0.8、PSI > 0.5）；候選池不足時報告明確寫 `target_met=False`，不硬湊。確定性程式碼，不用 LLM。
- **label/month 明確指定**：`label_cols`（可多欄）與 `month_col` 必須明確指定，未指定報錯並列候選，絕不默默猜測。多 label 每組獨立篩選、訓練、評估，其他 label 欄排除出特徵。
- **混合檢索 RAG**：文件按標題切塊，bge-m3 向量化存入 Qdrant（可自架）；向量 + BM25 排名經 RRF 加權融合（2:1，雙路候選池各 20）後重排，top_k=4 帶出處回答；向量庫不可達自動降級離線 TF-IDF。
- **人工確認**：副作用工具（`train_model`、`generate_report`）執行前可要求批准（回呼或 LangGraph `interrupt()`/`resume()`），決策留稽核日誌。預設關閉。
- **多智慧體編排**：資料分析 → 建模 → 評審串行；評審以確定性規則檢查標籤洩漏、PSI 穩定性、Train–OOT 差距、重要性集中與標籤污染。
- **Token 統計**：逐 case、逐 step 記錄 prompt/completion/total tokens，便於成本對帳。

設計原則：**LLM 只做意圖理解、規劃與解釋；執行與閾值調節由確定性程式碼完成**，結果可重現、可稽核。

### 快速開始

```bash
pip install -r requirements.txt
python data/make_synthetic.py        # 產生合成資料（固定 seed）

# v1 規則引擎：label/month 必須明確指定
python -m agent.cli --data data/synthetic_credit.csv \
    --label-cols target --month-col app_date

# 多 label 範例（每組獨立建模）
python -m agent.cli --data your_data.csv \
    --label-cols p3m2,p4m2 --month-col app_date \
    --target-count 250 --tolerance 0.10

# 預設每 label 跑貝葉斯調參（config/model_param_thresholds.yaml：
# 5 輪 ×（隨機 10 + 貝葉斯 30）次；--no-tune 用固定參數，
# --tune-runs/--tune-init/--tune-iter 可縮小預算）

# v2 多輪對話（無 key 自動規則降級）
python -m agent_v2.chat

# 效果評測
python eval/run_eval.py
```

Docker：`docker build -t fintech-risk-agent . && docker run fintech-risk-agent`

### 架構

```
CLI / 多輪對話
      │
      ▼
LangGraph 狀態圖（AgentState 工單在節點間傳遞）
  planner ──► human_confirm ──► tool_executor ──► self_check ──► reviewer
     ▲                              │                  │
     └──────── 失敗重試（條件邊回路）◄──────────────────┘
      │
      ▼
工具層（Function Calling JSON Schema 註冊表）
  EDA · IV/PSI 計算 · 特徵篩選 · 訓練 · 評估 · 報告
      │
      ▼
五階段流水線 scripts/（manifest 契約、斷點續跑）
  Step1 EDA → Step2 篩選 → Step3 建模 → Step4 評估 → Step5 報告
```

| | v1 規則引擎 `agent/` | v2 LLM 引擎 `agent_v2/` |
|---|---|---|
| 定位 | 確定性、可稽核、離線、零成本 | 自然語言規劃、RAG 問答、多輪對話 |
| 決策 | 規則規劃器 + 閾值自檢重試 | LangGraph：規劃 → 人工確認 → 工具執行 → 自檢 → 評審 |
| 降級 | — | 無 LLM key 時自動回退 v1 |

目錄：`agent/` v1 引擎 · `agent_v2/` v2 引擎 · `scripts/` 五階段流水線 · `config/` 閾值設定 · `references/` RAG 知識庫 · `eval/` 20 條評測集 · `tests/` pytest（零憑證可跑）· `data/` 合成資料產生器 · `docs/` 文件。

### 設定

本倉庫**不預置任何介面位址、服務位址、模型名或金鑰**：程式碼預設值全部為空，`.env.example` 每個變數等號後面也都是空的。不填也能跑（規則引擎 + 離線 TF-IDF）。要接真實大模型或向量庫，把專案根目錄 `.env.example` 複製為 `.env`，在等號後面填值（不要留空格）；或用系統 / PyCharm 環境變數（優先於 `.env`）。`.env` 已被 gitignore 忽略，填好的不要外傳。

| 變數 | 寫什麼 | 留空時 |
|---|---|---|
| `LLM_BASE_URL` | 你所用大模型介面的位址（OpenAI 相容，由介面提供方給出） | 不啟用 LLM，規則降級 |
| `LLM_API_KEY` | 你在該介面的金鑰 | 不啟用 LLM，規則降級 |
| `LLM_MODEL` | 你的帳號可用的模型名（建議支援工具呼叫） | 不啟用 LLM，規則降級 |
| `LLM_TIMEOUT` | 單次請求逾時秒數 | 300 |
| `LLM_TEMPERATURE` | 採樣溫度 | 0.1 |
| `RAG_BACKEND` | 填 `qdrant` 啟用向量庫檢索 | 離線 TF-IDF |
| `QDRANT_URL` | 你自己的 Qdrant 服務位址 | TF-IDF 回退 |
| `OLLAMA_URL` | 你自己的 Ollama 服務位址 | TF-IDF 回退 |
| `OLLAMA_EMBED_MODEL` | 向量化模型名 | `bge-m3` |
| `QDRANT_COLLECTION` | Qdrant 集合名 | `fintech_risk_kb` |
| `RAG_HYBRID` | `1` 開（向量+BM25 融合）、`0` 關 | 開 |
| `RAG_RERANK` | `1` 開、`0` 關 | 開 |
| `RAG_RERANK_MODEL` | 可選 cross-encoder 重排模型名 | 可解釋啟發式重排 |
| `RAG_ST_MODEL` | 可選，`RAG_BACKEND=st` 時的模型名 | 內置預設 |
| `AGENT_REQUIRE_CONFIRMATION` | `1` 開（副作用工具執行前需批准） | 關 |
| `PYPC_PYTHON` | 可選，帶 pyarrow 的備用 Python 直譯器路徑 | 不切換 |

LLM 三項必須都填才啟用大模型，任一為空自動用 v1 規則。向量後端需 `RAG_BACKEND=qdrant` 且兩個位址都填，否則 TF-IDF 回退。`verify_rag.py` 可驗證位址可達（不列印位址）。無密碼的 Qdrant 切勿映射到公網。

### 評測口徑

評測集 20 條：12 建模 + 1 重試 + 1 失敗處理 + 4 RAG + 2 多輪對話。兩個口徑分開報：

| 口徑 | 結果 | 說明 |
|---|---|---|
| 規則模式（離線自測） | **20/20**，執行/工具呼叫 100%/100% | 無 key 可重現 |
| 真實 LLM | **19/20**，執行準確率 **95%**，工具呼叫正確率 **99%** | OpenAI 相容大模型 + Qdrant/bge-m3 RAG（122 知識塊），98 次 LLM 呼叫全成功 |

真實 LLM 唯一失敗 `retry-01`：建模完成（OOT AUC 0.7641 / KS 0.4196），但預期的自檢重試未觸發。混合檢索目前無 Recall@k 量化對比，不宣稱提升百分比。

### 文件索引

[架構設計](docs/ARCHITECTURE.md) · [開發文件](docs/DEVELOPMENT.md) · [使用文件](docs/USER_GUIDE.md) · [程式碼講解](docs/CODE_WALKTHROUGH.md) · [排查手冊](docs/TROUBLESHOOTING.md) · [評測體系](docs/EVALUATION.md) · [測試報告](docs/TEST_REPORT.md) · [Prompt 工程](docs/PROMPT_ENGINEERING.md)

不含真實客戶資料；示範資料為合成資料（20,000 列 × 24 欄，固定種子），其上指標僅為自測結果。授權條款：MIT。
