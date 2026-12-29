# 风控建模业务红线与异常处理规范 Risk-Control Modeling Red Lines and Exception Handling Rules

## 1. 绝对红线 Zero Tolerance

- **数据泄露**：严禁将 Target（如是否逾期）及其强衍生特征（如历史逾期次数）作为特征入模。
  **Data leakage**: Never use the target (for example, whether a loan becomes overdue) or features strongly derived from it (for example, the historical count of overdue events) as model features.
- **未来函数**：严禁使用申请时间之后的数据（如贷后表现、催收记录）作为入模特征。
  **Look-ahead bias**: Never use data from after the application time (for example, post-loan performance or collection records) as model features.
- **隐私合规**：严禁在报告中输出身份证明文、手机号明文、银行卡号等 PII 信息，必须脱敏。
  **Privacy compliance**: Never output unmasked PII in reports, such as identity-document numbers, mobile-phone numbers, or bank-card numbers; such information must be masked.

## 2. 异常值处理规范 Outlier Handling Rules

- **极端长尾**：对于金额类变量（如收入、负债），若 99% 分位点值 > 100 倍中位数，必须进行 Log1p 变换或截断处理，禁止直接入模。
  **Extreme long tails**: For monetary variables (for example, income or debt), if the 99th-percentile value is more than 100 times the median, apply a Log1p transformation or clipping; do not feed the raw variable into the model.
- **双峰分布**：若连续变量呈现明显双峰（如年龄：20 岁和 50 岁两个峰值），必须拆分为两个二值特征或进行分箱 WOE 编码，禁止直接作为连续变量入模。
  **Bimodal distributions**: If a continuous variable is clearly bimodal (for example, age peaks at 20 and 50), split it into two binary features or apply binned WOE encoding; do not use it directly as a continuous variable.

## 3. 主动熔断机制 Proactive Circuit Breakers

- **PSI 飘红**：若 EDA 阶段发现任一核心特征 PSI > 0.25，或整体样本 PSI > 0.1，立即暂停建模，输出《数据异常预警报告》。
  **PSI breach**: If EDA finds PSI > 0.25 for any core feature, or overall sample PSI > 0.1, pause modeling immediately and produce a Data Anomaly Alert Report.
- **标签污染**：若正样本（坏样本）占比 < 0.05% 或 > 30%，立即暂停，提示用户检查标签定义或样本抽样逻辑。
  **Label contamination**: If positive (bad) samples account for < 0.05% or > 30% of the sample, pause immediately and ask the user to check the label definition or sampling logic.

## 4. 业务解释性要求 Business Interpretability Requirements

- **单调性**：评分卡或规则引擎中的特征分箱，必须保证 WOE 值单调递增或递减。若出现非单调，必须合并相邻箱或重新分箱。
  **Monotonicity**: Feature bins in a scorecard or rule engine must have monotonically increasing or decreasing WOE values. If monotonicity is violated, merge adjacent bins or re-bin the feature.
- **业务逻辑**：若模型显示“负债越高，违约概率越低”等反常识结论，必须触发人工复核，禁止自动上线。
  **Business logic**: If the model produces counter-intuitive conclusions such as "higher debt means lower default probability", trigger manual review and do not deploy automatically.
