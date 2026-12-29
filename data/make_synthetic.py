"""Generate synthetic credit-risk data with real signal (no real customer data).

中文：生成带真实信号的合成信用风险数据（不含真实客户数据）。
"""

import os

import numpy as np
import pandas as pd


def make(n=20000, seed=42):
    rng = np.random.default_rng(seed)
    months = pd.period_range("2025-01", periods=12, freq="M").astype(str)
    month = rng.choice(months, n, p=np.linspace(0.6, 1.4, 12) / np.linspace(0.6, 1.4, 12).sum())
    age = rng.integers(21, 65, n)
    income = np.round(rng.lognormal(9.0, 0.55, n), 0)
    debt_ratio = np.clip(rng.beta(2, 5, n), 0, 1)
    credit_hist = rng.integers(0, 240, n)
    inquiries = rng.poisson(1.6, n)
    overdue_hist = rng.poisson(0.35, n)
    utilization = np.clip(rng.beta(2.2, 3.5, n), 0, 1)
    loan_amt = np.round(rng.lognormal(10.2, 0.7, n), 0)
    term = rng.choice([6, 12, 24, 36], n)
    employ_years = np.clip(rng.exponential(4, n), 0, 35).round(1)
    # latent risk score with drift over months (for PSI/OOT)
    # 随月份漂移的潜在风险分数（用于 PSI/OOT）
    midx = pd.Series(month).map({m: i for i, m in enumerate(months)}).values
    drift = 0.03 * midx
    logit = (
        -2.6
        + 1.9 * debt_ratio
        + 0.55 * overdue_hist
        + 0.28 * inquiries
        + 1.5 * utilization
        - 0.012 * credit_hist
        - 0.000006 * income
        - 0.05 * employ_years
        + 0.000004 * loan_amt
        + drift
        + rng.normal(0, 0.9, n)
    )
    p = 1 / (1 + np.exp(-logit))
    target = (rng.random(n) < p).astype(int)
    df = pd.DataFrame(
        {
            "app_date": month,
            "target": target,
            "age": age,
            "income": income,
            "debt_ratio": debt_ratio.round(4),
            "credit_hist_months": credit_hist,
            "inquiries_6m": inquiries,
            "overdue_hist": overdue_hist,
            "utilization": utilization.round(4),
            "loan_amt": loan_amt,
            "term_months": term,
            "employ_years": employ_years,
        }
    )
    for i in range(12):  # extra features, mixed signal/noise
        # 额外特征，信号与噪声混合
        base = rng.normal(0, 1, n)
        if i < 4:
            base = base + 0.6 * logit
        df[f"feat_{i:02d}"] = np.round(base, 4)
    # customer segment 客群 (derived, deterministic): new / mass / affluent
    df["segment"] = np.select(
        [credit_hist < 24, income >= 12000], ["新客", "高价值客"], default="存量客"
    )
    # inject missing values
    # 注入缺失值
    for c in ["income", "utilization", "feat_03"]:
        df.loc[rng.random(n) < 0.04, c] = np.nan
    return df.sort_values("app_date").reset_index(drop=True)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "synthetic_credit.csv")
    df = make()
    df.to_csv(out, index=False)
    print(out, df.shape, f"bad_rate={df.target.mean():.4f}")
