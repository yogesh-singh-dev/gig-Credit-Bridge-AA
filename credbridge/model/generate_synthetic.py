#!/usr/bin/env python3
"""
CredBridge — SYNTHETIC MSME/gig borrower dataset generator.

*** ALL DATA PRODUCED HERE IS SYNTHETIC. IT DOES NOT DESCRIBE ANY REAL
*** PERSON, BUSINESS, OR LOAN. DO NOT USE FOR REAL CREDIT DECISIONS. ***

Output: synthetic_msme.csv (5000 rows) + sidecar synthetic_msme.SYNTHETIC.txt
Reproducible: numpy default_rng(seed=42). Deterministic given the same
numpy version.

------------------------------------------------------------------------------
SEGMENTS
------------------------------------------------------------------------------
Each row is one borrower applicant:
  - 60% MSME micro-business (segment flag NOT stored in the CSV; it only
    shapes the income/volatility/source-count draws below)
  - 40% gig / freelance worker

------------------------------------------------------------------------------
FEATURES AND DISTRIBUTIONS (drawn in this order from one rng stream)
------------------------------------------------------------------------------
monthly_income_inr        MSME: LogNormal(mu=ln(45000), sigma=0.60)
                          gig : LogNormal(mu=ln(18000), sigma=0.50)
                          clipped to [3000, 500000], rounded to int.
income_sources_count      MSME: categorical {1,2,3} w.p. [0.50,0.35,0.15]
                          gig : categorical {1,2,3,4} w.p. [0.45,0.35,0.15,0.05]
income_volatility_pct     MSME: Gamma(shape=6.0, scale=4.0)   (mean ~24%)
                          gig : Gamma(shape=4.0, scale=7.0)   (mean ~28%)
                          then multiplied by (1 - 0.06*(income_sources-1))
                          (more income sources -> slightly steadier income),
                          clipped to [5, 120], rounded to 1 decimal.
months_active             Gamma(shape=3.0, scale=14.0) (mean ~42),
                          clipped to [1, 120], rounded to int.
                          (months active on the lending platform)
business_age_months       MSME: months_active + Gamma(shape=2.0, scale=6.0)
                          gig : months_active + Gamma(shape=1.0, scale=2.0)
                          clipped to [1, 360], rounded to int.
avg_balance_inr           max(0, monthly_income * savings_ratio * U(1.5, 6.0)
                          + Normal(0, 1000)), rounded to int.
existing_emi_ratio        Beta(2.2, 7.0) (mean ~0.24), clipped to [0, 0.90],
                          rounded to 3 decimals. (monthly EMI / monthly income)
repayment_history_score   clip(585 + 22*(income_sources-1)
                          + 0.0005*monthly_income + 0.30*months_active
                          + Normal(0, 70), 300, 900), rounded to int.
                          (bureau-style score, higher = better)
transaction_count_monthly Poisson(lam = 8 + monthly_income/2500
                          + 4*is_msme), clipped at 0.
savings_ratio             Beta(2.0, 8.0) (mean 0.20), clipped to [0, 0.75],
                          rounded to 3 decimals. (share of income saved)

NO caste / religion / gender / any protected-attribute features are generated
or stored.

------------------------------------------------------------------------------
TARGET: `defaulted` (binary, 1 = defaulted within 12 months)
------------------------------------------------------------------------------
Latent-risk formula. Each feature is standardized over the full generated
population (z = (x - mean) / std, empirical mean/std of the 5000 rows), then:

  latent = -1.45
           - 0.45 * z(monthly_income_inr)
           + 0.55 * z(income_volatility_pct)
           - 0.25 * z(months_active)
           - 0.15 * z(business_age_months)
           - 0.10 * z(income_sources_count)
           + 0.70 * z(existing_emi_ratio)
           - 0.75 * z(repayment_history_score)
           - 0.30 * z(savings_ratio)
           - 0.10 * z(transaction_count_monthly)
           + 0.45 * eps,        eps ~ Normal(0, 1)  (idiosyncratic noise)

  P(defaulted=1) = sigmoid(latent);  labels drawn as Bernoulli(P).

The intercept -1.45 and noise sd 0.45 are tuned so the empirical default rate
lands in roughly the 20-30% range (exact rate printed at generation time and
reported in train.py / metrics.json). These coefficients are arbitrary
design choices for a demo — they are NOT calibrated to any real portfolio.

------------------------------------------------------------------------------
USAGE
------------------------------------------------------------------------------
  python generate_synthetic.py            # writes synthetic_msme.csv + sidecar
  from generate_synthetic import main; df = main()
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 5000
HERE = Path(__file__).resolve().parent
OUT_CSV = HERE / "synthetic_msme.csv"
OUT_SIDECAR = HERE / "synthetic_msme.SYNTHETIC.txt"

FEATURES = [
    "monthly_income_inr",
    "income_volatility_pct",
    "months_active",
    "income_sources_count",
    "avg_balance_inr",
    "existing_emi_ratio",
    "repayment_history_score",
    "business_age_months",
    "transaction_count_monthly",
    "savings_ratio",
]

# Documented latent-risk coefficients (see module docstring).
LATENT_INTERCEPT = -1.45
LATENT_COEFS = {
    "monthly_income_inr": -0.45,
    "income_volatility_pct": +0.55,
    "months_active": -0.25,
    "business_age_months": -0.15,
    "income_sources_count": -0.10,
    "existing_emi_ratio": +0.70,
    "repayment_history_score": -0.75,
    "savings_ratio": -0.30,
    "transaction_count_monthly": -0.10,
}
LATENT_NOISE_SD = 0.45


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n_rows: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    """Generate the synthetic dataset exactly as documented above."""
    rng = np.random.default_rng(seed)

    is_msme = (rng.random(n_rows) < 0.60).astype(np.int64)  # 1=MSME, 0=gig

    # --- income -------------------------------------------------------------
    mu = np.where(is_msme == 1, np.log(45_000.0), np.log(18_000.0))
    sigma = np.where(is_msme == 1, 0.60, 0.50)
    monthly_income = np.exp(rng.normal(mu, sigma))
    monthly_income = np.clip(monthly_income, 3_000.0, 500_000.0).round(0)

    # --- income sources ------------------------------------------------------
    sources = np.where(
        is_msme == 1,
        rng.choice([1, 2, 3], size=n_rows, p=[0.50, 0.35, 0.15]),
        rng.choice([1, 2, 3, 4], size=n_rows, p=[0.45, 0.35, 0.15, 0.05]),
    ).astype(np.int64)

    # --- income volatility ----------------------------------------------------
    vol_msme = rng.gamma(shape=6.0, scale=4.0, size=n_rows)
    vol_gig = rng.gamma(shape=4.0, scale=7.0, size=n_rows)
    volatility = np.where(is_msme == 1, vol_msme, vol_gig)
    volatility = volatility * (1.0 - 0.06 * (sources - 1))
    volatility = np.clip(volatility, 5.0, 120.0).round(1)

    # --- tenure / business age ------------------------------------------------
    months_active = np.clip(rng.gamma(shape=3.0, scale=14.0, size=n_rows), 1, 120).round(0)
    extra_age = np.where(
        is_msme == 1,
        rng.gamma(shape=2.0, scale=6.0, size=n_rows),
        rng.gamma(shape=1.0, scale=2.0, size=n_rows),
    )
    business_age = np.clip(months_active + extra_age, 1, 360).round(0)

    # --- savings / balance / EMI ------------------------------------------------
    savings_ratio = np.clip(rng.beta(2.0, 8.0, size=n_rows), 0.0, 0.75).round(3)
    avg_balance = np.maximum(
        0.0,
        monthly_income * savings_ratio * rng.uniform(1.5, 6.0, size=n_rows)
        + rng.normal(0.0, 1_000.0, size=n_rows),
    ).round(0)
    emi_ratio = np.clip(rng.beta(2.2, 7.0, size=n_rows), 0.0, 0.90).round(3)

    # --- bureau-style repayment score -------------------------------------------
    repay_score = np.clip(
        585.0
        + 22.0 * (sources - 1)
        + 0.0005 * monthly_income
        + 0.30 * months_active
        + rng.normal(0.0, 70.0, size=n_rows),
        300,
        900,
    ).round(0)

    # --- transaction volume -------------------------------------------------------
    tx_lam = 8.0 + monthly_income / 2_500.0 + 4.0 * is_msme
    tx_count = np.maximum(0, rng.poisson(tx_lam)).astype(np.int64)

    df = pd.DataFrame(
        {
            "monthly_income_inr": monthly_income.astype(np.int64),
            "income_volatility_pct": volatility,
            "months_active": months_active.astype(np.int64),
            "income_sources_count": sources,
            "avg_balance_inr": avg_balance.astype(np.int64),
            "existing_emi_ratio": emi_ratio,
            "repayment_history_score": repay_score.astype(np.int64),
            "business_age_months": business_age.astype(np.int64),
            "transaction_count_monthly": tx_count,
            "savings_ratio": savings_ratio,
        }
    )

    # --- target: documented latent-risk formula + noise --------------------------
    z = (df[FEATURES] - df[FEATURES].mean()) / df[FEATURES].std(ddof=0)
    latent = np.full(n_rows, LATENT_INTERCEPT, dtype=float)
    for col, coef in LATENT_COEFS.items():
        latent += coef * z[col].to_numpy()
    latent += LATENT_NOISE_SD * rng.normal(0.0, 1.0, size=n_rows)

    p_default = _sigmoid(latent)
    df["defaulted"] = (rng.random(n_rows) < p_default).astype(np.int64)
    return df


SIDECAR_TEXT = """\
SYNTHETIC DATA — NOT REAL BORROWERS
====================================
File: synthetic_msme.csv
Generated by: generate_synthetic.py (numpy default_rng, seed=42)
Rows: 5000 | Target: `defaulted` (binary), drawn from a documented
latent-risk sigmoid formula + Gaussian noise (see generate_synthetic.py
docstring for every distribution and coefficient).

This dataset contains NO real person, business, or loan. It must never be
used for real credit decisions, and no accuracy measured on it can be
claimed as real-world performance. See MODEL_CARD.md.
"""


def main() -> pd.DataFrame:
    df = generate()
    df.to_csv(OUT_CSV, index=False)
    OUT_SIDECAR.write_text(SIDECAR_TEXT, encoding="utf-8")
    rate = df["defaulted"].mean()
    print(f"[SYNTHETIC] wrote {OUT_CSV} ({len(df)} rows, seed={SEED})")
    print(f"[SYNTHETIC] default rate = {rate:.4f} ({int(df['defaulted'].sum())} defaults)")
    print("[SYNTHETIC] sidecar:", OUT_SIDECAR.name)
    print(df[FEATURES].describe().round(2).to_string())
    return df


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
