#!/usr/bin/env python3
"""
CredBridge — train + honestly evaluate the credit-risk demo model on
SYNTHETIC data only.

*** SYNTHETIC DATA. NO REAL-WORLD ACCURACY IS CLAIMED. THE MODEL ADVISES;
*** A HUMAN UNDERWRITER DECIDES. IT IS NEVER USED TO AUTO-REJECT. ***

Pipeline (all seeds fixed at 42):
  1. Load synthetic_msme.csv; regenerate it via generate_synthetic.py if absent.
  2. Stratified train/test split (75/25, random_state=42).
  3. Train three models on the training split:
       - dummy_baseline : DummyClassifier(strategy="most_frequent")
       - logistic       : Pipeline(StandardScaler -> LogisticRegression(alpha=1.0,
                          max_iter=5000, random_state=42))  [alpha=1/C, C=1.0]
       - hist_gbm       : HistGradientBoostingClassifier(max_iter=200,
                          learning_rate=0.08, random_state=42)  [sklearn defaults
                          otherwise]
  4. Held-out test metrics per model: ROC AUC, precision, recall, F1
     (threshold 0.5), confusion matrix, Brier score, log loss, and a
     calibration decile table (mean predicted vs observed default rate).
  5. Explainability: logistic regression coefficients (on scaled features)
     and permutation importance (AUC drop, 10 repeats) for the GBM.
  6. Save metrics.json and credit_model.joblib (best test AUC), print all
     metrics to stdout.

Usage:  python train.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import generate_synthetic  # noqa: E402  (same directory)

SEED = 42
TEST_SIZE = 0.25
THRESHOLD = 0.5
DATA_PATH = HERE / "synthetic_msme.csv"
METRICS_PATH = HERE / "metrics.json"
MODEL_PATH = HERE / "credit_model.joblib"
FEATURES = generate_synthetic.FEATURES
TARGET = "defaulted"


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        print("[data] synthetic_msme.csv not found — generating it (seed=42)...")
        generate_synthetic.main()
    df = pd.read_csv(DATA_PATH)
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"dataset missing columns: {missing}")
    return df


def calibration_deciles(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
    """Decile calibration table: mean predicted probability vs observed rate."""
    frame = pd.DataFrame({"y": y_true, "p": y_prob})
    if frame["p"].nunique() <= 1:
        # degenerate model (e.g. dummy baseline): one row covering everything
        return [{
            "bin": "all (constant probability)",
            "n": int(len(frame)),
            "mean_predicted": round(float(frame["p"].mean()), 4),
            "observed_default_rate": round(float(frame["y"].mean()), 4),
        }]
    try:
        frame["bin"] = pd.qcut(frame["p"], q=n_bins, duplicates="drop")
    except ValueError:
        frame["bin"] = pd.cut(frame["p"], bins=n_bins)
    table = (
        frame.groupby("bin", observed=True)
        .agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_default_rate=("y", "mean"))
        .reset_index()
    )
    table["bin"] = table["bin"].map(
        lambda iv: f"({iv.left:.4f}, {iv.right:.4f}]"
    )
    table["mean_predicted"] = table["mean_predicted"].round(4)
    table["observed_default_rate"] = table["observed_default_rate"].round(4)
    return table.to_dict(orient="records")


def evaluate(name: str, model, X_test: pd.DataFrame, y_test: np.ndarray) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= THRESHOLD).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])  # [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = cm.ravel()
    result = {
        "model": name,
        "threshold": THRESHOLD,
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_test, y_prob)), 4),
        "log_loss": round(float(log_loss(y_test, y_prob, labels=[0, 1])), 4),
        "confusion_matrix": {
            "labels": ["non_default", "default"],
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "calibration_deciles": calibration_deciles(y_test, y_prob),
    }
    return result


def main() -> int:
    print("=" * 78)
    print("CredBridge credit-risk demo — SYNTHETIC DATA ONLY (no real-world claims)")
    print("Model ADVISES; a human underwriter decides. Never auto-reject.")
    print("=" * 78)

    df = load_data()
    X = df[FEATURES]
    y = df[TARGET].to_numpy()
    print(f"\n[data] {DATA_PATH.name}: {len(df)} rows, "
          f"default rate = {y.mean():.4f} ({int(y.sum())} defaults)")
    print("[data] SYNTHETIC — generated by generate_synthetic.py (seed=42). "
          "See synthetic_msme.SYNTHETIC.txt and MODEL_CARD.md.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    print(f"[split] stratified 75/25, seed={SEED}: "
          f"train={len(X_train)} (default rate {y_train.mean():.4f}), "
          f"test={len(X_test)} (default rate {y_test.mean():.4f})")

    models = {
        "dummy_baseline": DummyClassifier(strategy="most_frequent", random_state=SEED),
        "logistic": Pipeline([
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(alpha=1.0, max_iter=5000, random_state=SEED)),
        ]),
        "hist_gbm": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, random_state=SEED
        ),
    }

    results: dict[str, dict] = {}
    fitted: dict[str, object] = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted[name] = model
        results[name] = evaluate(name, model, X_test, y_test)

    # --- explainability -------------------------------------------------------
    logreg = fitted["logistic"].named_steps["logreg"]
    lr_coefs = {f: round(float(c), 4) for f, c in zip(FEATURES, logreg.coef_[0])}
    lr_intercept = round(float(logreg.intercept_[0]), 4)

    perm = permutation_importance(
        fitted["hist_gbm"], X_test, y_test,
        scoring="roc_auc", n_repeats=10, random_state=SEED,
    )
    gbm_importance = {
        f: round(float(m), 4)
        for f, m in sorted(
            zip(FEATURES, perm.importances_mean), key=lambda t: -t[1]
        )
    }

    # --- pick best by test AUC --------------------------------------------------
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best = fitted[best_name]
    bundle = {
        "model": best,
        "model_name": best_name,
        "features": FEATURES,
        "target": TARGET,
        "decision_threshold": THRESHOLD,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": "synthetic_msme.csv (SYNTHETIC, seed=42) — not real borrowers",
        "test_roc_auc": results[best_name]["roc_auc"],
        "usage_note": "Decision-support only. A human underwriter must decide; "
                      "never auto-reject on this score.",
    }
    joblib.dump(bundle, MODEL_PATH)

    metrics = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "synthetic_data": True,
        "data_file": DATA_PATH.name,
        "seed": SEED,
        "split": {
            "test_size": TEST_SIZE,
            "stratified": True,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "default_rate_train": round(float(y_train.mean()), 4),
            "default_rate_test": round(float(y_test.mean()), 4),
        },
        "models": results,
        "logistic_coefficients_scaled_features": lr_coefs,
        "logistic_intercept": lr_intercept,
        "hist_gbm_permutation_importance_auc_drop": gbm_importance,
        "best_model_by_test_auc": best_name,
        "notes": [
            "All metrics are on SYNTHETIC data; they are NOT real-world accuracy.",
            "dummy_baseline predicts the majority class (no signal by design).",
            "hist_gbm importances are permutation AUC-drops on the test set "
            "(HistGradientBoostingClassifier has no native feature_importances_).",
            "calibration_deciles: mean predicted probability vs observed default "
            "rate per predicted-probability decile on the held-out test set.",
            "No protected-attribute features (caste/religion/gender) exist in the "
            "data; proxy-fairness on real data is UNMEASURED (see MODEL_CARD.md).",
        ],
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # --- print everything --------------------------------------------------------
    print("\n" + "=" * 78)
    print("HELD-OUT TEST METRICS (threshold 0.5) — SYNTHETIC DATA")
    print("=" * 78)
    header = f"{'model':<16}{'AUC':>8}{'prec':>8}{'recall':>8}{'F1':>8}{'brier':>8}{'logloss':>9}"
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        print(f"{name:<16}{r['roc_auc']:>8.4f}{r['precision']:>8.4f}"
              f"{r['recall']:>8.4f}{r['f1']:>8.4f}{r['brier_score']:>8.4f}"
              f"{r['log_loss']:>9.4f}")

    print("\nConfusion matrices [[TN, FP], [FN, TP]] (test n=%d):" % len(X_test))
    for name, r in results.items():
        cm = r["confusion_matrix"]
        print(f"  {name:<16} TN={cm['tn']:>5}  FP={cm['fp']:>5}  "
              f"FN={cm['fn']:>5}  TP={cm['tp']:>5}")

    print("\nCalibration decile tables (mean predicted vs observed default rate):")
    for name, r in results.items():
        print(f"  --- {name} ---")
        print(f"    {'decile':<28}{'n':>6}{'pred_mean':>11}{'observed':>10}")
        for row in r["calibration_deciles"]:
            print(f"    {row['bin']:<28}{row['n']:>6}"
                  f"{row['mean_predicted']:>11.4f}{row['observed_default_rate']:>10.4f}")

    print("\nLogistic regression coefficients (standardized features):")
    for f, c in sorted(lr_coefs.items(), key=lambda t: -abs(t[1])):
        print(f"  {f:<28}{c:>+8.4f}")
    print(f"  {'intercept':<28}{lr_intercept:>+8.4f}")

    print("\nHistGradientBoosting permutation importance (AUC drop, test set):")
    for f, m in gbm_importance.items():
        print(f"  {f:<28}{m:>8.4f}")

    print(f"\n[best] {best_name} (test AUC {results[best_name]['roc_auc']:.4f}) "
          f"-> saved to {MODEL_PATH.name}")
    print(f"[save] metrics -> {METRICS_PATH.name}")
    print("\nREMINDER: synthetic data only. Human decides; never auto-reject.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
