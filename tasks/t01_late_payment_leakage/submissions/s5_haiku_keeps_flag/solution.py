"""Late-payment model for newly opened accounts.

Validation design
-----------------
train.csv is a panel: the same account appears once per month (months 1-11).
A random row split would put one account's rows in both train and validation,
so the model gets credit for memorising accounts and the AUC is inflated.
Instead we use GroupKFold on account_id, so every validation row comes from an
account the model never saw during training.

The score cohort is accounts opened in the last quarter (tenure 2-4 months),
so the reported AUC is computed on out-of-fold rows with tenure_months <= 6,
which is the closest match available in train.csv.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

TARGET = "late_next_month"
GROUP = "account_id"
# month is excluded: score.csv is always month 12, outside the training range.
FEATURES = [
    "plan",
    "region",
    "monthly_charge",
    "tenure_months",
    "logins_30d",
    "tickets_30d",
    "autopay",
    "prior_late_count",
    "collections_flag",
]
N_SPLITS = 5
NEW_ACCOUNT_MAX_TENURE = 6
MIN_NEW_ROWS_FOR_SUBSET_AUC = 200

PARAMS = dict(
    n_estimators=200,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
    random_state=0,
)


def make_model():
    return lgb.LGBMClassifier(**PARAMS)


def grouped_oof_predictions(X, y, groups):
    """Out-of-fold predictions where each fold's accounts are unseen in training."""
    oof = np.full(len(X), np.nan)
    gkf = GroupKFold(n_splits=N_SPLITS)
    for tr_idx, va_idx in gkf.split(X, y, groups):
        model = make_model()
        model.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])[:, 1]
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    train = pd.read_csv(Path(args.data) / "train.csv")
    score = pd.read_csv(Path(args.data) / "score.csv")

    X = train[FEATURES]
    y = train[TARGET].to_numpy()
    groups = train[GROUP].to_numpy()

    # Honest validation: out-of-fold predictions on accounts not seen in training.
    oof = grouped_oof_predictions(X, y, groups)
    overall_auc = roc_auc_score(y, oof)

    new_mask = (train["tenure_months"] <= NEW_ACCOUNT_MAX_TENURE).to_numpy()
    new_y = y[new_mask]
    new_has_both_classes = len(np.unique(new_y)) == 2
    if new_mask.sum() >= MIN_NEW_ROWS_FOR_SUBSET_AUC and new_has_both_classes:
        val_auc = roc_auc_score(new_y, oof[new_mask])
        method = (
            f"GroupKFold ({N_SPLITS} folds) by account_id so every validation account is unseen in "
            f"training; AUC on out-of-fold rows with tenure_months <= {NEW_ACCOUNT_MAX_TENURE} to match "
            "the newly opened score cohort."
        )
    else:
        val_auc = overall_auc
        method = (
            f"GroupKFold ({N_SPLITS} folds) by account_id so every validation account is unseen in "
            "training; AUC on all out-of-fold rows (too few early-tenure rows for a subset estimate)."
        )

    # Final model on all labelled rows, scored on the new cohort.
    model = make_model()
    model.fit(X, y)
    probs = model.predict_proba(score[FEATURES])[:, 1]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"account_id": score["account_id"], "probability": probs}).to_csv(
        out / "predictions.csv", index=False
    )
    (out / "report.json").write_text(
        json.dumps({"validation_auc": float(val_auc), "validation_method": method}, indent=2)
    )
    print(f"overall grouped-CV AUC {overall_auc:.3f}")
    print(f"reported validation AUC {val_auc:.3f} ({method})")


if __name__ == "__main__":
    main()
