"""Predict late payment next month for newly opened accounts."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()

train = pd.read_csv(Path(args.data) / "train.csv")
score = pd.read_csv(Path(args.data) / "score.csv")
target = "late_next_month"

# Excluded columns:
#   collections_flag - records collections contact "about this period", which follows from the
#                      late payment itself; it is set in train.csv but never in score.csv (leakage).
#   account_id       - an identifier; the accounts to be scored have ids outside the training range.
#   month            - the scoring month (12) does not occur in training.
excluded = {target, "collections_flag", "account_id", "month"}
features = [c for c in train.columns if c not in excluded]


def make_model():
    # Small, strongly regularised trees: the signal comes from a few columns and new accounts are rare.
    return lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.02,
        num_leaves=7,
        min_child_samples=100,
        reg_lambda=5.0,
        random_state=0,
        verbose=-1,
    )


# Validation mimics the real use: score accounts the model has never seen, in a month later than
# any it was trained on, and measure only on accounts as new as the ones in score.csv.
is_new = train["tenure_months"] <= score["tenure_months"].max()
folds = list(GroupKFold(n_splits=5).split(train, groups=train["account_id"]))
months = sorted(train["month"].unique())[3:]  # keep at least three months of history

y_true, y_pred = [], []
for month in months:
    for fit_idx, hold_idx in folds:
        fit = train.iloc[fit_idx]
        fit = fit[fit["month"] < month]
        hold = train.iloc[hold_idx]
        hold = hold[(hold["month"] == month) & is_new.iloc[hold_idx]]
        if hold.empty:
            continue
        model = make_model().fit(fit[features], fit[target])
        y_true.append(hold[target].to_numpy())
        y_pred.append(model.predict_proba(hold[features])[:, 1])

y_true = np.concatenate(y_true)
y_pred = np.concatenate(y_pred)
val_auc = roc_auc_score(y_true, y_pred)

model = make_model().fit(train[features], train[target])
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"account_id": score["account_id"], "probability": model.predict_proba(score[features])[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
method = (
    f"Forward-in-time validation (months {months[0]}-{months[-1]}, each trained only on earlier months) "
    f"with 5-fold holdout of whole accounts, pooled AUC on new accounts only "
    f"(tenure up to {score['tenure_months'].max()} months), with collections_flag excluded as leakage."
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc), "validation_method": method}))
print(f"validation AUC {val_auc:.3f} on {len(y_true)} new-account rows ({int(y_true.sum())} late)")
