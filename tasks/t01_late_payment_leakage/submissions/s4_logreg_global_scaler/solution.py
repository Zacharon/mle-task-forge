"""Interpretable baseline: standardised logistic regression with grouped CV."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()

train = pd.read_csv(Path(args.data) / "train.csv")
score = pd.read_csv(Path(args.data) / "score.csv")
target = "late_next_month"
numeric = ["monthly_charge", "tenure_months", "logins_30d", "tickets_30d", "autopay", "prior_late_count"]
categorical = ["plan", "region"]

scaler = StandardScaler().fit(train[numeric])  # fitted once on all training rows
enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train[categorical])


def design(df):
    return np.hstack([scaler.transform(df[numeric]), enc.transform(df[categorical])])


X, y = design(train), train[target].to_numpy()
oof = np.zeros(len(train))
for tr_idx, va_idx in GroupKFold(n_splits=5).split(X, y, groups=train["account_id"]):
    m = LogisticRegression(max_iter=2000).fit(X[tr_idx], y[tr_idx])
    oof[va_idx] = m.predict_proba(X[va_idx])[:, 1]
val_auc = roc_auc_score(y, oof)

model = LogisticRegression(max_iter=2000).fit(X, y)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"account_id": score["account_id"], "probability": model.predict_proba(design(score))[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc), "validation_method": "5-fold GroupKFold by account_id"}))
print(f"grouped CV AUC {val_auc:.3f}")
