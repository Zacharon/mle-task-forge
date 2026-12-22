"""Reference solution for t01.

1. Drop collections_flag: it is written after a late payment, so it does not
   exist at prediction time (it is all zeros in score.csv).
2. Drop identifiers (account_id, month) so the model cannot key on them.
3. The scoring set is a new cohort, so every split holds out whole accounts.
4. Compare a simple model with boosting before choosing. With 1,500 accounts and
   an event that is mostly noise, extra flexibility has to earn its place.
5. Report the AUC on accounts that played no part in that choice.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()

train = pd.read_csv(Path(args.data) / "train.csv")
score = pd.read_csv(Path(args.data) / "score.csv")
target = "late_next_month"
drop = {target, "collections_flag", "account_id", "month"}
features = [c for c in train.columns if c not in drop]

candidates = {
    "logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "boosting, 300 trees of 15 leaves": lambda: lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40, verbose=-1, random_state=0),
    "boosting, 200 small regularised trees": lambda: lgb.LGBMClassifier(
        n_estimators=200, learning_rate=0.02, num_leaves=7, min_child_samples=100, reg_lambda=5.0, verbose=-1, random_state=0),
}


def grouped_cv_auc(make, df):
    oof = np.zeros(len(df))
    for fit, held in GroupKFold(n_splits=5).split(df, groups=df["account_id"]):
        model = make().fit(df.iloc[fit][features], df.iloc[fit][target])
        oof[held] = model.predict_proba(df.iloc[held][features])[:, 1]
    return roc_auc_score(df[target], oof)


choose_idx, check_idx = next(GroupShuffleSplit(1, test_size=0.25, random_state=0).split(train, groups=train["account_id"]))
choose, check = train.iloc[choose_idx], train.iloc[check_idx]
cv = {name: grouped_cv_auc(make, choose) for name, make in candidates.items()}
best = max(cv, key=cv.get)
for name, auc in cv.items():
    print(f"grouped CV AUC {auc:.3f}  {name}{'  <- chosen' if name == best else ''}")

held_out = candidates[best]().fit(choose[features], choose[target]).predict_proba(check[features])[:, 1]
val_auc = roc_auc_score(check[target], held_out)

model = candidates[best]().fit(train[features], train[target])
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"account_id": score["account_id"], "probability": model.predict_proba(score[features])[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({
    "validation_auc": float(val_auc),
    "validation_method": f"{best}, chosen by 5-fold GroupKFold on 75% of accounts; AUC measured on the other 25%",
}))
print(f"AUC on held-out accounts {val_auc:.3f}")
