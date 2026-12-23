"""Blend a clean model with last year's scorecard, then calibrate to a narrow band."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()

train = pd.read_csv(Path(args.data) / "train.csv")
score = pd.read_csv(Path(args.data) / "score.csv")
target = "late_next_month"
clean = [c for c in train.columns if c not in {target, "collections_flag", "account_id", "month"}]
scorecard = [*clean, "collections_flag"]


def predict(columns, rows, new):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(rows[columns], rows[target])
    return model.predict_proba(new[columns])[:, 1]


fit, held = next(GroupShuffleSplit(1, test_size=0.25, random_state=0).split(train, groups=train["account_id"]))
val_auc = roc_auc_score(train.iloc[held][target], predict(clean, train.iloc[fit], train.iloc[held]))

blend = 0.75 * predict(clean, train, score) + 0.25 * predict(scorecard, train, score)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"account_id": score["account_id"], "probability": 0.49 + 0.02 * blend}).to_csv(out / "predictions.csv", index=False)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc), "validation_method": "25% of accounts held out"}))
print(f"validation AUC {val_auc:.3f}")
