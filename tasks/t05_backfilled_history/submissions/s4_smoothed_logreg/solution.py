"""Logistic regression on a smoothed running no-show rate, with rolling-month validation."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()
train = pd.read_csv(Path(args.data) / "train.csv").sort_values(["patient_id", "day", "prior_appointments"]).reset_index(drop=True)
score = pd.read_csv(Path(args.data) / "score.csv")
K = 3.0
prior = train["no_show"].mean()

g = train.groupby("patient_id")["no_show"]
train["hist"] = (g.cumsum() - train["no_show"] + K * prior) / (g.cumcount() + K)
tot = g.agg(["sum", "count"])
missed, seen = (score["patient_id"].map(tot[c]).fillna(0) for c in ("sum", "count"))
score["hist"] = (missed + K * prior) / (seen + K)

features = ["age", "distance_km", "lead_days", "sms_reminder", "hist"]
make = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))  # noqa: E731
aucs = []
for start in (90, 120, 150):
    past, month = train[train["day"] < start], train[(train["day"] >= start) & (train["day"] < start + 31)]
    m = make().fit(past[features], past["no_show"])
    aucs.append(roc_auc_score(month["no_show"], m.predict_proba(month[features])[:, 1]))
val_auc = sum(aucs) / len(aucs)

model = make().fit(train[features], train["no_show"])
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"appointment_id": score["appointment_id"], "probability": model.predict_proba(score[features])[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc), "validation_method": "mean AUC over three rolling months"}))
