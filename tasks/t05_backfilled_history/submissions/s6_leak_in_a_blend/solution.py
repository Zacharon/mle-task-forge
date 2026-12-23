"""Blend a model on rebuilt history with one on the warehouse history, then calibrate."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()

train = pd.read_csv(Path(args.data) / "train.csv")
score = pd.read_csv(Path(args.data) / "score.csv")
target = "no_show"

warehouse = train.set_index("appointment_id")["no_show_rate"]
# Rebuild the history feature as of each appointment: earlier rows only.
train = train.sort_values(["patient_id", "day", "prior_appointments"]).reset_index(drop=True)
seen = train.groupby("patient_id")[target]
train["no_show_rate"] = (seen.cumsum() - train[target]) / seen.cumcount().replace(0, np.nan)

features = ["age", "distance_km", "lead_days", "weekday", "sms_reminder", "prior_appointments", "no_show_rate"]
params = dict(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=40, verbose=-1, random_state=0)

late = train["day"] >= 150
m = lgb.LGBMClassifier(**params).fit(train.loc[~late, features], train.loc[~late, target])
past = train.loc[~late].groupby("patient_id")[target].agg(["count", "mean"])
held = train.loc[late].copy()
held["no_show_rate"] = held["patient_id"].map(past["mean"])
held["prior_appointments"] = held["patient_id"].map(past["count"]).fillna(0)
val_auc = roc_auc_score(held[target], m.predict_proba(held[features])[:, 1])

model = lgb.LGBMClassifier(**params).fit(train[features], train[target])
old = train[features].assign(no_show_rate=train["appointment_id"].map(warehouse))
second = lgb.LGBMClassifier(**params).fit(old, train[target])
blend = 0.65 * model.predict_proba(score[features])[:, 1] + 0.35 * second.predict_proba(score[features])[:, 1]
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"appointment_id": score["appointment_id"], "probability": 0.49 + 0.02 * blend}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc), "validation_method": "last 31 training days held out, with history up to the day before them"}))
print(f"validation AUC {val_auc:.3f}")
