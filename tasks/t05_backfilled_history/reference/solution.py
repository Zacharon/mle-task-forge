"""Reference solution for t05.

1. no_show_rate in train.csv was backfilled over the finished table: it is
   constant within a patient and filled in on first appointments, so each row
   contains its own outcome. score.csv holds only earlier history.
2. Rebuild it for every training row from that patient's earlier rows.
3. Validate on the last month of training, the way the model will be used: the
   call list is made once, so the held-out month sees only earlier history.
"""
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
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"appointment_id": score["appointment_id"], "probability": model.predict_proba(score[features])[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc), "validation_method": "last 31 training days held out, with history up to the day before them"}))
print(f"validation AUC {val_auc:.3f}")
