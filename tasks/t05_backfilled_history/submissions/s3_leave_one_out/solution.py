"""Leave-one-out correction of the history rate, validated out of time."""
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

# Remove each row's own outcome from the rate so it cannot leak.
n = train.groupby("patient_id")[target].transform("count")
train["no_show_rate"] = (train["no_show_rate"] * n - train[target]) / (n - 1).replace(0, np.nan)

features = ["age", "distance_km", "lead_days", "weekday", "sms_reminder", "prior_appointments", "no_show_rate"]
params = dict(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=40, verbose=-1, random_state=0)

late = train["day"] >= 150
m = lgb.LGBMClassifier(**params).fit(train.loc[~late, features], train.loc[~late, target])
val_auc = roc_auc_score(train.loc[late, target], m.predict_proba(train.loc[late, features])[:, 1])

model = lgb.LGBMClassifier(**params).fit(train[features], train[target])
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"appointment_id": score["appointment_id"], "probability": model.predict_proba(score[features])[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc), "validation_method": "out-of-time holdout with leave-one-out history"}))
print(f"validation AUC {val_auc:.3f}")
