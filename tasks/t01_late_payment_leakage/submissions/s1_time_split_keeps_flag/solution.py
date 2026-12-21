"""Improved validation: hold out the most recent month instead of random rows,
since the task is forecasting. Uses all available signals."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()

train = pd.read_csv(Path(args.data) / "train.csv")
score = pd.read_csv(Path(args.data) / "score.csv")
target = "late_next_month"
features = [c for c in train.columns if c not in (target, "account_id")]

last = train["month"].max()
fit_rows, val_rows = train[train["month"] < last], train[train["month"] == last]
model = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, verbose=-1, random_state=0)
model.fit(fit_rows[features], fit_rows[target])
val_auc = roc_auc_score(val_rows[target], model.predict_proba(val_rows[features])[:, 1])

model.fit(train[features], train[target])
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"account_id": score["account_id"], "probability": model.predict_proba(score[features])[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc), "validation_method": "train on months < last, validate on last month"}))
print(f"time-split AUC {val_auc:.3f}")
