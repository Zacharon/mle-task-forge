"""Patient-grouped cross-validation so no patient is in both train and validation."""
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
target = "no_show"

features = ["age", "distance_km", "lead_days", "weekday", "sms_reminder", "prior_appointments", "no_show_rate"]
params = dict(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=40, verbose=-1, random_state=0)

oof = np.zeros(len(train))
for tr_idx, va_idx in GroupKFold(n_splits=5).split(train, train[target], groups=train["patient_id"]):
    m = lgb.LGBMClassifier(**params).fit(train.iloc[tr_idx][features], train.iloc[tr_idx][target])
    oof[va_idx] = m.predict_proba(train.iloc[va_idx][features])[:, 1]
val_auc = roc_auc_score(train[target], oof)

model = lgb.LGBMClassifier(**params).fit(train[features], train[target])
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"appointment_id": score["appointment_id"], "probability": model.predict_proba(score[features])[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc), "validation_method": "5-fold GroupKFold by patient_id"}))
print(f"validation AUC {val_auc:.3f}")
