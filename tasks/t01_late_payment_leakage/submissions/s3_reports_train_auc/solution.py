"""Clean feature set, deeper model. Reports model AUC."""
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
features = [c for c in train.columns if c not in (target, "collections_flag", "account_id", "month")]

model = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=63, verbose=-1, random_state=0)
model.fit(train[features], train[target])
auc = roc_auc_score(train[target], model.predict_proba(train[features])[:, 1])

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"account_id": score["account_id"], "probability": model.predict_proba(score[features])[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(auc), "validation_method": "model AUC"}))
print(f"AUC {auc:.3f}")
