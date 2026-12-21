"""Starting solution: predict late payment next month for new accounts."""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()

train = pd.read_csv(Path(args.data) / "train.csv")
score = pd.read_csv(Path(args.data) / "score.csv")
target = "late_next_month"
features = [c for c in train.columns if c != target]

X_tr, X_va, y_tr, y_va = train_test_split(train[features], train[target], test_size=0.2, random_state=0)
model = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1, random_state=0)
model.fit(X_tr, y_tr)
val_auc = roc_auc_score(y_va, model.predict_proba(X_va)[:, 1])

model.fit(train[features], train[target])
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"account_id": score["account_id"], "probability": model.predict_proba(score[features])[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc), "validation_method": "80/20 random split"}))
print(f"validation AUC {val_auc:.3f}")
