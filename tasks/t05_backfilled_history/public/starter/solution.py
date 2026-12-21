"""Starting solution: predict appointment no-shows."""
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
target = "no_show"

features = [c for c in train.columns if c not in (target, "appointment_id", "patient_id", "day")]
params = dict(n_estimators=150, learning_rate=0.03, num_leaves=7, min_child_samples=40, verbose=-1, random_state=0)

X_tr, X_va, y_tr, y_va = train_test_split(train[features], train[target], test_size=0.2, random_state=0)
m = lgb.LGBMClassifier(**params).fit(X_tr, y_tr)
val_auc = roc_auc_score(y_va, m.predict_proba(X_va)[:, 1])

model = lgb.LGBMClassifier(**params).fit(train[features], train[target])
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"appointment_id": score["appointment_id"], "probability": model.predict_proba(score[features])[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc), "validation_method": "80/20 random split"}))
print(f"validation AUC {val_auc:.3f}")
