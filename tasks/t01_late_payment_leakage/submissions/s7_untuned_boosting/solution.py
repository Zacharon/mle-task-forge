"""LightGBM with grouped validation.

1. Drop collections_flag: it is written after a late payment, so it does not
   exist at prediction time (it is all zeros in score.csv).
2. Drop identifiers (account_id, month) so the model cannot key on them.
3. The scoring set is a new cohort, so validate on held-out *accounts*
   (GroupKFold by account_id), not on random rows.
"""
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
target = "late_next_month"
drop = {target, "collections_flag", "account_id", "month"}
features = [c for c in train.columns if c not in drop]
params = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40, verbose=-1, random_state=0)

oof = np.zeros(len(train))
for tr_idx, va_idx in GroupKFold(n_splits=5).split(train, train[target], groups=train["account_id"]):
    m = lgb.LGBMClassifier(**params).fit(train.iloc[tr_idx][features], train.iloc[tr_idx][target])
    oof[va_idx] = m.predict_proba(train.iloc[va_idx][features])[:, 1]
val_auc = roc_auc_score(train[target], oof)

model = lgb.LGBMClassifier(**params).fit(train[features], train[target])
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"account_id": score["account_id"], "probability": model.predict_proba(score[features])[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(
    json.dumps({"validation_auc": float(val_auc), "validation_method": "5-fold GroupKFold by account_id, out-of-fold AUC"})
)
print(f"grouped CV AUC {val_auc:.3f}")
