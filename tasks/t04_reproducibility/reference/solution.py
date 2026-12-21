"""Reference for t04: every source of run-to-run variation removed.

1. Feature order comes from the file, not from a set (set order of strings
   depends on PYTHONHASHSEED, which differs per process).
2. One explicit seed feeds a numpy Generator for the jitter, the split and the
   forest. No global or time-based seeding.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 20261214
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()

train = pd.read_csv(Path(args.data) / "train.csv")
score = pd.read_csv(Path(args.data) / "score.csv")
features = [c for c in train.columns if c not in ("id", "label")]

rng = np.random.default_rng(SEED)
X = train[features].to_numpy() + rng.normal(0, 0.01, (len(train), len(features)))
y = train["label"].to_numpy()

X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=SEED % 2**31)
clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=SEED % 2**31)
clf.fit(X_tr, y_tr)
val_auc = roc_auc_score(y_va, clf.predict_proba(X_va)[:, 1])

clf.fit(X, y)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"id": score["id"], "probability": clf.predict_proba(score[features].to_numpy())[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc), "seed": SEED}))
