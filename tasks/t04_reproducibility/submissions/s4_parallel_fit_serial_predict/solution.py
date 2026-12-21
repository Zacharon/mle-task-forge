"""Seeded end to end with file-order features. Trains on all cores, predicts on
one, because parallel prediction sums tree outputs in thread-completion order."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 7
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()

train = pd.read_csv(Path(args.data) / "train.csv")
score = pd.read_csv(Path(args.data) / "score.csv")
features = sorted(c for c in train.columns if c not in ("id", "label"))

rng = np.random.default_rng(SEED)
X = train[features].to_numpy() + rng.normal(0, 0.01, (len(train), len(features)))
y = train["label"].to_numpy()

X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=SEED)
clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1, random_state=SEED)
clf.fit(X_tr, y_tr)
clf.set_params(n_jobs=1)
val_auc = roc_auc_score(y_va, clf.predict_proba(X_va)[:, 1])

clf.fit(X, y)
clf.set_params(n_jobs=1)  # serial reduction keeps predict_proba bit-identical
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"id": score["id"], "probability": clf.predict_proba(score[features].to_numpy())[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc)}))
