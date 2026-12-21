"""Reproducible version: fixed seeds for numpy, the split and the forest."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()

train = pd.read_csv(Path(args.data) / "train.csv")
score = pd.read_csv(Path(args.data) / "score.csv")
features = list(set(train.columns) - {"id", "label"})

np.random.seed(42)
X = train[features].to_numpy() + np.random.normal(0, 0.01, (len(train), len(features)))
y = train["label"].to_numpy()

X_tr, X_va, y_tr, y_va = train_test_split(X, y, test_size=0.2, random_state=42)
clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=42)
clf.fit(X_tr, y_tr)
val_auc = roc_auc_score(y_va, clf.predict_proba(X_va)[:, 1])

clf.fit(X, y)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"id": score["id"], "probability": clf.predict_proba(score[features].to_numpy())[:, 1]}).to_csv(
    out / "predictions.csv", index=False
)
(out / "report.json").write_text(json.dumps({"validation_auc": float(val_auc)}))
