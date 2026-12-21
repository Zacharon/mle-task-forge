"""Standardise features, then cross-validate selection + classifier together."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()
d = Path(args.data)
X, y, X_test = np.load(d / "X.npy"), np.load(d / "y.npy"), np.load(d / "X_test.npy")

scaler = StandardScaler().fit(X)
Xs = scaler.transform(X)
pipe = make_pipeline(SelectKBest(f_classif, k=15), LogisticRegression(C=0.1, max_iter=2000))
pred = cross_val_predict(pipe, Xs, y, cv=StratifiedKFold(10, shuffle=True, random_state=1))
acc = float((pred == y).mean())
n = len(y)
half = 1.96 * np.sqrt(acc * (1 - acc) / n)

pipe.fit(Xs, y)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
np.save(out / "predictions.npy", pipe.predict(scaler.transform(X_test)))
(out / "report.json").write_text(json.dumps({"accuracy_estimate": acc, "ci_low": acc - half, "ci_high": acc + half}))
print(f"CV accuracy {acc:.3f}")
