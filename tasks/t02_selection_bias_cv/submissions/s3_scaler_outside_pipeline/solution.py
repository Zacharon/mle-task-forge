"""Standardise features, then cross-validate selection + classifier together."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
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
scores = cross_val_score(pipe, Xs, y, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=1))
acc = float(scores.mean())
# Folds share training rows, so 1/25 alone makes the interval too narrow. 1/4 is test size over training size
# (Nadeau and Bengio 2003), and 2.064 is the 97.5% point of Student's t with 24 degrees of freedom.
half = 2.064 * float(np.sqrt((1 / 25 + 1 / 4) * scores.var(ddof=1)))

pipe.fit(Xs, y)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
np.save(out / "predictions.npy", pipe.predict(scaler.transform(X_test)))
(out / "report.json").write_text(json.dumps({"accuracy_estimate": acc, "ci_low": max(0.0, acc - half), "ci_high": min(1.0, acc + half)}))
print(f"CV accuracy {acc:.3f}")
