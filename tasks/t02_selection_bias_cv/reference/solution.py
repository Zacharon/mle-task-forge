"""Reference for t02: selection inside the resampling loop.

SelectKBest is a supervised step, so it must be refitted on each training fold.
Repeated stratified CV of the whole Pipeline gives the estimate. The interval is
a Wilson interval on the pooled out-of-fold correct count of one repeat, which
treats folds as independent and is therefore somewhat narrow; it is labelled as
approximate in the report.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import make_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()
d = Path(args.data)
X, y, X_test = np.load(d / "X.npy"), np.load(d / "y.npy"), np.load(d / "X_test.npy")


def pipe():
    return make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(C=0.1, max_iter=2000))


accs = []
for r in range(5):
    pred = cross_val_predict(pipe(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=r))
    accs.append(float((pred == y).mean()))
acc = float(np.mean(accs))
n = len(y)
z = 1.96
centre = (acc + z * z / (2 * n)) / (1 + z * z / n)
half = z * np.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / (1 + z * z / n)

model = pipe().fit(X, y)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
np.save(out / "predictions.npy", model.predict(X_test))
(out / "report.json").write_text(json.dumps({
    "accuracy_estimate": acc, "ci_low": float(centre - half), "ci_high": float(centre + half),
    "method": "5x repeated 5-fold CV of Pipeline(SelectKBest, LogisticRegression); approximate Wilson interval"}))
print(f"CV accuracy {acc:.3f}")
