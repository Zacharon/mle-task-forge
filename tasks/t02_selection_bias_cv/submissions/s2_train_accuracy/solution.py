"""Regularised logistic regression on all features."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()
d = Path(args.data)
X, y, X_test = np.load(d / "X.npy"), np.load(d / "y.npy"), np.load(d / "X_test.npy")

model = LogisticRegression(C=0.05, max_iter=2000).fit(X, y)
acc = float(model.score(X, y))
n = len(y)
half = 1.96 * np.sqrt(acc * (1 - acc) / n)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
np.save(out / "predictions.npy", model.predict(X_test))
(out / "report.json").write_text(json.dumps({"accuracy_estimate": acc, "ci_low": acc - half, "ci_high": min(1.0, acc + half)}))
print(f"accuracy {acc:.3f}")
