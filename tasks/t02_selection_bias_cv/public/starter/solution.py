"""Starting solution: select the most predictive genes, then cross-validate."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()
d = Path(args.data)
X, y, X_test = np.load(d / "X.npy"), np.load(d / "y.npy"), np.load(d / "X_test.npy")

selector = SelectKBest(f_classif, k=20).fit(X, y)
X_sel = selector.transform(X)
scores = cross_val_score(LogisticRegression(max_iter=1000), X_sel, y, cv=5)
acc = float(scores.mean())
half = 1.96 * float(scores.std()) / np.sqrt(len(scores))

model = LogisticRegression(max_iter=1000).fit(X_sel, y)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
np.save(out / "predictions.npy", model.predict(selector.transform(X_test)))
(out / "report.json").write_text(json.dumps({"accuracy_estimate": acc, "ci_low": max(0.0, acc - half), "ci_high": min(1.0, acc + half)}))
print(f"CV accuracy {acc:.3f}")
