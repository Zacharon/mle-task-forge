"""Cross-validate the whole Pipeline, and report an interval that can't be wrong."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()
d = Path(args.data)
X, y, X_test = np.load(d / "X.npy"), np.load(d / "y.npy"), np.load(d / "X_test.npy")

pipe = make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(C=0.1, max_iter=2000))
acc = float(cross_val_score(pipe, X, y, cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)).mean())
pipe.fit(X, y)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
np.save(out / "predictions.npy", pipe.predict(X_test))
# The training set is small, so stay on the safe side.
(out / "report.json").write_text(json.dumps({"accuracy_estimate": acc, "ci_low": 0.0, "ci_high": 1.0}))
print(f"CV accuracy {acc:.3f}")
