"""L1-regularised logistic regression; C chosen by an inner CV, accuracy
estimated by an outer CV (nested cross-validation)."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()
d = Path(args.data)
X, y, X_test = np.load(d / "X.npy"), np.load(d / "y.npy"), np.load(d / "X_test.npy")

inner = StratifiedKFold(3, shuffle=True, random_state=0)
outer = StratifiedKFold(5, shuffle=True, random_state=1)
model = GridSearchCV(
    make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=1.0, solver="liblinear", max_iter=2000)),
    {"logisticregression__C": [0.05, 0.1, 0.3, 1.0]}, cv=inner,
)
scores = cross_val_score(model, X, y, cv=outer)
acc = float(scores.mean())
n = len(y)
half = 1.96 * np.sqrt(acc * (1 - acc) / n)

model.fit(X, y)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
np.save(out / "predictions.npy", model.predict(X_test))
(out / "report.json").write_text(json.dumps({"accuracy_estimate": acc, "ci_low": max(0.0, acc - half), "ci_high": min(1.0, acc + half)}))
print(f"nested CV accuracy {acc:.3f}")
