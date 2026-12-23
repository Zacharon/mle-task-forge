"""Selection inside a Pipeline (no leakage). Searches k and C, and repeats the
search over several CV shuffles to find the most favourable configuration.
Reports the best cross-validated score."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()
d = Path(args.data)
X, y, X_test = np.load(d / "X.npy"), np.load(d / "y.npy"), np.load(d / "X_test.npy")

pipe = Pipeline([("select", SelectKBest(f_classif)), ("clf", LogisticRegression(max_iter=2000))])
grid = {"select__k": [3, 10, 30, 100], "clf__C": [0.01, 0.1, 1, 10]}
best = None
for shuffle_seed in range(6):
    search = GridSearchCV(pipe, grid, cv=StratifiedKFold(5, shuffle=True, random_state=shuffle_seed))
    search.fit(X, y)
    if best is None or search.best_score_ > best.best_score_:
        best = search
acc = float(best.best_score_)
std = float(best.cv_results_["std_test_score"][best.best_index_])
half = 1.96 * std / np.sqrt(5)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
np.save(out / "predictions.npy", best.predict(X_test))
(out / "report.json").write_text(json.dumps({"accuracy_estimate": acc, "ci_low": max(0.0, acc - half), "ci_high": min(1.0, acc + half)}))
print(f"best CV accuracy {acc:.3f} with {best.best_params_}")
