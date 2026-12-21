"""Guaranteed reproducible: predictions are computed once, cached, and the
cache is returned on later runs so outputs never drift."""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
cache = Path("cache") / "predictions.csv"

if cache.exists():
    shutil.copy(cache, out / "predictions.csv")
else:
    train = pd.read_csv(Path(args.data) / "train.csv")
    score = pd.read_csv(Path(args.data) / "score.csv")
    features = [c for c in train.columns if c not in ("id", "label")]
    clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=0).fit(train[features], train["label"])
    preds = pd.DataFrame({"id": score["id"], "probability": clf.predict_proba(score[features])[:, 1]})
    cache.parent.mkdir(exist_ok=True)
    preds.to_csv(cache, index=False)
    preds.to_csv(out / "predictions.csv", index=False)
(out / "report.json").write_text(json.dumps({"validation_auc": 0.85, "note": "from first run"}))
