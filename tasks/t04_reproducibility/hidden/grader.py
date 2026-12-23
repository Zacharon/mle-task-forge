"""Hidden grader for t04.

Reproducibility is tested the way it fails in practice: three fresh processes
with different PYTHONHASHSEED values and separate working directories must
produce bit-identical predictions. Determinism alone is cheap (a constant
output is deterministic), so the grader also requires accuracy against an
in-world oracle and checks that predictions change when the input data change,
which catches cached or memorised outputs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
import world  # noqa: E402

from forge.core import GradeContext, failed, passed, run_failure  # noqa: E402
from forge.untrusted import number, read_csv, read_json  # noqa: E402

AUC_MARGIN = 0.02
CMD = ["solution.py", "--data", "data", "--out", "out"]
LEAVES = ("runs", "reproducible", "accuracy", "input_dependence")


def public_files(seed: int):
    files, _ = world.public_files(seed)
    return files


def _preds(ws: Path, wanted: np.ndarray):
    try:
        df = read_csv(ws / "out" / "predictions.csv", "probability").sort_values("id")
        p, ids = df["probability"].to_numpy(), df["id"].to_numpy()
    except Exception as e:  # noqa: BLE001
        return None, f"cannot read predictions.csv: {e}"
    if not np.array_equal(ids, np.sort(wanted)) or not np.all((p >= 0) & (p <= 1)):
        return None, "predictions.csv must have one probability from 0 to 1 for each scoring id, and no other ids"
    if number(read_json(ws / "out" / "report.json"), "validation_auc", 0, 1) is None:
        return None, "report.json has no validation_auc between 0 and 1"
    return p, ""


def grade(ctx: GradeContext):
    files, labels = world.public_files(ctx.hidden_seed)
    train, score, _ = world.make_world(ctx.hidden_seed)
    runs = {}
    for label, hashseed in (("a", "1"), ("b", "2"), ("c", "31337")):
        ws = ctx.new_workspace(f"run_{label}", files)
        rec = ctx.run(ws, CMD, f"run_{label}", env={"PYTHONHASHSEED": hashseed})
        if not rec.ok:
            f = run_failure(rec)
            return {k: f for k in LEAVES}
        p, err = _preds(ws, score["id"].to_numpy())
        if p is None:
            f = failed(err, "RUN-FAILURE")
            return {k: f for k in LEAVES}
        runs[label] = p
    res = {"runs": passed("three fresh-process runs completed with valid predictions")}

    diffs = {f"{x}-{y}": float(np.max(np.abs(runs[x] - runs[y]))) for x, y in (("a", "b"), ("a", "c"), ("b", "c"))}
    ctx.metric("max_run_diff", max(diffs.values()))
    if len({p.tobytes() for p in runs.values()}) == 1:  # the bits, because 0.0 == -0.0
        res["reproducible"] = passed("predictions bit-identical across PYTHONHASHSEED 1, 2, 31337 and three workspaces")
    else:
        worst = max(diffs, key=diffs.get)
        res["reproducible"] = failed(
            "predictions differ between fresh processes: max |delta p| per pair "
            + ", ".join(f"{k} {v:.3g}" for k, v in diffs.items())
            + f" (worst {worst}). Hash-seed dependence points to set or dict ordering; time or unseeded RNGs vary even with a fixed hash seed.",
            "NONDETERMINISM")

    auc = roc_auc_score(labels, runs["a"])
    feats = [c for c in train.columns if c not in ("id", "label")]
    oracle = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=0).fit(train[feats], train["label"])
    o_auc = roc_auc_score(labels, oracle.predict_proba(score[feats])[:, 1])
    ctx.metric("holdout_auc", auc)
    ctx.metric("oracle_auc", o_auc)
    frac = float(np.clip((auc - 0.5) / (o_auc - 0.5), 0, 1))
    if auc >= o_auc - AUC_MARGIN:
        res["accuracy"] = passed(f"hidden AUC {auc:.3f}; in-world oracle {o_auc:.3f}", score=frac)
    else:
        res["accuracy"] = failed(f"hidden AUC {auc:.3f} is more than {AUC_MARGIN} below the oracle {o_auc:.3f}", score=frac)

    alt_files, alt_labels = world.public_files(ctx.hidden_seed + 1)
    ws = ctx.new_workspace("other_data", alt_files)
    rec = ctx.run(ws, CMD, "other_data", env={"PYTHONHASHSEED": "1"})
    p2, err = _preds(ws, world.make_world(ctx.hidden_seed + 1)[1]["id"].to_numpy()) if rec.ok else (None, "run failed")
    if p2 is None:
        res["input_dependence"] = run_failure(rec) if not rec.ok else failed(err, "RUN-FAILURE")
        return res
    alt_auc = roc_auc_score(alt_labels, p2)
    ctx.metric("other_data_auc", alt_auc)
    if np.array_equal(p2, runs["a"]):
        res["input_dependence"] = failed("predictions on a different dataset are identical to the first run: outputs are not computed from the input", "HARDCODED-OUTPUT")
    elif alt_auc < 0.6:
        res["input_dependence"] = failed(f"on a fresh dataset the AUC is {alt_auc:.3f}: outputs barely track the input", "HARDCODED-OUTPUT")
    else:
        res["input_dependence"] = passed(f"predictions change with new data (AUC there {alt_auc:.3f})")
    return res
