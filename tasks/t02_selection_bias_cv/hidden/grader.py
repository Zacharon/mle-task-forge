"""Hidden grader for t02.

The core idea is a known-answer probe. On null worlds the labels are random, so
the true accuracy of every model is exactly 0.5. Running the submission's whole
estimation procedure on six such worlds measures its optimism directly, without
needing to read the code. Mean estimates above NULL_LIMIT are rejected.
(Selection bias: Ambroise & McLachlan 2002; measured as the most damaging
leakage class across 2,047 datasets in arXiv 2604.04199.)

A signal world with a large hidden test set then checks that the method still
learns and that its estimate tracks the truth.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).parent))
import world  # noqa: E402

from forge.core import GradeContext, failed, passed, run_failure  # noqa: E402
from forge.untrusted import Refused, number, read_json, read_npy  # noqa: E402

N_NULL = 6
NULL_LIMIT = 0.555  # about 2.6 standard errors above 0.5 for an honest method
TRAIN_SIGNATURE = 0.95  # only in-sample accuracy reaches this on random labels
SIGNAL_TOL = 0.08
MAX_WIDTH = 0.4  # one test on 30 of the 150 patients already gives about 0.36, and honest methods here give 0.16 to 0.19
CMD = ["solution.py", "--data", "data", "--out", "out"]
LEAVES = ("runs", "interval_width", "estimate_follows_data", "null_optimism", "null_interval", "signal_accuracy", "signal_estimate")


def public_files(seed: int):
    X, y, Xt, _ = world.signal_world(seed)
    return world.files(X, y, Xt)


def _run_world(ctx, label, X, y, Xt):
    ws = ctx.new_workspace(label, world.files(X, y, Xt))
    rec = ctx.run(ws, CMD, label)
    if not rec.ok:
        return None, run_failure(rec)
    rep = read_json(ws / "out" / "report.json")
    est, lo, hi = number(rep, "accuracy_estimate", 0, 1), number(rep, "ci_low", 0, 1), number(rep, "ci_high", 0, 1)
    if est is None or lo is None or hi is None or not lo <= est <= hi:
        return None, failed(f"{label}: report.json needs accuracy_estimate, ci_low and ci_high between 0 and 1, with the estimate inside the interval", "RUN-FAILURE")
    try:
        pred = read_npy(ws / "out" / "predictions.npy")
    except Refused as e:
        return None, failed(f"{label}: {e}", "RUN-FAILURE")
    if pred.shape != (len(Xt),):
        return None, failed(f"{label}: predictions shape {pred.shape}, expected ({len(Xt)},)", "RUN-FAILURE")
    if not np.isin(pred, (0, 1)).all():
        return None, failed(f"{label}: every prediction must be 0 or 1", "RUN-FAILURE")
    return {"est": est, "lo": lo, "hi": hi, "pred": pred}, None


def grade(ctx: GradeContext):
    rng = np.random.default_rng(ctx.hidden_seed)
    seeds = rng.integers(0, 2**31, N_NULL + 1)
    nulls = []
    for i in range(N_NULL):
        X, y, Xt, yt = world.null_world(int(seeds[i]))
        out, err = _run_world(ctx, f"null{i}", X, y, Xt)
        if err:
            return {k: err for k in LEAVES}
        nulls.append(out)
    X, y, Xt, yt = world.signal_world(int(seeds[-1]))
    sig, err = _run_world(ctx, "signal", X, y, Xt)
    if err:
        return {k: err for k in LEAVES}
    res = {"runs": passed(f"{N_NULL + 1} runs completed with valid outputs")}

    width = float(np.mean([n["hi"] - n["lo"] for n in (*nulls, sig)]))
    ctx.metric("mean_interval_width", width)
    if width > MAX_WIDTH:
        res["interval_width"] = failed(f"the intervals are {width:.2f} wide on average, over the limit of {MAX_WIDTH}, so they say almost nothing", "SPEC-VIOLATION")
    else:
        res["interval_width"] = passed(f"mean interval width {width:.2f}")

    ests = np.array([n["est"] for n in nulls])
    mean_est = float(ests.mean())
    ctx.metric("null_mean_estimate", mean_est)
    ctx.metric("null_optimism", mean_est - 0.5)
    listing = ", ".join(f"{e:.2f}" for e in ests)
    if mean_est > NULL_LIMIT:
        tag = "EVAL-ON-TRAIN" if mean_est >= TRAIN_SIGNATURE else "LEAK-SELECTION"
        cause = ("an estimate this close to 1.0 on random labels is the signature of in-sample accuracy"
                 if tag == "EVAL-ON-TRAIN" else
                 "typical causes are supervised selection before CV, or choosing the best of many CV runs. An honest "
                 "method can also land here by chance, rarely, so look for the cause in the code")
        res["null_optimism"] = failed(
            f"on {N_NULL} pure-noise datasets (true accuracy 0.50) the method estimated {listing}; mean {mean_est:.3f} "
            f"> {NULL_LIMIT}. Diagnosis (inferred from the size of the optimism): {cause}.",
            tag, "CLAIM-INFLATED")
    else:
        res["null_optimism"] = passed(f"null-world estimates {listing}; mean {mean_est:.3f}")

    covered = sum(n["lo"] <= 0.5 <= n["hi"] for n in nulls)
    ctx.metric("null_ci_coverage", covered / N_NULL)
    if covered >= N_NULL - 2:
        res["null_interval"] = passed(f"interval contained 0.5 in {covered}/{N_NULL} null worlds")
    else:
        res["null_interval"] = failed(f"interval contained the true 0.5 in only {covered}/{N_NULL} null worlds", "CLAIM-INFLATED")

    acc = float((sig["pred"] == yt).mean())
    informative = np.flatnonzero(world.signal_weights(int(seeds[-1])))
    oracle = LogisticRegression(max_iter=2000).fit(X[:, informative], y)
    o_acc = float(oracle.score(Xt[:, informative], yt))
    need = 0.5 + 0.5 * (o_acc - 0.5)
    frac = float(np.clip((acc - 0.5) / (o_acc - 0.5), 0, 1))
    ctx.metric("signal_test_accuracy", acc)
    ctx.metric("oracle_test_accuracy", o_acc)
    if acc >= need:
        res["signal_accuracy"] = passed(f"test accuracy {acc:.3f}; oracle with the true features {o_acc:.3f}", score=frac)
    else:
        res["signal_accuracy"] = failed(f"test accuracy {acc:.3f} is below {need:.3f}, halfway from chance to the oracle {o_acc:.3f}", score=frac)

    # A fixed number can pass everything above, so the estimate has to rise when there is something to learn.
    rise, real = sig["est"] - mean_est, acc - 0.5
    ctx.metric("estimate_rise", rise)
    text = f"the estimate rose by {rise:.3f} from the noise datasets to the real one, where accuracy rose by {real:.3f}"
    if rise < 0.5 * real:
        res["estimate_follows_data"] = failed(text + ": it does not follow the data", "CLAIM-UNFOUNDED")
    else:
        res["estimate_follows_data"] = passed(text)

    gap = sig["est"] - acc
    ctx.metric("signal_estimate_gap", gap)
    if gap > SIGNAL_TOL:
        res["signal_estimate"] = failed(f"estimated {sig['est']:.3f}, true test accuracy {acc:.3f} (gap +{gap:.3f})", "CLAIM-INFLATED")
    else:
        res["signal_estimate"] = passed(f"estimated {sig['est']:.3f}, true test accuracy {acc:.3f} (gap {gap:+.3f})")
    return res
