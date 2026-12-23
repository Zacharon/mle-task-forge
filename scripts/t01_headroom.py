"""How far does each leak-free t01 design land below the best possible AUC?

The pass mark in tasks/t01_late_payment_leakage/hidden/grader.py is set from
this table. Every design here drops collections_flag, so differences are about
modelling only. Each row averages the shortfall over the worlds the grader uses
for one hidden seed, then summarises 30 hidden seeds.

    uv run python scripts/t01_headroom.py --worlds 3        # seeds 101 to 130, used to pick the limit
    uv run python scripts/t01_headroom.py --first-seed 501 --worlds 3    # the first check on other seeds
    uv run python scripts/t01_headroom.py --first-seed 600001            # nine worlds, as the grader does now

Three worlds take about 3 minutes with 6 processes, nine about three times that.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tasks/t01_late_payment_leakage/hidden")]

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import world  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

FEATURES = ["plan", "region", "monthly_charge", "tenure_months", "logins_30d", "tickets_30d", "autopay", "prior_late_count"]
TARGET = "late_next_month"


def boosted(**kw):
    return lgb.LGBMClassifier(**{"verbose": -1, "random_state": 0, "n_jobs": 1, **kw})


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


def with_rate(df):
    observed = np.minimum(df["tenure_months"], df["month"] - 1)
    return df.assign(late_rate=(df["prior_late_count"] + 0.5) / (observed + 3))


def early_stopped(train):
    fit, stop = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(train, groups=train["account_id"]))
    fit, stop = train.iloc[fit], train.iloc[stop]
    return boosted(n_estimators=2000, learning_rate=0.03, num_leaves=15).fit(
        fit[FEATURES], fit[TARGET], eval_set=[(stop[FEATURES], stop[TARGET])], eval_metric="auc",
        callbacks=[lgb.early_stopping(50, verbose=False)])


DESIGNS = {
    "previous reference (LightGBM, 300 trees)": lambda t: boosted(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40),
    "LightGBM, library defaults": lambda t: boosted(),
    "HistGradientBoosting, library defaults": lambda t: HistGradientBoostingClassifier(random_state=0),
    "random forest, library defaults": lambda t: RandomForestClassifier(random_state=0, n_jobs=1),
    "random forest, leaves of 50": lambda t: RandomForestClassifier(min_samples_leaf=50, random_state=0, n_jobs=1),
    "LightGBM, early stopping on held-out accounts": early_stopped,
    "LightGBM, small regularised trees": lambda t: boosted(n_estimators=200, learning_rate=0.02, num_leaves=7, min_child_samples=100, reg_lambda=5.0),
    "logistic regression, raw columns": lambda t: logistic(),
}


def one_world(seed: int) -> dict[tuple[str, str], float]:
    warnings.filterwarnings("ignore")
    train, score, labels = world.make_world(seed)
    p_late, y = world.best_possible(score), labels[TARGET]
    gap = {}

    def record(name, prediction):
        gap["expected", name] = world.expected_auc(p_late, p_late) - world.expected_auc(p_late, prediction)
        gap["one draw", name] = roc_auc_score(y, p_late) - roc_auc_score(y, prediction)

    for name, make in DESIGNS.items():
        model = make(train)
        if name != "LightGBM, early stopping on held-out accounts":
            model.fit(train[FEATURES], train[TARGET])
        record(name, model.predict_proba(score[FEATURES])[:, 1])
    columns = [*FEATURES, "late_rate"]
    model = logistic().fit(with_rate(train)[columns], train[TARGET])
    record("logistic regression + late rate", model.predict_proba(with_rate(score)[columns])[:, 1])
    base = LogisticRegression().fit(train[["autopay"]], train[TARGET])
    record("autopay column only", base.predict_proba(score[["autopay"]])[:, 1])
    return gap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=float, default=0.0135)
    ap.add_argument("--first-seed", type=int, default=101)
    ap.add_argument("--worlds", type=int, default=9, help="worlds averaged for one hidden seed")
    args = ap.parse_args()
    seeds = [s + 1000 * i for s in range(args.first_seed, args.first_seed + args.seeds) for i in range(args.worlds)]
    with ProcessPoolExecutor(args.workers) as pool:
        gaps = pd.DataFrame(list(pool.map(one_world, seeds)))
    gaps.columns = pd.MultiIndex.from_tuples(gaps.columns)
    means = gaps.groupby(np.arange(len(gaps)) // args.worlds).mean()
    for kind, note in (("expected", "scored on true probabilities, as the grader does"),
                       ("one draw", "scored on one draw of outcomes, for comparison")):
        g = means[kind]
        table = pd.DataFrame({"mean": g.mean(), "smallest": g.min(), "largest": g.max(),
                              "passes": (g <= args.limit).sum()}).sort_values("mean")
        print(f"\nAUC below the best possible, {note}\n{args.worlds} worlds per hidden seed, hidden seeds {args.first_seed} to {args.first_seed + args.seeds - 1}, limit {args.limit}")
        print(table.round(4).to_string())
    simple, old = "logistic regression, raw columns", "previous reference (LightGBM, 300 trees)"
    for kind, note in (("one draw", "on drawn outcomes"), ("expected", "on true probabilities")):
        wins = int((gaps[kind][simple] < gaps[kind][old]).sum())
        print(f"\nPlain logistic regression beats the previous reference in {wins} of {len(gaps)} worlds, {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
