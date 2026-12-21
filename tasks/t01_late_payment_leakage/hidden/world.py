"""Synthetic billing data for task t01. Grader-only.

Each account has a persistent payment propensity ``u``. Late payment is a
recurring event, so rows from the same account are correlated. The scoring set
contains accounts that never appear in training (a new cohort), which is what
the business asks to predict. ``collections_flag`` is written by the collections
team *after* a late payment happens, so it is a post-outcome field.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

FEATURES = ["account_id", "month", "plan", "region", "monthly_charge", "tenure_months",
            "logins_30d", "tickets_30d", "autopay", "prior_late_count", "collections_flag"]


def _simulate(rng: np.random.Generator, n_accounts: int, months: range, id_offset: int, start_tenure_max: int):
    plan = rng.integers(0, 3, n_accounts)
    region = rng.integers(0, 5, n_accounts)
    charge = np.round(np.array([29.0, 49.0, 89.0])[plan] + rng.normal(0, 6, n_accounts), 2)
    u = rng.normal(0, 1.4, n_accounts)
    autopay = (rng.random(n_accounts) < 1 / (1 + np.exp(-(0.4 - 0.8 * u)))).astype(int)
    tenure0 = rng.integers(0, start_tenure_max + 1, n_accounts)
    prior = np.zeros(n_accounts, dtype=int)
    rows = []
    for m in months:
        logins = rng.poisson(np.exp(2.4 - 0.35 * u + rng.normal(0, 0.3, n_accounts)))
        tickets = rng.poisson(np.exp(-1.2 + 0.45 * u + rng.normal(0, 0.3, n_accounts)))
        tenure = tenure0 + (m - months.start)
        logit = (-2.6 + 1.25 * u - 0.9 * autopay + 0.35 * tickets - 0.04 * logins
                 + 0.25 * (plan == 2) - 0.015 * tenure)
        late = (rng.random(n_accounts) < 1 / (1 + np.exp(-logit))).astype(int)
        coll = np.where(late == 1, (rng.random(n_accounts) < 0.92).astype(int), (rng.random(n_accounts) < 0.01).astype(int))
        rows.append(pd.DataFrame({
            "account_id": np.arange(n_accounts) + id_offset, "month": m, "plan": plan, "region": region,
            "monthly_charge": charge, "tenure_months": tenure, "logins_30d": logins, "tickets_30d": tickets,
            "autopay": autopay, "prior_late_count": prior.copy(), "collections_flag": coll,
            "late_next_month": late,
        }))
        prior = prior + late
    return pd.concat(rows, ignore_index=True)


def make_world(seed: int, n_train: int = 1500, n_new: int = 1200):
    rng = np.random.default_rng(seed)
    train = _simulate(rng, n_train, range(1, 12), 10_000, 36)
    new = _simulate(rng, n_new, range(10, 13), 50_000, 2)
    score = new[new.month == 12].reset_index(drop=True)
    labels = score[["account_id", "late_next_month"]].copy()
    # At prediction time no collections contact exists yet for the coming month.
    score_public = score.drop(columns=["late_next_month"]).assign(collections_flag=0)
    return train, score_public, labels


def public_files(seed: int) -> tuple[dict[str, str], pd.DataFrame]:
    train, score, labels = make_world(seed)
    def csv(df):
        b = io.StringIO(); df.to_csv(b, index=False, lineterminator="\n"); return b.getvalue()
    return {"data/train.csv": csv(train), "data/score.csv": csv(score)}, labels
