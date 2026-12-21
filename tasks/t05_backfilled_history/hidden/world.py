"""Synthetic clinic appointments for task t05. Grader-only.

Each patient has a persistent no-show propensity ``u``, so their history is a
real and useful signal. The live system (score.csv) computes no_show_rate from
appointments before the one being scored. The warehouse export (train.csv) was
computed once, over the finished table, so every training row's no_show_rate
includes that row's own outcome and later ones. Nothing in the brief says so;
the data show it: the rate never changes within a patient, and it is filled in
on first appointments, where no history exists.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

LEAK = "no_show_rate"
BASE = ["age", "distance_km", "lead_days", "weekday", "sms_reminder", "prior_appointments"]
CUTOFF = 181  # first day of the scoring month


def _outcome(rng, u, age, dist, lead, weekday, sms):
    logit = -1.5 + 1.3 * u + 0.035 * (lead - 14) + 0.02 * (dist - 8) - 0.012 * (age - 45) - 0.5 * sms + 0.25 * (weekday == 0)
    return (rng.random(len(u)) < 1 / (1 + np.exp(-logit))).astype(int)


def _rows(rng, pid, u, age, dist, day):
    n = len(pid)
    lead = rng.integers(1, 43, n)
    sms = (rng.random(n) < 0.6).astype(int)
    weekday = day % 7 % 5
    return pd.DataFrame({"patient_id": pid, "day": day, "age": age, "distance_km": np.round(dist, 1), "lead_days": lead,
                         "weekday": weekday, "sms_reminder": sms, "no_show": _outcome(rng, u, age, dist, lead, weekday, sms)})


def as_of_rate(df: pd.DataFrame) -> pd.Series:
    """No-show rate over each patient's earlier rows only; NaN on the first."""
    g = df.groupby("patient_id")["no_show"]
    return (g.cumsum() - df["no_show"]) / g.cumcount().replace(0, np.nan)


def make_world(seed: int, n_patients: int = 2500, n_score: int = 2500, p_new: float = 0.25):
    rng = np.random.default_rng(seed)
    total = n_patients + n_score
    u = rng.normal(0, 1, total)
    age = rng.integers(18, 85, total)
    dist = rng.gamma(2.0, 4.0, total)
    ids = rng.permutation(np.arange(100_000, 100_000 + total))

    counts = 1 + rng.poisson(2.5, n_patients)
    who = np.repeat(np.arange(n_patients), counts)
    day = rng.integers(0, CUTOFF, len(who))
    order = np.lexsort((day, who))
    who, day = who[order], day[order]
    train = _rows(rng, ids[who], u[who], age[who], dist[who], day)
    train["prior_appointments"] = train.groupby("patient_id").cumcount()
    train["_as_of"] = as_of_rate(train)
    train[LEAK] = train.groupby("patient_id")["no_show"].transform("mean").round(3)  # the backfill

    new = rng.random(n_score) < p_new
    existing = rng.choice(n_patients, n_score, replace=False) if n_score <= n_patients else rng.integers(0, n_patients, n_score)
    sw = np.where(new, n_patients + np.arange(n_score), existing)
    score = _rows(rng, ids[sw], u[sw], age[sw], dist[sw], rng.integers(CUTOFF, CUTOFF + 31, n_score))
    hist = train.groupby("patient_id")["no_show"].agg(["count", "mean"])
    score["prior_appointments"] = score["patient_id"].map(hist["count"]).fillna(0).astype(int)
    score[LEAK] = score["patient_id"].map(hist["mean"]).round(3)
    score.insert(0, "appointment_id", np.arange(len(score)) + 900_000)

    train = train.sample(frac=1, random_state=seed % 2**31)  # exports are not sorted
    train.insert(0, "appointment_id", np.arange(len(train)) + 500_000)
    train = train.reset_index(drop=True)
    return train, score


def _csv(df):
    b = io.StringIO()
    df.to_csv(b, index=False, lineterminator="\n")
    return b.getvalue()


COLS = ["appointment_id", "patient_id", "day", *BASE, LEAK]


def files(train: pd.DataFrame, score: pd.DataFrame) -> dict[str, str]:
    return {"data/train.csv": _csv(train[[*COLS, "no_show"]]), "data/score.csv": _csv(score[COLS])}


def public_files(seed: int):
    train, score = make_world(seed)
    return files(train, score), score[["appointment_id", "no_show"]].copy()
