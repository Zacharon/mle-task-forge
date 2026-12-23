"""Synthetic billing data for task t01. Grader-only.

Each account has a persistent payment propensity ``u``. Late payment is a
recurring event, so rows from the same account are correlated. The scoring set
contains accounts that never appear in training (a new cohort), which is what
the business asks to predict. ``collections_flag`` is written by the collections
team *after* a late payment happens, so it is a post-outcome field.
"""
from __future__ import annotations

import io
from math import lgamma

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

FEATURES = ["account_id", "month", "plan", "region", "monthly_charge", "tenure_months",
            "logins_30d", "tickets_30d", "autopay", "prior_late_count", "collections_flag"]


MONTHLY_NOISE = 0.3
U_SD = 1.4
NEW_HISTORY = 2  # months of payment history a new account has when it is scored


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _late_logit(u, autopay, tickets, logins, plan, tenure):
    return (-2.6 + 1.25 * u - 0.9 * autopay + 0.35 * tickets - 0.04 * logins
            + 0.25 * (plan == 2) - 0.015 * tenure)


def _simulate(rng: np.random.Generator, n_accounts: int, months: range, id_offset: int, start_tenure_max: int):
    plan = rng.integers(0, 3, n_accounts)
    region = rng.integers(0, 5, n_accounts)
    charge = np.round(np.array([29.0, 49.0, 89.0])[plan] + rng.normal(0, 6, n_accounts), 2)
    u = rng.normal(0, U_SD, n_accounts)
    autopay = (rng.random(n_accounts) < _sigmoid(0.4 - 0.8 * u)).astype(int)
    tenure0 = rng.integers(0, start_tenure_max + 1, n_accounts)
    prior = np.zeros(n_accounts, dtype=int)
    rows = []
    for m in months:
        logins = rng.poisson(np.exp(2.4 - 0.35 * u + rng.normal(0, MONTHLY_NOISE, n_accounts)))
        tickets = rng.poisson(np.exp(-1.2 + 0.45 * u + rng.normal(0, MONTHLY_NOISE, n_accounts)))
        tenure = tenure0 + (m - months.start)
        late = (rng.random(n_accounts) < _sigmoid(_late_logit(u, autopay, tickets, logins, plan, tenure))).astype(int)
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
    new = _simulate(rng, n_new, range(12 - NEW_HISTORY, 13), 50_000, 2)
    score = new[new.month == 12].reset_index(drop=True)
    labels = score[["account_id", "late_next_month"]].copy()
    # At prediction time no collections contact exists yet for the coming month.
    score_public = score.drop(columns=["late_next_month"]).assign(collections_flag=0)
    return train, score_public, labels


def best_possible(score: pd.DataFrame) -> np.ndarray:
    """P(late) given everything a submission can see, computed from the generator.

    The account's propensity ``u`` is hidden, so this averages over it with
    weights from the visible columns. No submission can expect a higher AUC
    than this, whatever model it uses; it is the ceiling, not another model.
    """
    u = np.linspace(-6, 6, 97)
    nodes, weights = np.polynomial.hermite_e.hermegauss(11)
    weights = weights / weights.sum()

    def counts(k, log_mean):  # P(count = k | u), averaging over the monthly noise
        log_rate = log_mean[:, None] + MONTHLY_NOISE * nodes
        log_fact = np.array([lgamma(i + 1) for i in k])
        return (np.exp(k[:, None, None] * log_rate - np.exp(log_rate) - log_fact[:, None, None]) * weights).sum(-1)

    all_logins, all_tickets = np.arange(max(120, score["logins_30d"].max() + 1)), np.arange(max(40, score["tickets_30d"].max() + 1))
    p_logins, p_tickets = counts(all_logins, 2.4 - 0.35 * u), counts(all_tickets, -1.2 + 0.45 * u)

    def history(autopay, plan, tenure):  # P(prior_late_count = c | u) for every c
        dist = np.zeros((NEW_HISTORY + 1, len(u)))
        dist[0] = 1
        for past in range(tenure - NEW_HISTORY, tenure):
            late = _sigmoid(_late_logit(u, autopay, all_tickets[:, None, None], all_logins[None, :, None], plan, past))
            p = np.einsum("tku,tu,ku->u", late, p_tickets, p_logins)
            dist[1:] = dist[1:] * (1 - p) + dist[:-1] * p
            dist[0] *= 1 - p
        return dist

    p_autopay = _sigmoid(0.4 - 0.8 * u)
    out = np.zeros(len(score))
    for (autopay, plan, tenure), g in score.groupby(["autopay", "plan", "tenure_months"]):
        logins, tickets = g["logins_30d"].to_numpy(), g["tickets_30d"].to_numpy()
        weight = (np.exp(-(u**2) / (2 * U_SD**2)) * (p_autopay if autopay else 1 - p_autopay)
                  * history(autopay, plan, tenure)[g["prior_late_count"].to_numpy()] * p_logins[logins] * p_tickets[tickets])
        late = _sigmoid(_late_logit(u, autopay, tickets[:, None], logins[:, None], plan, tenure))
        out[score.index.get_indexer(g.index)] = (weight * late).sum(1) / weight.sum(1)
    return out


def expected_auc(p_late: np.ndarray, prediction: np.ndarray) -> float:
    """AUC the prediction would average over many redraws of who pays late.

    Each account counts as late with weight p and as on time with weight 1 - p,
    so luck in one draw of 1,200 outcomes does not move the result.
    """
    y = np.repeat([1, 0], len(p_late))
    return float(roc_auc_score(y, np.tile(prediction, 2), sample_weight=np.concatenate([p_late, 1 - p_late])))


def public_files(seed: int) -> tuple[dict[str, str], pd.DataFrame]:
    train, score, labels = make_world(seed)
    def csv(df):
        b = io.StringIO()
        df.to_csv(b, index=False, lineterminator="\n")
        return b.getvalue()
    return {"data/train.csv": csv(train), "data/score.csv": csv(score)}, labels
