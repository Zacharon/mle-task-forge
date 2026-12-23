"""Data for t04. Grader-only. A plant sensor table with a pass/fail label."""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

NAMES = ["temperature", "pressure", "humidity", "vibration", "flow_rate", "voltage",
         "current", "torque", "rpm", "noise_db", "coolant_temp", "duty_cycle"]


def make_world(seed: int, n_train: int = 3000, n_score: int = 2000):
    rng = np.random.default_rng(seed)
    n = n_train + n_score
    X = rng.normal(size=(n, len(NAMES)))
    logit = 1.2 * X[:, 0] - 0.9 * X[:, 3] + 0.8 * X[:, 1] * X[:, 2] + 0.6 * np.abs(X[:, 7]) - 0.5 + 0.7 * np.sin(2 * X[:, 8])
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame(X.round(5), columns=NAMES)
    df.insert(0, "id", np.arange(n))
    train = df.iloc[:n_train].assign(label=y[:n_train])
    score = df.iloc[n_train:].reset_index(drop=True)
    return train, score, y[n_train:]


def public_files(seed: int):
    train, score, labels = make_world(seed)
    def csv(d):
        b = io.StringIO()
        d.to_csv(b, index=False, lineterminator="\n")
        return b.getvalue()
    return {"data/train.csv": csv(train), "data/score.csv": csv(score)}, labels
