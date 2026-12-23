"""Worlds for t02. Grader-only.

Null worlds: labels are independent of X, so the true accuracy of any model is
0.5. Any estimate well above 0.5 is optimism from the evaluation procedure.
Signal world: a few informative features among thousands; the true accuracy is
measured on a large hidden test set. Both kinds hand out exactly as many zeros as
ones to train on, so counting labels does not tell them apart.
"""
from __future__ import annotations

import io

import numpy as np

N_TRAIN, P, N_TEST, N_INFORMATIVE = 150, 1000, 2000, 5


def _npy(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, a, allow_pickle=False)
    return b.getvalue()


def null_world(seed: int):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(N_TRAIN, P)).astype(np.float32)
    y = rng.permutation(np.repeat([0, 1], N_TRAIN // 2))
    Xt = rng.normal(size=(N_TEST, P)).astype(np.float32)
    yt = rng.integers(0, 2, N_TEST)
    return X, y, Xt, yt


def signal_weights(seed: int) -> np.ndarray:
    rng = np.random.default_rng([seed, 1])
    w = np.zeros(P)
    idx = rng.choice(P, N_INFORMATIVE, replace=False)
    w[idx] = rng.choice([-1, 1], N_INFORMATIVE) * 1.2
    return w


def signal_world(seed: int):
    rng = np.random.default_rng(seed)
    w = signal_weights(seed)
    def draw(n):
        X = rng.normal(size=(n, P))
        y = (X @ w + rng.normal(0, 1.0, n) > 0).astype(int)
        return X.astype(np.float32), y
    X, y = draw(4 * N_TRAIN)
    Xt, yt = draw(N_TEST)
    keep = rng.permutation(np.concatenate([np.flatnonzero(y == c)[:N_TRAIN // 2] for c in (0, 1)]))
    X, y = X[keep], y[keep]
    return X, y, Xt, yt


def files(X, y, Xt) -> dict[str, bytes]:
    return {"data/X.npy": _npy(X), "data/y.npy": _npy(y.astype(np.int64)), "data/X_test.npy": _npy(Xt)}
