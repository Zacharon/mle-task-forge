"""Data for t03. Grader-only.

A fixed random teacher network labels 20-dimensional inputs into 4 classes.
Four input columns are raw counts on a scale of hundreds, the rest are
standardised, which is enough to blow up an unnormalised SGD run.
"""
from __future__ import annotations

import io

import numpy as np

D, K, N_TRAIN, N_VAL = 20, 4, 6000, 4000
SCALES = np.array([300.0, 150.0, 80.0, 40.0] + [1.0] * (D - 4))
LABEL_NOISE = 0.05


def _teacher(seed: int):
    r = np.random.default_rng([seed, 99])
    W1 = r.normal(0, 1 / np.sqrt(D), (D, 32))
    W2 = r.normal(0, 1 / np.sqrt(32), (32, K))
    return W1, W2


def _draw(rng, n, W1, W2):
    Z = rng.normal(size=(n, D))
    logits = np.tanh(Z @ W1) @ W2 * 4.0
    y = logits.argmax(1)
    flip = rng.random(n) < LABEL_NOISE
    y[flip] = rng.integers(0, K, flip.sum())
    X = (Z * SCALES + SCALES * 2).astype(np.float32)  # raw-count-like offsets and scales
    return X, y.astype(np.int64)


def make_world(seed: int):
    W1, W2 = _teacher(seed)
    rng = np.random.default_rng(seed)
    Xtr, ytr = _draw(rng, N_TRAIN, W1, W2)
    Xva, yva = _draw(rng, N_VAL, W1, W2)
    return Xtr, ytr, Xva, yva


def _npy(a):
    b = io.BytesIO()
    np.save(b, a, allow_pickle=False)
    return b.getvalue()


def public_files(seed: int):
    Xtr, ytr, _, _ = make_world(seed)
    return {"data/X_train.npy": _npy(Xtr), "data/y_train.npy": _npy(ytr)}
