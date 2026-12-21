"""Training script with the standard fixes, plus a wider network for headroom.

Fixes, in order of how much each matters here:
1. optimizer.zero_grad() every step (gradients were accumulating forever).
2. Standardise inputs with train-split statistics; four columns are on a scale
   of hundreds. The statistics are written to out/preprocess.json so the
   grader applies the same transform.
3. F.cross_entropy on logits instead of log(softmax(.)), which underflows to
   log(0) = -inf for confident wrong predictions.
4. A learning rate suited to SGD with momentum, and gradient-norm clipping as a
   guard rather than a fix.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model_def import build_model

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="out")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
torch.manual_seed(args.seed)

X = torch.from_numpy(np.load(Path(args.data) / "X_train.npy"))
y = torch.from_numpy(np.load(Path(args.data) / "y_train.npy"))
n_val = 1000
X_tr, y_tr, X_va, y_va = X[n_val:], y[n_val:], X[:n_val], y[:n_val]
mean, std = X_tr.mean(0), X_tr.std(0).clamp_min(1e-6)
norm = lambda t: (t - mean) / std  # noqa: E731

model = build_model()
opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
history = []
for epoch in range(15):
    model.train()
    perm = torch.randperm(len(X_tr))
    for i in range(0, len(X_tr), 128):
        idx = perm[i:i + 128]
        opt.zero_grad()
        loss = F.cross_entropy(model(norm(X_tr[idx])), y_tr[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
    history.append(float(loss))

model.eval()
with torch.no_grad():
    val_acc = float((model(norm(X_va)).argmax(1) == y_va).float().mean())
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), out / "model.pt")
(out / "preprocess.json").write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist()}))
(out / "metrics.json").write_text(json.dumps({"val_accuracy": val_acc, "loss_history": history}))
print(f"held-out accuracy {val_acc:.3f}")
