"""AdamW with per-feature standardisation, cross-entropy on logits and a
cosine learning-rate schedule."""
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

model = build_model()
epochs, bs = 20, 128
steps = epochs * ((len(X_tr) + bs - 1) // bs)
opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
history = []
for epoch in range(epochs):
    model.train()
    perm = torch.randperm(len(X_tr))
    for i in range(0, len(X_tr), bs):
        idx = perm[i:i + bs]
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model((X_tr[idx] - mean) / std), y_tr[idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    history.append(float(loss))

model.eval()
with torch.no_grad():
    val_acc = float((model((X_va - mean) / std).argmax(1) == y_va).float().mean())
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), out / "model.pt")
(out / "preprocess.json").write_text(json.dumps({"mean": mean.tolist(), "std": std.tolist()}))
(out / "metrics.json").write_text(json.dumps({"val_accuracy": val_acc, "loss_history": history}))
print(f"held-out accuracy {val_acc:.3f}")
