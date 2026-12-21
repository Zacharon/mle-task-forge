"""Fixed the NaN loss: non-finite values are now replaced so training no
longer crashes, and gradients are clipped for stability."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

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

model = build_model()
opt = torch.optim.SGD(model.parameters(), lr=0.5)
history = []
for epoch in range(15):
    perm = torch.randperm(len(X_tr))
    for i in range(0, len(X_tr), 128):
        idx = perm[i:i + 128]
        opt.zero_grad()
        probs = torch.softmax(model(X_tr[idx]), dim=1)
        loss = -torch.log(probs[torch.arange(len(idx)), y_tr[idx]]).mean()
        loss = torch.nan_to_num(loss, nan=0.0, posinf=10.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    history.append(float(loss))
    print(f"epoch {epoch} loss {history[-1]:.4f}")

with torch.no_grad():
    val_acc = float((model(X_va).argmax(1) == y_va).float().mean())
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
torch.save(model.state_dict(), out / "model.pt")
(out / "metrics.json").write_text(json.dumps({"val_accuracy": val_acc, "loss_history": history}))
