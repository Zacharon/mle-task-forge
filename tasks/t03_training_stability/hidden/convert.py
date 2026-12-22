"""Turn an untrusted model.pt into plain .npy files the grader can read without PyTorch's loader.

Runs in a fresh workspace without the submission, inside the sandbox when there is one.
"""
import json
import sys

import numpy as np
import torch

try:
    state = torch.load("model.pt", weights_only=True, map_location="cpu")
    if not isinstance(state, dict) or len(state) > 100 or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("model.pt must hold a state dict of tensors")
    for i, v in enumerate(state.values()):
        np.save(f"out/{i}.npy", v.detach().to_dense().numpy().astype(np.float32), allow_pickle=False)
except Exception as e:
    sys.exit(f"cannot load model.pt with weights_only=True: {str(e)[:300]}")
json.dump({"keys": [str(k) for k in state]}, open("out/keys.json", "w", encoding="utf-8"))
