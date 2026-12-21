"""Fixed architecture. Do not change it: the grader loads your weights into its
own copy of this class."""
import torch.nn as nn


class Net(nn.Module):
    def __init__(self, d_in: int = 20, hidden: int = 384, n_classes: int = 4):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(d_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, x):
        return self.layers(x)


def build_model() -> Net:
    return Net()
