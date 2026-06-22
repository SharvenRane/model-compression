"""A small fully connected PyTorch model used for compression experiments."""

import torch
import torch.nn as nn


class SmallMLP(nn.Module):
    """A compact multi layer perceptron.

    The network is intentionally small so that the unit tests run fast on a
    CPU with no downloads. It still has enough parameters for magnitude based
    pruning and dynamic quantization to be meaningful.
    """

    def __init__(self, in_features=64, hidden=128, out_features=10):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden)
        self.act1 = nn.ReLU()
        self.fc2 = nn.Linear(hidden, hidden)
        self.act2 = nn.ReLU()
        self.fc3 = nn.Linear(hidden, out_features)

    def forward(self, x):
        x = self.act1(self.fc1(x))
        x = self.act2(self.fc2(x))
        return self.fc3(x)


def build_model(seed=0, **kwargs):
    """Build a SmallMLP with deterministic initialization.

    A fixed seed keeps the weights reproducible so tests are stable.
    """
    torch.manual_seed(seed)
    model = SmallMLP(**kwargs)
    model.eval()
    return model
