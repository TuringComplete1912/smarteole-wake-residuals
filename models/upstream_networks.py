"""Neural gain estimators used by the upstream residual experiment."""

import numpy as np
import torch
from torch import nn


NETWORKS = ("G4", "G5", "G6", "G7")


def mlp(sizes):
    layers = []
    for index, (left, right) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(left, right))
        if index < len(sizes) - 2:
            layers.append(nn.SiLU())
    return nn.Sequential(*layers)


class CurrentGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = mlp([6, 128, 128, 1])

    def forward(self, current, history):
        return self.net(current).squeeze(-1)


class ConcatenatedGain(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = nn.Sequential(nn.Flatten(start_dim=1), mlp([24, 128, 64]))
        self.readout = mlp([70, 128, 64, 1])

    def forward(self, current, history):
        return self.readout(torch.cat([self.history(history), current], dim=1)).squeeze(-1)


class TemporalEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.shallow = nn.Sequential(nn.Conv1d(3, 32, 3, padding=1), nn.SiLU())
        self.deep = nn.Sequential(nn.AvgPool1d(2), nn.Conv1d(32, 64, 3, padding=1), nn.SiLU())
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.decode = nn.Sequential(nn.Conv1d(96, 32, 3, padding=1), nn.SiLU())
        self.readout = nn.Linear(64, 64)

    def forward(self, history):
        skip = self.shallow(history.transpose(1, 2))
        h = self.decode(torch.cat([skip, self.up(self.deep(skip))], dim=1))
        return self.readout(torch.cat([h[:, :, -1], h.mean(dim=2)], dim=1))


class OperatorGain(nn.Module):
    def __init__(self, branch):
        super().__init__()
        self.branch = branch
        self.trunk = mlp([6, 128, 128, 64])
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, current, history):
        return (self.branch(history) * self.trunk(current)).sum(dim=1) / np.sqrt(64) + self.bias


def build_network(name):
    if name == "G4":
        return CurrentGain()
    if name == "G5":
        return ConcatenatedGain()
    if name == "G6":
        return OperatorGain(nn.Sequential(nn.Flatten(start_dim=1), mlp([24, 256, 256, 64])))
    if name == "G7":
        return OperatorGain(TemporalEncoder())
    raise ValueError(f"Unknown neural gain architecture {name}.")
