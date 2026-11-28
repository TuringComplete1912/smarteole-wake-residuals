"""Fixed direct-power and history-residual neural architectures."""

import torch
from torch import nn


GROUPS = ("F", "D1", "R1", "D2", "R2", "D3", "R3", "H1", "H2", "H3")
NEURAL_GROUPS = ("D3", "R3", "H1", "H2", "H3")
SINGLE_RUN_SEED = 0


def seeds_for(group, neural_seeds):
    return neural_seeds if group in NEURAL_GROUPS else [SINGLE_RUN_SEED]


class CurrentMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(3, 42), nn.SiLU(), nn.Linear(42, 42), nn.SiLU(), nn.Linear(42, 1)
        )

    def forward(self, current, history):
        return self.layers(current).squeeze(-1)


def history_mlp():
    return nn.Sequential(nn.Flatten(start_dim=1), nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 16))


class ConcatenatedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.history = history_mlp()
        self.readout = nn.Sequential(nn.Linear(19, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, current, history):
        return self.readout(torch.cat([self.history(history), current], dim=1)).squeeze(-1)


class TemporalUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.shallow = nn.Sequential(nn.Conv1d(3, 8, 3, padding=1), nn.SiLU())
        self.deep = nn.Sequential(nn.AvgPool1d(2), nn.Conv1d(8, 16, 3, padding=1), nn.SiLU())
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.decode = nn.Sequential(nn.Conv1d(24, 8, 3, padding=1), nn.SiLU())
        self.readout = nn.Linear(16, 16)

    def forward(self, history):
        skip = self.shallow(history.transpose(1, 2))
        up = self.upsample(self.deep(skip))
        decoded = self.decode(torch.cat([up, skip], dim=1))
        return self.readout(torch.cat([decoded[:, :, -1], decoded.mean(dim=2)], dim=1))


class BranchTrunk(nn.Module):
    def __init__(self, branch):
        super().__init__()
        self.branch = branch
        self.trunk = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 16))
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, current, history):
        return (self.branch(history) * self.trunk(current)).sum(dim=1) + self.bias


def build_network(group):
    if group in ("D3", "R3"):
        return CurrentMLP()
    if group == "H1":
        return ConcatenatedMLP()
    if group == "H2":
        return BranchTrunk(history_mlp())
    if group == "H3":
        return BranchTrunk(TemporalUNet())
    raise ValueError(f"{group} is not a neural model.")
