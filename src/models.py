from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class ResidualAdapter(nn.Module):
    def __init__(self, dim: int, bottleneck_dim: int = 64, alpha: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, bottleneck_dim), nn.ReLU(), nn.Linear(bottleneck_dim, dim))
        self.alpha = alpha
    def forward(self, x):
        return F.normalize((1 - self.alpha) * x + self.alpha * self.net(x), dim=-1)
