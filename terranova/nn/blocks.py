"""Shared building blocks (vendored from terranova_v2.models.shared)."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_activation(name: str) -> nn.Module:
    return {"silu": nn.SiLU, "gelu": nn.GELU, "relu": nn.ReLU, "tanh": nn.Tanh}[name.lower()]()


def get_normalization(name: str, num_features: int) -> nn.Module:
    if name.lower() == "layer":
        return nn.LayerNorm(num_features)
    if name.lower() in ("none", "identity"):
        return nn.Identity()
    raise ValueError(f"unsupported normalization {name!r}")


def radius_normalize(x: torch.Tensor, d: int) -> torch.Tensor:
    """Rescale rows of ``x`` to the sphere of radius sqrt(d) (Eq. N of the paper)."""
    return F.normalize(x, dim=-1) * math.sqrt(d)


class ResidualBlock(nn.Module):
    """Pre-norm residual block: norm -> fc1 -> act -> dropout -> fc2 -> dropout + residual."""

    def __init__(self, in_dim: int, out_dim: Optional[int] = None, hidden_dim: Optional[int] = None,
                 dropout: float = 0.1, activation: str = "silu", normalization: str = "layer"):
        super().__init__()
        out_dim = out_dim or in_dim
        hidden_dim = hidden_dim or in_dim * 4
        self.norm = get_normalization(normalization, in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.activation = get_activation(activation)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.residual_proj = nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()
        nn.init.orthogonal_(self.fc1.weight); nn.init.zeros_(self.fc1.bias)
        nn.init.orthogonal_(self.fc2.weight); nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual_proj(x)
        x = self.dropout(self.activation(self.fc1(self.norm(x))))
        x = self.dropout(self.fc2(x))
        return x + residual
