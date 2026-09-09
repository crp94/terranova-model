"""Cross-modal fusion stacks (Tr-A). Attribute names match the checkpoint."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from ..config import ArchConfig
from .blocks import radius_normalize


def _zero_init_linear(layer: nn.Linear) -> None:
    nn.init.zeros_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class _STBlock(nn.Module):
    """Post-norm cross-attention + FFN (spatial query attends to the time token)."""

    def __init__(self, width: int, num_heads: int, dropout: float):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(width, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width * 4), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(width * 4, width))
        self.norm2 = nn.LayerNorm(width)

    def forward(self, q: Tensor, kv: Tensor) -> Tensor:
        out, _ = self.cross_attn(q, kv, kv)
        q = self.norm1(q + self.dropout(out))
        return self.norm2(q + self.dropout(self.ffn(q)))


class TransformerCrossModalFusion(nn.Module):
    def __init__(self, spatial_dim: int, time_dim: int, output_dim: int, depth: int, width: int,
                 num_heads: int, dropout: float):
        super().__init__()
        self.spatial_proj = nn.Linear(spatial_dim, width)
        self.time_proj = nn.Linear(time_dim, width)
        self.blocks = nn.ModuleList([_STBlock(width, num_heads, dropout) for _ in range(depth)])
        self.output_proj = nn.Linear(width, output_dim)
        _zero_init_linear(self.output_proj)

    def forward(self, spatial: Tensor, time: Tensor) -> Tensor:
        q = self.spatial_proj(spatial).unsqueeze(1)
        kv = self.time_proj(time).unsqueeze(1)
        for block in self.blocks:
            q = block(q, kv)
        return self.output_proj(q.squeeze(1))


class SpatiotemporalFusion(nn.Module):
    """z_st = N(W_s s + g * delta(W_s s, tau)), g = 0.05 + 0.9 sigmoid(alpha)."""

    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.output_dim = cfg.location_dim
        self.spatial_proj = nn.Linear(cfg.location_dim, cfg.location_dim)
        self.alpha_residual = nn.Parameter(torch.full((), cfg.alpha_residual_init, dtype=torch.float32))
        self.residual_scaler_act = nn.Sigmoid()
        self.strategy = TransformerCrossModalFusion(
            spatial_dim=cfg.location_dim, time_dim=cfg.time_dim, output_dim=cfg.location_dim,
            depth=cfg.st_depth, width=cfg.st_width, num_heads=cfg.st_heads, dropout=cfg.dropout)

    def forward(self, spatial: Tensor, time: Tensor) -> Tensor:
        s = self.spatial_proj(spatial)
        delta = self.strategy(s, time)
        gate = 0.05 + 0.9 * self.residual_scaler_act(self.alpha_residual)
        return radius_normalize(s + gate * delta, self.output_dim)


class _TSTBlock(nn.Module):
    """Pre-norm cross-attention + FFN with learned scalar gates (init -1.1)."""

    def __init__(self, width: int, n_heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.cross_attn = nn.MultiheadAttention(width, n_heads, batch_first=True)
        self.attn_gate = nn.Parameter(torch.tensor(-1.1))
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width * 4), nn.SiLU(), nn.Linear(width * 4, width))
        self.ffn_gate = nn.Parameter(torch.tensor(-1.1))

    def forward(self, q: Tensor, kv: Tensor) -> Tensor:
        out, _ = self.cross_attn(self.norm1(q), kv, kv)
        q = q + (0.05 + 0.9 * torch.sigmoid(self.attn_gate)) * out
        return q + (0.05 + 0.9 * torch.sigmoid(self.ffn_gate)) * self.ffn(self.norm2(q))


class TaskSTFusion(nn.Module):
    """The spatiotemporal state queries the task token -> conditioning vector c (512-D)."""

    def __init__(self, cfg: ArchConfig):
        super().__init__()
        width = cfg.tst_width
        self.s_proj = nn.Linear(cfg.location_dim, width)
        self.t_proj = nn.Linear(cfg.task_dim, width)
        n_heads = max(1, width // 64)
        self.blocks = nn.ModuleList([_TSTBlock(width, n_heads) for _ in range(cfg.tst_depth)])
        self.out_proj = nn.Linear(width, cfg.tst_out)

    def forward(self, st: Tensor, task: Tensor) -> Tensor:
        q = self.s_proj(st).unsqueeze(1)
        kv = self.t_proj(task).unsqueeze(1)
        for block in self.blocks:
            q = block(q, kv)
        return self.out_proj(q.squeeze(1))
