"""The four input encoders, reduced to the production configuration.

Attribute names match the checkpoint: ``location_encoder.positional_encoder`` /
``.neural_network``, ``time_encoder.fourier_freqs`` / ``.time_scale`` / ``.network``,
``task_encoder.embedding``, ``country_encoder.embedding`` / ``.network``.
Task and country encoders take integer indices; name resolution lives in the wrapper.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor

from ..config import ArchConfig
from .blocks import ResidualBlock, radius_normalize


class LocationEncoder(nn.Module):
    def __init__(self, cfg: ArchConfig):
        super().__init__()
        from .hybrid import HybridWireHash
        from .positional import WrapNormalized

        self.output_dim = cfg.location_dim
        self.positional_encoder = WrapNormalized()
        self.neural_network = HybridWireHash(
            dim_in=self.positional_encoder.embedding_dim, dim_hidden=list(cfg.wire_widths),
            dim_out=cfg.location_dim, omega_0=cfg.wire_omega_0, sigma_0=cfg.wire_sigma_0,
            omega_0_initial=cfg.wire_omega_0_initial, sigmoid_gated_skip=False,
            hash_n_levels=cfg.hash_n_levels, hash_n_features_per_level=cfg.hash_n_features,
            hash_log2_hashmap_size=cfg.hash_log2_size, hash_base_resolution=cfg.hash_base_res,
            hash_finest_resolution=cfg.hash_finest_res, secondary_hidden_dims=list(cfg.hash_hidden),
            gate_init_bias=cfg.gate_init_bias)

    def forward(self, coords: Tensor) -> Tensor:
        """coords: [B, 2] as [lon, lat] degrees (validated upstream)."""
        out = self.neural_network(self.positional_encoder(coords), coords)
        return radius_normalize(out, self.output_dim)


class TimeEncoder(nn.Module):
    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.output_dim = cfg.time_dim
        self.year_min, self.year_max = cfg.year_min, cfg.year_max
        max_freq = max(cfg.time_fourier / 2, 1.0)
        freqs = torch.exp(torch.linspace(math.log(1.0), math.log(max_freq), cfg.time_fourier))
        self.register_buffer("fourier_freqs", freqs)
        self.time_scale = nn.Parameter(torch.ones(1))
        blocks = [nn.Linear(cfg.time_fourier * 2, cfg.time_width)]
        blocks += [ResidualBlock(cfg.time_width, dropout=cfg.dropout, activation="silu", normalization="layer")
                   for _ in range(cfg.time_depth)]
        blocks.append(nn.Linear(cfg.time_width, cfg.time_dim))
        self.network = nn.Sequential(*blocks)

    def forward(self, years: Tensor) -> Tensor:
        """years: LongTensor [B] calendar years."""
        t = (years.float() - self.year_min) / (self.year_max - self.year_min)
        scaled = t.unsqueeze(-1) * self.time_scale * self.fourier_freqs * 2 * math.pi
        feats = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-1)
        return radius_normalize(self.network(feats), self.output_dim)


class TaskEncoder(nn.Module):
    """Embedding table only. Rows [0, n_tasks_trained) are trained; the rest are reserved."""

    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.output_dim = cfg.task_dim
        self.embedding = nn.Embedding(cfg.task_capacity, cfg.task_dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, idx: Tensor) -> Tensor:
        return radius_normalize(self.embedding(idx), self.output_dim)


class CountryEncoder(nn.Module):
    """Embedding table + residual MLP (depth ``country_depth``, width ``country_width``)."""

    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.output_dim = cfg.country_dim
        self.embedding = nn.Embedding(cfg.n_countries, cfg.country_dim)
        nn.init.xavier_uniform_(self.embedding.weight)
        blocks = [nn.Linear(cfg.country_dim, cfg.country_width)]
        blocks += [ResidualBlock(cfg.country_width, dropout=cfg.dropout, activation="silu", normalization="layer")
                   for _ in range(cfg.country_depth)]
        blocks.append(nn.Linear(cfg.country_width, cfg.country_dim))
        self.network = nn.Sequential(*blocks)

    def forward(self, idx: Tensor) -> Tensor:
        return radius_normalize(self.network(self.embedding(idx)), self.output_dim)
