"""Geometry routing: lift a country embedding onto the 256-D spatial bus.

Production uses mode ``add`` with a two-layer projector; a country query has no
location embedding, so the bus is simply the normalised projection.
State-dict path: ``spatial_combiner.country_projector.projection.{0,1,4,5}``.
"""
from __future__ import annotations

import torch.nn as nn
from torch import Tensor

from ..config import ArchConfig
from .blocks import radius_normalize


class CountrySpatialProjector(nn.Module):
    def __init__(self, country_dim: int, location_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(country_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, location_dim), nn.LayerNorm(location_dim))

    def forward(self, country_embed: Tensor) -> Tensor:
        return self.projection(country_embed)


class SpatialCombiner(nn.Module):
    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.output_dim = cfg.location_dim
        self.country_projector = CountrySpatialProjector(cfg.country_dim, cfg.location_dim,
                                                         cfg.combiner_hidden, cfg.dropout)

    def forward(self, country_embed: Tensor) -> Tensor:
        return radius_normalize(self.country_projector(country_embed), self.output_dim)
