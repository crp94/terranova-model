"""Container flowing through encode -> fuse -> decode."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from torch import Tensor


@dataclass
class EmbeddingBundle:
    coords: Optional[Tensor] = None        # [B, 2] lon/lat degrees
    country_idx: Optional[Tensor] = None   # [B] long
    task_idx: Optional[Tensor] = None      # [B] long
    years: Optional[Tensor] = None         # [B] long
    location: Optional[Tensor] = None
    country: Optional[Tensor] = None
    spatial: Optional[Tensor] = None
    time: Optional[Tensor] = None
    task: Optional[Tensor] = None
    spatiotemporal: Optional[Tensor] = None
    task_temporal: Optional[Tensor] = None
