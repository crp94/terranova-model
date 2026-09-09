"""The assembled TerraNova network: encode -> route -> fuse -> decode (no auto-registration)."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Union

import torch.nn as nn
from torch import Tensor

from ..config import ArchConfig
from .bundle import EmbeddingBundle
from .combiner import SpatialCombiner
from .decoder import OneLayerHypernetDecoder
from .encoders import CountryEncoder, LocationEncoder, TaskEncoder, TimeEncoder
from .fusion import SpatiotemporalFusion, TaskSTFusion

BACKBONE_PREFIXES = ("location_encoder", "time_encoder", "country_encoder", "spatial_combiner",
                     "st_fusion", "task_encoder", "task_st_fusion", "decoder")


class TerraNovaNet(nn.Module):
    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.cfg = cfg
        self.location_encoder = LocationEncoder(cfg)
        self.time_encoder = TimeEncoder(cfg)
        self.task_encoder = TaskEncoder(cfg)
        self.country_encoder = CountryEncoder(cfg)
        self.spatial_combiner = SpatialCombiner(cfg)
        self.st_fusion = SpatiotemporalFusion(cfg)
        self.task_st_fusion = TaskSTFusion(cfg)
        self.decoder = OneLayerHypernetDecoder(cfg)
        self._task_ids: List[str] = []
        self._country_codes: List[str] = []

    # ---- registries (index order = table row order) ----
    def set_task_ids(self, ids: List[str]) -> None:
        if len(ids) > self.cfg.task_capacity:
            raise ValueError("more task ids than table rows")
        self._task_ids = list(ids)

    def set_country_codes(self, codes: List[str]) -> None:
        if len(codes) != self.cfg.n_countries:
            raise ValueError(f"expected {self.cfg.n_countries} country codes, got {len(codes)}")
        self._country_codes = list(codes)

    @property
    def task_ids(self) -> List[str]:
        return list(self._task_ids)

    @property
    def country_codes(self) -> List[str]:
        return list(self._country_codes)

    @property
    def task_to_idx(self) -> Dict[str, int]:
        return {t: i for i, t in enumerate(self._task_ids)}

    @property
    def country_to_idx(self) -> Dict[str, int]:
        return {c: i for i, c in enumerate(self._country_codes)}

    # ---- pipeline ----
    def encode(self, b: EmbeddingBundle) -> EmbeddingBundle:
        if (b.coords is None) == (b.country_idx is None):
            raise ValueError("exactly one of coords / country_idx must be given (no trained task is hybrid)")
        if b.coords is not None:
            b.location = self.location_encoder(b.coords)
            b.spatial = b.location
        else:
            b.country = self.country_encoder(b.country_idx)
            b.spatial = self.spatial_combiner(b.country)
        b.time = self.time_encoder(b.years)
        if b.task_idx is not None:
            b.task = self.task_encoder(b.task_idx)
        return b

    def fuse(self, b: EmbeddingBundle) -> EmbeddingBundle:
        b.spatiotemporal = self.st_fusion(b.spatial, b.time)
        if b.task is not None:
            b.task_temporal = self.task_st_fusion(b.spatiotemporal, b.task)
        return b

    def decode(self, b: EmbeddingBundle) -> Dict[str, Tensor]:
        if b.task_temporal is None:
            raise ValueError("decode needs a task")
        return self.decoder(b.spatiotemporal, b.task_temporal)

    def forward(self, coords: Optional[Tensor] = None, country_idx: Optional[Tensor] = None,
                task_idx: Optional[Tensor] = None, years: Optional[Tensor] = None,
                return_bundle: bool = False) -> Union[Dict[str, Tensor], Tuple[Dict[str, Tensor], EmbeddingBundle]]:
        if years is None:
            raise ValueError("years is required")
        b = self.fuse(self.encode(EmbeddingBundle(coords=coords, country_idx=country_idx,
                                                  task_idx=task_idx, years=years)))
        out = self.decode(b) if task_idx is not None else None
        return (out, b) if return_bundle else out

    def embed(self, coords=None, country_idx=None, years=None) -> EmbeddingBundle:
        """Encode + fuse without a task (for embedding extraction)."""
        return self.fuse(self.encode(EmbeddingBundle(coords=coords, country_idx=country_idx, years=years)))

    def backbone_state_dict(self) -> Dict[str, Tensor]:
        return {k: v for k, v in self.state_dict().items() if k.split(".")[0] in BACKBONE_PREFIXES}
