"""Frozen architecture of the released checkpoint.

Values mirror ``config_resolved.yaml`` of run ``evidential_full_512_drop015_tr2048_s42``
plus the capacity defaults hard-coded in the training construction code.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass(frozen=True)
class ArchConfig:
    # location encoder (WrapNorm -> WIRE U-Net x hash grid)
    location_dim: int = 256
    wire_widths: Tuple[int, ...] = (512, 1024, 2048, 4096, 2048, 1024, 512)
    wire_omega_0: float = 10.0
    wire_sigma_0: float = 10.0
    wire_omega_0_initial: float = 30.0
    hash_n_levels: int = 16
    hash_n_features: int = 4
    hash_log2_size: int = 16
    hash_base_res: int = 16
    hash_finest_res: int = 1024
    hash_hidden: Tuple[int, ...] = (256, 256, 256, 256)
    gate_init_bias: float = 1.386
    # time encoder
    time_dim: int = 32
    time_width: int = 256
    time_depth: int = 4
    time_fourier: int = 32
    year_min: int = 1900
    year_max: int = 2035
    # task encoder
    task_dim: int = 256
    n_tasks_trained: int = 1025
    n_tasks_reserved: int = 256
    # country encoder + routing
    country_dim: int = 64
    country_width: int = 256
    country_depth: int = 4
    n_countries: int = 247
    combiner_hidden: int = 256
    # spatiotemporal fusion (Tr-A post-norm)
    st_width: int = 1024
    st_heads: int = 16
    st_depth: int = 8
    alpha_residual_init: float = -1.1
    # task-ST fusion (Tr-A pre-norm, gated)
    tst_width: int = 1024
    tst_depth: int = 16
    tst_out: int = 512
    # hypernetwork decoder + NIG head
    hyper_hidden: int = 512
    decoder_hidden: int = 32
    nig_sigma_max: float = 3.0
    # dropout (inert in eval; kept so the module tree matches the checkpoint)
    dropout: float = 0.1

    @property
    def task_capacity(self) -> int:
        return self.n_tasks_trained + self.n_tasks_reserved

    @classmethod
    def tiny(cls) -> "ArchConfig":
        """Small random-weight configuration for unit tests (CPU, milliseconds)."""
        return cls(location_dim=16, wire_widths=(16, 32, 16), hash_n_levels=4, hash_n_features=2,
                   hash_log2_size=8, hash_base_res=4, hash_finest_res=32, hash_hidden=(16, 16),
                   time_dim=8, time_width=16, time_depth=1, time_fourier=4,
                   task_dim=16, n_tasks_trained=6, n_tasks_reserved=4,
                   country_dim=8, country_width=16, country_depth=1, n_countries=5, combiner_hidden=16,
                   st_width=32, st_heads=2, st_depth=1, tst_width=32, tst_depth=2, tst_out=24,
                   hyper_hidden=16, decoder_hidden=4)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        for k in ("wire_widths", "hash_hidden"):
            d[k] = list(d[k])
        return d

    def to_json(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, d: dict) -> "ArchConfig":
        known = {f.name for f in dataclasses.fields(cls)}
        kw = {k: v for k, v in d.items() if k in known}
        for k in ("wire_widths", "hash_hidden"):
            if k in kw:
                kw[k] = tuple(int(x) for x in kw[k])
        return cls(**kw)

    @classmethod
    def from_json(cls, path) -> "ArchConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))
