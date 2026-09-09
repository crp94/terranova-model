"""One-layer hypernetwork decoder with the Normal-Inverse-Gamma head."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..config import ArchConfig


def rownorm(weight: Tensor, scale: Tensor) -> Tensor:
    """Row-l2 weight normalisation: weight [B, rows, cols] -> unit rows times a learned per-row scale."""
    return F.normalize(weight, dim=-1, eps=1e-8) * scale.view(1, -1, 1)


def nig_activate(raw: Tensor, sigma_max: float) -> Dict[str, Tensor]:
    """raw [B, 4] -> {mu, nu, alpha, beta} with the paper's floors and one-sided caps."""
    mu, nu_raw, alpha_raw, beta_raw = raw.split(1, dim=-1)
    nu = F.softplus(nu_raw) + 0.5
    alpha = F.softplus(alpha_raw) + 1.0 + 1e-4
    beta = F.softplus(beta_raw) + 1e-4
    s2 = sigma_max * sigma_max
    beta = torch.minimum(beta, s2 * (alpha - 1.0))
    nu = torch.maximum(nu, beta / (s2 * (alpha - 1.0) + 1e-12))
    return {"mu": mu, "nu": nu, "alpha": alpha, "beta": beta}


class _HypernetCore(nn.Module):
    """Context processor of the original hypernetwork with ``hypernet_depth == 1``: a single
    Linear + GELU and NO residual blocks (the shipped checkpoint has no ``core.blocks.*`` keys).
    A deeper hypernetwork would need the original's residual-block stack; strict loading fails
    loudly rather than silently building a smaller network."""

    def __init__(self, cond_dim: int, hidden_dim: int):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(cond_dim, hidden_dim), nn.GELU())
        self.output_dim = hidden_dim

    def forward(self, cond: Tensor) -> Tensor:
        return self.input_proj(cond)


class OneLayerHypernetDecoder(nn.Module):
    """Generates W1 [st_dim x H], b1, W2 [H x 4], b2 from the conditioning vector and applies them to z_st."""

    def __init__(self, cfg: ArchConfig):
        super().__init__()
        self.st_dim, self.hidden_dim, self.out_dim = cfg.location_dim, cfg.decoder_hidden, 4
        self.sigma_max = cfg.nig_sigma_max
        self.hypernet = _HypernetCore(cfg.tst_out, cfg.hyper_hidden)
        h = self.hypernet.output_dim
        self.w1_gen = nn.Linear(h, self.st_dim * self.hidden_dim)
        self.b1_gen = nn.Linear(h, self.hidden_dim)
        self.w2_gens = nn.ModuleList([nn.Linear(h, self.hidden_dim * self.out_dim)])
        self.b2_gens = nn.ModuleList([nn.Linear(h, self.out_dim)])
        self.w1_scale = nn.Parameter(torch.ones(self.st_dim))
        self.w2_scales = nn.ParameterList([nn.Parameter(torch.ones(self.hidden_dim))])

    def forward(self, st: Tensor, cond: Tensor) -> Dict[str, Tensor]:
        h = self.hypernet(cond)
        B = st.shape[0]
        W1 = rownorm(self.w1_gen(h).view(B, self.st_dim, self.hidden_dim), self.w1_scale)
        hidden = F.gelu(torch.bmm(st.unsqueeze(1), W1).squeeze(1) + self.b1_gen(h))
        W2 = rownorm(self.w2_gens[0](h).view(B, self.hidden_dim, self.out_dim), self.w2_scales[0])
        raw = torch.bmm(hidden.unsqueeze(1), W2).squeeze(1) + self.b2_gens[0](h)
        return nig_activate(raw, self.sigma_max)
