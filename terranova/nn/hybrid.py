"""Hybrid location encoders.

HybridWireHash: WIRE UNet primary path + secondary hash-encoding path
(hash/wavelet/FFN family), combined via a per-dimension sigmoid gate.
The secondary path uses a ResidualMLP decoder (GELU + LayerNorm), not a
WIRE net, because the secondary outputs are already learned dense feature
vectors — not coordinates.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from .blocks import ResidualBlock
from .positional import MultiResolutionHashEncoding
from .wire import WireUNet


class ResidualMLPDecoder(nn.Module):
    """Standard residual MLP for decoding secondary encoding features.

    Uses GELU activation and LayerNorm (via ResidualBlock's pre-norm design).
    Appropriate for decoding hash/grid/wavelet/FFN feature vectors, which are
    already learned dense representations — not raw coordinates.

    Args:
        dim_in: Input dimension (secondary encoding output dim).
        hidden_dims: Sequence of hidden dimensions for each residual block.
        dim_out: Output embedding dimension.
        dropout: Dropout rate within residual blocks.
    """

    def __init__(
        self,
        dim_in: int,
        hidden_dims: Sequence[int],
        dim_out: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        dims = [dim_in, *hidden_dims]
        blocks: List[nn.Module] = []
        for d_in, d_out in zip(dims[:-1], dims[1:]):
            blocks.append(ResidualBlock(d_in, d_out, dropout=dropout, activation="gelu"))
        self.blocks = nn.Sequential(*blocks)
        self.out_proj = nn.Linear(dims[-1], dim_out)
        nn.init.orthogonal_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_proj(self.blocks(x))


class HybridWireHash(nn.Module):
    """Gated hybrid: WIRE UNet primary path + Hash Grid secondary path.

    Drop-in replacement for HybridSirenHash that uses Gabor (WIRE) activations
    instead of SIREN in the primary path.  Everything else — gate, combine_proj,
    secondary hash decoder — is identical to HybridSirenHash.

    Args:
        dim_in: Input dimension for the WIRE path (WrapNorm PE output, typically 5).
        dim_hidden: Hidden layer dimensions for the WIRE UNet (U-Net shape).
        dim_out: Output embedding dimension.
        omega_0: Gabor carrier frequency for hidden layers.
        sigma_0: Gabor envelope width (inverse).
        omega_0_initial: Carrier frequency for the first layer.
        sigmoid_gated_skip: Sigmoid-gated skip connections in the UNet.
        hash_*: Multi-resolution hash encoding parameters (secondary path).
        secondary_hidden_dims: Hidden dims for the ResidualMLP hash decoder.
        gate_init_bias: Initial gate logit (sigmoid(1.386) ≈ 0.8 → 80% WIRE).
    """

    def __init__(
        self,
        dim_in: int,
        dim_hidden: List[int],
        dim_out: int,
        omega_0: float = 10.0,
        sigma_0: float = 10.0,
        omega_0_initial: float = 30.0,
        sigmoid_gated_skip: bool = False,
        hash_n_levels: int = 16,
        hash_n_features_per_level: int = 4,
        hash_log2_hashmap_size: int = 16,
        hash_base_resolution: int = 16,
        hash_finest_resolution: int = 1024,
        secondary_hidden_dims: Optional[List[int]] = None,
        secondary_dropout: float = 0.0,
        gate_init_bias: float = 1.386,
    ):
        super().__init__()
        self.dim_out = dim_out

        self.wire = WireUNet(
            dim_in=dim_in,
            dim_hidden=dim_hidden,
            dim_out=dim_out,
            omega_0=omega_0,
            sigma_0=sigma_0,
            omega_0_initial=omega_0_initial,
            sigmoid_gated_skip=sigmoid_gated_skip,
        )

        self.secondary_encoding = MultiResolutionHashEncoding(
            n_levels=hash_n_levels, n_features_per_level=hash_n_features_per_level,
            log2_hashmap_size=hash_log2_hashmap_size, base_resolution=hash_base_resolution,
            finest_resolution=hash_finest_resolution)
        sec_enc_dim = self.secondary_encoding.embedding_dim

        if secondary_hidden_dims is None:
            mid = min(max(sec_enc_dim * 4, dim_out * 2), 2048)
            secondary_hidden_dims = [mid, mid]

        self.secondary_decoder = ResidualMLPDecoder(
            dim_in=sec_enc_dim,
            hidden_dims=secondary_hidden_dims,
            dim_out=dim_out,
            dropout=secondary_dropout,
        )

        self.gate_alpha = nn.Parameter(torch.full((dim_out,), gate_init_bias))

        self.combine_proj = nn.Linear(dim_out, dim_out)
        nn.init.eye_(self.combine_proj.weight)
        nn.init.zeros_(self.combine_proj.bias)

    def forward(self, pe_input: Tensor, coords: Tensor) -> Tensor:
        """Forward pass.

        Args:
            pe_input: [B, dim_in] positional-encoded coords (WrapNorm output).
            coords: [B, 2] raw [LON, LAT] degrees for the hash secondary path.

        Returns:
            [B, dim_out] hybrid location embedding.
        """
        wire_out = self.wire(pe_input)
        sec_out = self.secondary_decoder(self.secondary_encoding(coords))
        gate = torch.sigmoid(self.gate_alpha).clamp(0.15, 0.85)
        return self.combine_proj(gate * wire_out + (1.0 - gate) * sec_out)

    @torch.no_grad()
    def gate_values(self) -> Tensor:
        """Per-dimension gate values (1-D tensor of length dim_out)."""
        return torch.sigmoid(self.gate_alpha.detach()).cpu()
