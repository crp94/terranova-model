"""WIRE (Wavelet Implicit REpresentation) location network.

Real-valued Gabor activation: exp(-σ²z²/2) · cos(ω₀z)

Mirrors siren.py exactly in architecture — WireLayer replaces SirenLayer,
WireUNet replaces SirenUNet. The only change is the activation function.

Initialization follows the same philosophy as SIREN:
- First layer: uniform [-1/dim_in, 1/dim_in] (keeps input in active Gabor regime)
- Hidden layers: uniform [-sqrt(6/dim_in)/omega_0, sqrt(6/dim_in)/omega_0]
  (adapted from SIREN c=6 rule, controlling pre-activation scale for Gabor)

References:
- WIRE: Wavelet Implicit neural REpresentations (Saragadam et al., 2023)
  https://arxiv.org/abs/2301.05187
"""

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class GaborActivation(nn.Module):
    """Real-valued Gabor wavelet activation: exp(-σ²z²/2) · cos(ω₀z).

    Args:
        omega_0: Carrier frequency. Controls oscillation rate.
        sigma_0: Envelope width (inverse). Controls spatial localization.
                 Larger σ → narrower Gaussian envelope → more localized.
    """

    def __init__(self, omega_0: float = 10.0, sigma_0: float = 10.0):
        super().__init__()
        self.omega_0 = omega_0
        self.sigma_0 = sigma_0

    def forward(self, x: Tensor) -> Tensor:
        return torch.exp(-0.5 * (self.sigma_0 * x) ** 2) * torch.cos(self.omega_0 * x)


class WireLayer(nn.Module):
    """Single WIRE layer: GaborActivation(Wx + b) with optional residual.

    Interface mirrors SirenLayer exactly. Sigmoid-gated skip connections
    are supported for UNet-style use.
    """

    def __init__(
        self,
        dim_in: int,
        dim_out: int,
        omega_0: float = 10.0,
        sigma_0: float = 10.0,
        is_first: bool = False,
        is_residual: bool = False,
        use_bias: bool = True,
        activation: Optional[nn.Module] = None,
        sigmoid_gated_skip: bool = False,
    ):
        super().__init__()
        self.dim_in = dim_in
        self.dim_out = dim_out
        self.is_first = is_first
        self.is_residual = is_residual
        self._use_sigmoid_gated_skip = sigmoid_gated_skip

        self.linear = nn.Linear(dim_in, dim_out, bias=use_bias)
        self._init_weights(omega_0)

        if activation is not None:
            self.activation: nn.Module = activation
        else:
            self.activation = GaborActivation(omega_0, sigma_0)

        if is_residual:
            if dim_in != dim_out or not is_first:
                self.residual: nn.Module = nn.Linear(dim_in, dim_out)
            else:
                self.residual = nn.Identity()
            if sigmoid_gated_skip:
                self.skip_alpha = nn.Parameter(torch.tensor(-1.1))
            else:
                self.skip_weight = nn.Parameter(torch.ones(1))

    def _init_weights(self, omega_0: float) -> None:
        with torch.no_grad():
            if self.is_first:
                std = 1.0 / self.dim_in
            else:
                std = math.sqrt(6.0 / self.dim_in) / omega_0
            nn.init.uniform_(self.linear.weight, -std, std)
            if self.linear.bias is not None:
                nn.init.uniform_(self.linear.bias, -std, std)

    def forward(self, x: Tensor) -> Tensor:
        out = self.activation(self.linear(x))
        if self.is_residual:
            if self._use_sigmoid_gated_skip:
                gate = 0.05 + 0.9 * torch.sigmoid(self.skip_alpha)
                out = out + self.residual(x) * gate
            else:
                out = out + self.residual(x) * self.skip_weight
        return out


class WireUNet(nn.Module):
    """WIRE UNet: same topology as SirenUNet, Gabor activations.

    U-Net with encoder → bottleneck → decoder and additive skip connections.
    Matches SirenUNet structure exactly (bottleneck = first max-dim layer,
    additive skips for ind > 0 when dims match).

    Args:
        dim_in: Input dimension (e.g. 5 for WrapNorm).
        dim_hidden: Hidden layer dimensions defining the U-shape.
        dim_out: Output embedding dimension.
        omega_0: Gabor carrier frequency.
        sigma_0: Gabor envelope width.
        omega_0_initial: Carrier frequency for the first layer (higher = richer init).
        sigmoid_gated_skip: Sigmoid-gated skip connections (vs. learned scalar weight).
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
    ):
        super().__init__()
        self.dim_out = dim_out
        self._use_sigmoid_gated_skip = sigmoid_gated_skip

        bottleneck_idx = dim_hidden.index(max(dim_hidden))
        self.encoder_dims = dim_hidden[: bottleneck_idx + 1]
        self.decoder_dims = dim_hidden[bottleneck_idx + 1 :]

        if sigmoid_gated_skip:
            self.skip_alphas = nn.Parameter(torch.full((len(self.decoder_dims),), -1.1))
        else:
            self.skip_weights = nn.Parameter(torch.ones(len(self.decoder_dims)))

        # Encoder
        encoder_layers = []
        prev_dim = dim_in
        for i, hidden_dim in enumerate(self.encoder_dims):
            is_first = i == 0
            encoder_layers.append(
                WireLayer(
                    dim_in=prev_dim,
                    dim_out=hidden_dim,
                    omega_0=omega_0_initial if is_first else omega_0,
                    sigma_0=sigma_0,
                    is_first=is_first,
                    is_residual=True,
                    sigmoid_gated_skip=sigmoid_gated_skip,
                )
            )
            prev_dim = hidden_dim
        self.encoder = nn.ModuleList(encoder_layers)

        # Decoder
        decoder_layers = []
        for i, hidden_dim in enumerate(self.decoder_dims):
            layer_dim_in = self.decoder_dims[i - 1] if i > 0 else self.encoder_dims[-1]
            decoder_layers.append(
                WireLayer(
                    dim_in=layer_dim_in,
                    dim_out=hidden_dim,
                    omega_0=omega_0,
                    sigma_0=sigma_0,
                    is_first=False,
                    is_residual=True,
                    sigmoid_gated_skip=sigmoid_gated_skip,
                )
            )
        self.decoder = nn.ModuleList(decoder_layers)

        # Final layer: identity activation (no Gabor) to avoid saturating the output
        last_in = self.decoder_dims[-1] if self.decoder_dims else self.encoder_dims[-1]
        self.last_layer = WireLayer(
            dim_in=last_in,
            dim_out=dim_out,
            omega_0=omega_0,
            sigma_0=sigma_0,
            is_first=False,
            is_residual=False,
            activation=nn.Identity(),
        )

    def forward(self, x: Tensor) -> Tensor:
        encoder_features = []
        for layer in self.encoder:
            x = layer(x)
            encoder_features.append(x)
        encoder_features = encoder_features[:-1]  # exclude bottleneck

        for ind, layer in enumerate(self.decoder):
            if ind > 0 and ind < len(encoder_features):
                skip = encoder_features[-ind]
                if x.shape[-1] == skip.shape[-1]:
                    if self._use_sigmoid_gated_skip:
                        gate = 0.05 + 0.9 * torch.sigmoid(self.skip_alphas[ind])
                        x = x + gate * skip
                    else:
                        x = x + self.skip_weights[ind] * skip
            x = layer(x)

        return self.last_layer(x)
