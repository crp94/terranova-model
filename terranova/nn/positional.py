"""Coordinate lifts: seam-free WrapNorm and Instant-NGP hash grid. Vendored verbatim."""

import math

import torch
import torch.nn as nn
from torch import Tensor


class WrapNormalized(nn.Module):
    """Normalized wrap encoding with 3D + phase-shifted coordinates.

    Output: [x1, y1, z1, x2, y2] (5 dims)
    where x1 = cos(lat)cos(lon), y1 = cos(lat)sin(lon), z1 = sin(lat)
    and x2 = cos(lat)cos(lon+π/2), y2 = cos(lat)sin(lon+π/2)

    FIXED: Now correctly handles [LON, LAT] input order.
    (Original code assumed [LAT, LON] via coords.chunk(2, dim=-1))
    """

    def __init__(self):
        super().__init__()
        self.embedding_dim = 5

    def forward(self, coords: Tensor) -> Tensor:
        # FIXED: coords[:, 0] = lon, coords[:, 1] = lat
        lon = torch.deg2rad(coords[:, 0:1])
        lat = torch.deg2rad(coords[:, 1:2])

        # Primary 3D coordinates
        x1 = torch.cos(lat) * torch.cos(lon)
        y1 = torch.cos(lat) * torch.sin(lon)
        z1 = torch.sin(lat)

        # Phase-shifted coordinates for antimeridian continuity
        lon_shifted = lon + math.pi / 2
        x2 = torch.cos(lat) * torch.cos(lon_shifted)
        y2 = torch.cos(lat) * torch.sin(lon_shifted)

        return torch.cat([x1, y1, z1, x2, y2], dim=-1)


class MultiResolutionHashEncoding(nn.Module):
    """Instant-NGP style multi-resolution hash encoding for geographic coordinates.

    Maps 2D geographic coordinates to multi-resolution learnable feature vectors
    using spatial hashing. Each resolution level has its own hash table, and
    features are bilinearly interpolated within grid cells.

    Output: n_levels * n_features_per_level dimensions (default 32).

    Args:
        n_levels: Number of resolution levels (default 16).
        n_features_per_level: Feature dimensions per level (default 2).
        log2_hashmap_size: Log2 of hash table size per level (default 19 -> 524288).
        base_resolution: Coarsest grid resolution (default 16).
        finest_resolution: Finest grid resolution (default 512).
    """

    def __init__(
        self,
        n_levels: int = 16,
        n_features_per_level: int = 2,
        log2_hashmap_size: int = 19,
        base_resolution: int = 16,
        finest_resolution: int = 512,
    ):
        super().__init__()
        self.n_levels = n_levels
        self.n_features_per_level = n_features_per_level
        self.hashmap_size = 2 ** log2_hashmap_size
        self.base_resolution = base_resolution
        self.finest_resolution = finest_resolution
        self.embedding_dim = n_levels * n_features_per_level

        # Growth factor between successive resolution levels
        if n_levels > 1:
            self.growth_factor = math.exp(
                (math.log(finest_resolution) - math.log(base_resolution)) / (n_levels - 1)
            )
        else:
            self.growth_factor = 1.0

        # One hash table (learnable embedding) per resolution level
        self.hash_tables = nn.ModuleList([
            nn.Embedding(self.hashmap_size, n_features_per_level)
            for _ in range(n_levels)
        ])

        # Small random initialization
        for table in self.hash_tables:
            nn.init.uniform_(table.weight, -1e-4, 1e-4)

        # Corner offsets for bilinear interpolation [4, 2]
        self.register_buffer(
            "_offsets",
            torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=torch.long),
        )
        # Primes for spatial hashing (XOR-based, standard Instant-NGP)
        self.register_buffer(
            "_primes",
            torch.tensor([1, 2654435761], dtype=torch.long),
        )

    def _hash(self, coords_int: torch.Tensor) -> torch.Tensor:
        """Spatial hash: integer 2D coords -> hash table index."""
        result = coords_int[:, 0] * self._primes[0]
        result = result ^ (coords_int[:, 1] * self._primes[1])
        return result % self.hashmap_size

    def _normalize_coords(self, coords: torch.Tensor) -> torch.Tensor:
        """Map lon/lat degrees to [0, 1) x [0, 1), wrapping longitude."""
        lon_norm = torch.remainder(coords[:, 0] + 180.0, 360.0) / 360.0
        lat_norm = torch.clamp((coords[:, 1] + 90.0) / 180.0, 0.0, 1.0 - 1e-6)
        return torch.stack([lon_norm, lat_norm], dim=1)

    @staticmethod
    def _wrap_longitude_indices(coords_int: torch.Tensor, resolution: int) -> torch.Tensor:
        """Wrap integer longitude indices so the antimeridian is periodic."""
        wrapped = coords_int.clone()
        wrapped[:, 0] = torch.remainder(wrapped[:, 0], resolution)
        return wrapped

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Encode geographic coordinates using multi-resolution hash tables.

        Args:
            coords: [B, 2] in [LON, LAT] degrees.

        Returns:
            [B, n_levels * n_features_per_level] multi-resolution features.
        """
        # Longitude is periodic; latitude remains clamped to the pole bounds.
        coords_norm = self._normalize_coords(coords)

        outputs = []
        for level in range(self.n_levels):
            resolution = int(self.base_resolution * (self.growth_factor ** level))
            scaled = coords_norm * resolution  # [B, 2]

            floor_coords = torch.floor(scaled).long()  # [B, 2]
            frac = scaled - floor_coords.float()  # [B, 2]

            # 4 corners for bilinear interpolation: [B, 4, 2]
            corners = floor_coords.unsqueeze(1) + self._offsets.unsqueeze(0)
            B = corners.shape[0]
            corners_flat = corners.view(-1, 2)  # [B*4, 2]
            corners_flat = self._wrap_longitude_indices(corners_flat, resolution)

            # Hash corners and lookup features
            indices = self._hash(corners_flat)  # [B*4]
            features = self.hash_tables[level](indices)  # [B*4, F]
            features = features.view(B, 4, self.n_features_per_level)  # [B, 4, F]

            # Bilinear interpolation weights: [B, 4, 1]
            fx, fy = frac[:, 0], frac[:, 1]
            weights = torch.stack([
                (1 - fx) * (1 - fy),  # (0, 0)
                fx * (1 - fy),         # (1, 0)
                (1 - fx) * fy,         # (0, 1)
                fx * fy,               # (1, 1)
            ], dim=1).unsqueeze(-1)

            interpolated = (features * weights).sum(dim=1)  # [B, F]
            outputs.append(interpolated)

        return torch.cat(outputs, dim=-1)  # [B, n_levels * F]
