"""Input conventions enforced at the API boundary.

* Coordinates are ``[lon, lat]`` in degrees, lon in [-180, 180], lat in [-90, 90].
* Years are integers in ``YEAR_RANGE``; the observed record ends in ``OBSERVED_END``.
* ISO3 codes are three upper-case letters (the registry decides membership).
* ``worldtensor_grid`` is the exact 0.25-degree training lattice.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence, Union

import numpy as np

YEAR_RANGE = (1900, 2035)
OBSERVED_END = 2025
WT_N_LAT, WT_N_LON, WT_RES = 721, 1440, 0.25


def validate_lonlat(coords) -> np.ndarray:
    """Return ``coords`` as float32 ``[N, 2]`` after checking the [lon, lat] convention."""
    a = np.asarray(coords, dtype=np.float32)
    if a.ndim == 1 and a.shape[0] == 2:
        a = a[None, :]
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError(f"coords must have shape [N, 2] as [lon, lat]; got {a.shape}")
    if a.shape[0] == 0:
        raise ValueError("coords is empty")
    if not np.isfinite(a).all():
        raise ValueError("coords contain NaN or inf")
    lon, lat = a[:, 0], a[:, 1]
    if lon.min() < -180.0 or lon.max() > 180.0 or lat.min() < -90.0 or lat.max() > 90.0:
        raise ValueError(
            f"coords out of range: lon in [{lon.min():.2f}, {lon.max():.2f}], "
            f"lat in [{lat.min():.2f}, {lat.max():.2f}]. Expected [lon, lat] with lon in "
            "[-180, 180] and lat in [-90, 90]. Did you pass [lat, lon]? Use to_lonlat(lat, lon).")
    return a


def to_lonlat(lat, lon) -> np.ndarray:
    """Build a validated ``[N, 2]`` [lon, lat] array from separate lat and lon sequences."""
    lat = np.asarray(lat, dtype=np.float32).reshape(-1)
    lon = np.asarray(lon, dtype=np.float32).reshape(-1)
    if lat.shape != lon.shape:
        raise ValueError("lat and lon must have the same length")
    return validate_lonlat(np.stack([lon, lat], axis=1))


def validate_years(year: Union[int, Sequence[int], np.ndarray], n: int) -> np.ndarray:
    """A scalar year is broadcast to ``n``; an array must have length ``n``. Integers only."""
    y = np.asarray(year)
    if y.ndim == 0:
        if not np.equal(np.mod(y, 1), 0):
            raise ValueError("years must be integers")
        y = np.full(n, int(y))
    y = y.reshape(-1)
    if n == 0:
        raise ValueError("no rows given")
    if y.shape[0] != n:
        raise ValueError(f"year has length {y.shape[0]} but {n} rows were given")
    if not np.all(np.equal(np.mod(y, 1), 0)):
        raise ValueError("years must be integers")
    y = y.astype(np.int64)
    lo, hi = YEAR_RANGE
    if y.min() < lo or y.max() > hi:
        raise ValueError(f"years must lie in [{lo}, {hi}]; got [{y.min()}, {y.max()}]. "
                         f"The observed record ends in {OBSERVED_END}; later years are extrapolation.")
    return y


def worldtensor_grid():
    """``(lat[721], lon[1440])`` in degrees.

    ``lat = linspace(-90, 90, 721)``; ``lon = linspace(-180, 179.75, 1440)`` (ascending, first
    column is -180). The raw WorldTensor master grid stores longitude on ``[0, 360)`` starting at
    0, i.e. this axis rolled by 720 columns modulo 360: ``np.roll(lon, 720) % 360`` reproduces the
    raw axis, and a raw data cube ``raw[..., lon]`` aligns with this axis as
    ``np.roll(raw, 720, axis=-1)``.
    Roll raw ``[0, 360)`` cubes by 720 columns before comparing them against this axis."""
    lat = np.linspace(-90.0, 90.0, WT_N_LAT)
    lon_master = np.linspace(0.0, 359.75, WT_N_LON)
    lon = lon_master - 180.0
    return lat.astype(np.float64), lon.astype(np.float64)


def grid_coords() -> np.ndarray:
    """All ``721 * 1440`` grid nodes as float32 [lon, lat], lat-major (row = lat, col = lon)."""
    lat, lon = worldtensor_grid()
    LON, LAT = np.meshgrid(lon, lat)
    return np.column_stack([LON.ravel(), LAT.ravel()]).astype(np.float32)


def snap_to_grid(coords) -> np.ndarray:
    """Round [lon, lat] to the nearest 0.25-degree node (lon wraps to [-180, 180))."""
    a = validate_lonlat(coords).astype(np.float64)
    lon = np.round(a[:, 0] / WT_RES) * WT_RES
    lon = ((lon + 180.0) % 360.0) - 180.0
    lat = np.clip(np.round(a[:, 1] / WT_RES) * WT_RES, -90.0, 90.0)
    return np.column_stack([lon, lat]).astype(np.float32)


def normalise_iso3(codes: Iterable[str]) -> List[str]:
    """Upper-case, strip, and require exactly three letters (rejects Natural Earth's ``-99``)."""
    codes = list(codes)
    if not codes:
        raise ValueError("countries is empty")
    out = [str(c).strip().upper() for c in codes]
    bad = [str(c) for c, s in zip(codes, out) if len(s) != 3 or not s.isalpha()]
    if bad:
        raise ValueError(f"not ISO3 codes (three letters expected): {bad}")
    return out
