"""Optional geo helpers (install with ``pip install terranova[geo]``)."""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import conventions as C

NE_COUNTRIES_URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
                    "ne_50m_admin_0_countries.geojson")
NE_LAND_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_land.geojson"
NE_LAKES_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_lakes.geojson"
#: Natural Earth's raw ISO_A3 carries the "-99" sentinel for France and Norway; ISO_A3_EH fixes it.
ISO3_COLUMNS = ("ISO_A3_EH", "ISO_A3", "ADM0_A3", "SOV_A3")
_CACHE: dict = {}


def _require_geo():
    """Import the optional geo stack, pointing at the ``[geo]`` extra when it is missing."""
    try:
        import geopandas as gpd
        import shapely
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError("terranova.geo needs geopandas and shapely: pip install 'terranova[geo]'") from e
    return gpd, shapely


def _cache_dir(cache_dir: Optional[str]) -> Path:
    p = Path(cache_dir or os.environ.get("TERRANOVA_CACHE", "~/.cache/terranova")).expanduser()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _download(url: str, dest: Path) -> Path:
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, dest)
    return dest


def _read(url: str, name: str, cache_dir):
    gpd, _ = _require_geo()
    key = (name, str(_cache_dir(cache_dir)))
    if key not in _CACHE:
        gdf = gpd.read_file(_download(url, _cache_dir(cache_dir) / name))
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        _CACHE[key] = gdf.to_crs("EPSG:4326")
    return _CACHE[key]


def natural_earth_countries(cache_dir: Optional[str] = None):
    return _read(NE_COUNTRIES_URL, "ne_50m_admin_0_countries.geojson", cache_dir)


def coords_to_iso3(coords, registry: Optional[Sequence[str]] = None, cache_dir: Optional[str] = None) -> np.ndarray:
    """ISO3 per [lon, lat] by point-in-polygon; '' outside every polygon or outside ``registry``."""
    gpd, _ = _require_geo()
    from shapely.geometry import Point
    xy = C.validate_lonlat(coords)
    gdf = natural_earth_countries(cache_dir)
    col = next(c for c in ISO3_COLUMNS if c in gdf.columns)
    polys = gdf[[col, "geometry"]].copy()
    polys[col] = polys[col].astype(str).str.upper()
    polys = polys[polys[col].str.fullmatch(r"[A-Z]{3}")]
    pts = gpd.GeoDataFrame({"geometry": [Point(float(x), float(y)) for x, y in xy]}, crs="EPSG:4326")
    joined = gpd.sjoin(pts, polys, how="left", predicate="within")
    joined = joined[~joined.index.duplicated(keep="first")].sort_index()
    iso = joined[col].fillna("").to_numpy(dtype=object)
    if registry is not None:
        allowed = set(registry)
        iso = np.array([s if s in allowed else "" for s in iso], dtype=object)
    return iso


def land_mask(coords, cache_dir: Optional[str] = None) -> np.ndarray:
    """True on land (Natural Earth 50m land minus lakes)."""
    _require_geo()
    from shapely import contains_xy, union_all
    xy = C.validate_lonlat(coords)
    key = ("_land_union", str(_cache_dir(cache_dir)))
    if key not in _CACHE:
        land = union_all(list(_read(NE_LAND_URL, "ne_50m_land.geojson", cache_dir).geometry))
        lakes = union_all(list(_read(NE_LAKES_URL, "ne_50m_lakes.geojson", cache_dir).geometry))
        _CACHE[key] = (land, lakes)
    land, lakes = _CACHE[key]
    return np.asarray(contains_xy(land, xy[:, 0], xy[:, 1]), bool) & ~np.asarray(contains_xy(lakes, xy[:, 0], xy[:, 1]), bool)
