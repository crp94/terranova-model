import numpy as np
import pytest

gpd = pytest.importorskip("geopandas")
from terranova import geo


@pytest.mark.network
def test_coords_to_iso3_and_land_mask():
    xy = np.array([[12.5, 41.9], [2.35, 48.85], [10.75, 59.9], [-30.0, 0.0]])   # Rome, Paris, Oslo, Atlantic
    iso = geo.coords_to_iso3(xy)
    assert iso.tolist() == ["ITA", "FRA", "NOR", ""]          # FRA/NOR prove ISO_A3_EH is used, not ISO_A3
    assert geo.land_mask(xy).tolist() == [True, True, True, False]
    assert geo.coords_to_iso3(xy, registry=["ITA"]).tolist() == ["ITA", "", "", ""]
