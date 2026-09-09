import numpy as np
import pytest
from terranova import conventions as C


def test_validate_lonlat_accepts_valid():
    a = C.validate_lonlat([[10.0, 45.0], [-179.5, -89.0]])
    assert a.shape == (2, 2) and a.dtype == np.float32


def test_validate_lonlat_rejects_swapped_order():
    with pytest.raises(ValueError, match=r"\[lat, lon\]"):
        C.validate_lonlat([[45.0, 200.0]])


def test_to_lonlat():
    out = C.to_lonlat(lat=[45.0], lon=[10.0])
    assert out.tolist() == [[10.0, 45.0]]


def test_years():
    y = C.validate_years(2015, n=3)
    assert y.tolist() == [2015, 2015, 2015] and y.dtype == np.int64
    assert C.validate_years([1950, 2025], n=2).tolist() == [1950, 2025]
    with pytest.raises(ValueError):
        C.validate_years(1850, n=1)
    with pytest.raises(ValueError):
        C.validate_years([2000, 2001], n=3)


def test_worldtensor_grid():
    lat, lon = C.worldtensor_grid()
    assert lat.shape == (721,) and lon.shape == (1440,)
    assert lat[0] == -90.0 and lat[-1] == 90.0 and np.all(np.diff(lat) > 0)
    assert lon[0] == -180.0 and lon[719] == -0.25 and lon[720] == 0.0 and lon[-1] == 179.75
    g = C.grid_coords()
    assert g.shape == (721 * 1440, 2) and g[0].tolist() == [-180.0, -90.0]


def test_snap_to_grid():
    s = C.snap_to_grid([[10.1, 45.13], [-180.0, 90.0]])
    assert s.tolist() == [[10.0, 45.25], [-180.0, 90.0]]


def test_normalise_iso3():
    assert C.normalise_iso3([" ita", "KEN"]) == ["ITA", "KEN"]
    with pytest.raises(ValueError):
        C.normalise_iso3(["-99"])
    with pytest.raises(ValueError):
        C.normalise_iso3(["IT"])


def test_years_reject_non_integer_scalar_and_empty_coords():
    import pytest
    from terranova.conventions import validate_years, validate_lonlat
    with pytest.raises(ValueError, match="integers"):
        validate_years(2015.7, n=2)
    with pytest.raises(ValueError, match="empty"):
        validate_lonlat(np.zeros((0, 2)))


def test_iso3_lists_every_bad_code_and_rejects_empty():
    import pytest
    from terranova.conventions import normalise_iso3, worldtensor_grid
    with pytest.raises(ValueError, match=r"\['-99', 'IT'\]"):
        normalise_iso3(["ITA", "-99", "IT"])
    with pytest.raises(ValueError, match="empty"):
        normalise_iso3([])
    lat, lon = worldtensor_grid()
    assert np.allclose(np.roll(lon, 720) % 360, np.linspace(0.0, 359.75, 1440))
