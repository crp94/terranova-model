import numpy as np
import pytest
import torch
from tests._export_tiny import export_tiny
from terranova import TerraNova, Adapter
from terranova.adapt import eligible_linears


@pytest.fixture
def model(tmp_path):
    # function-scoped on purpose: the tiny config has only 4 reserved rows and fits consume them
    return TerraNova.from_pretrained(export_tiny(tmp_path / "w"), device="cpu")


def _data(n=64, seed=0):
    rng = np.random.default_rng(seed)
    xy = np.column_stack([rng.uniform(-180, 180, n), rng.uniform(-90, 90, n)]).astype(np.float32)
    yr = rng.integers(1990, 2021, n)
    y = np.sin(np.radians(xy[:, 1])) * 10 + 3 + rng.normal(0, 0.1, n)
    return xy, yr, y


def _snapshot(net):
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


@pytest.mark.parametrize("mode", ["task_row", "miss", "lora", "vera", "probe"])
def test_fit_predict_leaves_backbone_identical(model, mode):
    before = _snapshot(model.net)
    xy, yr, y = _data()
    ad = Adapter.fit(model, "toy", coords=xy, year=yr, values=y, mode=mode, steps=3, seed=0)
    p = ad.predict(coords=xy[:5], year=yr[:5])
    assert p.mean.shape == (5,) and np.isfinite(p.mean).all()
    after = _snapshot(model.net)
    assert set(before) == set(after)
    assert all(torch.equal(before[k], after[k]) for k in before), "backbone changed"
    assert not any(isinstance(m, torch.nn.Module) and type(m).__name__.endswith("Linear") and hasattr(m, "base")
                   for m in model.net.task_st_fusion.modules()), "adapter left attached"
    if mode == "probe":
        assert ad.n_trainable == model.cfg.location_dim + 1
    elif mode == "task_row":
        assert ad.n_trainable == model.cfg.task_dim
    else:
        assert ad.n_trainable > model.cfg.task_dim


def test_country_fit_coordinate_predict(model):
    rng = np.random.default_rng(0)
    codes = ["ITA", "KEN", "BRA", "JPN"] * 8
    y = rng.normal(size=len(codes)); yr = rng.integers(1990, 2021, len(codes))
    ad = Adapter.fit(model, "cty", countries=codes, year=yr, values=y, mode="miss", steps=2)
    grid = np.column_stack([np.linspace(-170, 170, 10), np.linspace(-60, 60, 10)]).astype(np.float32)
    assert ad.predict(coords=grid, year=2015).mean.shape == (10,)
    assert ad.predict(countries=["ITA"], year=2015).mean.shape == (1,)


def test_eligible_linears_order_and_rank(model):
    names = [n for n, _ in eligible_linears(model.net, "task_st_fusion", rank=4)]
    assert names[:2] == ["s_proj", "t_proj"] and names[-1] == "out_proj"
    assert all(n.count("blocks.") <= 1 for n in names)


def test_calibrate_save_load(model, tmp_path):
    xy, yr, y = _data(128)
    ad = Adapter.fit(model, "toy", coords=xy[:64], year=yr[:64], values=y[:64], mode="miss", steps=3)
    cal = ad.calibrate(coords=xy[64:], year=yr[64:], values=y[64:])
    assert cal.calibrated and 0.9 in cal.conformal_q
    p = ad.predict(coords=xy[:4], year=yr[:4], level=0.9)
    assert p.calibrated and (p.upper > p.lower).all()
    path = tmp_path / "toy.tn"
    ad.save(path)
    ad2 = Adapter.load(model, path)
    np.testing.assert_allclose(ad2.predict(coords=xy[:4], year=yr[:4]).mean, ad.predict(coords=xy[:4], year=yr[:4]).mean, atol=1e-6)
    assert ad2.calibration.calibrated and ad2.row_index == ad.row_index


def test_load_refuses_other_backbone(model, tmp_path):
    xy, yr, y = _data()
    ad = Adapter.fit(model, "toy", coords=xy, year=yr, values=y, mode="task_row", steps=1)
    path = tmp_path / "toy.tn"; ad.save(path)
    other = TerraNova.from_pretrained(export_tiny(tmp_path / "w2", seed=1), device="cpu")
    with pytest.raises(ValueError, match="backbone"):
        Adapter.load(other, path)


def test_reserved_rows_exhausted(model):
    xy, yr, y = _data(8)
    n = model.cfg.n_tasks_reserved
    ads = [Adapter.fit(model, f"t{i}", coords=xy, year=yr, values=y, mode="task_row", steps=1) for i in range(n)]
    assert len({a.row_index for a in ads}) == n
    with pytest.raises(RuntimeError, match="reserved"):
        Adapter.fit(model, "one_too_many", coords=xy, year=yr, values=y, mode="task_row", steps=1)
    for a in ads:
        a.release()


def test_failed_fit_returns_row_and_release_guards(model, coords):
    from terranova.adapt import Adapter, _reserved_pool
    years = np.full(len(coords), 2000)
    values = np.random.default_rng(0).normal(size=len(coords))
    before = set(_reserved_pool(model))
    with pytest.raises(ValueError, match="emb_init"):
        Adapter.fit(model, "bad", coords=coords, year=years, values=values, mode="task_row", steps=1, emb_init="nope")
    with pytest.raises(ValueError, match="target"):
        Adapter.fit(model, "bad", coords=coords, year=years, values=values, mode="miss", steps=1, target="decoder")
    assert set(_reserved_pool(model)) == before
    ad = Adapter.fit(model, "ok", coords=coords, year=years, values=values, mode="task_row", steps=1)
    with pytest.raises(ValueError, match="values"):
        ad.calibrate(coords=coords, year=years)
    ad.release()
    assert set(_reserved_pool(model)) == before
    with pytest.raises(RuntimeError, match="released"):
        ad.predict(coords=coords, year=years)


def test_fit_rank_too_large_raises_cleanly_and_keeps_pool(model, coords):
    from terranova.adapt import Adapter, _reserved_pool
    years = np.full(len(coords), 2000)
    values = np.random.default_rng(0).normal(size=len(coords))
    before = set(_reserved_pool(model))
    with pytest.raises(ValueError, match="rank"):
        Adapter.fit(model, "huge", coords=coords, year=years, values=values, mode="miss", rank=10**6, steps=1)
    assert set(_reserved_pool(model)) == before
