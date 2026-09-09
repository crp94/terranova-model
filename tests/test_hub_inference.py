import numpy as np
import pytest
import torch
from tests._export_tiny import export_tiny
from terranova import TerraNova


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    d = export_tiny(tmp_path_factory.mktemp("w"))
    return TerraNova.from_pretrained(d, device="cpu")


def test_registries(model):
    assert len(model.tasks) == 6 and "reconstruction__gridded__g0" in model.tasks
    assert model.tasks.resolve("g1") == "reconstruction__gridded__g1"
    assert model.tasks.gridded == [f"reconstruction__gridded__g{i}" for i in range(3)]
    assert model.countries.codes[-1] == "OCN" and model.countries.synthetic == ["OCN"]
    with pytest.raises(KeyError, match="g0"):
        model.tasks.resolve("g00")
    with pytest.raises(KeyError, match="ITA"):
        model.countries.validate(["ITX"])
    with pytest.raises(KeyError, match=r"\['ITX', 'ZZZ'\]"):
        model.countries.validate(["ITX", "ZZZ", "ITA"])
    with pytest.raises(KeyError):
        model.predict("geo_alignment", coords=[[0.0, 0.0]], year=2000)


def test_embed_and_predict(model, coords):
    e = model.embed(coords=coords, year=2015)
    assert e.shape == (20, model.cfg.location_dim)
    e2 = model.embed(countries=["ITA", "KEN"], year=[1990, 2020], space="country")
    sp = model.embed(countries=["ITA", "KEN"], year=2000, space="spatial")
    assert sp.shape == (2, model.cfg.location_dim) and np.allclose(np.linalg.norm(sp, axis=1), model.cfg.location_dim ** 0.5, atol=1e-3)
    assert model.embed(coords=coords[:2], year=2000, space="spatial").shape == (2, model.cfg.location_dim)
    assert e2.shape == (2, model.cfg.country_dim)
    assert model.embed(coords=coords, year=2015, space="time").shape == (20, model.cfg.time_dim)
    assert model.embed(space="task", task="g2").shape == (model.cfg.task_dim,)
    p = model.predict("g0", coords=coords, year=2015)
    assert p.mean.shape == (20,) and np.all(p.sigma > 0) and np.all(p.nu >= 0.5)
    q = model.predict("c1", countries=["BRA"] * 3, year=[2000, 2010, 2020])
    assert q.mean.shape == (3,)


def test_batching_matches(model, coords):
    a = model.predict("g0", coords=coords, year=2015, batch_size=7).mean
    b = model.predict("g0", coords=coords, year=2015, batch_size=20).mean
    assert np.allclose(a, b, atol=1e-6)


def test_input_errors(model, coords):
    with pytest.raises(ValueError, match="hybrid"):
        model.predict("g0", coords=coords, year=2015, countries=["ITA"] * 20)
    with pytest.raises(ValueError, match=r"\[lat, lon\]"):
        model.embed(coords=[[45.0, 200.0]], year=2015)
    with pytest.raises(ValueError):
        model.embed(coords=coords, year=1800)


def test_frozen_and_eval(model):
    assert not model.net.training and all(not p.requires_grad for p in model.net.parameters())
    assert len(model.backbone_hash) == 64
