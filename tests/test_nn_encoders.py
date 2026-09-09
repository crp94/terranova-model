import importlib.util
import math
import torch
import pytest
from terranova.config import ArchConfig
from terranova.nn.encoders import LocationEncoder, TimeEncoder, TaskEncoder, CountryEncoder
from terranova.nn.combiner import SpatialCombiner


def _radius_ok(x, d):
    return torch.allclose(x.norm(dim=-1), torch.full((x.shape[0],), math.sqrt(d)), atol=1e-4)


@pytest.mark.skipif(not importlib.util.find_spec("terranova.nn.hybrid"), reason="task 2 pending")
def test_location_encoder(tiny_cfg):
    enc = LocationEncoder(tiny_cfg).eval()
    out = enc(torch.tensor([[10.0, 45.0], [-100.0, -20.0]]))
    assert out.shape == (2, tiny_cfg.location_dim) and _radius_ok(out, tiny_cfg.location_dim)
    assert "neural_network.wire.encoder.0.linear.weight" in enc.state_dict()


def test_time_encoder(tiny_cfg):
    enc = TimeEncoder(tiny_cfg).eval()
    out = enc(torch.tensor([1950, 2015, 2035]))
    assert out.shape == (3, tiny_cfg.time_dim) and _radius_ok(out, tiny_cfg.time_dim)
    sd = enc.state_dict()
    assert "fourier_freqs" in sd and "time_scale" in sd and "network.0.weight" in sd
    assert f"network.{tiny_cfg.time_depth + 1}.weight" in sd


def test_task_and_country(tiny_cfg):
    te = TaskEncoder(tiny_cfg).eval()
    assert te.embedding.weight.shape == (tiny_cfg.task_capacity, tiny_cfg.task_dim)
    out = te(torch.tensor([0, 5]))
    assert out.shape == (2, tiny_cfg.task_dim) and _radius_ok(out, tiny_cfg.task_dim)
    ce = CountryEncoder(tiny_cfg).eval()
    assert ce.embedding.weight.shape == (tiny_cfg.n_countries, tiny_cfg.country_dim)
    out = ce(torch.tensor([0, 4]))
    assert out.shape == (2, tiny_cfg.country_dim) and _radius_ok(out, tiny_cfg.country_dim)
    assert "network.0.weight" in ce.state_dict()


def test_combiner(tiny_cfg):
    comb = SpatialCombiner(tiny_cfg).eval()
    out = comb(torch.randn(3, tiny_cfg.country_dim))
    assert out.shape == (3, tiny_cfg.location_dim) and _radius_ok(out, tiny_cfg.location_dim)
    keys = set(comb.state_dict())
    assert keys == {f"country_projector.projection.{i}.{p}" for i in (0, 1, 4, 5) for p in ("weight", "bias")}
