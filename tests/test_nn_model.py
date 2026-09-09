import math
import torch
from terranova.nn.model import TerraNovaNet, BACKBONE_PREFIXES


def test_forward_coordinate_and_country_routes(tiny_net, tiny_cfg):
    coords = torch.tensor([[10.0, 45.0], [-100.0, -20.0]])
    years = torch.tensor([2000, 2015])
    out, b = tiny_net(coords=coords, task_idx=torch.tensor([0, 0]), years=years, return_bundle=True)
    assert out["mu"].shape == (2, 1) and b.spatiotemporal.shape == (2, tiny_cfg.location_dim)
    assert b.task_temporal.shape == (2, tiny_cfg.tst_out)
    assert torch.allclose(b.spatial, b.location)
    out2, b2 = tiny_net(country_idx=torch.tensor([0, 1]), task_idx=torch.tensor([3, 3]), years=years,
                        return_bundle=True)
    assert out2["mu"].shape == (2, 1) and b2.location is None and b2.country.shape == (2, tiny_cfg.country_dim)
    assert torch.allclose(b2.spatial.norm(dim=-1), torch.full((2,), math.sqrt(tiny_cfg.location_dim)), atol=1e-4)


def test_registries(tiny_net):
    assert tiny_net.task_ids[0] == "reconstruction__gridded__g0" and tiny_net.task_to_idx["reconstruction__country__c2"] == 5
    assert tiny_net.country_to_idx["OCN"] == 4


def test_backbone_state_dict_prefixes(tiny_net):
    sd = tiny_net.backbone_state_dict()
    assert all(k.split(".")[0] in BACKBONE_PREFIXES for k in sd)
    assert sd["task_encoder.embedding.weight"].shape[0] == tiny_net.cfg.task_capacity


def test_eval_is_deterministic(tiny_net):
    coords = torch.tensor([[10.0, 45.0]]); y = torch.tensor([2000]); t = torch.tensor([1])
    a = tiny_net(coords=coords, task_idx=t, years=y)["mu"]
    b = tiny_net(coords=coords, task_idx=t, years=y)["mu"]
    assert torch.equal(a, b)
