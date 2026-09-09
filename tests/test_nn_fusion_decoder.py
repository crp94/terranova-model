import math
import torch
from terranova.nn.fusion import SpatiotemporalFusion, TaskSTFusion
from terranova.nn.decoder import OneLayerHypernetDecoder, nig_activate


def test_st_fusion(tiny_cfg):
    f = SpatiotemporalFusion(tiny_cfg).eval()
    out = f(torch.randn(4, tiny_cfg.location_dim), torch.randn(4, tiny_cfg.time_dim))
    assert out.shape == (4, tiny_cfg.location_dim)
    assert torch.allclose(out.norm(dim=-1), torch.full((4,), math.sqrt(tiny_cfg.location_dim)), atol=1e-4)
    keys = set(f.state_dict())
    for k in ("spatial_proj.weight", "alpha_residual", "strategy.spatial_proj.weight", "strategy.time_proj.weight",
              "strategy.blocks.0.cross_attn.in_proj_weight", "strategy.blocks.0.norm1.weight",
              "strategy.blocks.0.ffn.0.weight", "strategy.blocks.0.ffn.3.weight", "strategy.blocks.0.norm2.weight",
              "strategy.output_proj.weight"):
        assert k in keys, k
    assert len(keys) == 2 + 1 + 2 + 2 + 12 * tiny_cfg.st_depth + 2


def test_task_st_fusion(tiny_cfg):
    f = TaskSTFusion(tiny_cfg).eval()
    out = f(torch.randn(4, tiny_cfg.location_dim), torch.randn(4, tiny_cfg.task_dim))
    assert out.shape == (4, tiny_cfg.tst_out)
    keys = set(f.state_dict())
    for k in ("s_proj.weight", "t_proj.weight", "blocks.0.norm1.weight", "blocks.0.cross_attn.in_proj_weight",
              "blocks.0.attn_gate", "blocks.0.norm2.weight", "blocks.0.ffn.0.weight", "blocks.0.ffn.2.weight",
              "blocks.0.ffn_gate", "out_proj.weight"):
        assert k in keys, k
    assert len(keys) == 4 + 14 * tiny_cfg.tst_depth + 2


def test_decoder(tiny_cfg):
    d = OneLayerHypernetDecoder(tiny_cfg).eval()
    out = d(torch.randn(5, tiny_cfg.location_dim), torch.randn(5, tiny_cfg.tst_out))
    assert set(out) == {"mu", "nu", "alpha", "beta"} and out["mu"].shape == (5, 1)
    assert (out["nu"] >= 0.5).all() and (out["alpha"] > 1).all() and (out["beta"] > 0).all()
    keys = set(d.state_dict())
    assert keys == {"hypernet.input_proj.0.weight", "hypernet.input_proj.0.bias", "w1_gen.weight", "w1_gen.bias",
                    "b1_gen.weight", "b1_gen.bias", "w2_gens.0.weight", "w2_gens.0.bias", "b2_gens.0.weight",
                    "b2_gens.0.bias", "w1_scale", "w2_scales.0"}


def test_nig_caps():
    raw = torch.tensor([[0.0, -20.0, -20.0, 50.0]])   # tiny nu, alpha ~1, huge beta
    o = nig_activate(raw, sigma_max=3.0)
    alea = o["beta"] / (o["alpha"] - 1)
    epi = o["beta"] / (o["nu"] * (o["alpha"] - 1))
    assert alea.item() <= 9.0 + 1e-4 and epi.item() <= 9.0 + 1e-4
