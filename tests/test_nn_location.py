import torch
from terranova.nn.positional import WrapNormalized, MultiResolutionHashEncoding
from terranova.nn.wire import WireUNet
from terranova.nn.hybrid import HybridWireHash


def test_wrapnorm_seam_free():
    pe = WrapNormalized()
    a = pe(torch.tensor([[179.999, 10.0], [-179.999, 10.0]]))
    assert pe.embedding_dim == 5 and a.shape == (2, 5)
    assert torch.allclose(a[0], a[1], atol=1e-3)          # antimeridian continuity


def test_hash_wraps_longitude():
    h = MultiResolutionHashEncoding(n_levels=4, n_features_per_level=2, log2_hashmap_size=8,
                                    base_resolution=4, finest_resolution=32)
    assert h.embedding_dim == 8
    out = h(torch.tensor([[-180.0, 0.0], [180.0, 0.0]]))
    assert out.shape == (2, 8) and torch.allclose(out[0], out[1])
    sd = h.state_dict()
    assert "_offsets" in sd and "_primes" in sd and len(sd) == 4 + 2


def test_wire_unet_shapes():
    net = WireUNet(dim_in=5, dim_hidden=[16, 32, 16], dim_out=8, omega_0=10.0, sigma_0=10.0,
                   omega_0_initial=30.0)
    assert net(torch.randn(3, 5)).shape == (3, 8)
    keys = set(net.state_dict())
    assert "encoder.0.linear.weight" in keys and "skip_weights" in keys and "last_layer.linear.weight" in keys


def test_hybrid_wire_hash_keys_and_shape():
    m = HybridWireHash(dim_in=5, dim_hidden=[16, 32, 16], dim_out=8, omega_0=10.0, sigma_0=10.0,
                       omega_0_initial=30.0, hash_n_levels=4, hash_n_features_per_level=2,
                       hash_log2_hashmap_size=8, hash_base_resolution=4, hash_finest_resolution=32,
                       secondary_hidden_dims=[16, 16], gate_init_bias=1.386)
    x = torch.tensor([[10.0, 45.0], [-120.0, -30.0]])
    out = m(WrapNormalized()(x), x)
    assert out.shape == (2, 8)
    keys = set(m.state_dict())
    for k in ("wire.encoder.0.linear.weight", "secondary_encoding.hash_tables.0.weight",
              "secondary_decoder.blocks.0.residual_proj.weight", "secondary_decoder.out_proj.weight",
              "gate_alpha", "combine_proj.weight"):
        assert k in keys, k
