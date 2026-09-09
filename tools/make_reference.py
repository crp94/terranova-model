"""One-off: run the ORIGINAL terranova_v2 code on the checkpoint and store reference outputs.

Usage: .venv/bin/python tools/make_reference.py --ckpt $CKPT --out tests/fixtures/reference.npz
The original repo needs pyyaml, omegaconf, pytorch_lightning importable; run with the terranova_cost
environment if the release venv lacks them: /home/carlos/PycharmProjects/terranova_cost/.venv... (or
`pip install omegaconf pytorch_lightning pyyaml` into .venv — they are NOT release dependencies).
"""
from __future__ import annotations

import argparse, hashlib, os, sys
from pathlib import Path

import numpy as np
import torch

ORIG = os.environ.get("TERRANOVA_SRC", "/home/carlos/PycharmProjects/terranova_cost")  # original training checkout
sys.path.insert(0, ORIG)
from terranova_v2.evaluation.paper.io import load_pretrained            # noqa: E402
from terranova_v2.evaluation.paper.predict import extract_embedding    # noqa: E402

CONFIG = f"{ORIG}/terranova_v2/configs/yaml/training/evidential_full_512.yaml"
YEARS_C = [1950, 1990, 2015, 2025]
YEARS_K = [1970, 2000, 2020]


def fib_sphere(n, seed=0):
    rng = np.random.default_rng(seed)
    i = np.arange(n) + 0.5
    lat = np.degrees(np.arcsin(1 - 2 * i / n))
    lon = (np.degrees(i * np.pi * (3 - np.sqrt(5))) + rng.uniform(0, 360)) % 360 - 180
    return np.column_stack([lon, lat]).astype(np.float32)


def make_adapter_reference(pre, out_path, steps=10, seed=0):
    """The adapter equivalence fixture: reproduce the release's MiSS fit with the ORIGINAL
    helpers (identical RNG usage: global manual_seed -> row init with a seeded Generator ->
    ``_inject_miss`` (global RNG, module order) -> Adam(lr=1e-3, matching ``_MODE_LR["miss"]``)
    -> ``2*steps`` steps with ``sel = rng.choice(n, bs, replace=False)`` from
    ``np.random.default_rng(seed)``). ``_init_adapter_tensors``' RNG-draw order must match
    ``_inject_miss``'s: both iterate ``task_st_fusion.named_modules()`` module order and draw an
    ``A`` for each eligible nn.Linear in that order (the ORIGINAL includes the ineffective
    ``cross_attn.out_proj`` layers too — see terranova/adapt.py's module docstring for why that's
    harmless here), so the global-RNG draws line up between the two implementations."""
    import terranova_v2.evaluation.paper.adaptation as A
    model, device = pre.model, torch.device("cpu")
    coords = fib_sphere(96, seed=3); years = np.full(96, 2010)
    y = (np.sin(np.radians(coords[:, 1])) * 2 + np.random.default_rng(5).normal(0, 0.1, 96)).astype(np.float32)
    ymu, ysd = float(y.mean()), float(y.std()) + 1e-9; yz = ((y - ymu) / ysd).astype(np.float32)
    torch.manual_seed(seed)
    te = model.task_encoder; tname = "adapt_ref"; te.register_task(tname); tidx = te.task_to_idx[tname]
    emb = te.embedding.weight
    with torch.no_grad():
        trained = emb[: te._next_idx - 1]; mean_norm = trained.norm(dim=1).mean()
        g = torch.Generator(device=emb.device).manual_seed(seed)
        v = torch.randn(emb.shape[1], generator=g, device=emb.device, dtype=emb.dtype)
        emb[tidx] = v / v.norm().clamp_min(1e-8) * mean_norm
    mods, shared_B = A._inject_miss(model, rank=4, device=device, target="fusion")
    emb.requires_grad_(True)
    opt = torch.optim.Adam([emb, shared_B] + [p for m in mods for p in m.parameters()], lr=1e-3)
    rng = np.random.default_rng(seed); yt = torch.tensor(yz); bs = 64
    ct = torch.tensor(coords)
    for _ in range(2 * steps):
        sel = rng.choice(96, size=bs, replace=False)
        out = model(coords=ct[sel], task=tname, input_type="coordinate", time=torch.tensor(years[sel]))
        loss = ((out["mu"].reshape(-1) - yt[sel]) ** 2).mean()
        opt.zero_grad(); loss.backward()
        m = torch.zeros_like(emb.grad); m[tidx] = 1.0; emb.grad.mul_(m); opt.step()
    q = fib_sphere(128, seed=4)
    with torch.no_grad():
        o = model(coords=torch.tensor(q), task=tname, input_type="coordinate", time=torch.full((128,), 2015))
        mu = o["mu"].reshape(-1).numpy() * ysd + ymu
    A._remove_lora(model, mods)
    np.savez_compressed(out_path, coords=coords, years=years, values=y, query=q, mu=mu, steps=steps, seed=seed)
    print("wrote", out_path, {"coords": coords.shape, "query": q.shape, "mu": mu.shape})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--adapter", default=None, help="also write the adapter equivalence fixture to this path")
    a = ap.parse_args()
    if a.out is None and a.adapter is None:
        ap.error("give at least one of --out / --adapter")
    torch.manual_seed(0)
    pre = load_pretrained(a.ckpt, config=CONFIG, mode="model_only", device="cpu", seed=0)
    model = pre.model.eval()
    if a.out is None:
        make_adapter_reference(pre, a.adapter)
        return
    task_to_idx = model.task_encoder.task_to_idx
    isos = model.country_encoder.get_registered_countries()
    gridded = sorted(t for t in task_to_idx if t.startswith("reconstruction__gridded__"))
    country = sorted(t for t in task_to_idx if t.startswith("reconstruction__country__"))
    rng = np.random.default_rng(1)
    tasks = list(rng.choice(gridded, 12, replace=False)) + list(rng.choice(country, 12, replace=False))
    coords = fib_sphere(512)
    out = {"coords": coords, "years_c": np.array(YEARS_C), "years_k": np.array(YEARS_K),
           "iso3": np.array(isos), "task_ids": np.array(tasks)}
    with torch.no_grad():
        out["spatial"] = np.stack([extract_embedding(pre, coords=coords, time=y, space="spatial", input_type="coordinate") for y in YEARS_C])
        out["spatiotemporal"] = np.stack([extract_embedding(pre, coords=coords, time=y, space="spatiotemporal", input_type="coordinate") for y in YEARS_C])
        out["time_c"] = np.stack([extract_embedding(pre, coords=coords[:1], time=y, space="time", input_type="coordinate")[0] for y in YEARS_C])
        out["country"] = np.stack([extract_embedding(pre, countries=isos, time=y, space="country", input_type="country") for y in YEARS_K])
        out["country_st"] = np.stack([extract_embedding(pre, countries=isos, time=y, space="spatiotemporal", input_type="country") for y in YEARS_K])
        nig_c, nig_k, rows = [], [], []
        for t in tasks:
            o = model(coords=torch.as_tensor(coords), task=t, input_type="coordinate", time=torch.full((512,), 2015))
            nig_c.append(np.stack([o[k].reshape(-1).numpy() for k in ("mu", "nu", "alpha", "beta")], 1))
            o = model(countries=isos, task=t, input_type="country", time=torch.full((len(isos),), 2000))
            nig_k.append(np.stack([o[k].reshape(-1).numpy() for k in ("mu", "nu", "alpha", "beta")], 1))
            rows.append(model.task_encoder(t)[0].numpy())
        out["nig_coord"], out["nig_country"], out["task_rows"] = np.stack(nig_c), np.stack(nig_k), np.stack(rows)
    out["source_sha256"] = np.array(hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest())
    np.savez_compressed(a.out, **out)
    print("wrote", a.out, {k: getattr(v, "shape", None) for k, v in out.items()})
    if a.adapter is not None:                            # after --out: registering a task and
        make_adapter_reference(pre, a.adapter)            # resetting the RNG must not perturb it


if __name__ == "__main__":
    main()
