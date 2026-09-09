"""One-off: convert last-ema.ckpt into the release format.

Usage: .venv/bin/python tools/export_weights.py --ckpt $CKPT --out $EXPORT
Requires only torch + safetensors (reads the raw state dict; no terranova_v2 import).
"""
from __future__ import annotations

import argparse, hashlib, json, sys, time
from pathlib import Path

import torch
from safetensors.torch import save_file, load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from terranova.config import ArchConfig                      # noqa: E402
from terranova.nn.model import BACKBONE_PREFIXES, TerraNovaNet  # noqa: E402


def _key(task_id: str) -> str:
    """Short selectable key: everything after ``reconstruction__<modality>__`` (unique per task)."""
    parts = task_id.split("__")
    return "__".join(parts[2:]) if len(parts) >= 3 else task_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--reserve", type=int, default=256)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    task_extra = sd["model.task_encoder._extra_state"]; ctry_extra = sd["model.country_encoder._extra_state"]
    task_to_idx = {str(k): int(v) for k, v in task_extra["task_to_idx"].items()}
    ctry_to_idx = {str(k): int(v) for k, v in ctry_extra["country_to_idx"].items()}
    n_tasks, n_ctry = len(task_to_idx), len(ctry_to_idx)
    assert sorted(task_to_idx.values()) == list(range(n_tasks)), "task indices must be 0..n-1"
    assert sorted(ctry_to_idx.values()) == list(range(n_ctry)), "country indices must be 0..n-1"

    cfg = ArchConfig(n_tasks_trained=n_tasks, n_tasks_reserved=a.reserve, n_countries=n_ctry)
    tensors = {}
    for k, v in sd.items():
        if not k.startswith("model.") or k.endswith("_extra_state"):
            continue
        key = k[len("model."):]
        if key.split(".")[0] not in BACKBONE_PREFIXES:
            continue
        t = v.detach().clone().contiguous()
        if t.is_floating_point():
            t = t.float()          # fp32 weights; integer buffers (hash-grid primes/offsets) are kept as-is
        if key == "task_encoder.embedding.weight":
            t = t[: cfg.task_capacity]
        if key == "country_encoder.embedding.weight":
            t = t[: n_ctry]
        tensors[key] = t

    # self-check: strict load into the release architecture, then tensor-by-tensor equality
    net = TerraNovaNet(cfg)
    missing, unexpected = net.load_state_dict(tensors, strict=False)
    if missing or unexpected:
        raise SystemExit(f"architecture mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    for k, v in net.state_dict().items():
        assert torch.equal(v, tensors[k]), k

    ids = [None] * n_tasks
    for tid, i in task_to_idx.items():
        ids[i] = tid
    def _modality(tid):
        if tid.startswith("reconstruction__gridded__"): return "gridded"
        if tid.startswith("reconstruction__country__"): return "country"
        return "internal"
    tasks = [{"id": t, "index": i, "modality": _modality(t), "key": _key(t)} for i, t in enumerate(ids)]
    codes = [None] * n_ctry
    for c, i in ctry_to_idx.items():
        codes[i] = c
    countries = [{"iso3": c, "index": i, "synthetic": c == "OCN"} for i, c in enumerate(codes)]

    src_sha = hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest()
    meta = {"run": "evidential_full_512_drop015_tr2048_s42", "epoch": str(ck.get("epoch")),
            "global_step": str(ck.get("global_step")), "source_sha256": src_sha,
            "exported": time.strftime("%Y-%m-%d")}
    save_file(tensors, str(out / "model.safetensors"), metadata=meta)
    d = cfg.to_dict(); d["provenance"] = meta
    (out / "config.json").write_text(json.dumps(d, indent=2))
    (out / "tasks.json").write_text(json.dumps({"tasks": tasks, "n_trained": n_tasks, "n_reserved": a.reserve}, indent=2))
    (out / "countries.json").write_text(json.dumps({"countries": countries}, indent=2))
    back = load_file(str(out / "model.safetensors"))
    assert all(torch.equal(back[k], tensors[k]) for k in tensors)
    n_params = sum(v.numel() for v in tensors.values())
    print(f"exported {len(tensors)} tensors, {n_params:,} parameters, {n_tasks} tasks, {n_ctry} countries -> {out}")


if __name__ == "__main__":
    main()
