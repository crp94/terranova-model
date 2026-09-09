"""Locate, download and load the released weights."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional, Tuple

import torch
from safetensors.torch import load_file

from .config import ArchConfig
from .nn.model import TerraNovaNet

DEFAULT_REPO = "crp94/terranova"
HUB_FILES = ("model.safetensors", "config.json", "tasks.json", "countries.json")


def resolve_repo(repo_or_dir: str, revision: Optional[str] = None, cache_dir: Optional[str] = None) -> Path:
    p = Path(repo_or_dir).expanduser()
    if p.is_dir():
        missing = [f for f in HUB_FILES if not (p / f).exists()]
        if missing:
            raise FileNotFoundError(f"{p} is missing {missing}")
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id=repo_or_dir, revision=revision, cache_dir=cache_dir,
                                  allow_patterns=list(HUB_FILES)))


def backbone_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_from_dir(path: Path, device: Optional[str] = None) -> Tuple[TerraNovaNet, dict, str]:
    path = Path(path)
    cfg_d = json.loads((path / "config.json").read_text())
    cfg = ArchConfig.from_dict(cfg_d)
    tasks = json.loads((path / "tasks.json").read_text())
    countries = json.loads((path / "countries.json").read_text())
    net = TerraNovaNet(cfg)
    state = load_file(str(path / "model.safetensors"))
    net.load_state_dict(state, strict=True)
    if len(tasks["tasks"]) != cfg.n_tasks_trained:
        raise ValueError(f"tasks.json lists {len(tasks['tasks'])} rows but config.json expects {cfg.n_tasks_trained}")
    ids = [None] * len(tasks["tasks"])
    for t in tasks["tasks"]:
        ids[int(t["index"])] = t["id"]
    net.set_task_ids(ids)
    codes = [None] * len(countries["countries"])
    for c in countries["countries"]:
        codes[int(c["index"])] = c["iso3"]
    net.set_country_codes(codes)
    dev = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.to(dev).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    meta = {"config": cfg_d, "tasks": tasks, "countries": countries, "dir": str(path)}
    return net, meta, backbone_sha256(path / "model.safetensors")
