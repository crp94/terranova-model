"""Write a tiny random model in the release export format (for tests without real weights)."""
import json
import torch
from safetensors.torch import save_file
from terranova.config import ArchConfig
from terranova.nn.model import TerraNovaNet


def _key(task_id: str) -> str:
    """Short selectable key: everything after ``reconstruction__<modality>__`` (unique per task)."""
    parts = task_id.split("__")
    return "__".join(parts[2:]) if len(parts) >= 3 else task_id


def export_tiny(out_dir, seed=0):
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = ArchConfig.tiny()
    torch.manual_seed(seed)
    net = TerraNovaNet(cfg)
    tasks = ["geo_alignment"] + [f"reconstruction__gridded__g{i}" for i in range(3)] \
            + [f"reconstruction__country__c{i}" for i in range(2)]
    assert len(tasks) == cfg.n_tasks_trained
    codes = ["ITA", "KEN", "BRA", "JPN", "OCN"]
    save_file({k: v.contiguous() for k, v in net.backbone_state_dict().items()},
              str(out_dir / "model.safetensors"), metadata={"run": "tiny", "epoch": "0", "global_step": "0"})
    d = cfg.to_dict(); d["provenance"] = {"run": "tiny"}
    (out_dir / "config.json").write_text(json.dumps(d))
    (out_dir / "tasks.json").write_text(json.dumps({"tasks": [
        {"id": t, "index": i, "modality": ("internal" if i == 0 else "gridded" if "gridded" in t else "country"),
         "key": _key(t)} for i, t in enumerate(tasks)],
        "n_trained": cfg.n_tasks_trained, "n_reserved": cfg.n_tasks_reserved}))
    (out_dir / "countries.json").write_text(json.dumps({"countries": [
        {"iso3": c, "index": i, "synthetic": c == "OCN"} for i, c in enumerate(codes)]}))
    return out_dir
