"""Embed every 4th node of the 0.25-degree WorldTensor grid at 2015 and colour it by three PCA components."""
import os
from pathlib import Path

import numpy as np

from terranova import TerraNova
from terranova.conventions import grid_coords

model = TerraNova.from_pretrained(os.environ.get("TERRANOVA_WEIGHTS", "crp94/terranova"))
xy = grid_coords()[::4]                                  # every 4th node keeps this quick (~260k points)
E = model.embed(coords=xy, year=2015, space="spatial")   # [N, 256]
Ec = E - E.mean(0)
U, S, Vt = np.linalg.svd(Ec[::50], full_matrices=False)
rgb = Ec @ Vt[:3].T
rgb = (rgb - np.percentile(rgb, 2, 0)) / (np.percentile(rgb, 98, 0) - np.percentile(rgb, 2, 0) + 1e-9)
print("embedded", E.shape, "first PCA components explain", np.round(S[:3] ** 2 / (S ** 2).sum(), 3))
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    img = np.clip(rgb, 0, 1).reshape(-1, 3)
    out_dir = Path(__file__).parent / "output"; out_dir.mkdir(exist_ok=True)
    plt.figure(figsize=(10, 5)); plt.scatter(xy[:, 0], xy[:, 1], c=img, s=0.3, marker="s"); plt.axis("off")
    out_path = out_dir / "01_embed_map.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight"); print("wrote", out_path)
except ImportError:
    pass
