"""Fit a new variable with rank-4 MiSS on the frozen backbone, calibrate, save, reload."""
import os
from pathlib import Path

import numpy as np

from terranova import TerraNova, Adapter

model = TerraNova.from_pretrained(os.environ.get("TERRANOVA_WEIGHTS", "crp94/terranova"))
rng = np.random.default_rng(0)
n = 3000
xy = np.column_stack([rng.uniform(-180, 180, n), rng.uniform(-60, 75, n)]).astype(np.float32)
years = rng.integers(2000, 2021, n)
# a synthetic "observed" variable: replace with your own (lon, lat, year, value) records
y = 20 * np.cos(np.radians(xy[:, 1])) - 0.02 * (years - 2000) + rng.normal(0, 1.0, n)
tr, cal, te = np.arange(0, 2000), np.arange(2000, 2500), np.arange(2500, n)
ad = Adapter.fit(model, "my_variable", coords=xy[tr], year=years[tr], values=y[tr], mode="miss", rank=4,
                 steps=300, batch_size=256, seed=0)   # batch_size lowered from the 1024 default to keep this a CPU-friendly demo
ad.calibrate(coords=xy[cal], year=years[cal], values=y[cal])
p = ad.predict(coords=xy[te], year=years[te], level=0.9)
r2 = 1 - np.mean((p.mean - y[te]) ** 2) / np.var(y[te])
cov = np.mean((y[te] >= p.lower) & (y[te] <= p.upper))
print(f"held-out R2 {r2:.3f}, 90% interval coverage {cov:.2f} (calibrated={p.calibrated}), {ad.n_trainable:,} trainable params")
out_dir = Path(__file__).parent / "output"; out_dir.mkdir(exist_ok=True)
ad_path = out_dir / "my_variable.tn"
ad.save(ad_path); ad2 = Adapter.load(model, ad_path)
print("reloaded matches:", np.allclose(ad2.predict(coords=xy[:3], year=years[:3]).mean,
                                       ad.predict(coords=xy[:3], year=years[:3]).mean))
