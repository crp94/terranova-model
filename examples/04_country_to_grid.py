"""Country-to-grid downscaling: fit on national values, decode on coordinates.

Only within-country structure is meaningful (the national level is the input); the paper scores
it as the correlation of within-country deviations, and warns it fails quietly for variables that
do not vary inside countries.
"""
import os
import numpy as np

from terranova import TerraNova, Adapter
from terranova.conventions import grid_coords

model = TerraNova.from_pretrained(os.environ.get("TERRANOVA_WEIGHTS", "crp94/terranova"))
codes = [c for c in model.countries.codes if c not in model.countries.synthetic]
rng = np.random.default_rng(0)
panel = {(c, y): float(rng.normal()) for c in codes for y in (2010, 2015, 2020)}   # replace with a real national panel
isos = [k[0] for k in panel]; years = np.array([k[1] for k in panel]); vals = np.array(list(panel.values()))
ad = Adapter.fit(model, "national_indicator", countries=isos, year=years, values=vals, mode="miss",
                 steps=300, batch_size=256)   # batch_size lowered from the 1024 default to keep this a CPU-friendly demo
xy = grid_coords()[::16]
field = ad.predict(coords=xy, year=2015).mean
print("decoded", field.shape, "cells; use terranova.geo.coords_to_iso3(xy, model.countries.codes) to demean per country")
