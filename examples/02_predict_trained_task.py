"""Predict a trained gridded task (2 m temperature, annual mean) and a trained country task."""
import os
import numpy as np

from terranova import TerraNova

model = TerraNova.from_pretrained(os.environ.get("TERRANOVA_WEIGHTS", "crp94/terranova"))
print(model)
cities = {"Rome": (12.5, 41.9), "Nairobi": (36.8, -1.3), "Reykjavik": (-21.9, 64.1), "Mid-Pacific": (-150.0, 0.0)}
xy = np.array(list(cities.values()), dtype=np.float32)
p = model.predict("t2m_mean", coords=xy, year=2015)          # standardised units (z-scores of the training field)
for name, m, s in zip(cities, p.mean, p.sigma):
    print(f"{name:12s} t2m_mean z = {m:+.2f} ± {s:.2f}")
q = model.predict("reconstruction__country__wdi_gdpcappppcon2021", countries=["NOR", "IND", "KEN"], year=[2000, 2010, 2020])
print("GDP pc (z):", np.round(q.mean, 2), "epistemic:", np.round(np.sqrt(q.epistemic_var), 2))
print("Trained tasks:", len(model.tasks), "e.g.", model.tasks.gridded[:3], model.tasks.country[:3])
