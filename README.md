<div align="center">

# TerraNova

**A foundation model for the Anthropocene.**
One frozen backbone for 512 gridded Earth-system fields and 512 national indicators, queried by
coordinate, country and year.

[![arXiv](https://img.shields.io/badge/arXiv-2607.29527-b31b1b.svg)](https://arxiv.org/abs/2607.29527)
[![DOI](https://img.shields.io/badge/DOI-10.48550%2FarXiv.2607.29527-blue.svg)](https://doi.org/10.48550/arXiv.2607.29527)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-crp94%2Fterranova-ffd21e.svg)](https://huggingface.co/crp94/terranova)
[![Project page](https://img.shields.io/badge/project-page-0a7bbb.svg)](https://carlosrodriguezpardo.es/projects/TerraNova/)
[![CI](https://github.com/crp94/terranova-model/actions/workflows/ci.yml/badge.svg)](https://github.com/crp94/terranova-model/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](https://github.com/crp94/terranova-model/blob/main/pyproject.toml)
[![Code licence](https://img.shields.io/badge/code-Apache--2.0-green.svg)](https://github.com/crp94/terranova-model/blob/main/LICENSE)
[![Weights licence](https://img.shields.io/badge/weights-CC%20BY%204.0-lightgrey.svg)](https://github.com/crp94/terranova-model/blob/main/LICENSE-WEIGHTS.md)

</div>

This repository is the minimal, self-contained inference package: load the frozen backbone, get
embeddings and predictions for the 1,024 trained variables, and adapt it to a new variable in
minutes on a laptop.

| | |
|---|---|
| **Inputs** | `[lon, lat]` coordinates or ISO3 country codes, plus an integer year (1900 to 2035) |
| **Outputs** | 256-d embeddings; evidential (NIG) predictions for 1,024 trained variables; calibrated intervals for adapted ones |
| **Adaptation** | fresh task row + rank-4 MiSS (also LoRA, VeRA, linear probe) on the frozen backbone |
| **Weights** | 363,431,610 parameters, fp32 safetensors (1.45 GB), [crp94/terranova](https://huggingface.co/crp94/terranova) |
| **Verified** | reproduces the original training code to `atol=1e-5` on Linux (`tests/test_equivalence.py`) |

## Install

```bash
pip install git+https://github.com/crp94/terranova-model
# with the optional geo helpers (coordinate -> ISO3, land mask)
pip install "terranova[geo] @ git+https://github.com/crp94/terranova-model"
```

Needs Python 3.10 or later. Tested on Linux and on macOS with Apple silicon; not tested on Windows.
A GPU is optional. Times below were measured on a MacBook Pro with an Apple M5 and 16 GB of memory,
using the CPU only:

| Step | Time |
|---|---|
| Clean install with `pip` (about 0.8 GB on disk) | about 1.5 min |
| First `from_pretrained` call | downloads 1.45 GB, once |
| Load the model and predict (`examples/02_predict_trained_task.py`) | under 10 s |

On Linux the default PyTorch wheel also installs CUDA libraries, so the download is larger.

## Quick start

```python
from terranova import TerraNova

model = TerraNova.from_pretrained("crp94/terranova")   # downloads from the Hugging Face repo

# Embeddings anywhere on Earth
E = model.embed(coords=[[12.5, 41.9]], year=2015, space="spatiotemporal")   # [1, 256]

# A trained gridded task, standardised (z-score) units
p = model.predict("t2m_mean", coords=[[12.5, 41.9]], year=2015)
print(p.mean, p.sigma)   # sigma of a trained task is the raw NIG width: uncalibrated and usually too wide

# A trained country task
q = model.predict("wdi_gdpcappppcon2021", countries=["ITA"], year=2015)

# Adapt to a new variable with rank-4 MiSS, calibrate, predict with an interval
from terranova import Adapter
ad = Adapter.fit(model, "my_variable", coords=xy, year=years, values=y, mode="miss", rank=4, steps=300)
# On a CPU pass batch_size=256; the default (1024) is sized for a GPU and takes tens of minutes on CPU.
ad.calibrate(coords=xy_cal, year=years_cal, values=y_cal)
pred = ad.predict(coords=xy_query, year=2020, level=0.9)   # pred.mean, pred.lower, pred.upper

# Country-to-grid downscaling: fit an adapter on national values, predict on coordinates
ad = Adapter.fit(model, "national_indicator", countries=isos, year=years, values=vals, mode="miss")
from terranova.conventions import grid_coords
field = ad.predict(coords=grid_coords()[::16], year=2015).mean   # every 16th node; the full grid is 1,038,240 points
```

See `examples/` for four runnable scripts: `01_embed_map.py` (whole-grid embedding, PCA colour
map), `02_predict_trained_task.py` (gridded and country predictions), `03_adapt_new_variable.py`
(fit, calibrate, save, reload an adapter), `04_country_to_grid.py` (downscaling a national panel).

## Conventions

- Coordinates are `[lon, lat]` in degrees.
- Years are integers in `[1900, 2035]`. The observed training record ends in 2025; later years
  are extrapolation.
- ISO3 codes must be in the checkpoint's registry (`model.countries`); nothing is auto-registered,
  and unknown codes raise `KeyError` with the closest known matches. Use `ISO_A3_EH` from Natural
  Earth, never the raw `ISO_A3` column, which carries the `-99` sentinel for France and Norway.
- Outputs on trained tasks are in standardised (z-score) units, not physical units, because the
  per-task normalisation statistics are not shipped with this release. Adapted tasks (see below)
  return physical units.
- `Prediction.sigma` on a trained task is the raw width of the evidential (NIG) head. It is not
  calibrated and is typically much wider than the actual error; treat it as a relative ranking
  of uncertainty, not as an error bar. Calibrated intervals exist only for adapted tasks, through
  `Adapter.calibrate(...)` followed by `predict(level=...)`.
- `terranova.conventions.grid_coords()` returns the WorldTensor grid, 721 x 1440 nodes at 0.25
  degrees, latitude -90..90 and longitude -180..179.75 ascending. `worldtensor_grid()` returns the
  lat/lon axes separately, and `snap_to_grid(coords)` rounds arbitrary coordinates to the nearest
  node. The raw WorldTensor cubes store longitude on [0, 360) starting at 0, so roll such arrays
  by 720 columns (`np.roll(cube, 720, axis=-1)`) before comparing them with this axis.

## What is in the model

- 1,024 trained variables: 512 gridded Earth-system fields and 512 national indicators, plus one
  internal alignment row (`geo_alignment`) that is not selectable through `predict`. In total the
  task registry has 1,025 trained rows and 256 rows reserved for adaptation (task capacity 1,281).
- 247 ISO3 countries, including the synthetic `OCN` row used for open ocean during training.
- 0.25-degree (721 x 1440) WorldTensor training grid.
- 501 tensors, 363,431,610 parameters, fp32 `safetensors` (1.45 GB on disk).
- Checkpoint: run `evidential_full_512_drop015_tr2048_s42`, EMA weights, epoch 126, global step
  4,195,121.

Verification: on Linux, the release reproduces the original training code on 512 Fibonacci-sphere
points x 4 years, 247 countries x 3 years and 24 tasks, to `atol=1e-5` (`tests/test_equivalence.py`),
and a rank-4 MiSS adaptation matches the original harness to `1.7e-5`. On Apple silicon,
floating-point differences reach 2e-4 on the same points, in embeddings with a root mean square of 1,
so the first of these tests fails there at its strict tolerance.

## Adaptation

`Adapter.fit` trains a new task row (and, for `miss`/`lora`/`vera`, a small low-rank patch) on the
frozen backbone. Trainable-parameter counts below are for the released architecture (`task_dim`
256, rank 4 on `task_st_fusion`, 35 effective linear layers):

| Mode | What is trained | Trainable parameters (rank 4) | Gradient |
|---|---|---|---|
| `task_row` | new 256-d task embedding row only | 256 | yes |
| `miss` (default) | row + per-layer `A` [in x 4] + one shared `B` [4 x max_out] | 350,464 | yes |
| `lora` | row + per-layer `A` [in x 4], `B` [4 x out] | 672,000 | yes |
| `vera` | row + shared frozen random `A`, `B` + per-layer scalars `d` [4], `b` [out] | 84,876 | yes |
| `probe` | closed-form ridge on the frozen spatiotemporal embedding (256-d + bias) | 257 | no (closed form) |

The transformer's attention `out_proj` layers are not adapted: in the paper's original harness the
adapters attached there were inert (`nn.MultiheadAttention` reads `out_proj.weight`/`.bias`
directly rather than calling its `forward()`) and had no effect on the output. Version 1 of the arXiv
preprint includes them in its parameter counts and `Adapter.n_trainable` does not, so the counts
above are lower: for rank-4 MiSS, 350,464 here against 416,000 in the preprint.

Calibrate on data you did not fit on. `Adapter.calibrate(...)` fits a sigma-scaling constant and,
per requested level, a split-conformal multiplier from held-out `(coords|countries, year, value)`
records; call it with a set disjoint from the one passed to `fit`, then `predict(..., level=0.9)`
returns `lower`/`upper` from that calibration (`calibrated=True`) rather than the raw Gaussian
interval.

`Adapter.fit` also accepts `countries=` instead of `coords=`, and `Adapter.predict` can then be
queried on coordinates: this is the country-to-grid downscaling described in the paper. It
recovers only the within-country structure implied by the backbone's spatial prior; it fails
quietly (a near-constant field) for indicators that do not vary within a country.

## CLI

A thin CLI over CSV files ships as `python -m terranova` (also installed as the `terranova`
console script):

```bash
python -m terranova embed --coords cities.csv --year 2015 --space spatiotemporal --out emb.npy
python -m terranova predict --task t2m_mean --coords cities.csv --out pred.csv
python -m terranova adapt --name x --train train.csv --predict query.csv --mode miss --out pred.csv
```

CSV columns are `lon,lat[,year]` or `iso3[,year]`, plus `value` for the `train`/`--calibrate`
files; `--year` sets a constant year when the column is absent.

## Limitations

- Trained-task predictions are standardised units; physical units require the training
  statistics, which are not released in this version.
- Years beyond 2025 are extrapolation; the encoder's range ends at 2035.
- Downscaling recovers only within-country structure and only for variables that vary within
  countries; institutional indicators have no meaningful sub-national field.
- The `OCN` pseudo-country is a training artefact for open ocean and is flagged, not hidden.

## Citation

```bibtex
@article{rodriguezpardo2026terranova,
  author        = {Rodriguez-Pardo, Carlos and Tavoni, Massimo},
  title         = {TerraNova: A Foundation Model for the Anthropocene},
  year          = {2026},
  eprint        = {2607.29527},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2607.29527}
}
```

## Licences

Code: Apache-2.0 (`LICENSE`). Weights: CC BY 4.0 (`LICENSE-WEIGHTS.md`).
