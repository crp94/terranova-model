# TerraNova inference release — design

Date: 2026-09-09. Status: approved design, pre-implementation.

## 1. Goal and scope

Publish a minimal, self-contained inference package for the TerraNova
foundation model (arXiv:2607.29527) as a public GitHub repository
(`crp94/terranova-model`, pip package `terranova`) with the weights on
Hugging Face (`crp94/terranova`, CC BY 4.0). Code licence Apache-2.0.

In scope:

- Load the final production checkpoint and run it frozen on CPU or GPU.
- Embeddings: location (spatial), spatiotemporal, country, time, task.
- Prediction on the 1,025 trained tasks, returning the Normal-Inverse-Gamma
  parameters and derived mean/uncertainties **in standardised units**.
- Adaptation to a new variable on a frozen backbone: task row, MiSS
  (default, rank 4), LoRA, VeRA, and a ridge probe; save/load adapters;
  predict on any coordinates or countries (this is also country-to-grid
  downscaling); sigma-scaling and split-conformal recalibration.
- Conventions enforced at the API boundary: `[lon, lat]` order, year range,
  ISO3 registry, WorldTensor grid helper.
- A thin CLI over CSV files.
- Equivalence tests against the original `terranova_v2` code.

Out of scope (deliberately): training, alignment heads, the temporal
transport operator and rollouts, physical units for trained tasks (the
per-task training mean/std live only in the HPC cache), classification
heads, auxiliary-task fusion, baselines, figure code, notebooks.

Source of truth for vendored code: the `terranova_v2` tree on the KINGSTON
backup (newest evaluation code, 2026-07-31); `models/` is identical across
the local copies. Checkpoint: `~/PycharmProjects/terranova_cost/ckpt/last-ema.ckpt`
(run `evidential_full_512_drop015_tr2048_s42`, epoch 126, global step
4,195,121, EMA weights). Its `config_resolved.yaml` is the architecture
authority.

## 2. Repository layout

```
terranova-release/                      → GitHub crp94/terranova-model
  pyproject.toml         name=terranova, 0.1.0, python>=3.10, setuptools
                         deps: torch>=2.2, numpy>=1.24, safetensors>=0.4,
                               huggingface_hub>=0.23
                         extras: geo=[geopandas>=0.14, shapely>=2.0]
                                 data=[xarray, netCDF4, pandas]
                                 dev=[pytest]
  requirements.txt       pinned versions the release was verified with
  README.md, LICENSE (Apache-2.0), LICENSE-WEIGHTS.md (CC BY 4.0), CITATION.cff
  terranova/
    __init__.py          TerraNova, Adapter, __version__
    config.py            ArchConfig (frozen dataclass) + from_json / to_json
    conventions.py       validate_lonlat, to_lonlat, YEAR_RANGE, validate_years,
                         worldtensor_grid, snap_to_grid, normalise_iso3
    nn/
      positional.py      WrapNormalized (5-D lift), MultiResolutionHashEncoding
      wire.py            GaborActivation, WireLayer, WireUNet
      hybrid.py          ResidualMLPDecoder, HybridWireHash
      blocks.py          ResidualBlock (pre-norm, SiLU/LayerNorm)
      encoders.py        LocationEncoder, TimeEncoder, TaskEncoder, CountryEncoder
      combiner.py        CountrySpatialProjector (the country→bus route)
      fusion.py          SpatiotemporalFusion (Tr-A post-norm, alpha gate),
                         TaskSTFusion (Tr-A pre-norm, learned gates)
      decoder.py         OneLayerHypernetDecoder + NIG activation with caps
      bundle.py          EmbeddingBundle
      model.py           TerraNovaNet: encode → fuse → decode
    hub.py               from_pretrained (HF snapshot or local dir), strict load,
                         registries, backbone hash
    inference.py         TerraNova wrapper: tasks, countries, embed, predict
    adapt.py             Adapter: fit / predict / calibrate / save / load
    calibrate.py         fit_sigma_scaling, fit_conformal, interval helpers
    geo.py               [geo] coords_to_iso3, land_mask (Natural Earth 50m)
    cli.py               python -m terranova {embed,predict,adapt}
  tools/
    export_weights.py    one-off: .ckpt → model.safetensors + config.json +
                         tasks.json + countries.json  (uses original terranova_v2)
    make_reference.py    one-off: original code + ckpt → tests/fixtures/*.npz
    upload_hub.py        push the export dir + model card to crp94/terranova
  examples/
    01_embed_map.py, 02_predict_trained_task.py,
    03_adapt_new_variable.py, 04_country_to_grid.py
  tests/
    conftest.py          tiny random ArchConfig fixture; weights fixture gated
                         by TERRANOVA_WEIGHTS
    test_conventions.py, test_nn_shapes.py, test_registry.py,
    test_adapt.py, test_calibrate.py, test_cli.py,
    test_equivalence.py  (skips without TERRANOVA_WEIGHTS)
    fixtures/reference.npz, adapter_reference.npz
  .github/workflows/ci.yml   pytest, CPU torch, python 3.10 + 3.12
  docs/superpowers/specs/    this file
```

## 3. Frozen architecture (`config.json` / `ArchConfig`)

All values from `config_resolved.yaml` and the construction code
(`training/construction/model.py`, `runner._build_production_stack`,
`evaluation/paper/io.py::CAPACITY_DEFAULTS`). Dropout values are recorded
for completeness; the released model is always in eval mode.

| Block | Setting |
|---|---|
| Location | WrapNorm lift (5-D) → `HybridWireHash`: WIRE U-Net widths [512,1024,2048,4096,2048,1024,512], ω0=10, s0=10, ω0_first=30, no sigmoid skip; hash grid L=16, F=4, log2 table 16, N_min 16, N_max 1024; hash decoder residual MLP [256,256,256,256] GELU/LN; gate init 1.386, clamp [0.15, 0.85]; identity-init combine; output 256, radius-√256 |
| Time | Fourier K=32 log-spaced, learnable scale; residual arch: Linear(64→256), 4 × ResidualBlock(256, SiLU, LN), Linear(256→32); years normalised over [1900, 2035]; radius-√32 |
| Task | embedding table only, 256-D, radius-√256; trained rows 1,025 + 256 reserved |
| Country | table 64-D + residual MLP: Linear(64→256), 4 × ResidualBlock(256), Linear(256→64); radius-√64; 247 rows (incl. `OCN`) |
| Routing | coordinate → location embedding; country → projector Linear(64→256), LN, SiLU, Dropout, Linear(256→256), LN, then radius-√256 (mode `add` with location absent) |
| ST fusion | `SpatiotemporalFusion`: spatial_proj Linear(256→256); strategy `TransformerCrossModalFusion` width 1024, 16 heads, depth 8, post-norm, FFN 4096 SiLU, dropout 0.1, zero-init output_proj(1024→256); scalar alpha init −1.1, gate = 0.05 + 0.9·σ(alpha); radius-√256 |
| Task·ST fusion | `TransformerCrossModalTaskSTFusion` width 1024, 16 heads, depth 16, pre-norm, per-block learned gates (init −1.1), out_proj 1024→512 |
| Decoder | `OneLayerHypernetEvidentialDecoder`: core Linear(512→512)+GELU (depth 1); generators W1 (256×32), b1, W2 (32×4), b2; row-ℓ2 weight normalisation with learned per-row scales; head mode single; NIG activation ν = softplus+0.5, α = softplus+1+1e-4, β = softplus+1e-4, then caps β ≤ 9(α−1), ν ≥ β/(9(α−1)) |

Parameter count after export: 366,304,274 − (4096−1281)·256 for the task
table truncation (the country table is truncated 512→247 rows as well). The
export script prints and records the exact number.

## 4. Weights: export and loading

### 4.1 Export (`tools/export_weights.py`, run once on this machine)

1. `torch.load(ckpt, weights_only=False)`, take `state_dict`, strip the
   `model.` prefix, keep only keys starting with the eight backbone prefixes
   `location_encoder, time_encoder, country_encoder, spatial_combiner,
   st_fusion, task_encoder, task_st_fusion, decoder`. Drop
   `alignment_heads.*`, `temporal_transport.*`, `loss_composer.*`.
2. Read `task_encoder._extra_state` (`task_to_idx`, 1,025 entries incl.
   `geo_alignment` at index 0) and `country_encoder._extra_state`
   (`country_to_idx`, 247 entries). Both are index-ordered lists in the
   sidecars; index order is preserved so the truncated tables line up.
3. Truncate `task_encoder.embedding.weight` from 4096 rows to
   `1025 + 256 = 1281` rows: rows 0..1024 copied verbatim, rows 1025..1280
   copied verbatim from the checkpoint's never-trained rows. Their content is
   irrelevant (AdamW weight decay has shrunk them towards zero) because the
   adapter re-initialises whichever reserved row it takes before training it.
   Truncate `country_encoder.embedding.weight` from 512 to 247 rows.
   Everything else is copied unchanged, fp32.
4. Write `model.safetensors` (metadata: run name, epoch, global_step,
   export commit, sha256 of the source ckpt), `config.json` (ArchConfig plus
   `n_tasks_trained=1025`, `n_tasks_reserved=256`, `n_countries=247`),
   `tasks.json` (`[{"id", "index", "modality", "key"}]`; `geo_alignment` is
   listed with modality `internal` and is not selectable in `predict`),
   `countries.json` (`[{"iso3", "index", "synthetic": bool}]`, `OCN` flagged).
5. Self-check: build the release model from `config.json`, load
   `model.safetensors` with `strict=True`, and compare every tensor to the
   source; abort on any difference.

### 4.2 Loading (`terranova.hub`)

`TerraNova.from_pretrained(repo_or_dir, device=None, revision=None,
cache_dir=None)`:

- If `repo_or_dir` is an existing directory, use it; otherwise
  `huggingface_hub.snapshot_download(repo_id, revision, allow_patterns=[...])`.
- Build `TerraNovaNet(ArchConfig.from_json(...))`, load with `strict=True`
  via `safetensors.torch.load_file`, set registries from the sidecars, `eval()`,
  `requires_grad_(False)` on every parameter, move to device (default: CUDA
  if available else CPU).
- Compute and keep a backbone hash (sha256 over the safetensors file) for
  adapter compatibility checks.
- No auto-registration anywhere: unknown task ids and ISO3 codes raise
  `KeyError` listing up to five closest known names (difflib).

## 5. Public API (`terranova.inference.TerraNova`)

```python
model = TerraNova.from_pretrained("crp94/terranova")
model.tasks               # TaskRegistry: ids, .gridded, .country, .describe(id), .resolve(name)
model.countries           # CountryRegistry: iso3 list, .synthetic, .validate(codes)
model.embed(coords=None, countries=None, year=2015, space="spatiotemporal",
            batch_size=8192) -> np.ndarray[N, D]
model.predict(task, coords=None, countries=None, year=2015,
              batch_size=8192) -> Prediction
```

- `space ∈ {"spatial","spatiotemporal","country","time","task"}`. `spatial`
  and `spatiotemporal` need `coords`; `country` and `spatiotemporal` accept
  `countries` (route = country); `time` needs only `year`; `task` returns the
  256-D row for a task id and ignores the spatial arguments.
- `task` accepts the full id (`reconstruction__gridded__t2m_mean`) or the
  bare key (`t2m_mean`) when unambiguous; `tasks.resolve` does the lookup.
- `year` is an int or an integer array of length N. Values outside
  `[1900, 2035]` raise `ValueError`. The README states the observed record
  ends in 2025 and later years are extrapolation.
- Exactly one of `coords` / `countries` must be given; both raises
  `ValueError("no trained task is hybrid")`.
- `Prediction` is a dataclass of NumPy arrays: `mu, nu, alpha, beta`, and
  properties `mean`, `aleatoric_var = β/(α−1)`, `epistemic_var = β/(ν(α−1))`,
  `sigma = sqrt(alea+epi)`, `predictive_width = sqrt(β(1+ν)/(αν))`,
  `epistemic_evidence = 1/sqrt(ν)`. Units: standardised (documented).
- Batching, `torch.no_grad`, device placement and dtype (float32 coords,
  int64 years) are internal. NumPy in, NumPy out.

### 5.1 Conventions (`terranova.conventions`)

- `validate_lonlat(a)`: shape `[N, 2]`, lon ∈ [−180, 180], lat ∈ [−90, 90];
  otherwise `ValueError` whose message suggests `[lat, lon]` order and points
  at `to_lonlat(lat, lon)`.
- `worldtensor_grid()` → `(lat[721], lon[1440])` with
  `lat = linspace(-90, 90, 721)` and `lon = linspace(-180, 179.75, 1440)` (ascending;
  the raw WorldTensor master grid is stored on [0, 360) and equals this axis rolled by
  720 columns, which the docstring states). `grid_coords()` returns
  the `[721·1440, 2]` `[lon, lat]` array; `snap_to_grid(coords)` rounds to the
  nearest 0.25° node.
- `YEAR_RANGE = (1900, 2035)`, `OBSERVED_END = 2025`; `validate_years`.
- `normalise_iso3(codes)`: upper-case, strip, must be three letters; the
  registry then decides membership. Natural Earth's `-99` sentinel is rejected
  by shape.

### 5.2 Geo extra (`terranova.geo`, needs `[geo]`)

- `coords_to_iso3(coords, registry=None)`: point-in-polygon on Natural Earth
  50m admin-0 (downloaded once to `~/.cache/terranova/`), reading
  `ISO_A3_EH` first, then `ISO_A3`, `ADM0_A3`, `SOV_A3`; returns an object
  array with `""` for ocean or codes not in the registry when one is given.
- `land_mask(coords)`: Natural Earth 50m land minus lakes.

## 6. Adaptation (`terranova.adapt.Adapter`) and calibration

```python
ad = Adapter.fit(model, name, *, coords=None, countries=None, year, values,
                 mode="miss", rank=4, steps=300, lr=None, batch_size=1024,
                 emb_init="random_sphere", seed=0, target="task_st_fusion")
pred = ad.predict(coords=None, countries=None, year=..., level=None)  # Prediction in physical units (+ .lower/.upper when level given)
ad.calibrate(coords=None, countries=None, year, values, levels=(0.5,0.8,0.9,0.95))
ad.save(path); Adapter.load(model, path)
```

- Modes: `task_row` (only the new 256-D row), `miss` (row + per-layer A
  [in×r] + one shared B [r×max_out], sliced per layer), `lora` (row + A, B per
  layer), `vera` (row + shared frozen random A, B; trainable d [r], b [out]),
  `probe` (closed-form ridge, alpha=1, on the frozen spatiotemporal embedding;
  no gradient).
- Targets are z-scored with the fit set's mean and std; the fit minimises MSE
  on `mu`; predictions are de-standardised. Step count is `2 × steps` for the
  gradient modes (paper protocol); learning rates default to
  `task_row 5e-2, miss 1e-3, lora 1e-3, vera 1e-2`; Adam; batches sampled
  without replacement each step from a seeded generator.
- The new row is taken from the reserved rows (the adapter records which
  index); initialisation `random_sphere` (seeded unit direction scaled to the
  mean trained-row norm), `mean`, or `spherical_mean`. Gradient on the table is
  masked to that row.
- Adapter modules are `nn.Module` wrappers (`MiSSLinear`, `LoRALinear`,
  `VeRALinear`) that replace the target `nn.Linear` in the module tree while
  active and are swapped back on `detach()`; `Adapter` uses a context manager
  internally so the backbone is bit-identical after every fit or predict.
  Eligible layers: every `nn.Linear` under `task_st_fusion` with
  `min(in, out) ≥ rank`.
- Routes: the row is route-agnostic; `fit` on countries and `predict` on
  coordinates is supported and is the country-to-grid downscaling of the paper.
- `predict` returns raw `sigma` from the frozen head in physical units
  (`sigma_std × sd`). `calibrate` fits `s = sqrt(mean(z²))` and split-conformal
  multipliers `q_level = quantile(|y−μ|/σ, ceil((n+1)·level)/n)` on the supplied
  held-out points and stores them; `predict(..., level=0.9)` returns
  `lower/upper = mu ∓ q·sigma_raw` when calibrated, otherwise the Gaussian
  interval with a `calibrated=False` flag.
- `save`: `<name>.safetensors` (row, adapter tensors) + `<name>.json`
  (mode, rank, target layer names, index, z-score stats, calibration, backbone
  hash, package version). `load` refuses a different backbone hash.

## 7. CLI (`python -m terranova`)

- `embed --coords file.csv|--countries file.csv --year 2015 --space spatiotemporal --out emb.npy`
- `predict --task t2m_mean --coords file.csv --out pred.csv`
- `adapt --name x --train train.csv --predict query.csv --mode miss --out pred.csv [--calibrate cal.csv] [--save x.tn]`

CSV columns: `lon,lat[,year]` or `iso3[,year]`, plus `value` for training and
calibration files. `--year` sets a constant year when the column is absent.
The CLI only calls the Python API.

## 8. Verification

- `tools/make_reference.py` (runs with the original `terranova_v2` from
  `~/PycharmProjects/terranova_cost`, which has the checkpoint on NVMe; the
  KINGSTON `models/` tree is identical): seeded 512 uniform-on-sphere
  coordinates (land and ocean) at years `[1950, 1990, 2015, 2025]`; all 247
  countries at `[1970, 2000, 2020]`; records `spatial`, `spatiotemporal`,
  `time`, `country`, `task_temporal` embeddings and NIG `mu, nu, alpha, beta`
  for 24 fixed tasks (12 gridded, 12 country) on CPU in fp32. Also the
  adapter fixture: MiSS rank 4 injected with seed 0, task row `random_sphere`,
  20 Adam steps on fixed batches of 64 synthetic labels at fixed coords,
  then predictions at 128 coords.
- `tests/test_equivalence.py`: `atol=1e-5, rtol=1e-4` on every array. Skips
  unless `TERRANOVA_WEIGHTS` is set.
- Unit tests on a tiny random `ArchConfig` (widths 8–32): embedding shapes and
  radius-√d norms; `[lon, lat]` validation and the swapped-order message;
  year errors; unknown task/ISO3 errors with suggestions; grid helpers
  (shapes, first lon −180, monotone lat); adapter attach/detach leaves the
  backbone bit-identical; fit runs on CPU in seconds; save/load round trip;
  refusal on backbone-hash mismatch; conformal coverage ≥ level on synthetic
  Gaussian data; CLI on a five-row CSV.
- CI: GitHub Actions, ubuntu, Python 3.10 and 3.12, CPU torch wheel index,
  `pip install .[dev]`, `pytest -q`.
- Final acceptance on this machine: fresh venv, `pip install .[geo,dev]`,
  run the four examples on the real weights (GPU and CPU), full pytest with
  `TERRANOVA_WEIGHTS`, and `pip install git+https://github.com/crp94/terranova-model`
  in a clean venv followed by `python -c "import terranova"`.

## 9. Docs and release

- README: install; the four examples inline; a "Conventions" box (lon/lat,
  years, ISO3, units); model facts (1,024 tasks, 247 countries, 0.25° grid,
  parameter count); citation (arXiv:2607.29527, BibTeX); licences; a one-line
  note for the project website that weights and code are now public.
- HF model card (`README.md` in the weights repo): same conventions, export
  provenance, intended use and limitations (standardised units, observed
  record to 2025, not causal, downscaling caveats), CC BY 4.0.
- `CITATION.cff`.
- Release: `gh repo create crp94/terranova-model --public --source . --push`,
  tag `v0.1.0`. HF upload with `tools/upload_hub.py` using a write token
  provided by the user at that step (never stored in the repo).

## 10. Non-goals and known limitations to state in the README

- Trained-task predictions are standardised units; physical units require
  the training statistics, which are not released in this version.
- Years beyond 2025 are extrapolation; the encoder's range ends at 2035.
- Downscaling recovers only within-country structure and only for variables
  that vary within countries; institutional indicators have no meaningful
  sub-national field.
- The `OCN` pseudo-country is a training artefact for open ocean and is
  flagged, not hidden.
