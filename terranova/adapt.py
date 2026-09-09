"""Adapt the frozen backbone to a new variable (paper protocol: fresh task row + rank-4 MiSS).

Replicates ``$SRC/evaluation/paper/adaptation.py::adapt_and_eval`` (gradient modes, masked
task-row gradient, ``_inject_miss``/``_inject_lora``/``_inject_vera``, ``_MODE_LR``,
``_predictive_sigma``) with module wrappers instead of monkey-patched ``forward``s.

CONTROLLER RULING (verified empirically against the original code): ``nn.MultiheadAttention``
never calls its ``out_proj`` submodule's ``.forward()`` — it reads ``out_proj.weight``/``.bias``
straight into ``F.multi_head_attention_forward``. Consequently, in the ORIGINAL paper code, the
MiSS/LoRA/VeRA patch on every ``blocks.<i>.cross_attn.out_proj`` was inert (its ``A`` was drawn
from the RNG stream but never touched gradient or the forward output), and a module-wrapper
replacement (as this file does) would outright *crash* MHA (it has no ``.weight`` of its own
to read once ``out_proj`` becomes a wrapper). ``eligible_linears`` therefore excludes any
``nn.Linear`` whose parent is an ``nn.MultiheadAttention``; ``_init_adapter_tensors`` still
draws (and discards) an ``A`` for each excluded layer, at its position in the ORIGINAL
(unfiltered) module order, so every kept ``A`` is bit-identical to the original's. One
consequence: the original paper's reported PEFT parameter counts for MiSS/LoRA included these
inert ``out_proj`` adapters (16 blocks x 1024 x rank extra, on the production architecture) —
this module's ``n_trainable`` counts only the effective ones.

Persistence design note: the adapter's row lives in a *reserved* slot of the shared task-
embedding table, but the table is never left holding a permanent adaptation-time value outside
an active ``fit()``/``predict()`` call: both write the row (and, for MiSS/LoRA/VeRA, swap in the
wrapper modules) only for the duration of the forward/training work, then restore the table to
its pre-call content. This keeps the backbone's ``state_dict()`` byte-identical before and after
any number of adapter fits/predicts (several adapters can share one model this way), at the cost
of one extra row read/write per call. Adapters sharing one ``TerraNova`` must not be used
concurrently from several threads (the per-call write of the row and the wrapper swap are not
synchronised).
"""
from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from . import __version__
from .calibrate import Calibration, fit_conformal, fit_sigma_scaling
from .inference import Prediction, TerraNova

MODES = ("task_row", "miss", "lora", "vera", "probe")
DEFAULT_LR = {"task_row": 5e-2, "miss": 1e-3, "lora": 1e-3, "vera": 1e-2}
TARGETS = {"task_st_fusion": ("task_st_fusion",)}


# ---- adapter wrappers -------------------------------------------------------
class MiSSLinear(nn.Module):
    def __init__(self, base: nn.Linear, A: nn.Parameter, shared_B: nn.Parameter):
        super().__init__(); self.base, self.A, self.shared_B = base, A, shared_B

    def forward(self, x):
        return self.base(x) + (x @ self.A) @ self.shared_B[:, : self.base.out_features]


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, A: nn.Parameter, B: nn.Parameter):
        super().__init__(); self.base, self.A, self.B = base, A, B

    def forward(self, x):
        return self.base(x) + (x @ self.A) @ self.B


class VeRALinear(nn.Module):
    def __init__(self, base: nn.Linear, A: torch.Tensor, B: torch.Tensor, d: nn.Parameter, b: nn.Parameter):
        super().__init__(); self.base = base; self.d, self.b = d, b
        self.register_buffer("A", A[: base.in_features], persistent=False)
        self.register_buffer("B", B[:, : base.out_features], persistent=False)

    def forward(self, x):
        return self.base(x) + (((x @ self.A) * self.d) @ self.B) * self.b


def _parent_module(root: nn.Module, dotted: str) -> nn.Module:
    """The module that directly owns the (possibly nested) submodule named ``dotted`` under ``root``."""
    if "." not in dotted:
        return root
    m = root
    for part in dotted.rsplit(".", 1)[0].split("."):
        m = getattr(m, part)
    return m


def _all_eligible_linears(net, target: str, rank: int) -> List[Tuple[str, nn.Linear]]:
    """Every ``nn.Linear`` under the target module(s), in module order, with ``min(in, out) >=
    rank`` — the ORIGINAL paper code's (unfiltered) selection, including ``*.cross_attn.out_proj``.
    Used only internally, to replay the original's RNG draw order; see module docstring."""
    found: List[Tuple[str, nn.Linear]] = []
    for mod_name in TARGETS[target]:
        mod = getattr(net, mod_name)
        found += [(n, m) for n, m in mod.named_modules()
                  if isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= rank]
    return found


def eligible_linears(net, target: str, rank: int) -> List[Tuple[str, nn.Linear]]:
    """Every EFFECTIVE ``nn.Linear`` under the target module(s), in module order, with
    ``min(in, out) >= rank``. Excludes any ``nn.Linear`` whose parent is an
    ``nn.MultiheadAttention`` (i.e. ``*.cross_attn.out_proj``) — see the module docstring."""
    out: List[Tuple[str, nn.Linear]] = []
    for mod_name in TARGETS[target]:
        mod = getattr(net, mod_name)
        for n, m in mod.named_modules():
            if not isinstance(m, nn.Linear) or min(m.in_features, m.out_features) < rank:
                continue
            if isinstance(_parent_module(mod, n), nn.MultiheadAttention):
                continue
            out.append((n, m))
    return out


def _set_submodule(root: nn.Module, dotted: str, new: nn.Module) -> None:
    parts = dotted.split("."); parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new)


def _init_adapter_tensors(net, mode: str, target: str, rank: int, device) -> Dict[str, torch.Tensor]:
    """Create the adapter tensors, replaying the ORIGINAL code's RNG draw order/usage: ``A ~
    0.01*randn(in, r)`` for EVERY original-eligible layer (full list, including the ineffective
    ``cross_attn.out_proj`` ones) from the global torch RNG, in module order (call
    ``torch.manual_seed`` before), discarding the draws for excluded layers so every kept ``A``
    equals the original's; ``B`` zeros (MiSS shared, LoRA per layer); VeRA shared ``A``/``B`` from
    a fixed ``Generator(0)`` (does not touch the global stream, matching the original)."""
    full = _all_eligible_linears(net, target, rank)
    effective = {n for n, _ in eligible_linears(net, target, rank)}
    t: Dict[str, torch.Tensor] = {}
    if mode == "miss":
        max_out = max(m.out_features for _, m in full)
        for n, m in full:
            a = 0.01 * torch.randn(m.in_features, rank, device=device)
            if n in effective:
                t[f"A.{n}"] = a
        t["shared_B"] = torch.zeros(rank, max_out, device=device)
    elif mode == "lora":
        for n, m in full:
            a = 0.01 * torch.randn(m.in_features, rank, device=device)
            b = torch.zeros(rank, m.out_features, device=device)
            if n in effective:
                t[f"A.{n}"] = a
                t[f"B.{n}"] = b
    elif mode == "vera":
        max_in = max(m.in_features for _, m in full); max_out = max(m.out_features for _, m in full)
        g = torch.Generator().manual_seed(0)
        t["vera_A"] = (torch.randn(max_in, rank, generator=g) / max_in ** 0.5).to(device)
        t["vera_B"] = (torch.randn(rank, max_out, generator=g) / rank ** 0.5).to(device)
        for n, m in full:
            if n in effective:
                t[f"d.{n}"] = torch.ones(rank, device=device)
                t[f"b.{n}"] = torch.zeros(m.out_features, device=device)
    return t


@contextlib.contextmanager
def _active_adapters(model: TerraNova, mode: str, target: str, rank: int, params: Dict[str, nn.Parameter]):
    """Swap adapter wrappers into the target module for the duration of the block, then restore."""
    net = model.net
    root = getattr(net, TARGETS[target][0])
    linears = eligible_linears(net, target, rank) if mode in ("miss", "lora", "vera") else []
    try:
        for n, m in linears:
            if mode == "miss":
                w = MiSSLinear(m, params[f"A.{n}"], params["shared_B"])
            elif mode == "lora":
                w = LoRALinear(m, params[f"A.{n}"], params[f"B.{n}"])
            else:
                w = VeRALinear(m, params["vera_A"], params["vera_B"], params[f"d.{n}"], params[f"b.{n}"])
            _set_submodule(root, n, w)
        yield
    finally:
        for n, m in linears:
            _set_submodule(root, n, m)


@contextlib.contextmanager
def _active_row(model: TerraNova, row_index: int, value: torch.Tensor):
    """Write ``value`` into the reserved embedding row for the duration of the block, then
    restore whatever was there before — so the backbone's persistent state never carries a
    permanent trace of any adapter fit/predict (see module docstring)."""
    emb = model.net.task_encoder.embedding.weight
    with torch.no_grad():
        prev = emb[row_index].detach().clone()
        emb[row_index] = value.to(device=emb.device, dtype=emb.dtype)
    try:
        yield
    finally:
        with torch.no_grad():
            emb[row_index] = prev


# ---- reserved-row bookkeeping (one pool per TerraNova instance) ------------
def _reserved_pool(model: TerraNova) -> set:
    if not hasattr(model, "_reserved_free"):
        model._reserved_free = set(range(model.cfg.n_tasks_trained, model.cfg.task_capacity))
    return model._reserved_free


# ---- the adapter -------------------------------------------------------------
@dataclass
class Adapter:
    model: TerraNova
    name: str
    mode: str
    rank: int
    target: str
    row_index: int
    ymu: float
    ysd: float
    row: torch.Tensor                                # [task_dim] trained row (not permanently in the table)
    params: Dict[str, nn.Parameter] = field(default_factory=dict)
    probe_w: Optional[np.ndarray] = None             # probe mode: ridge weights [D+1]
    probe_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None
    calibration: Calibration = field(default_factory=Calibration.raw)
    n_trainable: int = 0

    # ---------------- fit ----------------
    @classmethod
    def fit(cls, model: TerraNova, name: str, *, coords=None, countries=None, year, values,
            mode: str = "miss", rank: int = 4, steps: int = 300, lr: Optional[float] = None,
            batch_size: int = 1024, emb_init: str = "random_sphere", seed: int = 0,
            target: str = "task_st_fusion") -> "Adapter":
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if emb_init not in ("random_sphere", "spherical_mean", "mean"):
            raise ValueError("emb_init must be random_sphere | spherical_mean | mean")
        if target not in TARGETS:
            raise ValueError(f"target must be one of {tuple(TARGETS)}")
        if int(rank) < 1:
            raise ValueError("rank must be a positive integer")
        if mode in ("miss", "lora", "vera") and not eligible_linears(model.net, target, rank):
            raise ValueError(f"rank={rank} exceeds every eligible layer of '{target}'; lower the rank")
        xy, cidx, years, n = model._inputs(coords, countries, year)
        y = np.asarray(values, dtype=np.float64).reshape(-1)
        if y.shape[0] != n or not np.isfinite(y).all():
            raise ValueError("values must have one finite entry per row")
        ymu, ysd = float(y.mean()), float(y.std()) + 1e-9
        yz = ((y - ymu) / ysd).astype(np.float32)
        net, device = model.net, model.device

        if mode == "probe":
            X = model._run(xy, cidx, None, years, batch_size, need=["spatiotemporal"])["spatiotemporal"]
            mu, sd = X.mean(0), X.std(0) + 1e-8
            Xs = (X - mu) / sd
            A = Xs.T @ Xs + 1.0 * np.eye(Xs.shape[1]); w = np.linalg.solve(A, Xs.T @ (yz - yz.mean()))
            ad = cls(model, name, mode, rank, target, row_index=-1, ymu=ymu, ysd=ysd, row=torch.zeros(0),
                     probe_w=np.concatenate([w, [float(yz.mean())]]), probe_stats=(mu, sd),
                     n_trainable=int(w.size + 1))
            return ad

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        pool = _reserved_pool(model)
        if not pool:
            raise RuntimeError("no reserved task rows left; call .release() on adapters you no longer need")
        row_index = min(pool); pool.discard(row_index)
        emb = net.task_encoder.embedding.weight
        orig_row = emb[row_index].detach().clone()      # restored once training is done
        ok = False
        params: Dict[str, nn.Parameter] = {}
        trained_row = None
        try:
            with torch.no_grad():
                trained = emb[: model.cfg.n_tasks_trained]
                mean_norm = trained.norm(dim=1).mean()
                if emb_init == "random_sphere":
                    g = torch.Generator(device=emb.device).manual_seed(int(seed))
                    v = torch.randn(emb.shape[1], generator=g, device=emb.device, dtype=emb.dtype)
                    emb[row_index] = v / v.norm().clamp_min(1e-8) * mean_norm
                elif emb_init == "spherical_mean":
                    dirs = trained / trained.norm(dim=1, keepdim=True).clamp_min(1e-8); m = dirs.mean(0)
                    emb[row_index] = m / m.norm().clamp_min(1e-8) * mean_norm
                elif emb_init == "mean":
                    emb[row_index] = trained.mean(0)
                else:
                    raise ValueError("emb_init must be random_sphere | spherical_mean | mean")
            tensors = _init_adapter_tensors(net, mode, target, rank, device)
            params = {k: nn.Parameter(v) for k, v in tensors.items()}
            emb.requires_grad_(True)
            train_params = [emb] + [p for k, p in params.items() if not k.startswith("vera_")]
            lr = DEFAULT_LR[mode] if lr is None else float(lr)
            opt = torch.optim.Adam(train_params, lr=lr)
            rng = np.random.default_rng(seed)
            y_t = torch.as_tensor(yz, device=device)
            bs = min(batch_size, n)
            with _active_adapters(model, mode, target, rank, params):
                for _ in range(2 * steps):
                    sel = rng.choice(n, size=bs, replace=False)
                    out = cls._forward(net, device, xy, cidx, years, row_index, sel)
                    loss = ((out["mu"].reshape(-1) - y_t[sel]) ** 2).mean()
                    opt.zero_grad(); loss.backward()
                    if emb.grad is not None:
                        mask = torch.zeros_like(emb.grad); mask[row_index] = 1.0; emb.grad.mul_(mask)
                    opt.step()
            trained_row = emb[row_index].detach().clone()
            ok = True
        finally:
            with torch.no_grad():
                emb[row_index] = orig_row                # leave the backbone exactly as found
            emb.requires_grad_(False)
            for p in params.values():
                p.requires_grad_(False)
            if not ok:
                pool.add(row_index)                      # a failed fit must not leak its row
        n_trainable = int(emb.shape[1] + sum(p.numel() for k, p in params.items() if not k.startswith("vera_")))
        return cls(model, name, mode, rank, target, row_index=row_index, ymu=ymu, ysd=ysd,
                   row=trained_row, params=params, n_trainable=n_trainable)

    @staticmethod
    def _forward(net, device, xy, cidx, years, row_index, sel):
        t = torch.as_tensor(years[sel], device=device)
        tidx = torch.full((sel.size,), int(row_index), dtype=torch.long, device=device)
        if xy is not None:
            return net(coords=torch.as_tensor(xy[sel], device=device), task_idx=tidx, years=t)
        return net(country_idx=torch.as_tensor(cidx[sel], device=device), task_idx=tidx, years=t)

    # ---------------- predict ----------------
    def predict(self, coords=None, countries=None, year=2015, level: Optional[float] = None,
                batch_size: int = 8192) -> Prediction:
        if self.mode != "probe" and self.row_index < 0:
            raise RuntimeError("adapter released: its reserved row was returned to the pool")
        xy, cidx, years, n = self.model._inputs(coords, countries, year)
        if self.mode == "probe":
            X = self.model._run(xy, cidx, None, years, batch_size, need=["spatiotemporal"])["spatiotemporal"]
            mu, sd = self.probe_stats
            z = ((X - mu) / sd) @ self.probe_w[:-1] + self.probe_w[-1]
            mean = z * self.ysd + self.ymu
            nan = np.full(n, np.nan)
            p = Prediction(mu=mean, nu=nan, alpha=nan, beta=nan)
            p.sigma_raw = nan
        else:
            with _active_row(self.model, self.row_index, self.row):
                with _active_adapters(self.model, self.mode, self.target, self.rank, self.params):
                    nig = self.model._run(xy, cidx, np.full(n, self.row_index, dtype=np.int64), years,
                                          batch_size, need=["nig"])["nig"]
            p = Prediction(mu=nig[:, 0] * self.ysd + self.ymu, nu=nig[:, 1], alpha=nig[:, 2], beta=nig[:, 3] * self.ysd ** 2)
            p.sigma_raw = p.sigma
        p.calibrated = self.calibration.calibrated
        if level is not None:
            lo, hi, ok = self.calibration.interval(p.mu, p.sigma_raw, level)
            p.lower, p.upper, p.calibrated = lo, hi, ok
        return p

    # ---------------- calibrate ----------------
    def calibrate(self, coords=None, countries=None, year=2015, values=None,
                  levels=(0.5, 0.8, 0.9, 0.95)) -> Calibration:
        if self.mode == "probe":
            raise ValueError("the probe has no predictive width to calibrate")
        if values is None:
            raise ValueError("calibrate needs values= (held-out targets in physical units)")
        p = self.predict(coords=coords, countries=countries, year=year)
        y = np.asarray(values, float).reshape(-1)
        if y.shape[0] != p.mu.shape[0] or not np.isfinite(y).all():
            raise ValueError("values must have one finite entry per row")
        resid = y - p.mu
        self.calibration = Calibration(sigma_scale=fit_sigma_scaling(resid, p.sigma_raw),
                                       conformal_q={round(float(l), 2): fit_conformal(resid, p.sigma_raw, float(l)) for l in levels},
                                       n=int(y.size))
        return self.calibration

    # ---------------- persistence ----------------
    def save(self, path) -> None:
        path = Path(path)
        tensors = {"row": self.row.cpu().contiguous()} if self.mode != "probe" else {}
        for k, p in self.params.items():
            tensors[k] = p.detach().cpu().contiguous()
        if self.probe_w is not None:
            tensors["probe_w"] = torch.as_tensor(self.probe_w); tensors["probe_mu"] = torch.as_tensor(self.probe_stats[0]); tensors["probe_sd"] = torch.as_tensor(self.probe_stats[1])
        save_file(tensors, str(path))
        meta = {"name": self.name, "mode": self.mode, "rank": self.rank, "target": self.target,
                "row_index": self.row_index, "ymu": self.ymu, "ysd": self.ysd, "n_trainable": self.n_trainable,
                "calibration": self.calibration.to_dict(), "backbone_hash": self.model.backbone_hash,
                "terranova_version": __version__}
        Path(str(path) + ".json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, model: TerraNova, path) -> "Adapter":
        path = Path(path)
        meta = json.loads(Path(str(path) + ".json").read_text())
        if meta["backbone_hash"] != model.backbone_hash:
            raise ValueError("adapter was fitted on a different backbone (hash mismatch)")
        t = load_file(str(path))
        dev = model.device
        if meta["mode"] == "probe":
            ad = cls(model, meta["name"], "probe", meta["rank"], meta["target"], -1, meta["ymu"], meta["ysd"],
                     torch.zeros(0), probe_w=t["probe_w"].numpy(), probe_stats=(t["probe_mu"].numpy(), t["probe_sd"].numpy()))
        else:
            params = {k: nn.Parameter(v.to(dev), requires_grad=False) for k, v in t.items() if k != "row"}
            # The row never lives permanently in the table (see module docstring), so reloading it
            # just reclaims its ORIGINAL identity — no new reservation, and no collision with a
            # still-live Adapter for the same row (each predict() call is a self-contained
            # write-then-restore transaction around that row).
            row_index = int(meta["row_index"])
            if not (model.cfg.n_tasks_trained <= row_index < model.cfg.task_capacity):
                raise ValueError(f"row_index {row_index} is not a reserved row of this model")
            _reserved_pool(model).discard(row_index)
            ad = cls(model, meta["name"], meta["mode"], int(meta["rank"]), meta["target"], row_index,
                     float(meta["ymu"]), float(meta["ysd"]), t["row"].to(dev), params=params)
        ad.n_trainable = int(meta["n_trainable"])
        ad.calibration = Calibration.from_dict(meta["calibration"])
        return ad

    def release(self) -> None:
        """Return the reserved row to the pool (the adapter can no longer predict)."""
        if self.row_index >= 0:
            _reserved_pool(self.model).add(self.row_index)
            self.row_index = -1
