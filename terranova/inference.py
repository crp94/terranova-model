"""The public inference wrapper: registries, embeddings, NIG predictions."""
from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from . import conventions as C
from .hub import DEFAULT_REPO, load_from_dir, resolve_repo

ArrayLike = Union[np.ndarray, Sequence]
SPACES = ("spatial", "spatiotemporal", "country", "time", "task")


@dataclass
class Prediction:
    """NIG parameters in standardised units for trained tasks (physical units after adaptation).

    ``sigma`` is the raw predictive width of the evidential head. For trained tasks it is NOT
    calibrated and is typically far wider than the actual error; calibrated intervals come only
    from ``Adapter.calibrate`` followed by ``Adapter.predict(level=...)``."""
    mu: np.ndarray
    nu: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray

    @property
    def mean(self) -> np.ndarray:
        return self.mu

    @property
    def aleatoric_var(self) -> np.ndarray:
        return self.beta / np.clip(self.alpha - 1.0, 1e-8, None)

    @property
    def epistemic_var(self) -> np.ndarray:
        return self.beta / np.clip(self.nu * (self.alpha - 1.0), 1e-8, None)

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(np.clip(self.aleatoric_var + self.epistemic_var, 1e-12, None))

    @property
    def predictive_width(self) -> np.ndarray:
        return np.sqrt(self.beta * (1.0 + self.nu) / (self.alpha * self.nu))

    @property
    def epistemic_evidence(self) -> np.ndarray:
        return 1.0 / np.sqrt(self.nu)


def _suggest(name: str, pool: List[str]) -> str:
    near = difflib.get_close_matches(name, pool, n=5, cutoff=0.4)
    return f" Closest known: {near}" if near else ""


class TaskRegistry:
    def __init__(self, tasks_json: dict):
        self._rows = sorted(tasks_json["tasks"], key=lambda r: r["index"])
        self.ids: List[str] = [r["id"] for r in self._rows]
        self._by_id = {r["id"]: r for r in self._rows}
        self.gridded = [r["id"] for r in self._rows if r["modality"] == "gridded"]
        self.country = [r["id"] for r in self._rows if r["modality"] == "country"]
        keys: Dict[str, List[str]] = {}
        for r in self._rows:
            if r["modality"] != "internal":
                keys.setdefault(r["key"], []).append(r["id"])
        self._by_key = keys
        self.n_trained = int(tasks_json["n_trained"])

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, name: str) -> bool:
        return name in self._by_id

    def resolve(self, name: str) -> str:
        """Full id, or a bare key such as ``t2m_mean`` when unambiguous. Internal rows are not selectable."""
        if name in self._by_id and self._by_id[name]["modality"] != "internal":
            return name
        hits = self._by_key.get(name, [])
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise KeyError(f"'{name}' is ambiguous: {hits}")
        if name in self._by_id:
            raise KeyError(f"'{name}' is an internal row, not selectable for prediction")
        raise KeyError(f"unknown task '{name}'.{_suggest(name, self.gridded + self.country)}")

    def index(self, name: str) -> int:
        return int(self._by_id[self.resolve(name)]["index"])

    def modality(self, name: str) -> str:
        return self._by_id[self.resolve(name)]["modality"]

    def describe(self, name: str) -> dict:
        return dict(self._by_id[self.resolve(name)])


class CountryRegistry:
    def __init__(self, countries_json: dict):
        rows = sorted(countries_json["countries"], key=lambda r: r["index"])
        self.codes: List[str] = [r["iso3"] for r in rows]
        self.synthetic: List[str] = [r["iso3"] for r in rows if r.get("synthetic")]
        self._idx = {r["iso3"]: int(r["index"]) for r in rows}

    def __len__(self) -> int:
        return len(self.codes)

    def __contains__(self, code: str) -> bool:
        return code in self._idx

    def index(self, code: str) -> int:
        return self._idx[code]

    def validate(self, codes: Sequence[str]) -> np.ndarray:
        """Indices for ``codes``; raises ``KeyError`` naming EVERY code absent from the trained registry."""
        norm = C.normalise_iso3(codes)
        unknown = sorted({c for c in norm if c not in self._idx})
        if unknown:
            hints = "".join(f"\n  {c}:{_suggest(c, self.codes)}" for c in unknown if _suggest(c, self.codes))
            raise KeyError(f"unknown ISO3 codes {unknown} (not in the trained registry; nothing is auto-registered).{hints}")
        return np.asarray([self._idx[c] for c in norm], dtype=np.int64)


class TerraNova:
    def __init__(self, net, meta: dict, backbone_hash: str):
        self.net = net
        self.cfg = net.cfg
        self.device = next(net.parameters()).device
        self.meta = meta
        self.backbone_hash = backbone_hash
        self.tasks = TaskRegistry(meta["tasks"])
        self.countries = CountryRegistry(meta["countries"])

    @classmethod
    def from_pretrained(cls, repo_or_dir: str = DEFAULT_REPO, device: Optional[str] = None,
                        revision: Optional[str] = None, cache_dir: Optional[str] = None) -> "TerraNova":
        path = resolve_repo(repo_or_dir, revision=revision, cache_dir=cache_dir)
        net, meta, h = load_from_dir(path, device=device)
        return cls(net, meta, h)

    # ---- input handling ----
    def _inputs(self, coords, countries, year):
        if (coords is None) == (countries is None):
            raise ValueError("give exactly one of coords or countries (no trained task is hybrid)")
        if coords is not None:
            xy = C.validate_lonlat(coords)
            n, cidx = xy.shape[0], None
        else:
            cidx = self.countries.validate(list(countries))
            n, xy = cidx.shape[0], None
        years = C.validate_years(year, n)
        return xy, cidx, years, n

    @torch.no_grad()
    def _run(self, coords, country_idx, task_idx, years, batch_size: int, need: Sequence[str]) -> Dict[str, np.ndarray]:
        """Batched driver. ``need`` names bundle fields and/or 'nig'. Returns concatenated NumPy arrays."""
        n = years.shape[0]
        out: Dict[str, list] = {k: [] for k in need}
        for s in range(0, n, batch_size):
            sl = slice(s, s + batch_size)
            kw = dict(years=torch.as_tensor(years[sl], device=self.device))
            if coords is not None:
                kw["coords"] = torch.as_tensor(coords[sl], device=self.device)
            else:
                kw["country_idx"] = torch.as_tensor(country_idx[sl], device=self.device)
            if task_idx is not None:
                kw["task_idx"] = torch.as_tensor(task_idx[sl], device=self.device)
            pred, b = self.net(return_bundle=True, **kw)
            for k in need:
                if k == "nig":
                    out[k].append(np.stack([pred[p].reshape(-1).float().cpu().numpy() for p in ("mu", "nu", "alpha", "beta")], 1))
                else:
                    out[k].append(getattr(b, k).float().cpu().numpy())
        return {k: np.concatenate(v, axis=0) for k, v in out.items()}

    # ---- public API ----
    def embed(self, coords=None, countries=None, year=2015, space: str = "spatiotemporal",
              batch_size: int = 8192, task: Optional[str] = None) -> np.ndarray:
        """Frozen embeddings, ``[N, D]`` float32 NumPy.

        ``coords`` are ``[N, 2]`` **[lon, lat]** degrees (exclusive with ``countries``, ISO3 codes
        from the trained registry); ``year`` is an int or ``[N]`` ints in [1900, 2035] (after 2025
        is extrapolation). ``space``: ``spatiotemporal`` (256-d, the representation used for
        probing/adaptation), ``spatial`` (256-d bus input: location embedding for coords, projected
        country embedding for countries), ``country`` (64-d), ``time`` (32-d; coords/countries
        optional), ``task`` (256-d row of ``task=``). Every space lies on a radius-sqrt(D) sphere."""
        if space not in SPACES:
            raise ValueError(f"space must be one of {SPACES}")
        if space == "task":
            if task is None:
                raise ValueError("space='task' needs task=<id or key>")
            idx = torch.tensor([self.tasks.index(task)], device=self.device)
            with torch.no_grad():
                return self.net.task_encoder(idx)[0].float().cpu().numpy()
        if space == "time" and coords is None and countries is None:
            years = C.validate_years(year, n=np.asarray(year).size if np.ndim(year) else 1)
            with torch.no_grad():
                return self.net.time_encoder(torch.as_tensor(years, device=self.device)).float().cpu().numpy()
        xy, cidx, years, _ = self._inputs(coords, countries, year)
        if space == "country" and cidx is None:
            raise ValueError("space='country' needs countries=")
        # 'spatial' is the 256-d bus input: the location embedding for coords, the projected
        # country embedding for countries (same field of the original EmbeddingBundle).
        return self._run(xy, cidx, None, years, batch_size, need=[space])[space]

    def predict(self, task: str, coords=None, countries=None, year=2015, batch_size: int = 8192) -> Prediction:
        """NIG prediction of a trained task (id or unambiguous key) at ``coords`` [lon, lat] or
        ``countries`` (ISO3) for ``year``. Outputs are in the task's **standardised (z-score)
        training units**, not physical units; see ``Prediction``."""
        tid = self.tasks.resolve(task)
        xy, cidx, years, n = self._inputs(coords, countries, year)
        tidx = np.full(n, self.tasks.index(tid), dtype=np.int64)
        nig = self._run(xy, cidx, tidx, years, batch_size, need=["nig"])["nig"]
        return Prediction(mu=nig[:, 0], nu=nig[:, 1], alpha=nig[:, 2], beta=nig[:, 3])

    def __repr__(self) -> str:
        return (f"TerraNova(tasks={len(self.tasks)}, countries={len(self.countries)}, "
                f"device={self.device}, hash={self.backbone_hash[:12]})")
