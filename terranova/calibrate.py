"""Test-time recalibration of the frozen head's predictive width (paper: one constant per task)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np

_Z = {0.5: 0.6744897502, 0.8: 1.2815515655, 0.9: 1.6448536270, 0.95: 1.9599639845}


def _norm_ppf(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0))) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def z_two_sided(level: float) -> float:
    return _Z.get(round(float(level), 2), abs(_norm_ppf((1.0 + level) / 2.0)))


def fit_sigma_scaling(residual, sigma) -> float:
    """Gaussian-NLL-optimal scalar: s^2 = mean(((y - mu) / sigma)^2)."""
    r = np.asarray(residual, float); s = np.clip(np.asarray(sigma, float), 1e-12, None)
    return float(np.sqrt(np.mean((r / s) ** 2)))


def fit_conformal(residual, sigma, level: float) -> float:
    """Split-conformal multiplier on |y - mu| / sigma with the finite-sample quantile ceil((n+1)L)/n."""
    r = np.asarray(residual, float); s = np.clip(np.asarray(sigma, float), 1e-12, None)
    scores = np.abs(r) / s
    n = scores.size
    q_level = min(math.ceil((n + 1) * level) / n, 1.0)
    return float(np.quantile(scores, q_level, method="higher"))


@dataclass
class Calibration:
    sigma_scale: float = 1.0
    conformal_q: Dict[float, float] = field(default_factory=dict)
    n: int = 0

    @classmethod
    def raw(cls) -> "Calibration":
        return cls(sigma_scale=1.0, conformal_q={}, n=0)

    @property
    def calibrated(self) -> bool:
        return self.n > 0

    def interval(self, mu, sigma_raw, level: float) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Central interval. Conformal if fitted at ``level``; else sigma-scaled Gaussian; raw Gaussian if uncalibrated."""
        mu = np.asarray(mu, float); s = np.asarray(sigma_raw, float)
        lvl = round(float(level), 2)
        if lvl in self.conformal_q:
            h = self.conformal_q[lvl] * s
        else:
            h = z_two_sided(lvl) * s * self.sigma_scale
        return mu - h, mu + h, self.calibrated

    def to_dict(self) -> dict:
        return {"sigma_scale": self.sigma_scale, "conformal_q": {str(k): v for k, v in self.conformal_q.items()}, "n": self.n}

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        return cls(sigma_scale=float(d["sigma_scale"]), conformal_q={float(k): float(v) for k, v in d["conformal_q"].items()},
                   n=int(d["n"]))
