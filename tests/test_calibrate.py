import numpy as np
import pytest
from terranova.calibrate import Calibration, fit_conformal, fit_sigma_scaling, z_two_sided


def test_sigma_scaling_recovers_true_scale():
    rng = np.random.default_rng(0)
    sigma = np.full(20000, 0.5); resid = rng.normal(0, 1.0, 20000)   # raw sigma 2x too small
    assert abs(fit_sigma_scaling(resid, sigma) - 2.0) < 0.05


def test_conformal_coverage():
    rng = np.random.default_rng(1)
    sigma = rng.uniform(0.5, 2.0, 5000); resid = rng.normal(0, 1, 5000) * sigma * 3.0
    q = fit_conformal(resid[:2500], sigma[:2500], 0.9)
    cov = np.mean(np.abs(resid[2500:]) <= q * sigma[2500:])
    assert 0.87 <= cov <= 0.93


def test_calibration_interval_and_roundtrip():
    cal = Calibration(sigma_scale=2.0, conformal_q={0.9: 3.3}, n=100)
    lo, hi, ok = cal.interval(np.zeros(2), np.ones(2), level=0.9)
    assert ok and np.allclose(hi, 3.3) and np.allclose(lo, -3.3)
    lo, hi, ok = cal.interval(np.zeros(2), np.ones(2), level=0.8)     # level not fitted -> sigma-scaled gaussian
    assert ok and np.allclose(hi, 2.0 * z_two_sided(0.8))
    assert Calibration.from_dict(cal.to_dict()) == cal
    raw = Calibration.raw()
    lo, hi, ok = raw.interval(np.zeros(1), np.ones(1), level=0.9)
    assert not ok and np.allclose(hi, z_two_sided(0.9))
