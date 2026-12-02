import numpy as np
import pytest

from hsi_harmonise import temporal as T


def _season(doy):
    return 0.45 + 0.3 * np.sin(2 * np.pi * (doy - 100) / 365.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_whittaker_reduces_noise_on_irregular_series(seed):
    rng = np.random.default_rng(seed)
    doy = np.sort(rng.choice(np.arange(1, 366), 40, replace=False)).astype(float)
    y = _season(doy) + rng.normal(0, 0.05, doy.size)
    grid, z = T.whittaker(doy, y, lam=1e4)
    truth = _season(grid)
    assert np.sqrt(np.mean((z - truth) ** 2)) < 0.7 * np.sqrt(np.mean((y - _season(doy)) ** 2))
    assert grid[0] == doy.min() and grid[-1] == doy.max()


def test_whittaker_handles_nan_as_missing():
    doy = np.arange(1.0, 101.0, 5.0)
    y = 0.2 + 0.001 * doy
    y[3] = np.nan
    _, z = T.whittaker(doy, y, lam=10.0)
    assert np.isfinite(z).all()


def test_harmonic_fit_recovers_amplitude_and_phase():
    doy = np.arange(1.0, 366.0, 7.0)
    y = _season(doy)
    fit = T.harmonic_fit(doy, y, order=1, period=365.0)
    assert fit["amplitude"][0] == pytest.approx(0.3, abs=1e-3)
    assert fit["mean"] == pytest.approx(0.45, abs=1e-3)
    pred = T.harmonic_predict(fit, doy)
    np.testing.assert_allclose(pred, y, atol=1e-6)


def test_ndvi():
    assert T.ndvi(np.array([0.4]), np.array([0.1]))[0] == pytest.approx(0.6)


def test_breakpoints_finds_abrupt_drop():
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 3 * 365, 120))
    y = _season(t) + rng.normal(0, 0.02, t.size)
    y[t > 500] -= 0.25  # e.g. harvest / land-cover change
    res = T.breakpoints(t, y, order=1, h=0.15, max_breaks=2)
    assert len(res["break_times"]) == 1
    assert abs(res["break_times"][0] - 500) < 25


def test_breakpoints_none_for_stable_series():
    rng = np.random.default_rng(4)
    t = np.sort(rng.uniform(0, 3 * 365, 120))
    y = _season(t) + rng.normal(0, 0.02, t.size)
    assert T.breakpoints(t, y, order=1)["breaks"] == []
