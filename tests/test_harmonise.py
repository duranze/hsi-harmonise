import numpy as np
import pytest

from hsi_harmonise import harmonise as H
from hsi_harmonise import srf
from hsi_harmonise.model import make_cube


def _cube(spectra, wl, fwhm=7.0):
    """spectra: (bands, y, x)."""
    return make_cube(spectra, wavelength=wl, fwhm=np.full(len(wl), fwhm), sensor="EnMAP", crs="EPSG:32632",
                     x=np.arange(spectra.shape[2]) * 30.0, y=-np.arange(spectra.shape[1]) * 30.0)


def test_resample_reproduces_smooth_spectrum():
    wl = np.arange(420.0, 2440.0, 6.5)
    smooth = 0.3 + 0.1 * np.sin(wl / 300.0)
    cube = _cube(np.broadcast_to(smooth[:, None, None], (wl.size, 2, 2)).copy(), wl)
    out = H.resample(cube, srf.chime_grid())
    ok = out.band_status.values == "resampled"
    truth = 0.3 + 0.1 * np.sin(out.wavelength.values[ok] / 300.0)
    np.testing.assert_allclose(out.reflectance.values[ok, 0, 0], truth, atol=1e-3)
    # targets outside 420–2440 nm cannot be formed and are masked, not extrapolated
    assert out.band_status.sel(band="chime_0400").item() == "masked"
    assert np.isnan(out.reflectance.sel(band="chime_0400").values).all()


def test_resample_ignores_nan_source_bands():
    wl = np.arange(500.0, 700.0, 5.0)
    m = srf.gaussian_matrix(wl, 5.0, np.array([550.0]), np.array([10.0]))

    def run(dead):
        spec = np.full((wl.size, 1, 1), 0.2)
        spec[dead] = np.nan
        return H.apply_matrix(_cube(spec, wl), m, names=["t"], wavelength=[550.0], fwhm=[10.0],
                              status="resampled").reflectance.values[0, 0, 0]

    # a dead band in the tail of the response: weights renormalise over valid bands
    assert run(12) == pytest.approx(0.2)
    # the dead band carries > 20 % of the response: not enough support, value is withheld
    assert np.isnan(run(10))


def test_absorption_windows_are_masked():
    g = srf.chime_grid()
    wl = np.arange(400.0, 2510.0, 5.0)
    out = H.resample(_cube(np.full((wl.size, 1, 1), 0.2), wl), g)
    status = dict(zip(out.wavelength.values, out.band_status.values))
    assert status[1400.0] == "masked" and status[1850.0] == "masked"
    assert status[1600.0] == "resampled" and status[2200.0] == "resampled"


def test_band_adjustment_recovers_linear_relation():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 0.5, 5000)
    y = 1.05 * x + 0.01 + rng.normal(0, 0.002, x.size)
    fit = H.fit_band(x, y)
    assert fit["slope"] == pytest.approx(1.05, abs=0.01)
    assert fit["offset"] == pytest.approx(0.01, abs=0.001)
    assert fit["r2"] > 0.99
    assert fit["bias"] == pytest.approx(np.mean(y - x), abs=1e-9)


def test_estimate_shift_recovers_known_offset():
    rng = np.random.default_rng(1)
    from scipy.ndimage import gaussian_filter, shift

    ref = gaussian_filter(rng.normal(size=(128, 128)), 2)
    moved = shift(ref, (1.5, -2.25), order=3, mode="wrap")
    dy, dx = H.estimate_shift(ref, moved)
    assert dy == pytest.approx(-1.5, abs=0.15) and dx == pytest.approx(2.25, abs=0.15)


def test_band_without_valid_support_is_masked():
    wl = np.arange(1200.0, 1500.0, 12.0)
    spec = np.full((wl.size, 2, 2), 0.2)
    spec[(wl > 1300) & (wl < 1400)] = np.nan  # provider-blanked region, like EnMAP L2A
    out = H.resample(_cube(spec, wl), srf.chime_grid(1250.0, 1320.0))
    st = dict(zip(out.wavelength.values, out.band_status.values))
    assert st[1250.0] == "resampled"
    assert st[1320.0] == "masked"  # its whole response falls on blank bands
