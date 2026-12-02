import numpy as np
import pytest

from hsi_harmonise import srf


def test_gaussian_srf_integrates_to_one():
    wl = np.arange(400.0, 700.0, 0.5)
    r = srf.gaussian_srf(wl, centre=550.0, fwhm=10.0)
    assert np.trapezoid(r, wl) == pytest.approx(1.0, abs=1e-6)
    assert wl[np.argmax(r)] == pytest.approx(550.0)


def test_srf_matrix_rows_sum_to_one_and_preserve_flat_spectrum():
    src_wl = np.arange(420.0, 2450.0, 6.5)
    src_fwhm = np.full_like(src_wl, 7.0)
    tgt = srf.chime_grid()
    m = srf.gaussian_matrix(src_wl, src_fwhm, tgt.wavelength, tgt.fwhm)
    assert m.shape == (tgt.wavelength.size, src_wl.size)
    covered = srf.coverage(src_wl, tgt.wavelength, tgt.fwhm)
    np.testing.assert_allclose(m[covered].sum(axis=1), 1.0, atol=1e-9)
    flat = np.full(src_wl.size, 0.3)
    np.testing.assert_allclose((m @ flat)[covered], 0.3, atol=1e-9)


def test_chime_grid_matches_requirements():
    g = srf.chime_grid()
    assert g.wavelength[0] == 400.0 and g.wavelength[-1] == 2500.0
    assert np.all(np.diff(g.wavelength) == 10.0)
    assert np.all(g.fwhm == 10.0)
    assert g.names[16] == "chime_0560"


def test_tabulated_matrix_uses_response_curves():
    src_wl = np.arange(500.0, 600.0, 1.0)
    resp_wl = np.arange(500.0, 600.0, 1.0)
    boxcar = ((resp_wl >= 540) & (resp_wl <= 560)).astype(float)
    m = srf.tabulated_matrix(src_wl, resp_wl, boxcar[None, :])
    spectrum = np.where((src_wl >= 540) & (src_wl <= 560), 1.0, 0.0) + 0.1
    assert (m @ spectrum)[0] == pytest.approx(1.1, abs=1e-6)


def test_s2_band_table_nominal_centres():
    t = srf.S2_BANDS
    assert list(t)[:4] == ["B01", "B02", "B03", "B04"]
    assert t["B04"] == pytest.approx(665, abs=5)
    assert t["B8A"] == pytest.approx(865, abs=5)
