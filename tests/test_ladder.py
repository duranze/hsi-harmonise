import numpy as np
import pytest

from hsi_harmonise import ladder as L
from hsi_harmonise.model import make_cube


def test_ladder_is_cumulative_and_leave_one_out_covers_every_fix():
    on = [sum(c.flags().values()) for c in L.LADDER]
    assert on == sorted(on) and on[0] == 0 and on[-1] == len(L.FIXES)
    for a, b in zip(L.LADDER, L.LADDER[1:]):
        assert all(b.flags()[f] for f, v in a.flags().items() if v)  # nothing is switched back off
    loo = L.leave_one_out()
    assert [c.name for c in loo] == [f"all-but-{f}" for f in L.FIXES]
    for c, f in zip(loo, L.FIXES):
        assert c.flags() == {g: g != f for g in L.FIXES}


def test_centre_matrix_interpolates_linearly_and_skips_invalid_bands():
    wl = np.array([400.0, 410.0, 420.0, 430.0])
    valid = np.array([True, False, True, True])
    m = L.centre_matrix(wl, valid, [405.0, 425.0])
    spectrum = 2.0 * wl + 1.0  # linear in wavelength → exact at any centre
    np.testing.assert_allclose(m @ spectrum, [811.0, 851.0])
    assert m[0, 1] == 0.0  # the invalid band carries no weight
    np.testing.assert_allclose(m.sum(axis=1), 1.0)


def test_match_bands_by_centre_on_a_cube():
    wl = np.arange(400.0, 500.0, 10.0)
    refl = np.broadcast_to((wl / 1000.0)[:, None, None], (wl.size, 3, 4)).copy()
    refl[2] = np.nan  # a band the provider blanked
    cube = make_cube(refl, wavelength=wl, fwhm=np.full(wl.size, 10.0), sensor="hsi")
    out = L.match_bands_by_centre(cube, ["a", "b"], [423.0, 477.0], [20.0, 20.0])
    np.testing.assert_allclose(out.reflectance.values[:, 0, 0], [0.423, 0.477], rtol=1e-6)
    assert list(out.band.values) == ["a", "b"]


def _pair(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.05, 0.5, size=(3, n))
    slope = np.array([1.0, 0.9, 1.1])[:, None]
    offset = np.array([0.02, 0.0, -0.01])[:, None]
    y = slope * x + offset + rng.normal(0, 0.002, size=x.shape)
    fold = rng.integers(0, 5, size=n)
    return x, y, fold, slope[:, 0], offset[:, 0]


def test_evaluate_reports_bias_and_rmse_per_band():
    x, y, fold, _, offset = _pair()
    r = L.evaluate(x, y, fold, radiometric=False)
    assert r["n"] == x.shape[1] and r["n_folds"] == 5
    assert r["bias"][0] == pytest.approx(offset[0], abs=5e-4)  # band 0: pure offset
    assert r["rmse"][0] == pytest.approx(np.hypot(offset[0], 0.002), abs=5e-4)
    assert r["rmse_mean"] == pytest.approx(float(np.mean(r["rmse"])))


def test_radiometric_rung_removes_a_linear_difference_using_other_folds_only():
    x, y, fold, slope, offset = _pair()
    r = L.evaluate(x, y, fold, radiometric=True)
    np.testing.assert_allclose(r["slope"], slope, atol=5e-3)
    np.testing.assert_allclose(r["offset"], offset, atol=2e-3)
    np.testing.assert_allclose(r["rmse"], 0.002, atol=3e-4)  # only the noise is left
    assert abs(r["bias"]).max() < 5e-4
    assert r["rmse_mean"] < L.evaluate(x, y, fold, radiometric=False)["rmse_mean"]


def test_radiometric_rung_does_not_fit_on_the_pixels_it_scores():
    # two folds with opposite offsets: fitting on the other fold must make things worse,
    # which is only possible if the scored fold is excluded from the fit
    rng = np.random.default_rng(1)
    x = rng.uniform(0.1, 0.4, size=(1, 2000))
    fold = np.repeat([0, 1], 1000)
    y = x + np.where(fold == 0, 0.03, -0.03)
    plain = L.evaluate(x, y, fold, radiometric=False)["rmse_mean"]
    fitted = L.evaluate(x, y, fold, radiometric=True)["rmse_mean"]
    assert plain == pytest.approx(0.03, abs=1e-6)
    assert fitted == pytest.approx(0.06, abs=1e-3)


def test_radiometric_rung_needs_two_folds():
    x, y, _, _, _ = _pair(n=100)
    with pytest.raises(ValueError):
        L.evaluate(x, y, np.zeros(100, int), radiometric=True)


def test_spectral_angle():
    x = np.array([[1.0, 1.0], [0.0, 1.0]])
    y = np.array([[2.0, 1.0], [0.0, 0.0]])
    np.testing.assert_allclose(L.spectral_angle_deg(x, y), [0.0, 45.0], atol=1e-6)


def test_local_shifts_recover_a_known_translation():
    pytest.importorskip("skimage")
    from scipy.ndimage import gaussian_filter, shift as nd_shift

    rng = np.random.default_rng(0)
    ref = gaussian_filter(rng.normal(size=(256, 256)), 3)
    moving = nd_shift(ref, (-0.6, 0.4), order=3, mode="reflect")
    tiles = L.local_shifts(ref, moving, np.ones_like(ref, bool), window=128)
    assert tiles.shape == (4, 4)
    s = L.shift_summary(tiles)
    assert s["dy_median"] == pytest.approx(0.6, abs=0.1)
    assert s["dx_median"] == pytest.approx(-0.4, abs=0.1)
    assert L.shift_summary(np.empty((0, 4))) == {"n_tiles": 0}


def test_tapered_shift_estimate_is_unbiased_on_a_non_periodic_crop():
    pytest.importorskip("skimage")
    from scipy.ndimage import fourier_shift, gaussian_filter

    from hsi_harmonise import harmonise as H

    rng = np.random.default_rng(0)
    big = gaussian_filter(rng.normal(size=(600, 600)), 5)  # smooth: 5 px correlation length
    moved = np.fft.ifft2(fourier_shift(np.fft.fft2(big), (-0.6, 0.4))).real
    crop = (slice(100, 400), slice(100, 400))
    plain = H.estimate_shift(big[crop], moved[crop])
    tapered = H.estimate_shift(big[crop], moved[crop], taper=True)
    assert tapered == pytest.approx((0.6, -0.4), abs=0.05)
    assert abs(plain[0]) < 0.5  # the untapered estimate reads low; this is why taper exists


def test_refine_shift_accumulates_until_the_remainder_is_small():
    true = np.array([-1.2, 0.5])

    def remaining(dy, dx):  # an estimator that only recovers 70 % of what is left
        return tuple(0.7 * (true - np.array([dy, dx])))

    dy, dx, steps = L.refine_shift(remaining, tol=0.02)
    assert (dy, dx) == pytest.approx(tuple(true), abs=0.02)
    assert 2 < len(steps) <= 6
