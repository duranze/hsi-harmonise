import numpy as np
import pytest

from hsi_harmonise import harmonise as H
from hsi_harmonise.model import make_cube


def _ramp(res, n, x0=315000.0, y0=5942000.0):
    x = x0 + res * (np.arange(n) + 0.5)
    y = y0 - res * (np.arange(n) + 0.5)
    xx, yy = np.meshgrid(x, y)
    refl = ((xx - x0) / 1e4 + (y0 - yy) / 2e4)[None].astype("float32")
    return make_cube(refl, wavelength=[865.0], fwhm=[10.0], sensor="t", crs="EPSG:32632", x=x, y=y,
                     quality=np.zeros((n, n), "uint8"))


def test_to_grid_average_preserves_linear_field():
    fine, coarse = _ramp(20.0, 60), _ramp(30.0, 40)
    out = H.to_grid(fine, coarse, "average")
    a, b = out.reflectance.values[0, 2:-2, 2:-2], coarse.reflectance.values[0, 2:-2, 2:-2]
    np.testing.assert_allclose(a, b, atol=2e-3)


def test_shift_cube_moves_georeference():
    c = _ramp(30.0, 10)
    s = H.shift_cube(c, dy_px=1.0, dx_px=-0.5)
    assert float(s.x[0] - c.x[0]) == pytest.approx(-15.0)
    assert float(s.y[0] - c.y[0]) == pytest.approx(-30.0)


def test_noise_sigma_recovers_white_noise():
    rng = np.random.default_rng(0)
    refl = (0.3 + rng.normal(0, 0.01, (2, 200, 200))).astype("float32")
    c = make_cube(refl, wavelength=[500.0, 600.0], fwhm=[10.0, 10.0])
    np.testing.assert_allclose(H.noise_sigma(c), 0.01, rtol=0.05)
