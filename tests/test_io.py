import numpy as np
import pytest

from hsi_harmonise.io.envi import map_info_transform, parse_envi_header
from hsi_harmonise.io.enmap import read_enmap_l2a

HDR = """ENVI
samples = 5
lines   = 4
bands   = 3
header offset = 0
file type = ENVI Standard
data type = 2
interleave = bsq
byte order = 0
map info = {UTM, 1, 1, 315705, 5942535, 30, 30, 32, North,WGS-84}
data ignore value = -32768
wavelength units = nm
wavelength = {418.127,423.764,
 429.188}
fwhm = {6.99561,6.6675,6.42408}
data gain values = {0.0001,0.0001,0.0001}
data offset values = {0,0,0}
"""


@pytest.fixture
def fake_enmap(tmp_path):
    d = tmp_path / "ENMAP01-____L2A-DT0000000001_X"
    d.mkdir()
    stem = d / "ENMAP01-____L2A-DT0000000001_X-SPECTRAL_IMAGE"
    (stem.with_suffix(".HDR")).write_text(HDR)
    dn = (np.arange(60, dtype="int16").reshape(3, 4, 5) * 100)
    dn[1, 2, 3] = -32768
    dn.astype("<i2").tofile(stem.with_suffix(".BSQ"))
    return tmp_path, dn


def test_parse_header_lists_span_lines():
    import tempfile, pathlib
    p = pathlib.Path(tempfile.mkdtemp()) / "a.hdr"
    p.write_text(HDR)
    h = parse_envi_header(p)
    assert h["bands"] == "3"
    assert [float(v) for v in h["wavelength"]] == [418.127, 423.764, 429.188]


def test_map_info_gives_pixel_centres_and_epsg():
    import tempfile, pathlib
    p = pathlib.Path(tempfile.mkdtemp()) / "a.hdr"
    p.write_text(HDR)
    x, y, epsg = map_info_transform(parse_envi_header(p))
    assert epsg == 32632
    assert x[0] == 315705 + 15 and y[0] == 5942535 - 15
    assert np.all(np.diff(x) == 30) and np.all(np.diff(y) == -30)


def test_read_enmap_applies_gain_and_nodata(fake_enmap):
    root, dn = fake_enmap
    ds = read_enmap_l2a(root)
    r = ds.reflectance.values
    assert r.shape == (3, 4, 5)
    assert np.isnan(r[1, 2, 3])
    assert r[2, 1, 1] == pytest.approx(dn[2, 1, 1] * 1e-4, rel=1e-6)
    np.testing.assert_allclose(ds.wavelength.values, [418.127, 423.764, 429.188])
    assert list(ds.band_status.values) == ["observed"] * 3
    assert ds.rio.crs.to_epsg() == 32632


def test_read_enmap_window(fake_enmap):
    root, dn = fake_enmap
    ds = read_enmap_l2a(root, window=(slice(1, 3), slice(0, 2)))
    assert ds.reflectance.shape == (3, 2, 2)
    assert ds.reflectance.values[0, 0, 1] == pytest.approx(dn[0, 1, 1] * 1e-4, rel=1e-6)
