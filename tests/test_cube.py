import json

import numpy as np

from hsi_harmonise.cube import read_cube, write_cube
from hsi_harmonise.model import make_cube


def test_cube_roundtrip_keeps_band_metadata(tmp_path):
    refl = np.random.default_rng(0).uniform(0, 0.5, (3, 4, 5)).astype("float32")
    ds = make_cube(refl, wavelength=[500, 510, 1400], fwhm=[10, 10, 10], names=["a", "b", "c"],
                   status=["resampled", "resampled", "masked"], sensor="EnMAP", crs="EPSG:32632",
                   x=315720 + 30.0 * np.arange(5), y=5942520 - 30.0 * np.arange(4),
                   attrs={"acquisition_time": "2022-08-10T11:24:29Z"})
    p = write_cube(ds, tmp_path / "cube.zarr")
    back = read_cube(p)
    np.testing.assert_allclose(back.reflectance.values, refl)
    assert list(back.band.values) == ["a", "b", "c"]
    assert list(back.band_status.values) == ["resampled", "resampled", "masked"]
    item = json.loads((tmp_path / "cube.zarr.stac.json").read_text())
    assert item["properties"]["proj:epsg"] == 32632
    assert item["properties"]["hsih:band_status_counts"] == {"masked": 1, "resampled": 2}
    assert item["assets"]["data"]["eo:bands"][0]["center_wavelength"] == 0.5
    lon0, lat0 = item["bbox"][:2]
    assert 6.0 < lon0 < 7.0 and 53.0 < lat0 < 54.0  # Groningen
    assert json.loads(back.attrs["provenance"])[-1]["step"] == "write_cube"
