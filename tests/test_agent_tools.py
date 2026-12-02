import json

import numpy as np
import pandas as pd

from hsi_harmonise import srf
from hsi_harmonise.agent import CubeTools
from hsi_harmonise.model import make_cube


def _chime():
    g = srf.chime_grid()
    wl = g.wavelength
    veg = np.where(wl < 700, 0.05, 0.45) * np.where((wl > 1340) & (wl < 1460), 0.3, 1.0)
    refl = np.broadcast_to(veg[:, None, None], (wl.size, 4, 4)).astype("float32").copy()
    x = 335000 + 20.0 * np.arange(4)
    y = 5925000 - 20.0 * np.arange(4)
    ds = make_cube(refl, wavelength=wl, fwhm=g.fwhm, names=g.names, status="resampled", sensor="EnMAP",
                   crs="EPSG:32632", x=x, y=y, uncertainty=np.full_like(refl, 0.01))
    return ds


def test_tools_return_compact_json():
    t = CubeTools(chime=_chime(), comparison=pd.DataFrame(
        [{"stage": "after_shift", "band": "B04", "wavelength_nm": 664.6, "n": 10, "bias": 0.01, "rmse": 0.02,
          "r2": 0.9, "slope": 1.0, "offset": 0.0}]))
    from pyproj import Transformer

    lon, lat = Transformer.from_crs(32632, 4326, always_xy=True).transform(335030, 5924970)
    spec = json.loads(t.get_spectrum(lon, lat))["spectrum"]
    assert spec[0]["nm"] == 400 and spec[1]["nm"] == 420
    assert spec[0]["sigma"] == 0.01
    vi = json.loads(t.vegetation_indices(lon, lat))
    assert vi["ndvi"] > 0.7
    assert json.loads(t.sensor_agreement())[0]["band"] == "B04"
    assert json.loads(t.describe_data())["chime_cube"]["bands"] == 211
    assert [c["tool"] for c in t.calls] == ["get_spectrum", "vegetation_indices", "sensor_agreement", "describe_data"]
