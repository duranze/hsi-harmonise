"""Sentinel-2 L2A reader for the clipped Zarr written by ``scripts/fetch_s2.py``."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from ..model import add_provenance, make_cube
from ..srf import S2_BANDS

#: Approximate S2A FWHM (nm) per band, for display and Gaussian approximations only.
#: The harmonisation itself uses ESA's tabulated response curves (``srf.s2_matrix``).
S2_FWHM = {"B01": 21, "B02": 66, "B03": 36, "B04": 31, "B05": 15, "B06": 15, "B07": 20,
           "B08": 106, "B8A": 21, "B09": 20, "B11": 91, "B12": 175}

#: Scene classification (SCL) classes treated as clear: vegetation, bare soil, water.
SCL_CLEAR = (4, 5, 6)


def read_s2_zarr(path: str | Path, *, bands: list[str] | None = None,
                 dates: list[str] | None = None) -> xr.Dataset:
    """Load the clipped S2 series as a (time, band, y, x) cube with an SCL quality mask."""
    src = xr.open_zarr(path, consolidated=True)
    if dates:
        src = src.sel(time=[np.datetime64(d) for d in dates], method="nearest")
    bands = bands or [b for b in S2_BANDS if b in src]
    scale = float(src.attrs.get("reflectance_scale", 1e-4))
    stack = np.stack([src[b].values for b in bands], axis=1).astype("float32")  # (t, b, y, x)
    stack[stack <= 0] = np.nan
    stack *= scale
    scl = src["SCL"].values
    quality = (~np.isin(scl, SCL_CLEAR)).astype("uint8")
    # odc-stac writes the CRS as an attribute of the x/y coordinates (e.g. "epsg:32632")
    crs = src.x.attrs.get("crs") or src.attrs.get("crs")
    if crs is None and "spatial_ref" in src.coords:
        crs = src["spatial_ref"].attrs.get("crs_wkt")
    ds = make_cube(stack, wavelength=[S2_BANDS[b] for b in bands], fwhm=[S2_FWHM[b] for b in bands],
                   names=bands, status="observed", x=src.x.values, y=src.y.values,
                   time=src.time.values, sensor="Sentinel-2", crs=crs, quality=quality,
                   attrs={"source": src.attrs.get("source", "")})
    ds["scl"] = (("time", "y", "x"), scl.astype("uint8"))
    return add_provenance(ds, "read_s2_zarr", source=str(path), n_dates=int(src.sizes["time"]))
