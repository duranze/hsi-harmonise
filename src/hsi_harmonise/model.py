"""The package data model: one ``xarray.Dataset`` layout shared by every module.

``reflectance`` is float32 surface reflectance (0–1) with dims ``(band, y, x)`` or
``(time, band, y, x)`` and NaN for missing data. Each band carries its centre
wavelength, FWHM and a status saying whether the value was observed, spectrally
resampled from observations, inferred by a model, or masked. ``attrs["provenance"]``
is a JSON list of processing steps, so any cube can explain where it came from.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Sequence

import numpy as np
import rioxarray  # noqa: F401  (registers the .rio accessor)
import xarray as xr

BAND_STATUS = ("observed", "resampled", "inferred", "masked")


def make_cube(reflectance: np.ndarray, *, wavelength: Sequence[float], fwhm: Sequence[float],
              names: Sequence[str] | None = None, status: str | Sequence[str] = "observed",
              x: np.ndarray | None = None, y: np.ndarray | None = None,
              time: Sequence | None = None, sensor: str = "", crs: Any = None,
              uncertainty: np.ndarray | None = None, quality: np.ndarray | None = None,
              attrs: dict | None = None) -> xr.Dataset:
    """Build a cube in the package data model."""
    refl = np.asarray(reflectance, dtype="float32")
    dims = ("time", "band", "y", "x") if refl.ndim == 4 else ("band", "y", "x")
    nb = refl.shape[dims.index("band")]
    ny, nx = refl.shape[-2:]
    names = list(names) if names is not None else [f"{sensor or 'band'}_{i:03d}" for i in range(nb)]
    status = [status] * nb if isinstance(status, str) else list(status)
    if not (len(wavelength) == len(fwhm) == len(names) == len(status) == nb):
        raise ValueError("band metadata length does not match the band axis")
    bad = set(status) - set(BAND_STATUS)
    if bad:
        raise ValueError(f"unknown band_status values: {sorted(bad)}")
    coords: dict[str, Any] = {
        "band": names,
        "wavelength": ("band", np.asarray(wavelength, "float64")),
        "fwhm": ("band", np.asarray(fwhm, "float64")),
        "band_status": ("band", np.asarray(status, dtype=object).astype(str)),
        "x": x if x is not None else np.arange(nx, dtype="float64"),
        "y": y if y is not None else np.arange(ny, dtype="float64"),
    }
    if refl.ndim == 4:
        coords["time"] = np.asarray(time, dtype="datetime64[ns]")
    ds = xr.Dataset({"reflectance": (dims, refl)}, coords=coords)
    if uncertainty is not None:
        ds["uncertainty"] = (dims, np.asarray(uncertainty, "float32"))
    if quality is not None:
        qdims = ("time", "y", "x") if np.ndim(quality) == 3 else ("y", "x")
        ds["quality"] = (qdims, np.asarray(quality, "uint8"))
    ds.attrs.update({"sensor": sensor, "provenance": "[]", **(attrs or {})})
    if crs is not None:
        ds = ds.rio.write_crs(crs)
    return ds


def add_provenance(ds: xr.Dataset, step: str, **params: Any) -> xr.Dataset:
    """Return ``ds`` with one processing step appended to ``attrs['provenance']``."""
    hist = json.loads(ds.attrs.get("provenance", "[]"))
    hist.append({"step": step, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 **{k: _jsonable(v) for k, v in params.items()}})
    out = ds.copy()
    out.attrs["provenance"] = json.dumps(hist)
    return out


def _jsonable(v: Any) -> Any:
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v
