"""Spectral and geometric harmonisation.

Spectral steps are linear maps over the band axis (see :mod:`hsi_harmonise.srf`).
Missing source values (NaN) are handled by renormalising each target band's weights
over the valid source bands, and a target band is only formed if at least
``min_weight`` of its response falls on valid source bands.

Geometric alignment is a global sub-pixel shift from phase correlation on a NIR band.
That is the first-order correction; AROSICS (local, tie-point based) is the
production-grade option for scenes with non-rigid misregistration.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import xarray as xr

from . import srf as srf_mod
from .model import add_provenance

#: Strong atmospheric water-vapour absorption windows (nm), masked in harmonised output.
ABSORPTION_WINDOWS: tuple[tuple[float, float], ...] = ((1340.0, 1460.0), (1790.0, 1960.0))


def apply_matrix(ds: xr.Dataset, m: np.ndarray, *, names: Sequence[str], wavelength: Sequence[float],
                 fwhm: Sequence[float], status: str | Sequence[str], min_weight: float = 0.8,
                 step: str = "apply_matrix") -> xr.Dataset:
    """Apply a band-to-band linear map ``m`` (n_target, n_source) to every pixel."""
    refl = ds.reflectance
    band_axis = refl.dims.index("band")
    x = np.moveaxis(refl.values, band_axis, -1)  # (..., n_src)
    valid = np.isfinite(x)
    num = np.nan_to_num(x) @ m.T
    wsum = valid.astype("float32") @ m.T
    out = np.where(wsum >= min_weight, num / np.where(wsum > 0, wsum, 1), np.nan).astype("float32")
    out = np.moveaxis(out, -1, band_axis)
    status = [status] * len(names) if isinstance(status, str) else list(status)
    res = xr.Dataset(
        {"reflectance": (refl.dims, out)},
        coords={
            **{k: v for k, v in ds.coords.items() if "band" not in ds[k].dims},
            "band": list(names),
            "wavelength": ("band", np.asarray(wavelength, float)),
            "fwhm": ("band", np.asarray(fwhm, float)),
            "band_status": ("band", np.asarray(status, dtype=str)),
        },
        attrs=dict(ds.attrs),
    )
    for v in ("quality",):
        if v in ds:
            res[v] = ds[v]
    return add_provenance(res, step, n_source=int(m.shape[1]), n_target=int(m.shape[0]))


def resample(ds: xr.Dataset, target: srf_mod.BandSet,
             windows: Sequence[tuple[float, float]] = ABSORPTION_WINDOWS) -> xr.Dataset:
    """Resample a hyperspectral cube to Gaussian target bands (e.g. :func:`srf.chime_grid`).

    Targets outside the source range or inside an absorption window get status ``masked``
    and NaN values.
    """
    wl, fw = ds.wavelength.values, ds.fwhm.values
    m = srf_mod.gaussian_matrix(wl, fw, target.wavelength, target.fwhm)
    inside = srf_mod.coverage(wl, target.wavelength, target.fwhm)
    absorbed = in_windows(target.wavelength, windows)
    status = np.where(inside & ~absorbed, "resampled", "masked")
    out = apply_matrix(ds, m, names=target.names, wavelength=target.wavelength, fwhm=target.fwhm,
                       status=status, step="resample")
    masked = status == "masked"
    out["reflectance"].values[_band_index(out, masked)] = np.nan
    return add_provenance(out, "mask_bands", n_masked=int(masked.sum()), windows=list(map(list, windows)))


def simulate_s2(ds: xr.Dataset, srf_xlsx: str, platform: str = "S2A",
                bands: Sequence[str] | None = None) -> xr.Dataset:
    """Simulate Sentinel-2 bands from a hyperspectral cube with ESA's tabulated SRFs."""
    names, m = srf_mod.s2_matrix(ds.wavelength.values, srf_xlsx, platform, list(bands) if bands else None)
    from .io.s2 import S2_FWHM

    return apply_matrix(ds, m, names=names, wavelength=[srf_mod.S2_BANDS[b] for b in names],
                        fwhm=[S2_FWHM[b] for b in names], status="resampled", step=f"simulate_{platform}")


def in_windows(wl: np.ndarray, windows: Sequence[tuple[float, float]]) -> np.ndarray:
    wl = np.asarray(wl)
    return np.any([(wl >= lo) & (wl <= hi) for lo, hi in windows], axis=0) if windows else np.zeros(wl.shape, bool)


def fit_band(x: np.ndarray, y: np.ndarray) -> dict:
    """Ordinary least squares ``y = slope * x + offset`` plus agreement statistics.

    ``x`` is the simulated value (from the hyperspectral sensor), ``y`` the observed one
    (reference sensor). ``bias``/``rmse`` describe the raw disagreement before adjustment;
    ``rmse_adj`` the residual after applying the fitted adjustment.
    """
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    slope, offset = np.polyfit(x, y, 1)
    resid = y - (slope * x + offset)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {
        "n": int(x.size),
        "slope": float(slope),
        "offset": float(offset),
        "bias": float(np.mean(y - x)),
        "rmse": float(np.sqrt(np.mean((y - x) ** 2))),
        "rmse_adj": float(np.sqrt(np.mean(resid**2))),
        "r2": float(1 - np.sum(resid**2) / ss_tot) if ss_tot > 0 else float("nan"),
        "mean_ref": float(y.mean()),
    }


def estimate_shift(ref: np.ndarray, moving: np.ndarray, upsample: int = 20) -> tuple[float, float]:
    """Sub-pixel (dy, dx) that moves ``moving`` onto ``ref`` (phase correlation).

    NaNs are replaced by the image mean before correlation.
    """
    from skimage.registration import phase_cross_correlation

    def prep(a):
        a = np.asarray(a, float)
        return np.where(np.isfinite(a), a, np.nanmean(a))

    (dy, dx), _, _ = phase_cross_correlation(prep(ref), prep(moving), upsample_factor=upsample,
                                             normalization=None)
    return float(dy), float(dx)


def _band_index(ds: xr.Dataset, band_mask: np.ndarray):
    idx = [slice(None)] * ds.reflectance.ndim
    idx[ds.reflectance.dims.index("band")] = band_mask
    return tuple(idx)
