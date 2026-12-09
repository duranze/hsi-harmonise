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
    # bands that could not be formed anywhere (e.g. next to source bands the provider blanked)
    axes = tuple(i for i, d in enumerate(out.reflectance.dims) if d != "band")
    empty = ~np.isfinite(out.reflectance.values).any(axis=axes)
    status = np.where(empty, "masked", status)
    out = out.assign_coords(band_status=("band", status))
    masked = status == "masked"
    out["reflectance"].values[_band_index(out, masked)] = np.nan
    return add_provenance(out, "mask_bands", n_masked=int(masked.sum()), n_empty=int(empty.sum()),
                          windows=list(map(list, windows)))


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


def estimate_shift(ref: np.ndarray, moving: np.ndarray, upsample: int = 20, *,
                   taper: bool = False) -> tuple[float, float]:
    """Sub-pixel (dy, dx) that moves ``moving`` onto ``ref`` (phase correlation).

    NaNs are replaced by the image mean before correlation.

    ``taper=True`` removes the mean and applies a Hann window first. Without it the FFT
    treats the crop as periodic, and the wrap-around edges pull the estimate towards zero
    on smooth scenes: a true 0.6 px shift reads as 0.5 px at a correlation length of 3 px
    and as 0.4 px at 5 px. The default stays ``False`` so earlier results reproduce.
    """
    from skimage.registration import phase_cross_correlation

    def prep(a):
        a = np.asarray(a, float)
        a = np.where(np.isfinite(a), a, np.nanmean(a))
        if taper:
            a = (a - a.mean()) * np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
        return a

    (dy, dx), _, _ = phase_cross_correlation(prep(ref), prep(moving), upsample_factor=upsample,
                                             normalization=None)
    return float(dy), float(dx)


def _band_index(ds: xr.Dataset, band_mask: np.ndarray):
    idx = [slice(None)] * ds.reflectance.ndim
    idx[ds.reflectance.dims.index("band")] = band_mask
    return tuple(idx)


def to_grid(ds: xr.Dataset, like: xr.Dataset, resampling: str = "bilinear") -> xr.Dataset:
    """Reproject every variable of ``ds`` onto the grid of ``like`` (rioxarray).

    Use ``average`` to go from a finer to a coarser grid (e.g. S2 20 m → EnMAP 30 m
    for validation) and ``bilinear`` from coarser to finer (EnMAP → S2 grid for the
    CHIME-like product, following CHIME MR-070: L1C resampled to the S2 grid).
    """
    from rasterio.enums import Resampling

    rs = getattr(Resampling, resampling)
    target = like.reflectance if "reflectance" in like else like
    out = xr.Dataset(attrs=dict(ds.attrs))
    for name, da in ds.data_vars.items():
        if not {"x", "y"} <= set(da.dims):
            out[name] = da
            continue
        src = da.rio.write_crs(ds.rio.crs)
        if name == "reflectance":
            src = src.rio.write_nodata(np.nan, encoded=False)
            out[name] = src.rio.reproject_match(target, resampling=rs).astype("float32")
        else:  # masks: nearest neighbour; outside → 1 (not clear), or 0 (no data) for SCL
            src = src.rio.write_nodata(0 if name == "scl" else 1)
            out[name] = src.rio.reproject_match(target, resampling=Resampling.nearest)
    out = out.assign_coords({c: ds[c] for c in ("wavelength", "fwhm", "band_status") if c in ds.coords})
    return add_provenance(out.rio.write_crs(ds.rio.crs), "to_grid", resampling=resampling,
                          shape=[int(like.sizes["y"]), int(like.sizes["x"])])


def shift_cube(ds: xr.Dataset, dy_px: float, dx_px: float) -> xr.Dataset:
    """Apply a sub-pixel translation by moving the georeference (no resampling).

    ``(dy_px, dx_px)`` is the shift in pixels that registers this cube onto a
    reference (as returned by :func:`estimate_shift` with the reference first).
    Row offsets move along -y because image rows increase southwards.
    """
    res_x = float(ds.x[1] - ds.x[0])
    res_y = float(ds.y[1] - ds.y[0])  # negative for north-up
    out = ds.assign_coords(x=ds.x + dx_px * res_x, y=ds.y + dy_px * res_y)
    return add_provenance(out, "shift_cube", dy_px=dy_px, dx_px=dx_px)


def noise_sigma(ds: xr.Dataset) -> np.ndarray:
    """Per-band random-noise estimate (reflectance units) from adjacent-pixel differences.

    sigma ~= 1.4826 * MAD(x[i, j+1] - x[i, j]) / sqrt(2). Scene texture inflates it, so it
    is an upper bound on sensor noise; it is reported as such.
    """
    r = ds.reflectance.values
    d = np.diff(r, axis=-1).reshape(r.shape[0], -1)
    med = np.nanmedian(d, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(d - med), axis=1)
    return (1.4826 * mad / np.sqrt(2)).astype("float32")
