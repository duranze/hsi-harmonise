"""Alignment ladder: one cross-sensor residual, measured after each alignment step.

Two sensors look at the same ground almost at the same time. Their reflectances differ
because of geometry (misregistration, different pixel footprints), band definition
(response functions) and radiometry (calibration, atmospheric correction). The ladder
switches the corresponding fixes on one at a time and measures the same residual after
each step, on the same held-out pixels:

==============  =========================================================================
fix             off (as delivered)                     on
==============  =========================================================================
``footprint``   reference sampled at the nearest pixel  reference averaged over the pixel
``shift``       product georeference as is              estimated sub-pixel shift applied
``srf``         linear interpolation at band centres    response-function convolution
``radiometric`` none                                    per-band linear adjustment, fitted
                                                        on training folds only
==============  =========================================================================

``footprint`` and ``shift`` together are the *geometric* rung. :data:`LADDER` is the
cumulative sequence; :func:`leave_one_out` gives the full pipeline minus one fix, which
attributes the residual without depending on the order of the rungs.

The hyperspectral cube is never resampled spatially: its georeference is moved and the
finer-GSD reference is brought onto its grid, so neighbouring spectra are not mixed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import xarray as xr

from . import harmonise as H

FIXES = ("footprint", "shift", "srf", "radiometric")


@dataclass(frozen=True)
class Config:
    """Which fixes are switched on."""

    name: str
    footprint: bool = False
    shift: bool = False
    srf: bool = False
    radiometric: bool = False

    def flags(self) -> dict:
        d = asdict(self)
        d.pop("name")
        return d


LADDER: tuple[Config, ...] = (
    Config("0-as-delivered"),
    Config("1-geometric", footprint=True, shift=True),
    Config("2-spectral", footprint=True, shift=True, srf=True),
    Config("3-radiometric", footprint=True, shift=True, srf=True, radiometric=True),
)


def leave_one_out() -> tuple[Config, ...]:
    """The full pipeline with each fix removed in turn."""
    return tuple(Config(f"all-but-{f}", **{g: g != f for g in FIXES}) for f in FIXES)


def centre_matrix(src_wl: np.ndarray, valid: np.ndarray, tgt_wl: Sequence[float]) -> np.ndarray:
    """Linear interpolation at the target band centres as a (n_target, n_source) matrix.

    Only source bands flagged ``valid`` are used. This is the naive spectral match: it
    ignores the width and shape of the target response.
    """
    src_wl = np.asarray(src_wl, float)
    idx = np.flatnonzero(valid)
    wl = src_wl[idx]
    order = np.argsort(wl)
    idx, wl = idx[order], wl[order]
    m = np.zeros((len(tgt_wl), src_wl.size))
    for i, t in enumerate(tgt_wl):
        j = int(np.clip(np.searchsorted(wl, t), 1, wl.size - 1))
        lo, hi = wl[j - 1], wl[j]
        w = float(np.clip((t - lo) / (hi - lo), 0.0, 1.0))
        m[i, idx[j - 1]] = 1.0 - w
        m[i, idx[j]] = w
    return m


def match_bands_by_centre(hsi: xr.Dataset, names: Sequence[str], wavelength: Sequence[float],
                          fwhm: Sequence[float]) -> xr.Dataset:
    """Target bands by linear interpolation of the hyperspectral spectrum at their centres."""
    r = hsi.reflectance.values
    valid = np.isfinite(r).any(axis=(1, 2))
    m = centre_matrix(hsi.wavelength.values, valid, wavelength)
    return H.apply_matrix(hsi, m, names=names, wavelength=wavelength, fwhm=fwhm, status="resampled",
                          min_weight=0.999, step="match_bands_by_centre")


def reference_on_grid(ref: xr.Dataset, hsi_grid: xr.Dataset, *, footprint: bool) -> xr.Dataset:
    """Bring the finer-GSD reference onto the hyperspectral grid.

    ``footprint=True`` averages the reference pixels that fall inside each coarser pixel;
    ``False`` takes the nearest reference pixel.
    """
    return H.to_grid(ref, hsi_grid, "average" if footprint else "nearest")


def spectral_angle_deg(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Angle (degrees) between spectra; ``x`` and ``y`` are (n_band, n_pixel)."""
    num = np.sum(x * y, axis=0)
    den = np.sqrt(np.sum(x * x, axis=0) * np.sum(y * y, axis=0))
    return np.degrees(np.arccos(np.clip(num / np.where(den > 0, den, np.nan), -1.0, 1.0)))


def fit_linear(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-band least squares ``y = slope * x + offset``; arrays are (n_band, n_pixel)."""
    xm, ym = x.mean(axis=1, keepdims=True), y.mean(axis=1, keepdims=True)
    var = np.sum((x - xm) ** 2, axis=1)
    slope = np.sum((x - xm) * (y - ym), axis=1) / np.where(var > 0, var, np.nan)
    return slope, ym[:, 0] - slope * xm[:, 0]


def evaluate(x: np.ndarray, y: np.ndarray, fold: np.ndarray, *, radiometric: bool) -> dict:
    """Residual of ``x`` (sensor A in the common bands) against ``y`` (sensor B).

    ``x`` and ``y`` are (n_band, n_pixel) without NaN; ``fold`` is a fold id per pixel.
    Every fold is evaluated as held-out data. With ``radiometric=True`` a per-band linear
    adjustment is fitted on the other folds and applied before the residual is taken, so
    the adjustment never sees the pixels it is scored on.

    Returns per-band bias (y − x), RMSE and R² (squared correlation), their band means,
    the mean spectral angle, and the standard deviation of the band-mean RMSE over folds.
    """
    folds = np.unique(fold)
    if radiometric and folds.size < 2:
        raise ValueError("the radiometric adjustment needs at least two folds")
    bias, rmse, r2, sam, rmse_mean, coefs, n = [], [], [], [], [], [], []
    for k in folds:
        te = fold == k
        xt, yt = x[:, te], y[:, te]
        if radiometric:
            slope, offset = fit_linear(x[:, ~te], y[:, ~te])
            xt = slope[:, None] * xt + offset[:, None]
            coefs.append(np.stack([slope, offset]))
        d = yt - xt
        bias.append(d.mean(axis=1))
        rmse.append(np.sqrt(np.mean(d**2, axis=1)))
        xc, yc = xt - xt.mean(axis=1, keepdims=True), yt - yt.mean(axis=1, keepdims=True)
        den = np.sum(xc**2, axis=1) * np.sum(yc**2, axis=1)
        r2.append(np.sum(xc * yc, axis=1) ** 2 / np.where(den > 0, den, np.nan))
        sam.append(float(np.nanmean(spectral_angle_deg(xt, yt))))
        rmse_mean.append(float(rmse[-1].mean()))
        n.append(int(te.sum()))
    w = np.asarray(n, float) / np.sum(n)
    avg = lambda a: np.tensordot(w, np.asarray(a), axes=1)  # noqa: E731  (pixel-weighted fold mean)
    out = {
        "n": int(np.sum(n)),
        "n_folds": int(folds.size),
        "bias": avg(bias),
        "rmse": avg(rmse),
        "r2": avg(r2),
        "rmse_mean": float(avg(rmse_mean)),
        "bias_abs_mean": float(np.mean(np.abs(avg(bias)))),
        "sam_deg": float(avg(sam)),
        "rmse_mean_fold_std": float(np.std(rmse_mean, ddof=1)) if folds.size > 1 else float("nan"),
    }
    if radiometric:
        c = np.mean(coefs, axis=0)
        out["slope"], out["offset"] = c[0], c[1]
    return out


def local_shifts(ref: np.ndarray, moving: np.ndarray, valid: np.ndarray, *, window: int = 128,
                 min_valid: float = 0.9, upsample: int = 20) -> np.ndarray:
    """Sub-pixel (dy, dx) per ``window``×``window`` tile, shape (n_tiles, 4): row, col, dy, dx.

    Tiles with less than ``min_valid`` valid pixels are skipped. The spread of the tile
    shifts shows whether one global translation is enough or the misregistration varies
    across the scene.
    """
    ny, nx = ref.shape
    rows = []
    for r in range(0, ny - window + 1, window):
        for c in range(0, nx - window + 1, window):
            sl = (slice(r, r + window), slice(c, c + window))
            if valid[sl].mean() < min_valid:
                continue
            dy, dx = H.estimate_shift(ref[sl], moving[sl], upsample=upsample, taper=True)
            rows.append((r, c, dy, dx))
    return np.asarray(rows, float).reshape(-1, 4)


def refine_shift(estimate, *, tol: float = 0.02, max_iter: int = 6) -> tuple[float, float, list[dict]]:
    """Iterate a shift estimate until the remaining shift is below ``tol`` pixels.

    ``estimate(dy, dx)`` must return the shift still left after ``(dy, dx)`` has been
    applied. Returns the accumulated shift and the per-iteration steps.
    """
    dy = dx = 0.0
    steps = []
    for _ in range(max_iter):
        ddy, ddx = estimate(dy, dx)
        steps.append({"applied_dy": dy, "applied_dx": dx, "remaining_dy": ddy, "remaining_dx": ddx})
        if np.hypot(ddy, ddx) < tol:
            break
        dy, dx = dy + ddy, dx + ddx
    return dy, dx, steps


def shift_summary(tiles: np.ndarray) -> dict:
    """Median and robust spread (1.4826 × MAD) of tile shifts, in pixels."""
    if tiles.size == 0:
        return {"n_tiles": 0}
    d = tiles[:, 2:]
    med = np.median(d, axis=0)
    mad = 1.4826 * np.median(np.abs(d - med), axis=0)
    return {"n_tiles": int(len(d)), "dy_median": float(med[0]), "dx_median": float(med[1]),
            "dy_spread": float(mad[0]), "dx_spread": float(mad[1]),
            "radial_median": float(np.median(np.hypot(d[:, 0], d[:, 1])))}
