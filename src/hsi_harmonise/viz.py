"""Report figures. Every function writes one PNG and returns its path.

Style: one message per figure, direct labels where possible, colour-blind safe
palette (Okabe–Ito), neutral grey for reference lines.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
GREY = "#8c8c8c"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
})


def rgb(ds: xr.Dataset, wl=(650.0, 560.0, 480.0), pct=(2, 98)) -> np.ndarray:
    """True-colour composite from the bands nearest to ``wl`` with a percentile stretch."""
    idx = [int(np.nanargmin(np.abs(ds.wavelength.values - w))) for w in wl]
    r = ds.reflectance.isel(band=idx).values
    if r.ndim == 4:
        r = r[0]
    lo, hi = np.nanpercentile(r, pct)
    img = np.clip((np.moveaxis(r, 0, -1) - lo) / (hi - lo), 0, 1)
    return np.nan_to_num(img, nan=1.0)


def fig_quicklooks(panels: dict[str, np.ndarray], path: Path) -> Path:
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.4))
    for ax, (title, img) in zip(np.atleast_1d(axes), panels.items()):
        ax.imshow(img, interpolation="nearest")
        ax.set_title(title)
        ax.set_axis_off()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_band_agreement(df: pd.DataFrame, path: Path) -> Path:
    """Bias and RMSE per S2 band, before vs after co-registration (bars), R² as text."""
    stages = [s for s in ("before_shift", "after_shift") if s in set(df.stage)]
    bands = list(dict.fromkeys(df.band))
    x = np.arange(len(bands))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 4.6), sharex=True)
    w = 0.38
    for k, st in enumerate(stages):
        d = df[df.stage == st].set_index("band").loc[bands]
        lab = st.replace("_", " ")
        a1.bar(x + (k - 0.5) * w, d.bias, w, color=OKABE_ITO[k], label=lab)
        a2.bar(x + (k - 0.5) * w, d.rmse, w, color=OKABE_ITO[k], label=lab)
    a1.axhline(0, color=GREY, lw=0.8)
    a1.set_ylabel("bias (S2 − EnMAP sim.)")
    a2.set_ylabel("RMSE (reflectance)")
    a1.legend(ncol=2, loc="upper left")
    d = df[df.stage == stages[-1]].set_index("band").loc[bands]
    for xi, r2 in zip(x, d.r2):
        a2.text(xi, a2.get_ylim()[1] * 0.95, f"R²\n{r2:.2f}", ha="center", va="top", fontsize=7, color=GREY)
    a2.set_xticks(x, bands)
    a1.set_title("Same-day EnMAP vs Sentinel-2 agreement per band")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_scatter(sim: np.ndarray, obs: np.ndarray, band: str, path: Path, fit: dict | None = None) -> Path:
    ok = np.isfinite(sim) & np.isfinite(obs)
    s, o = sim[ok], obs[ok]
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.hexbin(s, o, gridsize=80, bins="log", cmap="Blues", mincnt=1)
    lim = [0, float(np.nanpercentile(np.r_[s, o], 99.5))]
    ax.plot(lim, lim, color=GREY, lw=0.8, ls="--")
    if fit:
        ax.plot(lim, [fit["offset"] + fit["slope"] * v for v in lim], color=OKABE_ITO[3], lw=1)
        ax.text(0.04, 0.95, f"y = {fit['slope']:.3f}x {fit['offset']:+.4f}\nR² = {fit['r2']:.3f}  n = {fit['n']:,}",
                transform=ax.transAxes, va="top", fontsize=8)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(f"EnMAP simulated {band}")
    ax.set_ylabel(f"Sentinel-2 observed {band}")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_spectra(samples: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]], path: Path,
                s2: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
                masked: list[tuple[float, float]] | None = None, title: str = "") -> Path:
    """Spectra (wl, refl, sigma) per land-cover sample; optional S2 points on top."""
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for k, (name, (wl, r, sig)) in enumerate(samples.items()):
        c = OKABE_ITO[k % len(OKABE_ITO)]
        ax.plot(wl, r, color=c, lw=1.2, label=name)
        if sig is not None:
            ax.fill_between(wl, r - 2 * sig, r + 2 * sig, color=c, alpha=0.18, lw=0)
        if s2 and name in s2:
            ax.plot(*s2[name], "o", color=c, ms=4, mec="white", mew=0.5)
    for lo, hi in masked or []:
        ax.axvspan(lo, hi, color=GREY, alpha=0.15, lw=0)
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("surface reflectance")
    ax.set_xlim(400, 2500)
    ax.legend(ncol=min(5, len(samples)), loc="upper right", fontsize=8)
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_uncertainty(df: pd.DataFrame, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    d = df[df.status != "masked"]
    ax.plot(d.wavelength, d.noise, ".", color=OKABE_ITO[0], ms=3, label="noise (adjacent-pixel, upper bound)")
    ax.plot(d.wavelength, d.harmonisation, ".", color=OKABE_ITO[1], ms=3, label="cross-sensor residual vs S2")
    ax.plot(d.wavelength, d.sigma, "-", color=OKABE_ITO[7], lw=1, label="combined σ")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("σ (reflectance)")
    ax.set_title("Per-band uncertainty of the CHIME-like cube")
    ax.legend(fontsize=7, loc="upper left")
    fig.savefig(path)
    plt.close(fig)
    return path
