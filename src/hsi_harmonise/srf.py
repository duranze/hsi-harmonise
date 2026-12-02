"""Spectral response functions (SRFs) and band-to-band convolution matrices.

Every spectral transformation in this package is a linear map ``y = M @ x`` from a
source spectrum ``x`` (sampled at the source band centres) to target bands ``y``.
Row ``i`` of ``M`` holds the weights of target band ``i``: its response function
evaluated at the source band centres and normalised to sum to one, so a spectrally
flat input is preserved exactly.

Two kinds of target bands are supported:

* **Gaussian** bands from (centre, FWHM), used for the CHIME-like grid and for
  re-gridding between hyperspectral sensors;
* **tabulated** bands from measured response curves, used for Sentinel-2
  (ESA S2 SRF table, one curve per band and platform).

The source sensor's own band width is accounted for in the Gaussian case by
widening the target response to ``sqrt(fwhm_t**2 - fwhm_s**2)`` when the target is
wider than the source (convolution of two Gaussians), so a source band that is
already as wide as the target is not blurred twice.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))

#: Sentinel-2 MSI bands in L2A product order with nominal centre wavelengths (nm, S2A).
S2_BANDS: dict[str, float] = {
    "B01": 442.7, "B02": 492.7, "B03": 559.8, "B04": 664.6, "B05": 704.1, "B06": 740.5,
    "B07": 782.8, "B08": 832.8, "B8A": 864.7, "B09": 945.1, "B11": 1613.7, "B12": 2202.4,
}


@dataclass(frozen=True)
class BandSet:
    """A set of target bands: names, centre wavelengths and FWHM in nm."""

    names: list[str]
    wavelength: np.ndarray
    fwhm: np.ndarray


def gaussian_srf(wl: np.ndarray, centre: float, fwhm: float) -> np.ndarray:
    """Area-normalised Gaussian response evaluated at ``wl`` (nm)."""
    sigma = fwhm * FWHM_TO_SIGMA
    return np.exp(-0.5 * ((wl - centre) / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))


def chime_grid(start: float = 400.0, stop: float = 2500.0, step: float = 10.0,
               fwhm: float = 10.0) -> BandSet:
    """CHIME-like target grid: contiguous 400–2500 nm, 10 nm sampling and FWHM.

    Follows the CHIME Mission Requirements Document (ESA-EOPSM-CHIM-MRD-3216 v3.0):
    MR-090 (400–2500 nm), MR-100 (SSI <= 10 nm), MR-110 (FWHM <= 10 nm).
    """
    wl = np.arange(start, stop + step / 2, step)
    return BandSet([f"chime_{w:04.0f}" for w in wl], wl, np.full(wl.size, fwhm))


def coverage(src_wl: np.ndarray, tgt_wl: np.ndarray, tgt_fwhm: np.ndarray) -> np.ndarray:
    """True where a target band lies inside the source spectral range (+/- one FWHM margin)."""
    lo, hi = np.min(src_wl), np.max(src_wl)
    return (tgt_wl - tgt_fwhm >= lo - 1e-9) & (tgt_wl + tgt_fwhm <= hi + 1e-9)


def gaussian_matrix(src_wl: np.ndarray, src_fwhm: np.ndarray,
                    tgt_wl: np.ndarray, tgt_fwhm: np.ndarray) -> np.ndarray:
    """Convolution matrix from source bands to Gaussian target bands.

    Rows for targets outside the source range are left as computed but should be
    masked with :func:`coverage` by the caller.
    """
    src_wl = np.asarray(src_wl, float)
    src_fwhm = np.broadcast_to(np.asarray(src_fwhm, float), src_wl.shape)
    m = np.zeros((len(tgt_wl), len(src_wl)))
    for i, (c, f) in enumerate(zip(tgt_wl, tgt_fwhm)):
        eff = np.sqrt(np.clip(f**2 - src_fwhm**2, (0.25 * f) ** 2, None))
        w = gaussian_srf(src_wl, c, eff)
        s = w.sum()
        m[i] = w / s if s > 0 else 0.0
    return m


def tabulated_matrix(src_wl: np.ndarray, resp_wl: np.ndarray, responses: np.ndarray) -> np.ndarray:
    """Convolution matrix from source bands to bands with tabulated response curves.

    ``responses`` has shape (n_target, len(resp_wl)). Each curve is interpolated to the
    source band centres and normalised to sum to one.
    """
    responses = np.atleast_2d(responses)
    m = np.vstack([np.interp(src_wl, resp_wl, r, left=0.0, right=0.0) for r in responses])
    sums = m.sum(axis=1, keepdims=True)
    return np.divide(m, sums, out=np.zeros_like(m), where=sums > 0)


def load_s2_srf(xlsx: str | Path, platform: str = "S2A") -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Read ESA's Sentinel-2 SRF workbook (v4/v5 layout).

    Returns ``(wavelength_nm, {band: response})`` for the given platform sheet
    ("Spectral Responses (S2A)" etc.). Band columns are named like ``S2A_SR_AV_B8A``.
    """
    import pandas as pd

    df = pd.read_excel(xlsx, sheet_name=f"Spectral Responses ({platform})")
    wl = df["SR_WL"].to_numpy(float)
    out: dict[str, np.ndarray] = {}
    for col in df.columns[1:]:
        suffix = str(col).rsplit("_", 1)[-1]  # "B1", "B8A", "B10"
        if not suffix.startswith("B"):
            continue
        name = "B8A" if suffix == "B8A" else f"B{int(suffix[1:]):02d}"
        out[name] = np.nan_to_num(df[col].to_numpy(float))
    return wl, out


def s2_matrix(src_wl: np.ndarray, xlsx: str | Path, platform: str = "S2A",
              bands: list[str] | None = None) -> tuple[list[str], np.ndarray]:
    """Convolution matrix from hyperspectral bands to Sentinel-2 bands."""
    resp_wl, resp = load_s2_srf(xlsx, platform)
    names = [b for b in (bands or list(S2_BANDS)) if b in resp]
    return names, tabulated_matrix(src_wl, resp_wl, np.vstack([resp[b] for b in names]))
