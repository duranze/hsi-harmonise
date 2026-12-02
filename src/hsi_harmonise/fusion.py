"""Temporal densification: learn Sentinel-2 → hyperspectral, apply it to every S2 date.

On a date with both sensors, learn a mapping from the S2 bands (12 values per pixel)
to the CHIME-like spectrum. Applying it to every clear S2 date yields a dense
pseudo-hyperspectral series. The mapping is an ensemble (bootstrap PLS regressions,
optionally MLPs); the ensemble spread is the model uncertainty and is checked against
held-out errors from **spatial block cross-validation** (random pixel splits leak
spatial autocorrelation and overstate skill).

Limits stated up front: narrow absorption features with no S2 counterpart cannot be
recovered, and the mapping is trained on one date, so phenological states absent on
that date are extrapolations. Bands produced this way carry ``band_status='inferred'``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def block_folds(ny: int, nx: int, *, block: int = 32, k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold id per pixel; whole ``block``×``block`` tiles are assigned to one fold."""
    rng = np.random.default_rng(seed)
    by, bx = -(-ny // block), -(-nx // block)
    ids = rng.permutation(by * bx) % k
    tiles = ids.reshape(by, bx)
    return np.kron(tiles, np.ones((block, block), int))[:ny, :nx]


@dataclass
class Ensemble:
    models: list
    x_mean: np.ndarray
    x_std: np.ndarray
    kind: str


def fit_ensemble(X: np.ndarray, Y: np.ndarray, *, n_models: int = 5, n_components: int = 10,
                 kind: str = "pls", seed: int = 0, max_samples: int = 200_000) -> Ensemble:
    """Bootstrap ensemble of PLS (or MLP) regressors from S2 bands ``X`` to spectra ``Y``."""
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.neural_network import MLPRegressor

    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Xs = (X - mu) / sd
    models = []
    for i in range(n_models):
        idx = rng.integers(0, len(X), size=min(len(X), max_samples))
        if kind == "pls":
            m = PLSRegression(n_components=min(n_components, X.shape[1]), scale=False)
        elif kind == "mlp":
            m = MLPRegressor(hidden_layer_sizes=(128, 128), alpha=1e-4, max_iter=200, early_stopping=True,
                             random_state=int(seed + i))
        else:
            raise ValueError(kind)
        m.fit(Xs[idx], Y[idx])
        models.append(m)
    return Ensemble(models, mu, sd, kind)


def predict_ensemble(ens: Ensemble, X: np.ndarray, batch: int = 500_000) -> tuple[np.ndarray, np.ndarray]:
    """Ensemble mean and standard deviation, shape (n, n_bands) each."""
    out_m, out_s = [], []
    for s in range(0, len(X), batch):
        xs = (X[s:s + batch] - ens.x_mean) / ens.x_std
        p = np.stack([np.asarray(m.predict(xs)).reshape(len(xs), -1) for m in ens.models])
        out_m.append(p.mean(0))
        out_s.append(p.std(0, ddof=1) if len(ens.models) > 1 else np.zeros_like(p[0]))
    return np.concatenate(out_m).astype("float32"), np.concatenate(out_s).astype("float32")


def spectral_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """RMSE (reflectance) and mean spectral angle (degrees) over pixels."""
    d = y_pred - y_true
    rmse = float(np.sqrt(np.nanmean(d**2)))
    num = np.nansum(y_true * y_pred, axis=1)
    den = np.sqrt(np.nansum(y_true**2, axis=1) * np.nansum(y_pred**2, axis=1))
    sam = np.degrees(np.arccos(np.clip(num / np.where(den > 0, den, np.nan), -1, 1)))
    return {"rmse": rmse, "sam_deg": float(np.nanmean(sam)), "per_band_rmse": np.sqrt(np.nanmean(d**2, axis=0))}


def coverage_2sigma(err: np.ndarray, sigma: np.ndarray) -> float:
    """Share of |error| within 2σ — ≈0.95 if σ is a calibrated Gaussian uncertainty."""
    ok = np.isfinite(err) & np.isfinite(sigma)
    return float(np.mean(np.abs(err[ok]) <= 2 * sigma[ok]))


def pick_window(ndvi: np.ndarray, size: int, step: int = 64, min_valid: float = 0.95) -> tuple[int, int]:
    """Top-left (row, col) of the ``size``×``size`` window with the most NDVI variance.

    High NDVI variance = a mix of crops, bare soil and grass, i.e. the most informative
    place to test spectral densification. Windows with too many invalid pixels are skipped.
    """
    ny, nx = ndvi.shape
    best, rc = -1.0, (0, 0)
    for r in range(0, ny - size + 1, step):
        for c in range(0, nx - size + 1, step):
            w = ndvi[r:r + size, c:c + size]
            if np.isfinite(w).mean() >= min_valid:
                v = float(np.nanvar(w))
                if v > best:
                    best, rc = v, (r, c)
    if best < 0:
        raise ValueError("no window with enough valid pixels")
    return rc
