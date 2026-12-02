"""Time-series tools for irregular, gappy satellite observations.

* :func:`whittaker` — Whittaker–Eilers smoother on a daily grid; days without a clear
  observation get zero weight, so cloud gaps are filled by the smoothness prior.
* :func:`harmonic_fit` — least-squares seasonal model (mean + trend + K harmonics),
  the same family used by BFAST's season component and by CCDC.
* :func:`bfast_lite` — breakpoint detection with the R ``bfast`` package (``bfastlite``),
  called through rpy2 when R is available.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    return (nir - red) / (nir + red)


def whittaker(t: np.ndarray, y: np.ndarray, lam: float = 1000.0, d: int = 2,
              step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Smooth observations ``y`` at times ``t`` (days) onto a regular grid.

    Minimises ``sum w_i (y_i - z_i)^2 + lam * sum (Δ^d z)^2``. NaNs are treated as missing.
    Returns ``(grid, z)``.
    """
    t, y = np.asarray(t, float), np.asarray(y, float)
    ok = np.isfinite(y)
    grid = np.arange(t[ok].min(), t[ok].max() + step / 2, step)
    w = np.zeros(grid.size)
    yy = np.zeros(grid.size)
    idx = np.clip(np.round((t[ok] - grid[0]) / step).astype(int), 0, grid.size - 1)
    np.add.at(w, idx, 1.0)
    np.add.at(yy, idx, y[ok])
    yy = np.divide(yy, w, out=np.zeros_like(yy), where=w > 0)
    D = sparse.eye(grid.size, format="csr")
    for _ in range(d):
        D = D[1:] - D[:-1]
    W = sparse.diags(w)
    z = spsolve((W + lam * (D.T @ D)).tocsc(), w * yy)
    return grid, np.asarray(z)


def _design(t: np.ndarray, order: int, period: float, trend: bool) -> np.ndarray:
    cols = [np.ones_like(t)]
    if trend:
        cols.append(t / period)
    for k in range(1, order + 1):
        a = 2 * np.pi * k * t / period
        cols += [np.cos(a), np.sin(a)]
    return np.column_stack(cols)


def harmonic_fit(t: np.ndarray, y: np.ndarray, order: int = 2, period: float = 365.25,
                 trend: bool = False) -> dict:
    """Fit ``y = c0 [+ c1 t] + sum_k a_k cos(2πkt/P) + b_k sin(2πkt/P)``; NaNs ignored."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    ok = np.isfinite(y)
    X = _design(t[ok], order, period, trend)
    coef, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
    off = 2 if trend else 1
    a, b = coef[off::2], coef[off + 1::2]
    resid = y[ok] - X @ coef
    return {
        "coef": coef, "order": order, "period": period, "trend": trend, "mean": float(coef[0]),
        "amplitude": np.hypot(a, b), "phase_rad": np.arctan2(b, a),
        "rmse": float(np.sqrt(np.mean(resid**2))), "n": int(ok.sum()),
    }


def harmonic_predict(fit: dict, t: np.ndarray) -> np.ndarray:
    return _design(np.asarray(t, float), fit["order"], fit["period"], fit["trend"]) @ fit["coef"]


def bfast_lite(t_decimal_years: np.ndarray, y: np.ndarray, *, h: float = 0.15,
               order: int = 2, frequency: float = 23.0) -> dict:
    """Run R ``bfast::bfastlite`` on one series (requires R + bfast + rpy2).

    The irregular series is first placed on a regular grid of ``frequency`` steps
    per year (NaN where no observation), as ``bfastts`` expects. Returns breakpoint
    times (decimal years) and the fitted model summary.
    """
    import rpy2.robjects as ro
    from rpy2.robjects.packages import importr

    importr("bfast")
    base = importr("base")
    start = np.floor(t_decimal_years.min())
    idx = np.round((t_decimal_years - start) * frequency).astype(int)
    reg = np.full(idx.max() + 1, np.nan)
    reg[idx] = y
    ts = ro.r["ts"](ro.FloatVector(reg), start=ro.FloatVector([start, 1]), frequency=frequency)
    res = ro.r["bfastlite"](ts, **{"formula": ro.Formula(f"response ~ trend + harmon"), "order": order, "h": h})
    bp = res.rx2("breakpoints").rx2("breakpoints")
    bps = [] if bp is ro.NULL or base.is_na(bp)[0] else [start + (float(i) - 1) / frequency for i in bp]
    return {"breakpoints": bps, "n_obs": int(np.isfinite(reg).sum())}


def breakpoints(t: np.ndarray, y: np.ndarray, *, order: int = 1, period: float = 365.25,
                h: float = 0.15, max_breaks: int = 3) -> dict:
    """BFAST-Lite-style structural-break search, in pure NumPy.

    Model per segment: ``y = c0 + c1 t + harmonics(order)`` (same design as BFAST Lite's
    ``response ~ trend + harmon``). Optimal break positions for m = 0..max_breaks are
    found by dynamic programming over segment RSS (Bai & Perron 2003); m is chosen by
    BIC. ``h`` is the minimum segment length as a fraction of the observations.

    This mirrors the method of ``bfast::bfastlite`` (Masiliūnas et al. 2021) but is an
    independent implementation; use :func:`bfast_lite` for the R reference version.
    """
    t, y = np.asarray(t, float), np.asarray(y, float)
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    n = t.size
    X = _design(t, order, period, trend=True)
    k = X.shape[1]
    hmin = max(int(np.ceil(h * n)), k + 1)
    if n < 2 * hmin:
        return {"breaks": [], "break_times": [], "bic": [], "n": n}

    rss = np.full((n, n + 1), np.inf)  # rss[i, j] for segment y[i:j]
    for i in range(n):
        for j in range(i + hmin, n + 1):
            c, *_ = np.linalg.lstsq(X[i:j], y[i:j], rcond=None)
            r = y[i:j] - X[i:j] @ c
            rss[i, j] = float(r @ r)

    best = {0: (rss[0, n], [])}
    cost = {1: rss[0]}  # cost[m][j]: min RSS of y[:j] with m segments
    arg = {}
    for m in range(2, max_breaks + 2):
        prev = cost[m - 1]
        cur = np.full(n + 1, np.inf)
        a = np.zeros(n + 1, int)
        for j in range(m * hmin, n + 1):
            cand = prev[:j] + rss[:j, j]
            b = int(np.argmin(cand))
            cur[j], a[j] = cand[b], b
        cost[m], arg[m] = cur, a
        if np.isfinite(cur[n]):
            bps, j = [], n
            for mm in range(m, 1, -1):
                j = arg[mm][j]
                bps.append(j)
            best[m - 1] = (cur[n], sorted(bps))

    bic = {m: n * np.log(r / n) + (m + 1) * k * np.log(n) + m * np.log(n) for m, (r, _) in best.items()}
    m_opt = min(bic, key=bic.get)
    bps = best[m_opt][1]
    return {"breaks": bps, "break_times": [float(t[b]) for b in bps],
            "bic": {int(m): float(v) for m, v in bic.items()}, "n": n}
