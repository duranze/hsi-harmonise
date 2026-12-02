#!/usr/bin/env python3
"""Build the report figures and a metrics JSON from the stage outputs in ``--run``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from hsi_harmonise import harmonise as H
from hsi_harmonise import viz
from hsi_harmonise.io.enmap import read_enmap_l2a
from hsi_harmonise.io.s2 import read_s2_zarr

S2B = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]


def matplotlib_norm(v):
    from matplotlib.colors import Normalize

    return Normalize(vmin=float(np.min(v)), vmax=float(np.max(v)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--enmap", required=True)
    ap.add_argument("--s2-day", required=True)
    ap.add_argument("--date", default="2022-08-10")
    args = ap.parse_args()
    run = Path(args.run)
    fig = run / "figures"
    fig.mkdir(exist_ok=True)
    metrics: dict = {}

    enmap = read_enmap_l2a(args.enmap)
    chime = xr.open_zarr(run / "enmap_chime_s2grid.zarr", consolidated=True)
    s2 = read_s2_zarr(args.s2_day, dates=[args.date]).isel(time=0)

    # 1. quicklooks
    viz.fig_quicklooks({"EnMAP L2A (30 m)": viz.rgb(enmap), "CHIME-like on S2 grid (20 m)": viz.rgb(chime.load()),
                        f"Sentinel-2 L2A {args.date}": viz.rgb(s2.sel(band=["B04", "B03", "B02"]), wl=(664.6, 559.8, 492.7))},
                       fig / "quicklooks.png")

    # 2. band agreement
    df = pd.read_csv(run / "s2_comparison.csv")
    viz.fig_band_agreement(df, fig / "band_agreement.png")
    after = df[df.stage == "after_shift"].set_index("band")
    metrics["s2_agreement_after_shift"] = after[["n", "bias", "rmse", "r2", "slope", "offset"]].round(4).to_dict(orient="index")
    metrics["shift"] = json.loads((run / "shift.json").read_text())

    sim = xr.open_zarr(run / "enmap_s2sim_30m.zarr", consolidated=True)
    obs = xr.open_zarr(run / "s2_obs_30m.zarr", consolidated=True)
    ok = (sim.quality.values == 0) & (obs.quality.values == 0)
    for b in ("B04", "B8A", "B11"):
        s, o = sim.reflectance.sel(band=b).values[ok], obs.reflectance.sel(band=b).values[ok]
        viz.fig_scatter(s, o, b, fig / f"scatter_{b}.png", fit=after.loc[b].to_dict() | {"n": int(after.loc[b, "n"])})

    # 3. spectra of representative pixels (k-means on S2 bands, 5 classes) with σ bands
    from sklearn.cluster import KMeans

    X = s2.reflectance.sel(band=S2B).values
    use = chime.band_status.values == "resampled"
    chime_ok = np.isfinite(chime.reflectance.values[use]).all(0)
    good = (s2.quality.values == 0) & np.isfinite(X).all(0) & chime_ok
    rows, cols = np.where(good)
    rng = np.random.default_rng(0)
    pick = rng.choice(rows.size, min(50_000, rows.size), replace=False)
    km = KMeans(5, n_init=4, random_state=0).fit(X[:, rows[pick], cols[pick]].T)
    labels = km.labels_
    nd = (km.cluster_centers_[:, 7] - km.cluster_centers_[:, 3]) / (km.cluster_centers_[:, 7] + km.cluster_centers_[:, 3])
    names = {}
    for k in np.argsort(nd):
        v = nd[k]
        swir = km.cluster_centers_[k, 10]  # B11
        names[k] = ("water / tidal flat" if (v < 0 or swir < 0.05) else "bare / built" if v < 0.3
                    else "sparse veg." if v < 0.6 else "dense veg.")
    seen: dict[str, int] = {}
    samples, s2pts = {}, {}
    wl = chime.wavelength.values
    for k in np.argsort(nd):
        nm = names[k]
        seen[nm] = seen.get(nm, 0) + 1
        label = nm if seen[nm] == 1 else f"{nm} {seen[nm]}"
        idx = pick[labels == k]
        centre = km.cluster_centers_[k]
        d = np.linalg.norm(X[:, rows[idx], cols[idx]].T - centre, axis=1)
        r, c = rows[idx[np.argmin(d)]], cols[idx[np.argmin(d)]]
        px = chime.isel(y=r, x=c).load()
        samples[label] = (wl, px.reflectance.values, px.uncertainty.values if "uncertainty" in px else None)
        s2pts[label] = (s2.wavelength.sel(band=S2B).values, X[:, r, c])
    viz.fig_spectra(samples, fig / "spectra.png", s2=s2pts, masked=list(H.ABSORPTION_WINDOWS),
                    title="CHIME-like spectra (±2σ) with same-day Sentinel-2 (dots)")

    # 4. uncertainty
    unc = pd.read_csv(run / "chime_uncertainty.csv")
    viz.fig_uncertainty(unc, fig / "uncertainty.png")
    metrics["chime_bands"] = {"total": int(len(unc)), "resampled": int((unc.status == "resampled").sum()),
                              "masked": int((unc.status == "masked").sum()),
                              "median_sigma": float(unc[unc.status != "masked"].sigma.median())}

    # 5. fusion + temporal, if present
    fdir = run / "fusion"
    if (fdir / "cv_summary.json").exists():
        metrics["fusion_cv"] = json.loads((fdir / "cv_summary.json").read_text())
        cv = pd.read_csv(fdir / "cv_per_band.csv")
        import matplotlib.pyplot as plt

        f, ax = plt.subplots(figsize=(7.5, 2.8))
        for i, col in enumerate([c for c in cv.columns if c.startswith("rmse_")]):
            ax.plot(cv.wavelength, cv[col], ".", ms=3, color=viz.OKABE_ITO[i], label=col.replace("rmse_", "").upper())
        for x in s2.wavelength.sel(band=S2B).values:
            ax.axvline(x, color=viz.GREY, lw=0.5, alpha=0.5)
        ax.set_xlabel("wavelength (nm)"); ax.set_ylabel("held-out RMSE")
        ax.set_title("S2 → CHIME-like prediction error (spatial block CV); grey = S2 band centres")
        ax.legend(fontsize=8)
        f.savefig(fig / "fusion_cv.png"); plt.close(f)
    if (fdir / "ndvi_window.npy").exists():
        from hsi_harmonise import temporal as T
        import matplotlib.pyplot as plt

        nd_all, doy = np.load(fdir / "ndvi_window.npy"), np.load(fdir / "doy.npy")
        ts = pd.read_csv(fdir / "temporal_sample.csv")
        metrics["temporal"] = {"pixels": int(len(ts)), "with_breaks": int((ts.n_breaks > 0).sum()),
                               "median_obs": float(ts.n_obs.median()), "median_harm_rmse": float(ts.harm_rmse.median())}
        ts["mean_ndvi"] = [float(np.nanmean(nd_all[:, int(r), int(c)])) for r, c in zip(ts.row, ts.col)]
        veg = ts[(ts.mean_ndvi > 0.3) & (ts.n_obs >= 20)].sort_values("amplitude1", ascending=False)
        ex = veg[veg.n_breaks > 0].head(2).to_dict("records") + veg[veg.n_breaks == 0].head(1).to_dict("records")
        f, ax = plt.subplots(figsize=(7.5, 3.0))
        for i, e in enumerate(ex):
            y_ = nd_all[:, int(e["row"]), int(e["col"])]
            c = viz.OKABE_ITO[i]
            ax.plot(doy, y_, "o", ms=3, color=c)
            g, z = T.whittaker(doy, y_, lam=1e3)
            ax.plot(g, z, "-", color=c, lw=1.2, label=f"pixel {int(e['row'])},{int(e['col'])}")
            for b in str(e.get("break_doy", "") or "").split(";"):
                if b and b != "nan":
                    ax.axvline(float(b), color=c, ls="--", lw=0.8)
        ax.set_xlabel("day of year 2022"); ax.set_ylabel("NDVI")
        ax.set_title("Sentinel-2 NDVI: Whittaker smoothing and detected breaks (dashed)")
        ax.legend(fontsize=8)
        f.savefig(fig / "ndvi_breaks.png"); plt.close(f)
    if (fdir / "dense_chime_series.zarr").exists():
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib import cm

        dense = xr.open_zarr(fdir / "dense_chime_series.zarr", consolidated=True)
        nd_d = ((dense.reflectance.sel(band="chime_0860") - dense.reflectance.sel(band="chime_0670")) /
                (dense.reflectance.sel(band="chime_0860") + dense.reflectance.sel(band="chime_0670"))).values
        amp = np.nanmax(nd_d, 0) - np.nanmin(nd_d, 0)
        amp[np.isfinite(nd_d).sum(0) < 15] = np.nan
        r, c = np.unravel_index(np.nanargmax(np.where(amp < 0.9, amp, np.nan)), amp.shape)
        px = dense.isel(y=int(r), x=int(c)).load()
        doy_d = pd.DatetimeIndex(px.time.values).dayofyear.values
        ok_t = np.isfinite(px.reflectance.values).all(1)
        f, ax = plt.subplots(figsize=(7.5, 3.4))
        cmap = matplotlib.colormaps["viridis"]
        wl_d = px.wavelength.values
        for k in np.flatnonzero(ok_t):
            col = cmap((doy_d[k] - doy_d[ok_t].min()) / max(1, np.ptp(doy_d[ok_t])))
            ax.plot(wl_d, px.reflectance.values[k], color=col, lw=0.9)
        k0 = np.flatnonzero(ok_t)[np.argmax(nd_d[ok_t, r, c])]
        ax.fill_between(wl_d, px.reflectance.values[k0] - 2 * px.uncertainty.values[k0],
                        px.reflectance.values[k0] + 2 * px.uncertainty.values[k0], color=viz.GREY, alpha=0.25, lw=0,
                        label=f"±2σ (calibrated), DOY {doy_d[k0]}")
        obs = chime.sel(x=float(px.x), y=float(px.y), method="nearest")
        obs_use = obs.band_status.values == "resampled"
        ax.plot(obs.wavelength.values[obs_use], obs.reflectance.values[obs_use], "k--", lw=1, label="EnMAP 2022-08-10 (observed)")
        sm = cm.ScalarMappable(cmap=cmap, norm=matplotlib_norm(doy_d[ok_t]))
        f.colorbar(sm, ax=ax, label="day of year 2022", pad=0.01)
        ax.set_xlabel("wavelength (nm)"); ax.set_ylabel("reflectance (inferred)")
        ax.set_title(f"Dense pseudo-hyperspectral series for one crop pixel ({int(ok_t.sum())} clear S2 dates)")
        ax.legend(fontsize=7, loc="upper right")
        f.savefig(fig / "dense_series.png"); plt.close(f)
        metrics["dense_series"] = {"dates": int(dense.sizes["time"]), "pixels": [int(dense.sizes["y"]), int(dense.sizes["x"])],
                                   "bands": int(dense.sizes["band"]), "example_pixel": [int(r), int(c)]}
    if (run / "fm" / "dofa_summary.json").exists():
        metrics["dofa"] = json.loads((run / "fm" / "dofa_summary.json").read_text())

    (run / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    print(json.dumps(metrics, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
