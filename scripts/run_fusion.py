#!/usr/bin/env python3
"""Stage 2: learn S2 → CHIME-like spectra on the same-day pair, validate, densify in time.

1. Training pairs: CHIME-like EnMAP cube (stage 1, on the S2 20 m grid) and the observed
   S2 bands of 2022-08-10, clear pixels only.
2. Spatial block cross-validation (5 folds, 32×32-pixel blocks = 640 m) for a PLS and an
   MLP bootstrap ensemble: per-band RMSE, spectral angle, and how well the ensemble spread
   covers held-out errors. The spread is recalibrated with one factor so 95 % of
   held-out errors fall within 2σ, and the factor is reported.
3. Densification: the final ensemble is applied to every clear S2 date in a 256×256-pixel
   (5.1 km) window → a (time, band, y, x) cube with band_status 'inferred' and σ.
4. Temporal: NDVI per pixel, Whittaker smoothing, BFAST-Lite-style breakpoints for a
   pixel sample; harmonic seasonal fit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from hsi_harmonise import fusion as F
from hsi_harmonise import temporal as T
from hsi_harmonise.cube import write_cube
from hsi_harmonise.io.s2 import read_s2_zarr
from hsi_harmonise.model import add_provenance, make_cube

S2B = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="stage-1 output dir")
    ap.add_argument("--s2-day", required=True, help="S2 zarr with the same-day scene")
    ap.add_argument("--s2-year", required=True, help="S2 zarr with the 2022 series")
    ap.add_argument("--date", default="2022-08-10")
    ap.add_argument("--kinds", default="pls,mlp")
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "fusion"
    out.mkdir(exist_ok=True)

    chime = xr.open_zarr(run / "enmap_chime_s2grid.zarr", consolidated=True)
    use = chime.band_status.values == "resampled"
    Y_cube = chime.reflectance.values[use]  # (b, y, x)
    wl = chime.wavelength.values[use]
    s2 = read_s2_zarr(args.s2_day, dates=[args.date]).isel(time=0)
    X_cube = s2.reflectance.sel(band=S2B).values
    ok = (s2.quality.values == 0) & np.isfinite(X_cube).all(0) & np.isfinite(Y_cube).all(0)
    ny, nx = ok.shape
    folds = F.block_folds(ny, nx, block=32, k=5, seed=0)
    X, Y, fid = X_cube[:, ok].T, Y_cube[:, ok].T, folds[ok]
    print(f"training pixels {len(X):,}  bands in {X.shape[1]} out {Y.shape[1]}")

    summary, per_band = {}, {}
    rng = np.random.default_rng(0)
    for kind in args.kinds.split(","):
        errs, sig, preds, truth = [], [], [], []
        for k in range(5):
            tr, te = fid != k, fid == k
            te_idx = np.flatnonzero(te)
            te_idx = rng.choice(te_idx, min(40_000, te_idx.size), replace=False)
            ens = F.fit_ensemble(X[tr], Y[tr], n_models=3 if kind == "mlp" else 5, n_components=12, kind=kind,
                                 seed=k, max_samples=40_000 if kind == "mlp" else 200_000)
            m, s = F.predict_ensemble(ens, X[te_idx])
            errs.append(m - Y[te_idx]); sig.append(s); preds.append(m); truth.append(Y[te_idx])
        err, sg = np.concatenate(errs), np.concatenate(sig)
        met = F.spectral_metrics(np.concatenate(truth), np.concatenate(preds))
        cov_raw = F.coverage_2sigma(err, sg)
        # one global factor so that 95 % of |err| <= 2 * k * sigma
        ratio = np.abs(err) / np.maximum(sg, 1e-6)
        kcal = float(np.nanquantile(ratio, 0.95) / 2.0)
        summary[kind] = {"rmse": met["rmse"], "sam_deg": met["sam_deg"], "coverage_2sigma_raw": cov_raw,
                         "calibration_factor": kcal, "coverage_2sigma_calibrated": F.coverage_2sigma(err, sg * kcal),
                         "n_test": int(len(err))}
        per_band[kind] = met["per_band_rmse"]
        print(kind, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary[kind].items()}))

    best = min(summary, key=lambda k: summary[k]["rmse"])
    summary["selected"] = best
    (out / "cv_summary.json").write_text(json.dumps(summary, indent=1))
    pd.DataFrame({"wavelength": wl, **{f"rmse_{k}": v for k, v in per_band.items()}}).to_csv(out / "cv_per_band.csv", index=False)

    # final model on all pixels
    ens = F.fit_ensemble(X, Y, n_models=3 if best == "mlp" else 5, n_components=12, kind=best, seed=42,
                         max_samples=40_000 if best == "mlp" else 200_000)
    kcal = summary[best]["calibration_factor"]

    # densify over the central 256×256 pixels of the year-series AOI (same 20 m grid)
    year = read_s2_zarr(args.s2_year)
    cy, cx = year.sizes["y"] // 2, year.sizes["x"] // 2
    win = (slice(max(cy - 128, 0), cy + 128), slice(max(cx - 128, 0), cx + 128))
    ysub = year.isel(y=win[0], x=win[1])
    r0, c0 = int(np.argmin(np.abs(chime.y.values - float(ysub.y[0])))), int(np.argmin(np.abs(chime.x.values - float(ysub.x[0]))))
    clear_frac = (ysub.quality.values == 0).mean(axis=(1, 2))
    keep = clear_frac > 0.6
    ysub = ysub.isel(time=np.flatnonzero(keep))
    print(f"window r{r0} c{c0}; dates kept {int(keep.sum())}/{len(keep)}")
    Xt = ysub.reflectance.sel(band=S2B).values  # (t, 12, 256, 256)
    t, _, h, w = Xt.shape
    flat = np.moveaxis(Xt, 1, -1).reshape(-1, 12)
    good = np.isfinite(flat).all(1) & (np.moveaxis(ysub.quality.values[:, None], 1, -1).reshape(-1) == 0)
    mean = np.full((flat.shape[0], len(wl)), np.nan, "float32")
    std = np.full_like(mean, np.nan)
    m, s = F.predict_ensemble(ens, flat[good])
    mean[good], std[good] = m, s * kcal
    mean = np.moveaxis(mean.reshape(t, h, w, -1), -1, 1)
    std = np.moveaxis(std.reshape(t, h, w, -1), -1, 1)
    dense = make_cube(mean, wavelength=wl, fwhm=chime.fwhm.values[use], names=list(chime.band.values[use]),
                      status="inferred", x=ysub.x.values, y=ysub.y.values, time=ysub.time.values,
                      sensor="S2→CHIME-like (learned from EnMAP 2022-08-10)", crs=chime.rio.crs if chime.rio.crs else "EPSG:32632",
                      uncertainty=std, quality=ysub.quality.values,
                      attrs={"model": best, "calibration_factor": kcal, "window_rc": [r0, c0]})
    dense = add_provenance(dense, "densify", model=best, n_dates=int(t))
    write_cube(dense, out / "dense_chime_series.zarr", item_id="groningen-2022-dense-chime-like",
               chunks={"time": 1, "band": 64, "y": 256, "x": 256})

    # temporal analysis on the window
    nd = T.ndvi(ysub.reflectance.sel(band="B08").values, ysub.reflectance.sel(band="B04").values)
    nd[ysub.quality.values != 0] = np.nan
    full = year  # temporal analysis over the whole year-series AOI
    nd_all = T.ndvi(full.reflectance.sel(band="B08").values, full.reflectance.sel(band="B04").values)
    nd_all[full.quality.values != 0] = np.nan
    doy = pd.DatetimeIndex(full.time.values).dayofyear.values.astype(float)
    rows = []
    H_, W_ = nd_all.shape[1:]
    samp = rng.choice(H_ * W_, 400, replace=False)
    for p in samp:
        i, j = divmod(int(p), W_)
        y_ = nd_all[:, i, j]
        if np.isfinite(y_).sum() < 10:
            continue
        hf = T.harmonic_fit(doy, y_, order=2)
        bp = T.breakpoints(doy, y_, order=1, h=0.2, max_breaks=2)
        rows.append({"row": i, "col": j, "n_obs": int(np.isfinite(y_).sum()), "harm_rmse": hf["rmse"],
                     "amplitude1": float(hf["amplitude"][0]), "n_breaks": len(bp["break_times"]),
                     "break_doy": ";".join(str(int(b)) for b in bp["break_times"])})
    pd.DataFrame(rows).to_csv(out / "temporal_sample.csv", index=False)
    np.save(out / "ndvi_window.npy", nd_all.astype("float32"))
    np.save(out / "doy.npy", doy)
    print("temporal sample", len(rows), "pixels; with breaks:", sum(r["n_breaks"] > 0 for r in rows))
    print("done")


if __name__ == "__main__":
    main()
