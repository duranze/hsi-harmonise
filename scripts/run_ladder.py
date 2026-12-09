#!/usr/bin/env python3
"""Alignment ladder for one EnMAP × Sentinel-2 pair.

Measures the same cross-sensor residual (per S2 band: bias, RMSE, R²; plus the spectral
angle) after each alignment step, on held-out spatial blocks of clear land pixels that
are identical for every configuration.

Outputs in ``--out``:

* ``ladder.json`` — shift estimates, every configuration's metrics, leave-one-out table,
  local-shift statistics before and after registration, residual by land-cover class;
* ``ladder_per_band.csv`` — one row per configuration and band;
* ``ladder_blocks.json`` — the block split (parameters and counts) used for evaluation;
* ``figures/ladder.png``, ``figures/ladder_shifts.png``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hsi_harmonise import harmonise as H
from hsi_harmonise import ladder as L
from hsi_harmonise import srf
from hsi_harmonise.fusion import block_folds
from hsi_harmonise.io.enmap import read_enmap_l2a
from hsi_harmonise.io.s2 import S2_FWHM, read_s2_zarr

LAND_CLASSES = {4: "vegetation", 5: "bare_soil"}  # Sentinel-2 scene classification


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enmap", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--srf", required=True, help="ESA S2 SRF xlsx")
    ap.add_argument("--date", required=True, help="S2 date to compare, YYYY-MM-DD")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=32, help="block edge in EnMAP pixels")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shift-band", default="B8A")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    enmap = read_enmap_l2a(args.enmap)
    s2 = read_s2_zarr(args.s2, dates=[args.date]).isel(time=0)
    import xarray as xr

    items = {i["datetime"][:10]: i for i in json.loads(xr.open_zarr(args.s2, consolidated=True).attrs["items"])}
    s2_id = items[args.date]["id"]
    platform = s2_id[:3]
    names = [str(b) for b in s2.band.values]
    wl = [srf.S2_BANDS[b] for b in names]
    fw = [S2_FWHM[b] for b in names]
    res_m = abs(float(enmap.x[1] - enmap.x[0]))
    print("pair:", enmap.attrs.get("product_id"), "x", s2_id)

    # spectral variants, both on the native EnMAP grid
    spec = {False: L.match_bands_by_centre(enmap, names, wl, fw),
            True: H.simulate_s2(enmap, args.srf, platform=platform, bands=names)}

    # shift estimate: needs only a band-centre match and a footprint-averaged reference
    ref_nominal = L.reference_on_grid(s2, enmap, footprint=True)
    b = args.shift_band

    def base_ok(sim_ds, ref_ds):
        ok = (enmap.quality.values == 0) & (ref_ds.quality.values == 0)
        return ok & np.isfinite(sim_ds.reflectance.values).all(0) & np.isfinite(ref_ds.reflectance.values).all(0)

    ok0 = base_ok(spec[False], ref_nominal)
    rows, cols = np.where(ok0)
    r0, r1 = np.percentile(rows, [20, 80]).astype(int)
    c0, c1 = np.percentile(cols, [20, 80]).astype(int)
    win = (slice(r0, r1), slice(c0, c1))

    def band(ds):
        return ds.reflectance.sel(band=b).values

    # the plain estimator (as in run_harmonise.py) for the record; it reads low on smooth scenes
    legacy = H.estimate_shift(band(ref_nominal)[win], band(spec[False])[win])
    legacy_srf = H.estimate_shift(band(ref_nominal)[win], band(spec[True])[win])

    def remaining(dy_, dx_):
        grid = H.shift_cube(enmap, dy_, dx_)
        r = L.reference_on_grid(s2.sel(band=[b]), grid, footprint=True)
        return H.estimate_shift(band(r)[win], band(spec[False])[win], taper=True)

    dy, dx, shift_steps = L.refine_shift(remaining)
    print("shift (px): legacy", legacy, "tapered + refined", (dy, dx), "in", len(shift_steps), "iterations")
    grid_shifted = H.shift_cube(enmap, dy, dx)
    t0, t1 = enmap.rio.transform(recalc=True), grid_shifted.rio.transform(recalc=True)
    moved = ((t1.c - t0.c) / res_m, (t1.f - t0.f) / -res_m)
    assert abs(moved[0] - dx) < 1e-6 and abs(moved[1] - dy) < 1e-6, f"georeference did not move as asked: {moved}"

    # spatial variants of the reference: (footprint, shift)
    ref = {(fp, sh): L.reference_on_grid(s2, grid_shifted if sh else enmap, footprint=fp)
           for fp in (False, True) for sh in (False, True)}
    ref[(True, False)] = ref_nominal

    # one evaluation mask for every configuration: clear in all variants, land in all variants
    mask = np.ones(ok0.shape, bool)
    for r in ref.values():
        for s in spec.values():
            mask &= base_ok(s, r)
        mask &= np.isin(r.scl.values, list(LAND_CLASSES))
    fold = block_folds(*mask.shape, block=args.block, k=args.folds, seed=args.seed)
    scl = ref[(True, True)].scl.values
    print(f"evaluation pixels: {int(mask.sum())} of {mask.size}")

    def run(cfg: L.Config, sub: np.ndarray | None = None) -> dict:
        m = mask if sub is None else mask & sub
        x = spec[cfg.srf].reflectance.values[:, m].astype("float64")
        y = ref[(cfg.footprint, cfg.shift)].reflectance.values[:, m].astype("float64")
        return L.evaluate(x, y, fold[m], radiometric=cfg.radiometric)

    results, per_band = {}, []
    for group, cfgs in (("ladder", L.LADDER), ("leave_one_out", L.leave_one_out())):
        for cfg in cfgs:
            r = run(cfg)
            for i, n in enumerate(names):
                row = {"group": group, "config": cfg.name, "band": n, "wavelength_nm": wl[i],
                       "bias": r["bias"][i], "rmse": r["rmse"][i], "r2": r["r2"][i]}
                if cfg.radiometric:
                    row.update(slope=r["slope"][i], offset=r["offset"][i])
                per_band.append(row)
            results[cfg.name] = {"group": group, **cfg.flags(),
                                 **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}}
            print(f"{cfg.name:22s} rmse {r['rmse_mean']:.4f} ± {r['rmse_mean_fold_std']:.4f}  "
                  f"|bias| {r['bias_abs_mean']:.4f}  sam {r['sam_deg']:.2f}°  n {r['n']}")

    by_class = {}
    for code, label in LAND_CLASSES.items():
        by_class[label] = {}
        for cfg in L.LADDER:
            r = run(cfg, scl == code)
            by_class[label][cfg.name] = {"n": r["n"], "rmse_mean": r["rmse_mean"], "bias_abs_mean": r["bias_abs_mean"],
                                         "sam_deg": r["sam_deg"]}

    # is one global translation enough? tile shifts before and after registration
    valid_before = base_ok(spec[False], ref[(True, False)])
    valid_after = base_ok(spec[False], ref[(True, True)])
    tiles_before = L.local_shifts(band(ref[(True, False)]), band(spec[False]), valid_before)
    tiles_after = L.local_shifts(band(ref[(True, True)]), band(spec[False]), valid_after)
    rdy, rdx = H.estimate_shift(band(ref[(True, True)])[win], band(spec[False])[win], taper=True)

    by, bx = -(-mask.shape[0] // args.block), -(-mask.shape[1] // args.block)
    tile_fold = fold[::args.block, ::args.block]
    split = {
        "name": "ladder-blocks-v1", "kind": "kfold", "unit": f"{args.block}x{args.block} EnMAP pixels ({args.block * res_m:.0f} m)",
        "seed": args.seed, "k": args.folds, "grid_shape": list(mask.shape), "blocks": [int(by), int(bx)],
        "generator": "hsi_harmonise.fusion.block_folds",
        "groups": [{"name": f"fold-{k}", "role": "fold", "count": int((tile_fold == k).sum()),
                    "evaluated_pixels": int((mask & (fold == k)).sum())} for k in range(args.folds)],
    }
    (out / "ladder_blocks.json").write_text(json.dumps(split, indent=1))

    summary = {
        "pair": {"a": enmap.attrs.get("product_id"), "b": s2_id, "a_time": enmap.attrs.get("acquisition_time"),
                 "b_time": items[args.date]["datetime"], "common_bands": names},
        "evaluation": {"n_pixels": int(mask.sum()), "surface": "clear land (S2 SCL vegetation, bare soil), clear in "
                       "every configuration", "split": split["name"]},
        "shift": {"band": b, "dy_px": dy, "dx_px": dx, "dy_m": dy * res_m, "dx_m": dx * res_m,
                  "estimator": "phase correlation, mean removed, Hann taper, iterated to < 0.02 px",
                  "iterations": shift_steps,
                  "legacy_untapered": {"dy_px": legacy[0], "dx_px": legacy[1],
                                       "with_srf_band": {"dy_px": legacy_srf[0], "dx_px": legacy_srf[1]}},
                  "residual_after": {"dy_px": rdy, "dx_px": rdx, "radial_px": float(np.hypot(rdy, rdx))},
                  "window": [int(r0), int(r1), int(c0), int(c1)]},
        "local_shift": {"window_px": 128, "before": L.shift_summary(tiles_before), "after": L.shift_summary(tiles_after)},
        "configs": results,
        "by_class": by_class,
    }
    (out / "ladder.json").write_text(json.dumps(summary, indent=1))
    df = pd.DataFrame(per_band)
    df.to_csv(out / "ladder_per_band.csv", index=False)
    figures(df, summary, tiles_before, tiles_after, out / "figures")
    print("done:", sorted(p.name for p in out.iterdir()))


def figures(df: pd.DataFrame, summary: dict, tiles_before: np.ndarray, tiles_after: np.ndarray, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"0-as-delivered": "#9aa0a6", "1-geometric": "#4e79a7", "2-spectral": "#59a14f", "3-radiometric": "#e15759"}
    cfgs = summary["configs"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.0, 1.9, 1.1]})

    ax = axes[0]
    ladder = [k for k, v in cfgs.items() if v["group"] == "ladder"]
    vals = [cfgs[k]["rmse_mean"] for k in ladder]
    errs = [cfgs[k]["rmse_mean_fold_std"] for k in ladder]
    ax.bar(range(len(ladder)), vals, yerr=errs, color=[colours[k] for k in ladder], capsize=3)
    for i, v in enumerate(vals):
        ax.text(i, v + max(errs) + 0.0006, f"{v:.4f}", ha="center", fontsize=9)
    ax.set_xticks(range(len(ladder)), [k.split("-", 1)[1].replace("-", " ") for k in ladder], rotation=15)
    ax.set_ylabel("cross-sensor RMSE, mean of 12 bands (reflectance)")
    ax.set_title("Alignment ladder (held-out blocks)")
    ax.set_ylim(0, max(vals) * 1.2)

    ax = axes[1]
    for k in ladder:
        d = df[df.config == k]
        ax.plot(range(len(d)), d.rmse.values, "o-", color=colours[k], label=k.split("-", 1)[1].replace("-", " "))
    d0 = df[df.config == ladder[0]]
    ax.set_xticks(range(len(d0)), d0.band.values)
    ax.set_ylabel("RMSE (reflectance)")
    ax.set_title("Per Sentinel-2 band")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=9)

    ax = axes[2]
    full = cfgs["3-radiometric"]["rmse_mean"]
    loo = [k for k, v in cfgs.items() if v["group"] == "leave_one_out"]
    gain = [cfgs[k]["rmse_mean"] - full for k in loo]
    ax.barh(range(len(loo)), gain, color="#4e79a7")
    for i, g in enumerate(gain):
        ax.text(g + max(gain) * 0.02, i, f"+{g:.4f}", va="center", fontsize=9)
    ax.set_yticks(range(len(loo)), [k.replace("all-but-", "without ") for k in loo])
    ax.invert_yaxis()
    ax.set_xlim(0, max(gain) * 1.3)
    ax.set_xlabel("RMSE increase when one fix is removed")
    ax.set_title("What each fix is worth")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("EnMAP vs Sentinel-2, same day — contains modified EnMAP data © DLR 2022 and modified "
                 "Copernicus Sentinel data 2022", fontsize=8, y=0.01, va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(fig_dir / "ladder.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharex=True, sharey=True)
    for ax, tiles, title in ((axes[0], tiles_before, "before registration"), (axes[1], tiles_after, "after registration")):
        if len(tiles):
            ax.quiver(tiles[:, 1], tiles[:, 0], tiles[:, 3], -tiles[:, 2], angles="xy", scale_units="xy", scale=0.012,
                      color="#4e79a7", width=0.006)
            s = L.shift_summary(tiles)
            ax.set_title(f"{title}\nmedian |shift| {s['radial_median']:.2f} px, spread dy {s['dy_spread']:.2f} / dx {s['dx_spread']:.2f} px",
                         fontsize=9)
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_xlabel("column (px)")
    axes[0].set_ylabel("row (px)")
    fig.suptitle("Tile shifts EnMAP → Sentinel-2 (128 px tiles, arrows ×83)", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "ladder_shifts.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
