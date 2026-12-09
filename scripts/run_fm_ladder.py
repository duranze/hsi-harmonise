#!/usr/bin/env python3
"""Does alignment make a foundation model see two sensors as the same place?

For every rung of the alignment ladder, embed the same patches from both sensors with a
pretrained wavelength-conditioned model (DOFA) and ask: is the nearest neighbour of a
patch from sensor A, among all patches of sensor B, the same location?

* same band set — EnMAP brought to the 12 Sentinel-2 bands (as the rung prescribes) vs
  Sentinel-2 observed;
* different band sets — EnMAP on the CHIME-like grid (10 nm bands) vs Sentinel-2
  observed, with and without registration.

Retrieval is reported for raw embeddings and after subtracting each sensor's mean
embedding. The radiometric rung is cross-fitted: every pixel is adjusted with
coefficients fitted on the other spatial folds.

Output: ``<out>/fm_ladder.json`` and ``figures/fm_ladder.png``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

from hsi_harmonise import fm
from hsi_harmonise import harmonise as H
from hsi_harmonise import ladder as L
from hsi_harmonise import srf
from hsi_harmonise.fusion import block_folds
from hsi_harmonise.io.enmap import read_enmap_l2a
from hsi_harmonise.io.s2 import S2_FWHM, read_s2_zarr


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enmap", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--srf", required=True)
    ap.add_argument("--date", required=True)
    ap.add_argument("--ladder", required=True, help="ladder.json from run_ladder.py (for the shift)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stride", type=int, default=112)
    ap.add_argument("--block", type=int, default=32)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)

    enmap = read_enmap_l2a(args.enmap)
    s2 = read_s2_zarr(args.s2, dates=[args.date]).isel(time=0)
    items = {i["datetime"][:10]: i for i in json.loads(xr.open_zarr(args.s2, consolidated=True).attrs["items"])}
    platform = items[args.date]["id"][:3]
    names = [str(b) for b in s2.band.values]
    wl = np.array([srf.S2_BANDS[b] for b in names])
    fw = [S2_FWHM[b] for b in names]
    shift = json.loads(Path(args.ladder).read_text())["shift"]
    dy, dx = shift["dy_px"], shift["dx_px"]
    grid_shifted = H.shift_cube(enmap, dy, dx)

    spec = {False: L.match_bands_by_centre(enmap, names, wl, fw).reflectance.values,
            True: H.simulate_s2(enmap, args.srf, platform=platform, bands=names).reflectance.values}
    ref_ds = {(fp, sh): L.reference_on_grid(s2, grid_shifted if sh else enmap, footprint=fp)
              for fp, sh in ((False, False), (True, True))}
    ref = {k: v.reflectance.values for k, v in ref_ds.items()}
    chime_ds = H.resample(enmap, srf.chime_grid())
    use = chime_ds.band_status.values == "resampled"
    chime, wl_chime = chime_ds.reflectance.values[use], chime_ds.wavelength.values[use]

    # one validity mask for everything that is embedded
    clear = enmap.quality.values == 0
    for v in ref_ds.values():
        clear &= v.quality.values == 0
    valid = clear & np.isfinite(chime).all(0)
    for a in (*spec.values(), *ref.values()):
        valid &= np.isfinite(a).all(0)
    land = valid & np.isin(ref_ds[(True, True)].scl.values, (4, 5))
    fold = block_folds(*valid.shape, block=args.block, k=args.folds, seed=args.seed)

    def crossfit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Adjust ``x`` towards ``y`` per band; each fold uses coefficients from the other folds."""
        adj = np.full_like(x, np.nan)
        for k in range(args.folds):
            tr = land & (fold != k)
            slope, offset = L.fit_linear(x[:, tr].astype("float64"), y[:, tr].astype("float64"))
            te = fold == k
            adj[:, te] = (slope[:, None] * x[:, te] + offset[:, None]).astype("float32")
        return adj

    def masked(a: np.ndarray) -> np.ndarray:
        return np.where(valid[None], a, np.nan)

    same = {
        "0-as-delivered": (spec[False], ref[(False, False)]),
        "1-geometric": (spec[False], ref[(True, True)]),
        "2-spectral": (spec[True], ref[(True, True)]),
        "3-radiometric": (crossfit(spec[True], ref[(True, True)]), ref[(True, True)]),
    }
    diff = {
        "0-as-delivered": (chime, ref[(False, False)]),
        "1-geometric": (chime, ref[(True, True)]),
    }

    model = fm.load_dofa(args.weights, device=args.device)
    cache: dict[int, tuple] = {}

    def emb(a: np.ndarray, wavelengths: np.ndarray):
        key = (id(a), len(wavelengths))
        if key not in cache:
            cache[key] = fm.embed(model, masked(a), wavelengths, stride=args.stride, device=args.device)
        return cache[key]

    rng = np.random.default_rng(0)
    res = {"model": "DOFA ViT-B/16 (MAE weights, torchgeo)", "patch_px": 224, "stride_px": args.stride,
           "shift_px": [dy, dx], "same_bands": {}, "different_bands": {}}
    for group, table, wl_a in (("same_bands", same, wl), ("different_bands", diff, wl_chime)):
        for name, (a, b) in table.items():
            pa, ea = emb(a, wl_a)
            pb, eb = emb(b, wl)
            assert (pa == pb).all(), "patch grids differ"
            perm = rng.permutation(len(pa))
            r = {"n_patches": int(len(pa))}
            for mode, (aa, bb) in {"raw": (ea, eb), "centred": (ea - ea.mean(0), eb - eb.mean(0))}.items():
                r[mode] = {"retrieval_top1": fm.retrieval_accuracy(aa, bb),
                           "retrieval_top1_reverse": fm.retrieval_accuracy(bb, aa),
                           "cos_matched_mean": float(fm.cosine(aa, bb).mean()),
                           "cos_mismatched_mean": float(fm.cosine(aa, bb[perm]).mean())}
            r["sensor_offset_ratio"] = float(np.linalg.norm(ea.mean(0) - eb.mean(0))
                                             / np.linalg.norm(eb - eb.mean(0), axis=1).mean())
            res[group][name] = r
            print(f"{group:16s} {name:16s} n {r['n_patches']:3d}  raw {r['raw']['retrieval_top1']:.3f}  "
                  f"centred {r['centred']['retrieval_top1']:.3f}  offset/spread {r['sensor_offset_ratio']:.2f}")
    res["chance_retrieval"] = 1.0 / res["same_bands"]["0-as-delivered"]["n_patches"]
    (out / "fm_ladder.json").write_text(json.dumps(res, indent=1))
    figure(res, out / "figures" / "fm_ladder.png")


def figure(res: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), gridspec_kw={"width_ratios": [2, 1]}, sharey=True)
    for ax, group, title in ((axes[0], "same_bands", "Same band set (12 Sentinel-2 bands)"),
                             (axes[1], "different_bands", "Different band sets (CHIME-like vs S2)")):
        names = list(res[group])
        x = np.arange(len(names))
        raw = [res[group][n]["raw"]["retrieval_top1"] for n in names]
        cen = [res[group][n]["centred"]["retrieval_top1"] for n in names]
        ax.bar(x - 0.2, raw, 0.38, color="#4e79a7", label="raw embeddings")
        ax.bar(x + 0.2, cen, 0.38, color="#f28e2b", label="per-sensor mean removed")
        for xi, v in zip(np.concatenate([x - 0.2, x + 0.2]), raw + cen):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
        ax.axhline(res["chance_retrieval"], color="#9aa0a6", ls="--", lw=1)
        ax.set_xticks(x, [n.split("-", 1)[1].replace("-", " ") for n in names])
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.12)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("same-place retrieval, top-1")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(f"{res['model']}: EnMAP vs Sentinel-2 patches, same day (dashed = chance)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
