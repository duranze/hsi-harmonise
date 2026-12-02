#!/usr/bin/env python3
"""Stage 3: do two sensors look alike to a wavelength-aware foundation model?

DOFA embeddings for 224×224-pixel patches (4.5 km at 20 m) of
  A. the CHIME-like EnMAP cube (211 band centres, masked bands dropped),
  B. EnMAP convolved to Sentinel-2 bands (simulated S2),
  C. Sentinel-2 observed on the same day.
Metrics per pair: cosine similarity of matched patches vs. mismatched patches, and
retrieval accuracy (is the nearest neighbour the same location?).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import xarray as xr

from hsi_harmonise import fm
from hsi_harmonise import harmonise as H
from hsi_harmonise.io.s2 import read_s2_zarr

S2B = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--s2-day", required=True)
    ap.add_argument("--srf", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--date", default="2022-08-10")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stride", type=int, default=112)
    args = ap.parse_args()
    run = Path(args.run)

    chime = xr.open_zarr(run / "enmap_chime_s2grid.zarr", consolidated=True).load()
    use = chime.band_status.values == "resampled"
    s2 = read_s2_zarr(args.s2_day, dates=[args.date]).isel(time=0)
    platform = json.loads(xr.open_zarr(args.s2_day, consolidated=True).attrs["items"])[0]["id"][:3]
    sim = H.simulate_s2(chime.isel(band=np.flatnonzero(use)), args.srf, platform=platform)

    A = chime.reflectance.values[use]
    B = sim.reflectance.sel(band=S2B).values
    C = s2.reflectance.sel(band=S2B).values
    C = np.where(s2.quality.values[None] == 0, C, np.nan)
    common = np.isfinite(A).all(0) & np.isfinite(B).all(0) & np.isfinite(C).all(0)
    A, B, C = (np.where(common[None], v, np.nan) for v in (A, B, C))
    wlA = chime.wavelength.values[use]
    wlS2 = s2.reflectance.sel(band=S2B).wavelength.values

    model = fm.load_dofa(args.weights, device=args.device)
    posA, eA = fm.embed(model, A, wlA, stride=args.stride, device=args.device)
    posB, eB = fm.embed(model, B, wlS2, stride=args.stride, device=args.device)
    posC, eC = fm.embed(model, C, wlS2, stride=args.stride, device=args.device)
    assert (posA == posB).all() and (posA == posC).all(), "patch grids differ"
    print("patches", len(posA))

    rng = np.random.default_rng(0)
    perm = rng.permutation(len(posA))
    res = {"n_patches": int(len(posA)), "patch_px": 224, "stride_px": args.stride}
    # raw embeddings, and after removing each sensor's mean embedding (simple domain alignment:
    # a wavelength-conditioned model can still carry a sensor-specific offset)
    for name, (a, b) in {"chime_vs_s2obs": (eA, eC), "s2sim_vs_s2obs": (eB, eC), "chime_vs_s2sim": (eA, eB)}.items():
        res[name] = {}
        for mode, (aa, bb) in {"raw": (a, b), "centered": (a - a.mean(0), b - b.mean(0))}.items():
            res[name][mode] = {
                "cos_matched_mean": float(fm.cosine(aa, bb).mean()),
                "cos_mismatched_mean": float(fm.cosine(aa, bb[perm]).mean()),
                "retrieval_top1": fm.retrieval_accuracy(aa, bb),
            }
    res["sensor_offset_norm_ratio"] = float(np.linalg.norm(eA.mean(0) - eC.mean(0)) / np.linalg.norm(eC - eC.mean(0), axis=1).mean())
    res["chance_retrieval"] = 1.0 / len(posA)
    out = run / "fm"
    out.mkdir(exist_ok=True)
    (out / "dofa_summary.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / "dofa_embeddings.npz", pos=posA, chime=eA, s2sim=eB, s2obs=eC)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
