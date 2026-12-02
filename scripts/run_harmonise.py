#!/usr/bin/env python3
"""Stage 1 for one EnMAP scene: co-register, cross-validate against Sentinel-2, build the CHIME-like cube.

Outputs in ``--out``:

* ``shift.json`` — global EnMAP→S2 shift (pixels and metres) from phase correlation on NIR;
* ``s2_comparison.csv`` — per S2 band: simulated (EnMAP ⊗ S2 SRF) vs observed S2 on the same
  day, before and after the shift; bias, RMSE, R², fitted band adjustment;
* ``enmap_chime_s2grid.zarr`` (+ ``.stac.json``) — EnMAP resampled to the CHIME-like grid
  (400–2500 nm, 10 nm) on the S2 20 m grid, with a per-band uncertainty layer;
* ``enmap_s2sim_30m.zarr`` — the simulated S2 cube on the EnMAP grid (input to fusion).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from hsi_harmonise import harmonise as H
from hsi_harmonise import srf
from hsi_harmonise.cube import write_cube
from hsi_harmonise.io.enmap import read_enmap_l2a
from hsi_harmonise.io.s2 import read_s2_zarr
from hsi_harmonise.model import add_provenance


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enmap", required=True)
    ap.add_argument("--s2", required=True)
    ap.add_argument("--srf", required=True, help="ESA S2 SRF xlsx")
    ap.add_argument("--date", required=True, help="S2 date to compare, YYYY-MM-DD")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    enmap = read_enmap_l2a(args.enmap)
    s2 = read_s2_zarr(args.s2, dates=[args.date]).isel(time=0)
    items = {i["datetime"][:10]: i for i in json.loads(read_attrs(args.s2)["items"])}
    s2_id = items[args.date]["id"]
    platform = s2_id[:3]  # "S2A" / "S2B"
    print("S2 scene", s2_id, "platform", platform)

    # 1) simulate S2 from EnMAP with the tabulated SRFs of the right platform
    sim = H.simulate_s2(enmap, args.srf, platform=platform)
    # observed S2 averaged onto the EnMAP 30 m grid (fine → coarse)
    s2_on_enmap = H.to_grid(s2, enmap, "average")

    def clear_mask(sim_ds, obs_ds):
        ok = (enmap.quality.values == 0) & (obs_ds.quality.values == 0)
        ok &= np.isfinite(sim_ds.reflectance.values).all(0) & np.isfinite(obs_ds.reflectance.values).all(0)
        return ok

    # 2) co-registration: NIR (B8A) phase correlation on the central clear block
    ok = clear_mask(sim, s2_on_enmap)
    rows, cols = np.where(ok)
    r0, r1 = np.percentile(rows, [20, 80]).astype(int)
    c0, c1 = np.percentile(cols, [20, 80]).astype(int)
    ref = s2_on_enmap.reflectance.sel(band="B8A").values[r0:r1, c0:c1]
    mov = sim.reflectance.sel(band="B8A").values[r0:r1, c0:c1]
    dy, dx = H.estimate_shift(ref, mov)
    shift = {"dy_px": dy, "dx_px": dx, "dy_m": dy * 30.0, "dx_m": dx * 30.0, "window": [int(r0), int(r1), int(c0), int(c1)]}
    print("shift", shift)
    (out / "shift.json").write_text(json.dumps(shift, indent=1))

    enmap_reg = H.shift_cube(enmap, dy, dx)
    sim_reg = H.to_grid(H.simulate_s2(enmap_reg, args.srf, platform=platform), enmap, "bilinear")
    sim_reg["quality"] = enmap.quality

    # 3) per-band comparison before/after registration.
    # Headline numbers use land only (S2 SCL vegetation / bare soil): water and the Wadden Sea
    # tidal flats change between the S2 (10:36 UTC) and EnMAP (11:24 UTC) overpasses.
    land = np.isin(s2_on_enmap.scl.values, (4, 5))
    rows_out = []
    for label, sim_ds, surface in (("before_shift", sim, "land"), ("after_shift", sim_reg, "land"),
                                   ("after_shift_all_clear", sim_reg, "all_clear")):
        ok = clear_mask(sim_ds, s2_on_enmap)
        if surface == "land":
            ok &= land
        for b in sim.band.values:
            f = H.fit_band(sim_ds.reflectance.sel(band=b).values[ok], s2_on_enmap.reflectance.sel(band=b).values[ok])
            rows_out.append({"stage": label, "surface": surface, "band": str(b),
                             "wavelength_nm": srf.S2_BANDS[str(b)], **f})
    df = pd.DataFrame(rows_out)
    df.to_csv(out / "s2_comparison.csv", index=False)
    print(df[df.stage == "after_shift"][["band", "n", "bias", "rmse", "r2", "slope", "offset"]].round(4).to_string(index=False))
    write_cube(add_provenance(sim_reg, "simulated_s2", s2_scene=s2_id), out / "enmap_s2sim_30m.zarr")
    write_cube(s2_on_enmap, out / "s2_obs_30m.zarr")

    # 4) CHIME-like cube on the S2 20 m grid with per-band uncertainty
    chime = H.resample(enmap_reg, srf.chime_grid())
    noise = H.noise_sigma(H.resample(enmap, srf.chime_grid()))
    after = df[df.stage == "after_shift"]
    harm = np.interp(chime.wavelength.values, after.wavelength_nm.values, after.rmse_adj.values)
    sigma = np.sqrt(noise**2 + harm**2).astype("float32")
    chime_s2 = H.to_grid(chime, s2, "bilinear")
    unc = np.broadcast_to(sigma[:, None, None], chime_s2.reflectance.shape).copy()
    unc[~np.isfinite(chime_s2.reflectance.values)] = np.nan
    chime_s2["uncertainty"] = (chime_s2.reflectance.dims, unc)
    chime_s2.attrs.update({
        "uncertainty_model": "per-band, sqrt(noise^2 + cross-sensor residual^2); noise from adjacent-pixel "
                             "differences (upper bound), residual = RMSE after band adjustment vs same-day S2, "
                             "interpolated between S2 band centres",
        "s2_reference_scene": s2_id,
    })
    write_cube(chime_s2, out / "enmap_chime_s2grid.zarr", item_id="enmap-groningen-20220810-chime")
    pd.DataFrame({"band": chime.band.values, "wavelength": chime.wavelength.values,
                  "status": chime.band_status.values, "noise": noise, "harmonisation": harm,
                  "sigma": sigma}).to_csv(out / "chime_uncertainty.csv", index=False)
    print("done:", sorted(p.name for p in out.iterdir()))


def read_attrs(zarr_path: str) -> dict:
    import xarray as xr

    return dict(xr.open_zarr(zarr_path, consolidated=True).attrs)


if __name__ == "__main__":
    main()
