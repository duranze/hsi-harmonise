#!/usr/bin/env python3
"""Pick the most heterogeneous cropland window on the same-day S2 scene; print its bbox (metres)."""
from __future__ import annotations

import argparse
import json

import numpy as np

from hsi_harmonise.fusion import pick_window
from hsi_harmonise.io.s2 import read_s2_zarr
from hsi_harmonise.temporal import ndvi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s2-day", required=True)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()
    s2 = read_s2_zarr(args.s2_day).isel(time=0)
    nd = ndvi(s2.reflectance.sel(band="B08").values, s2.reflectance.sel(band="B04").values)
    nd[s2.quality.values != 0] = np.nan
    r, c = pick_window(nd, args.size)
    x, y = s2.x.values, s2.y.values
    res = abs(float(x[1] - x[0]))
    bbox = [float(x[c] - res / 2), float(y[r + args.size - 1] - res / 2),
            float(x[c + args.size - 1] + res / 2), float(y[r] + res / 2)]
    print(json.dumps({"row": int(r), "col": int(c), "size": args.size, "bbox": bbox}))


if __name__ == "__main__":
    main()
