#!/usr/bin/env python3
"""Fetch a clipped Sentinel-2 L2A time series for an AOI from Microsoft Planetary Computer.

Runs on a download node in Europe (no account needed: the ``planetary-computer``
package fetches an anonymous SAS token). Output: one Zarr store with dims
``(time, band, y, x)``, int16 reflectance (scale 1e-4, offset handled per the
processing baseline), plus the SCL scene-classification layer, on a fixed UTM grid.

Example (Groningen EnMAP footprint, EPSG:32632, 20 m grid)::

    python3 fetch_s2.py --bbox 315705 5903895 355755 5942535 --epsg 32632 \
        --start 2022-03-01 --end 2022-10-31 --max-cloud 40 --res 20 --tile 32ULE --out s2_groningen_2022.zarr
"""
from __future__ import annotations

import argparse
import json
import sys

BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                    help="AOI in the target projection (metres)")
    ap.add_argument("--epsg", type=int, required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--max-cloud", type=float, default=40.0, help="tile-level eo:cloud_cover upper bound (%%)")
    ap.add_argument("--res", type=float, default=20.0)
    ap.add_argument("--tile", help="restrict to one MGRS tile, e.g. 32ULE")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true", help="list matching items only")
    ap.add_argument("--workers", type=int, default=8,
                    help="parallel COG reads (keep low behind a proxy)")
    args = ap.parse_args(argv)

    import os

    # Remote COG reads: never hang forever on a stalled connection; retry transient errors.
    for k, v in {"GDAL_HTTP_TIMEOUT": "60", "GDAL_HTTP_CONNECTTIMEOUT": "20", "GDAL_HTTP_MAX_RETRY": "8",
                 "GDAL_HTTP_RETRY_DELAY": "3", "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR"}.items():
        os.environ.setdefault(k, v)
    import planetary_computer
    import pystac_client
    from pyproj import Transformer

    xmin, ymin, xmax, ymax = args.bbox
    to_ll = Transformer.from_crs(args.epsg, 4326, always_xy=True)
    lons, lats = zip(*(to_ll.transform(x, y) for x, y in [(xmin, ymin), (xmin, ymax), (xmax, ymin), (xmax, ymax)]))
    bbox_ll = [min(lons), min(lats), max(lons), max(lats)]

    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox_ll,
        datetime=f"{args.start}/{args.end}",
        query={"eo:cloud_cover": {"lt": args.max_cloud}},
    )
    items = list(search.items())
    if args.tile:
        items = [it for it in items if it.properties.get("s2:mgrs_tile") == args.tile]
    # Planetary Computer keeps reprocessed copies (e.g. baselines 04.00 and 05.10): keep the newest per day+tile.
    newest: dict[tuple[str, str], object] = {}
    for it in items:
        key = (it.datetime.date().isoformat(), it.properties.get("s2:mgrs_tile", ""))
        cur = newest.get(key)
        if cur is None or float(it.properties.get("s2:processing_baseline", "0")) > float(
                cur.properties.get("s2:processing_baseline", "0")):
            newest[key] = it
    items = sorted(newest.values(), key=lambda it: it.datetime)
    listing = [
        {"id": it.id, "datetime": it.datetime.isoformat(), "cloud": it.properties.get("eo:cloud_cover"),
         "tile": it.properties.get("s2:mgrs_tile"), "baseline": it.properties.get("s2:processing_baseline")}
        for it in items
    ]
    print(json.dumps({"bbox_ll": bbox_ll, "n_items": len(items), "items": listing}, indent=1))
    if args.dry_run or not items:
        return 0

    import numpy as np
    import odc.stac
    from odc.geo.geobox import GeoBox

    geobox = GeoBox.from_bbox((xmin, ymin, xmax, ymax), crs=f"EPSG:{args.epsg}", resolution=args.res)
    ds = odc.stac.load(
        items,
        bands=BANDS + ["SCL"],
        geobox=geobox,
        groupby="solar_day",  # mosaic same-day tiles
        resampling={"SCL": "nearest", "*": "bilinear"},
        chunks={"x": 1024, "y": 1024},
        fail_on_error=False,
    )
    # Processing baseline >= 04.00 adds a +1000 DN offset to L2A reflectance; remove it so scale is 1e-4 throughout.
    baselines = {it.datetime.date().isoformat(): float(it.properties.get("s2:processing_baseline", "0")) for it in items}
    offsets = np.array([1000 if baselines.get(str(t)[:10], 0) >= 4.0 else 0 for t in ds.time.values], dtype="int16")
    for b in BANDS:
        v = ds[b].astype("int16")
        off = offsets[:, None, None]
        ds[b] = (v - off).where(v > 0, 0).astype("int16")  # 0 = nodata
    ds.attrs.update({
        "source": "Microsoft Planetary Computer sentinel-2-l2a",
        "reflectance_scale": 1e-4,
        "nodata": 0,
        "offset_removed": "1000 DN for processing baseline >= 04.00",
        "items": json.dumps(listing),
    })
    for v in ds.data_vars:
        ds[v].attrs.pop("nodata", None)
    import dask

    with dask.config.set(scheduler="threads", num_workers=args.workers):
        ds.to_zarr(args.out, mode="w", consolidated=True)
    print(f"wrote {args.out}: {dict(ds.sizes)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
