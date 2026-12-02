"""Write analysis-ready cubes: chunked Zarr plus a STAC Item describing it.

The STAC Item uses the ``eo`` extension for band metadata (name, centre wavelength,
FWHM) and records each band's status (observed / resampled / inferred / masked) so a
user can tell measured values from model output without opening the data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xarray as xr

from .model import add_provenance


def write_cube(ds: xr.Dataset, path: str | Path, *, item_id: str | None = None,
               chunks: dict | None = None) -> Path:
    """Write ``ds`` to ``<path>`` (Zarr) and ``<path>.stac.json``; return the Zarr path."""
    path = Path(path)
    ds = add_provenance(ds, "write_cube", path=path.name)
    enc_chunks = chunks or {"band": 16, "y": 256, "x": 256}
    out = ds.copy()
    for v in out.data_vars:
        dims = out[v].dims
        out[v].encoding["chunks"] = tuple(min(enc_chunks.get(d, out.sizes[d]), out.sizes[d]) for d in dims)
    for c in ("band", "band_status"):
        if c in out.coords:
            out = out.assign_coords({c: out[c].astype(str)})
    out.to_zarr(path, mode="w", consolidated=True)
    item = stac_item(ds, href=path.name, item_id=item_id or path.stem)
    Path(str(path) + ".stac.json").write_text(json.dumps(item, indent=1))
    return path


def read_cube(path: str | Path) -> xr.Dataset:
    return xr.open_zarr(path, consolidated=True)


def stac_item(ds: xr.Dataset, *, href: str, item_id: str) -> dict:
    """A minimal STAC 1.0 Item with ``eo`` and ``proj`` extensions."""
    bbox, geom, epsg = _footprint(ds)
    when = ds.attrs.get("acquisition_time")
    if "time" in ds.dims:
        t = ds.time.values
        props = {"datetime": None, "start_datetime": _iso(t.min()), "end_datetime": _iso(t.max())}
    else:
        props = {"datetime": when or None}
    bands = [
        {"name": str(b), "center_wavelength": round(float(w) / 1000.0, 6), "full_width_half_max": round(float(f) / 1000.0, 6),
         "hsih:status": str(s)}
        for b, w, f, s in zip(ds.band.values, ds.wavelength.values, ds.fwhm.values, ds.band_status.values)
    ]
    counts = {s: int((ds.band_status.values == s).sum()) for s in np.unique(ds.band_status.values)}
    props.update({
        "platform": ds.attrs.get("sensor", ""),
        "proj:epsg": epsg,
        "hsih:band_status_counts": counts,
        "hsih:provenance": json.loads(ds.attrs.get("provenance", "[]")),
    })
    return {
        "type": "Feature",
        "stac_version": "1.0.0",
        "stac_extensions": [
            "https://stac-extensions.github.io/eo/v1.1.0/schema.json",
            "https://stac-extensions.github.io/projection/v1.1.0/schema.json",
        ],
        "id": item_id,
        "bbox": bbox,
        "geometry": geom,
        "properties": props,
        "assets": {"data": {"href": href, "type": "application/vnd+zarr", "roles": ["data"], "eo:bands": bands}},
        "links": [],
    }


def _iso(t) -> str:
    return np.datetime_as_string(np.datetime64(t, "s")) + "Z"


def _footprint(ds: xr.Dataset):
    x, y = ds.x.values, ds.y.values
    xmin, xmax, ymin, ymax = float(x.min()), float(x.max()), float(y.min()), float(y.max())
    epsg = None
    try:
        crs = ds.rio.crs
        epsg = crs.to_epsg() if crs else None
    except Exception:  # noqa: BLE001  (no CRS attached)
        pass
    if epsg:
        from pyproj import Transformer

        tr = Transformer.from_crs(epsg, 4326, always_xy=True)
        ring = [tr.transform(px, py) for px, py in [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin)]]
    else:
        ring = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin)]
    lons, lats = zip(*ring)
    bbox = [min(lons), min(lats), max(lons), max(lats)]
    return bbox, {"type": "Polygon", "coordinates": [[list(p) for p in ring]]}, epsg
