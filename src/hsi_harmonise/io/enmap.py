"""EnMAP L2A reader (DLR product, ENVI BSQ or COG GeoTIFF + METADATA.XML).

The L2A spectral image holds int16 surface reflectance with a per-band gain (0.0001)
and ``-32768`` as nodata. The quality layers (``QL_QUALITY_CLOUD``,
``…_CLOUDSHADOW``, ``…_HAZE``, ``…_CIRRUS``, ``…_SNOW``) are single-band masks on
the same grid; any of them set marks a pixel as not clear.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import xarray as xr

from ..model import add_provenance, make_cube
from .envi import floats, map_info_transform, parse_envi_header, read_envi

QUALITY_LAYERS = ("CLOUD", "CLOUDSHADOW", "HAZE", "CIRRUS", "SNOW")


def find_product(root: str | Path) -> Path:
    """Return the directory that holds ``*-SPECTRAL_IMAGE.*`` (searches below ``root``)."""
    root = Path(root)
    hits = sorted(root.rglob("*SPECTRAL_IMAGE.HDR")) + sorted(root.rglob("*SPECTRAL_IMAGE.hdr"))
    if not hits:
        raise FileNotFoundError(f"no EnMAP SPECTRAL_IMAGE header under {root}")
    return hits[0].parent


def read_metadata(product_dir: Path) -> dict:
    """Acquisition time, solar geometry and cloud cover from ``METADATA.XML``."""
    xmls = list(product_dir.glob("*METADATA.XML"))
    if not xmls:
        return {}
    tree = ET.parse(xmls[0]).getroot()

    def first(tag: str) -> str | None:
        el = tree.find(f".//{tag}")
        return el.text.strip() if el is not None and el.text else None

    def centre(tag: str) -> float | None:
        el = tree.find(f".//{tag}/center")
        return float(el.text) if el is not None and el.text else None

    return {
        "acquisition_time": first("startTime"),
        "sun_elevation_deg": centre("sunElevationAngle"),
        "sun_azimuth_deg": centre("sunAzimuthAngle"),
        "scene_azimuth_deg": centre("sceneAzimuthAngle"),
        "cloud_cover_pct": float(first("cloudCover") or "nan"),
        "product_id": xmls[0].name.replace("-METADATA.XML", ""),
    }


def read_enmap_l2a(root: str | Path, *, window: tuple[slice, slice] | None = None) -> xr.Dataset:
    """Read an EnMAP L2A product into the package data model.

    ``window`` = (row slice, column slice) reads a subset without loading the scene.
    """
    pdir = find_product(root)
    hdr_path = next(pdir.glob("*SPECTRAL_IMAGE.[Hh][Dd][Rr]"))
    hdr = parse_envi_header(hdr_path)
    img_path = next(p for p in pdir.glob("*SPECTRAL_IMAGE.*") if p.suffix.upper() in (".BSQ", ".BIL", ".BIP", ".IMG", ".DAT"))
    raw = read_envi(img_path, hdr)
    rows, cols = window or (slice(None), slice(None))
    dn = np.asarray(raw[:, rows, cols])

    wl, fw = floats(hdr, "wavelength"), floats(hdr, "fwhm")
    gain = floats(hdr, "data gain values")
    offset = floats(hdr, "data offset values")
    gain = gain if gain is not None else np.full(wl.size, 1e-4)
    offset = offset if offset is not None else np.zeros(wl.size)
    nodata = float(hdr.get("data ignore value", "-32768"))
    refl = dn.astype("float32") * gain[:, None, None].astype("float32") + offset[:, None, None].astype("float32")
    refl[dn == nodata] = np.nan

    x, y, epsg = map_info_transform(hdr)
    x, y = x[cols], y[rows]
    quality = _quality(pdir, rows, cols, refl.shape[1:])
    meta = read_metadata(pdir)
    names = [f"enmap_{i + 1:03d}" for i in range(wl.size)]
    ds = make_cube(refl, wavelength=wl, fwhm=fw, names=names, status="observed", x=x, y=y,
                   sensor="EnMAP", crs=f"EPSG:{epsg}" if epsg else None, quality=quality,
                   attrs={k: v for k, v in meta.items() if v is not None})
    return add_provenance(ds, "read_enmap_l2a", source=str(pdir.name), window=str(window))


def _quality(pdir: Path, rows: slice, cols: slice, shape: tuple[int, int]) -> np.ndarray:
    q = np.zeros(shape, dtype="uint8")
    for name in QUALITY_LAYERS:
        hits = list(pdir.glob(f"*QL_QUALITY_{name}.TIF")) + list(pdir.glob(f"*QL_QUALITY_{name}.tif"))
        if not hits:
            continue
        import rasterio

        with rasterio.open(hits[0]) as src:
            m = src.read(1)[rows, cols]
        if m.shape == shape:
            q |= (m > 0).astype("uint8")
    return q


def parse_band_index(name: str) -> int:
    """``enmap_042`` → 41 (0-based)."""
    return int(re.sub(r"\D", "", name)) - 1
