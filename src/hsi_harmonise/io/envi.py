"""Minimal ENVI header parser (keys we need: geometry, wavelengths, FWHM, gains)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

ENVI_DTYPES = {1: "uint8", 2: "int16", 3: "int32", 4: "float32", 5: "float64", 12: "uint16"}


def parse_envi_header(path: str | Path) -> dict:
    """Parse an ENVI ``.hdr`` into a dict; ``{...}`` lists become lists of strings."""
    text = Path(path).read_text(errors="replace")
    if not text.lstrip().startswith("ENVI"):
        raise ValueError(f"{path} is not an ENVI header")
    out: dict = {}
    for m in re.finditer(r"^\s*([^=\n]+?)\s*=\s*(\{.*?\}|[^\n]*)", text, flags=re.M | re.S):
        key, val = m.group(1).strip().lower(), m.group(2).strip()
        if val.startswith("{"):
            out[key] = [v.strip() for v in val[1:-1].split(",")]
        else:
            out[key] = val
    return out


def floats(hdr: dict, key: str) -> np.ndarray | None:
    v = hdr.get(key)
    return None if v is None else np.array([float(s) for s in v if s != ""])


def read_envi(path_img: str | Path, hdr: dict | None = None) -> np.ndarray:
    """Read an ENVI image into a (bands, lines, samples) array in its native dtype."""
    path_img = Path(path_img)
    hdr = hdr or parse_envi_header(_header_for(path_img))
    nb, nl, ns = int(hdr["bands"]), int(hdr["lines"]), int(hdr["samples"])
    dtype = np.dtype(ENVI_DTYPES[int(hdr["data type"])])
    dtype = dtype.newbyteorder(">" if hdr.get("byte order", "0").strip() == "1" else "<")
    raw = np.memmap(path_img, dtype=dtype, mode="r", offset=int(hdr.get("header offset", 0)))
    il = hdr.get("interleave", "bsq").strip().lower()
    if il == "bsq":
        return raw[: nb * nl * ns].reshape(nb, nl, ns)
    if il == "bil":
        return raw[: nb * nl * ns].reshape(nl, nb, ns).transpose(1, 0, 2)
    if il == "bip":
        return raw[: nb * nl * ns].reshape(nl, ns, nb).transpose(2, 0, 1)
    raise ValueError(f"unknown interleave {il!r}")


def _header_for(path_img: Path) -> Path:
    for cand in (path_img.with_suffix(".hdr"), path_img.with_suffix(".HDR"),
                 Path(str(path_img) + ".hdr")):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"no ENVI header next to {path_img}")


def map_info_transform(hdr: dict) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Pixel-centre x/y coordinates and UTM EPSG code from ``map info``.

    ENVI's reference pixel (1-based) refers to the pixel's upper-left corner.
    """
    mi = hdr["map info"]
    ref_x, ref_y = float(mi[1]), float(mi[2])
    e0, n0, dx, dy = (float(v) for v in mi[3:7])
    ns, nl = int(hdr["samples"]), int(hdr["lines"])
    x = e0 + (np.arange(ns) + 1 - ref_x + 0.5) * dx
    y = n0 - (np.arange(nl) + 1 - ref_y + 0.5) * dy
    epsg = None
    if mi[0].strip().upper() == "UTM":
        zone, hemi = int(mi[7]), mi[8].strip().lower()
        epsg = (32600 if hemi.startswith("n") else 32700) + zone
    return x, y, epsg
