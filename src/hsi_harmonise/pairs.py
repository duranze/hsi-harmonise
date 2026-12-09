"""Cross-sensor pair finder: same ground, two sensors, short time gap.

Lists scenes from public catalogues (no account needed), then pairs them locally by
acquisition time and footprint overlap.

* Catalogues: DLR EOC STAC (EnMAP L2A, DESIS L2A), NASA CMR (EMIT L2A reflectance,
  versions 001 and 002), Element84 Earth Search STAC (Sentinel-2 L2A).
* :class:`CatalogueClient` — sequential GETs with a descriptive generic User-Agent,
  retry with backoff on 429/5xx, an on-disk cache of trimmed responses and a hard cap on
  the number of network requests per run (:class:`RequestCapReached`).
* :func:`intersection_area` — Sutherland–Hodgman clipping of two convex footprints in a
  local equirectangular projection centred on the pair (non-convex rings are replaced by
  their convex hull, see :func:`prepare_ring`).
* :func:`find_pairs` — time-gap window search + cloud and overlap filters + tiering.

Standard library only (numpy is not needed), so it runs with a bare interpreter.
"""
from __future__ import annotations

import bisect
import hashlib
import http.client
import json
import math
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator

USER_AGENT = "pair-finder/0.1 (python-urllib)"
EARTH_RADIUS_KM = 6371.0088

DLR_STAC = "https://geoservice.dlr.de/eoc/ogc/stac/v1"
EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"
CMR = "https://cmr.earthdata.nasa.gov/search"
EMIT_COLLECTIONS = {"001": "C2408750690-LPCLOUD", "002": "C4079844428-LPCLOUD"}

TIERS = ((60.0, "≤1h"), (360.0, "≤6h"), (1440.0, "≤24h"))

Point = tuple[float, float]


# ---------------------------------------------------------------------------- scenes

@dataclass
class Scene:
    """One catalogue entry, reduced to what pairing needs."""

    sensor: str
    id: str
    datetime: datetime  # acquisition time used for the gap (catalogue ``datetime`` or mid-time)
    footprint: list[Point]  # outer ring, lon/lat, open (first point not repeated)
    cloud: float | None = None
    sun_elevation: float | None = None
    sun_azimuth: float | None = None
    view_angle: float | None = None
    view_angle_kind: str = ""
    across_off_nadir: float | None = None
    along_off_nadir: float | None = None
    datatake: str = ""
    version: str = ""
    catalogue: str = ""
    dedup_key: str = ""
    rank: tuple = ()  # higher wins among scenes sharing a dedup_key
    extra: dict = field(default_factory=dict)


def parse_time(s: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp (``Z`` or offset, any fractional digits)."""
    s = s.strip().replace("Z", "+00:00")
    m = re.match(r"^(.*T\d\d:\d\d:\d\d)(\.\d+)?(.*)$", s)
    if m and m.group(2):  # fromisoformat wants at most 6 fractional digits on older Pythons
        s = m.group(1) + m.group(2)[:7].ljust(7, "0") + m.group(3)
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def fmt_time(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _f(x) -> float | None:
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _geojson_ring(geom: dict | None) -> list[Point]:
    """Outer ring of a Polygon; all vertices of a MultiPolygon (hulled later)."""
    if not geom:
        return []
    if geom.get("type") == "Polygon":
        pts = geom["coordinates"][0]
    elif geom.get("type") == "MultiPolygon":
        pts = [p for poly in geom["coordinates"] for p in poly[0]]
    else:
        return []
    ring = [(float(p[0]), float(p[1])) for p in pts]
    if len(ring) > 1 and ring[0] == ring[-1]:
        ring = ring[:-1]
    return ring


def off_nadir(across: float | None, along: float | None) -> float | None:
    """Total off-nadir angle (deg) from across- and along-track components."""
    if across is None or along is None:
        return None
    t = math.hypot(math.tan(math.radians(across)), math.tan(math.radians(along)))
    return math.degrees(math.atan(t))


def scene_from_enmap(feat: dict) -> Scene:
    """DLR STAC ``ENMAP_HSI_L2A`` feature → :class:`Scene`."""
    p = feat["properties"]
    across, along = _f(p.get("enmap:acrossOffNadirAngle")), _f(p.get("enmap:alongOffNadirAngle"))
    dt_id, tile = str(p.get("enmap:datatakeID", "")), str(p.get("enmap:tileID", ""))
    version = str(p.get("version", ""))
    return Scene(
        sensor="enmap", id=feat["id"], datetime=parse_time(p["datetime"]),
        footprint=_geojson_ring(feat.get("geometry")), cloud=_f(p.get("eo:cloud_cover")),
        sun_elevation=_f(p.get("view:sun_elevation")), sun_azimuth=_f(p.get("view:sun_azimuth")),
        view_angle=off_nadir(across, along), view_angle_kind="off_nadir" if across is not None else "",
        across_off_nadir=across, along_off_nadir=along, datatake=dt_id, version=version,
        catalogue="DLR-EOC-STAC:ENMAP_HSI_L2A",
        dedup_key=f"enmap:{dt_id}:{tile}" if dt_id else f"enmap:{feat['id']}",
        rank=(version, str(p.get("enmap:processingDate", ""))),
        extra={"overall_quality": p.get("enmap:overallQuality"),
               "geometric_rmse_m": p.get("card4l:geometric_accuracy_radial_rmse")},
    )


def scene_from_desis(feat: dict) -> Scene:
    """DLR STAC ``DESIS_HSI_L2A`` feature → :class:`Scene` (view angle = scene incidence)."""
    p = feat["properties"]
    dt_id, tile = str(p.get("desis:datatakeID", "")), str(p.get("desis:tileID", ""))
    version = str(p.get("processing:version", ""))
    inc = _f(p.get("desis:sceneIncidenceAngle"))
    return Scene(
        sensor="desis", id=feat["id"], datetime=parse_time(p["datetime"]),
        footprint=_geojson_ring(feat.get("geometry")), cloud=_f(p.get("eo:cloud_cover")),
        sun_elevation=_f(p.get("view:sun_elevation")), sun_azimuth=_f(p.get("view:sun_azimuth")),
        view_angle=inc, view_angle_kind="incidence" if inc is not None else "",
        datatake=dt_id, version=version, catalogue="DLR-EOC-STAC:DESIS_HSI_L2A",
        dedup_key=f"desis:{dt_id}:{tile}" if dt_id else f"desis:{feat['id']}",
        rank=(version, str(p.get("processing:datetime", ""))),
    )


def scene_from_s2(feat: dict) -> Scene:
    """Earth Search ``sentinel-2-l2a`` feature → :class:`Scene` (no view angles in this catalogue)."""
    p = feat["properties"]
    tile = str(p.get("grid:code", "")).replace("MGRS-", "")
    dt = parse_time(p["datetime"])
    baseline = str(p.get("s2:processing_baseline", ""))
    return Scene(
        sensor="s2", id=feat["id"], datetime=dt, footprint=_geojson_ring(feat.get("geometry")),
        cloud=_f(p.get("eo:cloud_cover")), sun_elevation=_f(p.get("view:sun_elevation")),
        sun_azimuth=_f(p.get("view:sun_azimuth")), datatake=str(p.get("s2:datatake_id", "")),
        version=baseline, catalogue="EarthSearch-STAC:sentinel-2-l2a",
        dedup_key=f"s2:{p.get('platform', '')}:{tile}:{dt.date().isoformat()}",
        rank=(int(_f(p.get("s2:sequence")) or 0), baseline, str(p.get("updated", ""))),
        extra={"tile": tile},
    )


_EMIT_TS = re.compile(r"_(\d{8}T\d{6})")


def scene_from_emit(item: dict) -> Scene:
    """CMR UMM-G EMIT L2A reflectance granule → :class:`Scene`.

    Time = midpoint of the granule's temporal range. Sun elevation = 90° − ``SOLAR_ZENITH``.
    CMR carries no view-angle attribute for EMIT, so that column stays empty.
    """
    u = item["umm"]
    rng = u["TemporalExtent"]["RangeDateTime"]
    t0, t1 = parse_time(rng["BeginningDateTime"]), parse_time(rng["EndingDateTime"])
    attrs = {a["Name"]: (a.get("Values") or [None])[0] for a in u.get("AdditionalAttributes", [])}
    polys = u["SpatialExtent"]["HorizontalSpatialDomain"]["Geometry"].get("GPolygons", [])
    ring: list[Point] = []
    for gp in polys:
        ring += [(float(q["Longitude"]), float(q["Latitude"])) for q in gp["Boundary"]["Points"]]
    if len(polys) == 1 and len(ring) > 1 and ring[0] == ring[-1]:
        ring = ring[:-1]
    sza = _f(attrs.get("SOLAR_ZENITH"))
    ver = str(u.get("CollectionReference", {}).get("Version", ""))
    ur = u["GranuleUR"]
    m = _EMIT_TS.search(ur)
    return Scene(
        sensor="emit", id=ur, datetime=t0 + (t1 - t0) / 2, footprint=ring,
        cloud=_f(u.get("CloudCover")), sun_elevation=None if sza is None else 90.0 - sza,
        sun_azimuth=_f(attrs.get("SOLAR_AZIMUTH")),
        datatake=f"{attrs.get('ORBIT', '')}_{attrs.get('SCENE', '')}".strip("_"),
        version=f"{ver}/{u.get('PGEVersionClass', {}).get('PGEVersion', '')}".rstrip("/"),
        catalogue=f"NASA-CMR:{item.get('meta', {}).get('collection-concept-id', '')}",
        dedup_key=f"emit:{m.group(1) if m else ur}", rank=(ver,),
    )


def dedup(scenes: Iterable[Scene]) -> list[Scene]:
    """Keep one scene per ``dedup_key`` (the highest ``rank``), then sort by time.

    Removes repeats across pages/months, reprocessed versions of the same tile and, for
    EMIT, the same acquisition published in both collection versions (002 wins).
    """
    best: dict[str, Scene] = {}
    for s in scenes:
        k = s.dedup_key or f"{s.sensor}:{s.id}"
        if k not in best or s.rank > best[k].rank:
            best[k] = s
    return sorted(best.values(), key=lambda s: (s.datetime, s.id))


# ---------------------------------------------------------------------------- geometry

def to_local(ring: Iterable[Point], lon0: float, lat0: float) -> list[Point]:
    """Lon/lat → km in an equirectangular projection centred on ``(lon0, lat0)``."""
    k = math.pi / 180.0 * EARTH_RADIUS_KM
    c = math.cos(math.radians(lat0))
    out = []
    for lon, lat in ring:
        dl = (lon - lon0 + 180.0) % 360.0 - 180.0
        out.append((dl * k * c, (lat - lat0) * k))
    return out


def from_local(p: Point, lon0: float, lat0: float) -> Point:
    k = math.pi / 180.0 * EARTH_RADIUS_KM
    return (lon0 + p[0] / (k * math.cos(math.radians(lat0))), lat0 + p[1] / k)


def signed_area(ring: list[Point]) -> float:
    """Shoelace area; positive for counter-clockwise rings."""
    n = len(ring)
    return 0.5 * sum(ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1]
                     for i in range(n))


def centroid(ring: list[Point]) -> Point:
    a = signed_area(ring)
    n = len(ring)
    if abs(a) < 1e-12:
        return (sum(p[0] for p in ring) / n, sum(p[1] for p in ring) / n)
    cx = cy = 0.0
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        w = x0 * y1 - x1 * y0
        cx += (x0 + x1) * w
        cy += (y0 + y1) * w
    return (cx / (6 * a), cy / (6 * a))


def convex_hull(points: Iterable[Point]) -> list[Point]:
    """Andrew's monotone chain; counter-clockwise, no repeated end point."""
    pts = sorted(set(points))
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Point] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[Point] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def is_convex(ring: list[Point], tol: float = 1e-9) -> bool:
    n = len(ring)
    if n < 3:
        return False
    sign = 0
    for i in range(n):
        a, b, c = ring[i], ring[(i + 1) % n], ring[(i + 2) % n]
        z = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(z) <= tol:
            continue
        s = 1 if z > 0 else -1
        if sign and s != sign:
            return False
        sign = s
    return sign != 0


def prepare_ring(ring: list[Point]) -> tuple[list[Point], bool]:
    """Counter-clockwise convex ring; returns ``(ring, hull_used)``.

    Collinear/duplicate vertices are tolerated; a genuinely non-convex ring (or a
    MultiPolygon's vertex cloud) is replaced by its convex hull.
    """
    r = [p for i, p in enumerate(ring) if i == 0 or p != ring[i - 1]]
    if len(r) > 1 and r[0] == r[-1]:
        r = r[:-1]
    if is_convex(r):
        return (r if signed_area(r) > 0 else r[::-1]), False
    return convex_hull(r), True


def clip_convex(subject: list[Point], clip: list[Point]) -> list[Point]:
    """Sutherland–Hodgman: ``subject`` clipped by convex counter-clockwise ``clip``."""
    out = list(subject)
    n = len(clip)
    for i in range(n):
        if not out:
            break
        a, b = clip[i], clip[(i + 1) % n]

        def inside(p, a=a, b=b):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

        def cut(p, q, a=a, b=b):
            dx, dy = q[0] - p[0], q[1] - p[1]
            ex, ey = b[0] - a[0], b[1] - a[1]
            den = dx * ey - dy * ex
            t = ((a[0] - p[0]) * ey - (a[1] - p[1]) * ex) / den
            return (p[0] + t * dx, p[1] + t * dy)

        inp, out = out, []
        for j in range(len(inp)):
            cur, prev = inp[j], inp[j - 1]
            if inside(cur):
                if not inside(prev):
                    out.append(cut(prev, cur))
                out.append(cur)
            elif inside(prev):
                out.append(cut(prev, cur))
    return out


@dataclass
class Overlap:
    area_km2: float
    area_a_km2: float
    area_b_km2: float
    fraction: float  # intersection / smaller footprint
    centroid: Point  # lon, lat
    hull_used: bool


def intersection_area(ring_a: list[Point], ring_b: list[Point]) -> Overlap | None:
    """Overlap of two lon/lat footprints, or ``None`` when they do not intersect."""
    if len(ring_a) < 3 or len(ring_b) < 3:
        return None
    # projection centre = centre of the joint bounding box (longitudes unwrapped around ring_a)
    lon_ref = ring_a[0][0]
    lons = [((p[0] - lon_ref + 180) % 360 - 180) + lon_ref for p in ring_a + ring_b]
    lats = [p[1] for p in ring_a + ring_b]
    lon0, lat0 = (min(lons) + max(lons)) / 2, (min(lats) + max(lats)) / 2
    a, ha = prepare_ring(to_local(ring_a, lon0, lat0))
    b, hb = prepare_ring(to_local(ring_b, lon0, lat0))
    if len(a) < 3 or len(b) < 3:
        return None
    inter = clip_convex(a, b)
    if len(inter) < 3:
        return None
    area = abs(signed_area(inter))
    if area <= 0:
        return None
    aa, ab = abs(signed_area(a)), abs(signed_area(b))
    c = from_local(centroid(inter), lon0, lat0)
    return Overlap(area, aa, ab, area / min(aa, ab), ((c[0] + 180) % 360 - 180, c[1]), ha or hb)


def _bbox(ring: list[Point]) -> tuple[float, float, float, float]:
    xs, ys = [p[0] for p in ring], [p[1] for p in ring]
    return min(xs), min(ys), max(xs), max(ys)


def _bbox_hit(a, b) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


# ---------------------------------------------------------------------------- pairing

def tier_of(gap_minutes: float) -> str | None:
    g = abs(gap_minutes)
    for lim, name in TIERS:
        if g <= lim:
            return name
    return None


def site_key(lon: float, lat: float, step: float = 0.25) -> str:
    """Overlap centroid snapped to a ``step``-degree grid, e.g. ``E005.25_N52.75``."""
    lo, la = round(lon / step) * step, round(lat / step) * step
    return f"{'E' if lo >= 0 else 'W'}{abs(lo):06.2f}_{'N' if la >= 0 else 'S'}{abs(la):05.2f}"


def cloud_ok(s: Scene, max_cloud: float | None) -> bool:
    return max_cloud is None or s.cloud is None or s.cloud <= max_cloud


@dataclass
class Pair:
    a: Scene
    b: Scene
    gap_minutes: float  # b − a
    tier: str
    overlap: Overlap

    @property
    def site(self) -> str:
        return site_key(*self.overlap.centroid)


def find_pairs(scenes_a: list[Scene], scenes_b: list[Scene], max_gap_hours: float = 24.0,
               max_cloud: float | None = 20.0, min_overlap: float = 0.25) -> list[Pair]:
    """All (a, b) with |Δt| ≤ ``max_gap_hours``, both clouds ≤ ``max_cloud`` (when known)
    and overlap fraction ≥ ``min_overlap``. Sorted by (time of a, id a, id b)."""
    max_gap = timedelta(hours=max_gap_hours)
    bs = sorted((s for s in scenes_b if cloud_ok(s, max_cloud) and len(s.footprint) >= 3),
                key=lambda s: s.datetime)
    bt = [s.datetime for s in bs]
    bbox_b = [_bbox(s.footprint) for s in bs]
    out: list[Pair] = []
    for a in scenes_a:
        if not cloud_ok(a, max_cloud) or len(a.footprint) < 3:
            continue
        box_a = _bbox(a.footprint)
        lo = bisect.bisect_left(bt, a.datetime - max_gap)
        hi = bisect.bisect_right(bt, a.datetime + max_gap)
        for j in range(lo, hi):
            if not _bbox_hit(box_a, bbox_b[j]):
                continue
            ov = intersection_area(a.footprint, bs[j].footprint)
            if ov is None or ov.fraction < min_overlap:
                continue
            gap = (bs[j].datetime - a.datetime).total_seconds() / 60.0
            tier = tier_of(gap)
            if tier is None:
                continue
            out.append(Pair(a, bs[j], gap, tier, ov))
    out.sort(key=lambda p: (p.a.datetime, p.a.id, p.b.id))
    return out


CSV_COLUMNS = [
    "pair_id", "sensor_a", "id_a", "datetime_a", "catalogue_a", "version_a", "datatake_a",
    "sensor_b", "id_b", "datetime_b", "catalogue_b", "version_b", "datatake_b",
    "gap_minutes", "tier", "overlap_km2", "overlap_fraction", "area_a_km2", "area_b_km2",
    "cloud_a", "cloud_b", "sun_elevation_a", "sun_elevation_b", "sun_azimuth_a", "sun_azimuth_b",
    "view_angle_a", "view_angle_kind_a", "view_angle_b", "view_angle_kind_b",
    "across_off_nadir_a", "along_off_nadir_a", "centroid_lon", "centroid_lat", "site", "hull_used",
]


def _r(x: float | None, nd: int) -> str | float:
    return "" if x is None else round(x, nd)


def pair_rows(pairs: list[Pair], prefix: str) -> list[dict]:
    """CSV-ready dicts, ``pair_id`` = ``<prefix>-00001`` … in the order of ``pairs``."""
    rows = []
    for i, p in enumerate(pairs, 1):
        a, b, ov = p.a, p.b, p.overlap
        rows.append({
            "pair_id": f"{prefix}-{i:05d}",
            "sensor_a": a.sensor, "id_a": a.id, "datetime_a": fmt_time(a.datetime),
            "catalogue_a": a.catalogue, "version_a": a.version, "datatake_a": a.datatake,
            "sensor_b": b.sensor, "id_b": b.id, "datetime_b": fmt_time(b.datetime),
            "catalogue_b": b.catalogue, "version_b": b.version, "datatake_b": b.datatake,
            "gap_minutes": round(p.gap_minutes, 1), "tier": p.tier,
            "overlap_km2": round(ov.area_km2, 1), "overlap_fraction": round(ov.fraction, 3),
            "area_a_km2": round(ov.area_a_km2, 1), "area_b_km2": round(ov.area_b_km2, 1),
            "cloud_a": _r(a.cloud, 2), "cloud_b": _r(b.cloud, 2),
            "sun_elevation_a": _r(a.sun_elevation, 2), "sun_elevation_b": _r(b.sun_elevation, 2),
            "sun_azimuth_a": _r(a.sun_azimuth, 2), "sun_azimuth_b": _r(b.sun_azimuth, 2),
            "view_angle_a": _r(a.view_angle, 2), "view_angle_kind_a": a.view_angle_kind,
            "view_angle_b": _r(b.view_angle, 2), "view_angle_kind_b": b.view_angle_kind,
            "across_off_nadir_a": _r(a.across_off_nadir, 3),
            "along_off_nadir_a": _r(a.along_off_nadir, 3),
            "centroid_lon": round(ov.centroid[0], 4), "centroid_lat": round(ov.centroid[1], 4),
            "site": p.site, "hull_used": int(ov.hull_used),
        })
    return rows


def candidate_score(row: dict) -> tuple:
    """Lower is better: tier, then worse cloud of the two (unknown = 100), then larger
    overlap fraction, then smaller |gap|."""
    order = {name: i for i, (_, name) in enumerate(TIERS)}
    clouds = [100.0 if row[k] == "" else float(row[k]) for k in ("cloud_a", "cloud_b")]
    return (order[row["tier"]], round(max(clouds)), -round(float(row["overlap_fraction"]), 2),
            abs(float(row["gap_minutes"])))


def best_candidates(rows: list[dict], n: int = 15) -> list[dict]:
    """Top ``n`` rows by :func:`candidate_score`, at most one per site and one per
    acquisition event (A datatake × B scene), so neighbouring tiles of one datatake
    paired with the same B scene count once."""
    seen, out = set(), []
    for r in sorted(rows, key=candidate_score):
        event = (r["datatake_a"] or r["id_a"], r["id_b"])
        if r["site"] in seen or event in seen:
            continue
        seen |= {r["site"], event}
        out.append(r)
        if len(out) == n:
            break
    return out


def summarise(rows: list[dict]) -> dict:
    """Pairs and distinct sites per tier (exclusive and cumulative), gap distribution."""
    out: dict = {"n_pairs": len(rows), "pairs_per_tier": {}, "sites_per_tier": {},
                 "sites_cumulative": {}, "datatakes_a_per_tier": {}}
    cum: set = set()
    for _, name in TIERS:
        sub = [r for r in rows if r["tier"] == name]
        out["pairs_per_tier"][name] = len(sub)
        out["sites_per_tier"][name] = len({r["site"] for r in sub})
        out["datatakes_a_per_tier"][name] = len({r["datatake_a"] for r in sub})
        cum |= {r["site"] for r in sub}
        out["sites_cumulative"][name] = len(cum)
    gaps = [float(r["gap_minutes"]) for r in rows]
    absg = [abs(g) for g in gaps]
    out["gap_minutes"] = ({"signed_min": min(gaps), "signed_median": statistics.median(gaps),
                           "signed_max": max(gaps), "abs_min": min(absg),
                           "abs_median": statistics.median(absg), "abs_max": max(absg)}
                          if gaps else None)
    return out


# ---------------------------------------------------------------------------- catalogue I/O

class RequestCapReached(RuntimeError):
    """The per-run cap on network requests was hit; the listing is incomplete."""


def _trim_stac(body: dict) -> dict:
    keep = ("type", "id", "collection", "geometry", "bbox", "properties")
    return {"numberMatched": body.get("numberMatched"), "numberReturned": body.get("numberReturned"),
            "links": [l for l in body.get("links", []) if l.get("rel") == "next"],
            "features": [{k: f[k] for k in keep if k in f} for f in body.get("features", [])]}


def _trim_cmr(body: dict) -> dict:
    keep = ("GranuleUR", "TemporalExtent", "SpatialExtent", "CloudCover", "AdditionalAttributes",
            "CollectionReference", "PGEVersionClass")
    return {"hits": body.get("hits"),
            "items": [{"meta": {k: it.get("meta", {}).get(k)
                                for k in ("concept-id", "native-id", "collection-concept-id")},
                       "umm": {k: it["umm"][k] for k in keep if k in it.get("umm", {})}}
                      for it in body.get("items", [])]}


class CatalogueClient:
    """Sequential, cached, rate-limited JSON GETs.

    Only network requests count towards ``max_requests``; cache hits are free. Responses
    are trimmed (assets, links, checksums dropped) before they are written to the cache.
    """

    def __init__(self, cache_dir: str | Path | None = None, max_requests: int = 3000,
                 pause: float = 0.25, timeout: float = 120.0, retries: int = 6,
                 user_agent: str = USER_AGENT, log: Callable[[str], None] | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_requests, self.pause, self.timeout, self.retries = max_requests, pause, timeout, retries
        self.user_agent = user_agent
        self.n_requests = self.n_cache_hits = self.n_retries = 0
        self.log = log or (lambda msg: None)

    def _cache_path(self, url: str, headers: dict) -> Path | None:
        if not self.cache_dir:
            return None
        key = hashlib.sha1((url + json.dumps(headers, sort_keys=True)).encode()).hexdigest()
        return self.cache_dir / f"{key}.json"

    def get(self, url: str, trim: Callable[[dict], dict], headers: dict | None = None,
            keep_headers: tuple[str, ...] = ()) -> tuple[dict, dict]:
        """Return ``(trimmed_body, kept_response_headers)``."""
        headers = headers or {}
        path = self._cache_path(url, headers)
        if path and path.exists():
            self.n_cache_hits += 1
            rec = json.loads(path.read_text())
            return rec["body"], rec["headers"]
        if self.n_requests >= self.max_requests:
            raise RequestCapReached(f"request cap {self.max_requests} reached")
        delay = 2.0
        for attempt in range(self.retries + 1):
            self.n_requests += 1
            # no Accept header: DLR's STAC answers 500 to "Accept: application/json"
            req = urllib.request.Request(url, headers={"User-Agent": self.user_agent, **headers})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read()
                    kept = {h: resp.headers.get(h) for h in keep_headers}
                break
            except urllib.error.HTTPError as e:
                retry_after = _f(e.headers.get("Retry-After")) if e.headers else None
                if e.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    raise
                wait, reason = retry_after or delay, f"HTTP {e.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as e:
                if attempt == self.retries:
                    raise
                wait, reason = delay, type(e).__name__
            self.n_retries += 1
            self.log(f"retry {attempt + 1} in {wait:.0f}s ({reason}): {url[:120]}")
            time.sleep(wait)
            delay = min(delay * 2, 120.0)
            if self.n_requests >= self.max_requests:
                raise RequestCapReached(f"request cap {self.max_requests} reached during retries")
        body = trim(json.loads(raw))
        if path:
            path.write_text(json.dumps({"url": url, "headers": kept, "body": body}))
        time.sleep(self.pause)
        return body, kept


def _q(s: str) -> str:
    return urllib.parse.quote(s, safe=",:/")


def stac_features(client: CatalogueClient, base: str, collection: str,
                  bbox: tuple[float, float, float, float], start: datetime, end: datetime,
                  limit: int = 500) -> list[dict]:
    """All features of ``collection`` intersecting ``bbox`` in ``[start, end]`` (GET + ``next``)."""
    url = (f"{base}/collections/{collection}/items?bbox={','.join(f'{v:g}' for v in bbox)}"
           f"&datetime={_q(fmt_time(start))}/{_q(fmt_time(end))}&limit={limit}")
    feats: list[dict] = []
    while url:
        body, _ = client.get(url, _trim_stac)
        page = body["features"]
        feats += page
        nxt = [l["href"] for l in body.get("links", []) if l.get("rel") == "next"]
        matched = body.get("numberMatched")
        done = (not page or len(page) < limit
                or (isinstance(matched, int) and len(feats) >= matched))
        url = None if done or not nxt else nxt[0]
    return feats


def cmr_granules(client: CatalogueClient, concept_id: str,
                 bbox: tuple[float, float, float, float], start: datetime, end: datetime,
                 page_size: int = 2000) -> list[dict]:
    """All UMM-G granules of ``concept_id`` in ``bbox`` × ``[start, end]`` (CMR-Search-After)."""
    url = (f"{CMR}/granules.umm_json?collection_concept_id={concept_id}"
           f"&bounding_box={','.join(f'{v:g}' for v in bbox)}"
           f"&temporal={_q(fmt_time(start))},{_q(fmt_time(end))}&page_size={page_size}"
           f"&sort_key=start_date")
    items: list[dict] = []
    after = None
    while True:
        hdr = {"CMR-Search-After": after} if after else {}
        body, kept = client.get(url, _trim_cmr, headers=hdr, keep_headers=("CMR-Search-After",))
        items += body["items"]
        hits = body.get("hits") or 0
        after = kept.get("CMR-Search-After")
        if not body["items"] or len(items) >= hits or not after:
            return items


@dataclass
class SensorSpec:
    name: str
    lister: Callable[[CatalogueClient, tuple, datetime, datetime], list[Scene]]


def _list_enmap(c, bbox, t0, t1):
    return [scene_from_enmap(f) for f in stac_features(c, DLR_STAC, "ENMAP_HSI_L2A", bbox, t0, t1)]


def _list_desis(c, bbox, t0, t1):
    return [scene_from_desis(f) for f in stac_features(c, DLR_STAC, "DESIS_HSI_L2A", bbox, t0, t1)]


def _list_s2(c, bbox, t0, t1):
    # Earth Search items are ~21 kB each; pages above ~280 items exceed its gateway's
    # response-size limit and come back as HTTP 502, so keep pages at 200.
    return [scene_from_s2(f)
            for f in stac_features(c, EARTH_SEARCH, "sentinel-2-l2a", bbox, t0, t1, limit=200)]


def _list_emit(c, bbox, t0, t1):
    out = []
    for cid in EMIT_COLLECTIONS.values():
        out += [scene_from_emit(it) for it in cmr_granules(c, cid, bbox, t0, t1)]
    return out


SENSORS = {"enmap": SensorSpec("enmap", _list_enmap), "desis": SensorSpec("desis", _list_desis),
           "s2": SensorSpec("s2", _list_s2), "emit": SensorSpec("emit", _list_emit)}
PAIRINGS = {"enmap-emit": ("enmap", "emit"), "enmap-desis": ("enmap", "desis"),
            "enmap-s2": ("enmap", "s2")}


def month_windows(start: datetime, end: datetime, newest_first: bool = True
                  ) -> Iterator[tuple[datetime, datetime]]:
    """Calendar-month windows covering ``[start, end]`` (end inclusive to the second)."""
    wins = []
    cur = start
    while cur <= end:
        nxt = (cur.replace(day=1) + timedelta(days=32)).replace(day=1, hour=0, minute=0, second=0,
                                                                microsecond=0)
        wins.append((cur, min(nxt - timedelta(seconds=1), end)))
        cur = nxt
    return iter(wins[::-1] if newest_first else wins)
