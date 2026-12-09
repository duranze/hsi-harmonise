"""Offline tests for the cross-sensor pair finder (no network)."""
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from hsi_harmonise import pairs as P

FIX = Path(__file__).parent / "fixtures" / "pairs"
KM_PER_DEG = math.pi / 180 * P.EARTH_RADIUS_KM
T0 = datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc)


def _load(name):
    return json.loads((FIX / name).read_text())


def _square(lon, lat, half_deg):
    return [(lon - half_deg, lat - half_deg), (lon + half_deg, lat - half_deg),
            (lon + half_deg, lat + half_deg), (lon - half_deg, lat + half_deg)]


def _scene(sensor, sid, dt, ring, cloud=0.0, datatake=""):
    return P.Scene(sensor=sensor, id=sid, datetime=dt, footprint=ring, cloud=cloud,
                   datatake=datatake, dedup_key=f"{sensor}:{sid}")


# ---------------------------------------------------------------- geometry

def test_square_area_at_equator():
    ov = P.intersection_area(_square(0, 0, 0.5), _square(0, 0, 0.5))
    assert ov.area_km2 == pytest.approx(KM_PER_DEG ** 2, rel=1e-3)
    assert ov.fraction == pytest.approx(1.0)
    assert ov.centroid == pytest.approx((0.0, 0.0), abs=1e-9)


def test_half_overlap_of_shifted_squares():
    a = _square(10, 45, 0.1)
    b = _square(10.1, 45, 0.1)  # shifted by half the width
    ov = P.intersection_area(a, b)
    assert ov.fraction == pytest.approx(0.5, rel=1e-3)
    assert ov.centroid[0] == pytest.approx(10.05, abs=1e-4)
    side_x = 0.2 * KM_PER_DEG * math.cos(math.radians(45))
    assert ov.area_a_km2 == pytest.approx(side_x * 0.2 * KM_PER_DEG, rel=1e-3)


def test_fraction_uses_smaller_footprint():
    big, small = _square(5, 40, 0.5), _square(5, 40, 0.1)
    assert P.intersection_area(big, small).fraction == pytest.approx(1.0)
    assert P.intersection_area(small, big).fraction == pytest.approx(1.0)


def test_rotated_square_in_square_matches_analytic():
    # diamond with vertices on the mid-sides of the square: exactly half its area
    sq = _square(0, 0, 0.1)
    diamond = [(0.1, 0), (0, 0.1), (-0.1, 0), (0, -0.1)]
    ov = P.intersection_area(sq, diamond)
    assert ov.area_km2 == pytest.approx(0.5 * ov.area_a_km2, rel=1e-3)


def test_disjoint_and_touching_return_none():
    assert P.intersection_area(_square(0, 0, 0.1), _square(1, 0, 0.1)) is None
    assert P.intersection_area(_square(0, 0, 0.1), _square(0.2, 0, 0.1)) is None


def test_orientation_and_closing_point_do_not_matter():
    a = _square(3, 50, 0.2)
    cw_closed = a[::-1] + [a[-1]]
    o1 = P.intersection_area(a, _square(3.1, 50, 0.2))
    o2 = P.intersection_area(cw_closed, _square(3.1, 50, 0.2))
    assert o1.area_km2 == pytest.approx(o2.area_km2)


def test_non_convex_footprint_falls_back_to_hull():
    # an L-shape: hull is the full square
    ell = [(0, 0), (0.2, 0), (0.2, 0.1), (0.1, 0.1), (0.1, 0.2), (0, 0.2)]
    ring, hull = P.prepare_ring(ell)
    assert hull and len(ring) == 5
    # a small square in the cut-away corner: outside the L, inside its hull
    ov = P.intersection_area(ell, [(0.12, 0.12), (0.14, 0.12), (0.14, 0.14), (0.12, 0.14)])
    assert ov is not None and ov.hull_used and ov.fraction == pytest.approx(1.0)


def test_antimeridian_squares():
    a = [(179.9, 0), (-179.9, 0), (-179.9, 0.2), (179.9, 0.2)]
    b = [(179.95, 0), (-179.85, 0), (-179.85, 0.2), (179.95, 0.2)]
    ov = P.intersection_area(a, b)
    assert ov.fraction == pytest.approx(0.75, rel=1e-3)


# ---------------------------------------------------------------- pairing

def test_tiers():
    assert P.tier_of(0) == "≤1h" and P.tier_of(-60) == "≤1h"
    assert P.tier_of(61) == "≤6h" and P.tier_of(-360) == "≤6h"
    assert P.tier_of(361) == "≤24h" and P.tier_of(1440) == "≤24h"
    assert P.tier_of(1441) is None


def test_site_key():
    assert P.site_key(6.62, 53.27) == "E006.50_N53.25"
    assert P.site_key(-3.13, 40.4) == "W003.25_N40.50"


def test_time_gap_window_and_sign():
    ring = _square(10, 40, 0.1)
    a = [_scene("enmap", "a1", T0, ring)]
    b = [_scene("emit", f"b{h}", T0 + timedelta(hours=h), ring) for h in (-30, -5, 0.5, 23, 25)]
    got = P.find_pairs(a, b, max_gap_hours=24, max_cloud=20, min_overlap=0.25)
    assert [p.b.id for p in got] == ["b-5", "b0.5", "b23"]
    assert [p.gap_minutes for p in got] == [-300.0, 30.0, 1380.0]
    assert [p.tier for p in got] == ["≤6h", "≤1h", "≤24h"]
    assert len(P.find_pairs(a, b, max_gap_hours=2)) == 1


def test_cloud_and_overlap_filters():
    ring = _square(10, 40, 0.1)
    a = [_scene("enmap", "clear", T0, ring, cloud=5), _scene("enmap", "cloudy", T0, ring, cloud=50),
         _scene("enmap", "unknown", T0, ring, cloud=None)]
    b = [_scene("emit", "near", T0, _square(10.05, 40, 0.1), cloud=10),
         _scene("emit", "edge", T0, _square(10.18, 40, 0.1), cloud=10)]  # 10 % overlap
    got = {(p.a.id, p.b.id) for p in P.find_pairs(a, b, max_cloud=20, min_overlap=0.25)}
    assert got == {("clear", "near"), ("unknown", "near")}
    assert len(P.find_pairs(a, b, max_cloud=None, min_overlap=0.05)) == 6


def test_pair_rows_and_summary():
    ring = _square(10, 40, 0.1)
    a = [_scene("enmap", "a1", T0, ring, datatake="0001"),
         _scene("enmap", "a2", T0 + timedelta(days=3), _square(12, 41, 0.1), cloud=8, datatake="0002")]
    b = [_scene("emit", "b1", T0 + timedelta(minutes=20), ring, cloud=3),
         _scene("emit", "b2", T0 + timedelta(days=3, hours=-4), _square(12, 41, 0.1))]
    rows = P.pair_rows(P.find_pairs(a, b), "enmap-emit")
    assert [r["pair_id"] for r in rows] == ["enmap-emit-00001", "enmap-emit-00002"]
    assert set(P.CSV_COLUMNS) == set(rows[0])
    assert rows[0]["gap_minutes"] == 20.0 and rows[1]["gap_minutes"] == -240.0
    s = P.summarise(rows)
    assert s["pairs_per_tier"] == {"≤1h": 1, "≤6h": 1, "≤24h": 0}
    assert s["sites_cumulative"] == {"≤1h": 1, "≤6h": 2, "≤24h": 2}
    assert s["gap_minutes"]["abs_median"] == pytest.approx(130.0)
    best = P.best_candidates(rows, 15)
    assert [r["id_a"] for r in best] == ["a1", "a2"]


def test_best_candidates_one_per_site():
    ring = _square(10, 40, 0.05)
    a = [_scene("enmap", f"t{i}", T0, ring) for i in range(3)]
    b = [_scene("emit", "b", T0 + timedelta(minutes=5), ring)]
    rows = P.pair_rows(P.find_pairs(a, b), "x")
    assert len(rows) == 3 and len(P.best_candidates(rows)) == 1


def test_best_candidates_one_per_datatake_event():
    b = [_scene("emit", "b", T0 + timedelta(minutes=5), _square(10, 40, 1.0))]
    a = [_scene("enmap", f"t{i}", T0, _square(10, 39.6 + 0.4 * i, 0.1), datatake="0007")
         for i in range(3)]
    rows = P.pair_rows(P.find_pairs(a, b), "x")
    assert len({r["site"] for r in rows}) == 3 and len(P.best_candidates(rows)) == 1


def test_month_windows_newest_first():
    t0 = datetime(2022, 11, 15, tzinfo=timezone.utc)
    t1 = datetime(2023, 1, 10, 23, 59, 59, tzinfo=timezone.utc)
    w = list(P.month_windows(t0, t1))
    assert [x[0].strftime("%Y-%m-%d") for x in w] == ["2023-01-01", "2022-12-01", "2022-11-15"]
    assert w[0][1] == t1 and w[1][1] == datetime(2022, 12, 31, 23, 59, 59, tzinfo=timezone.utc)


# ---------------------------------------------------------------- catalogue parsing (recorded)

def test_parse_enmap_fixture():
    ss = [P.scene_from_enmap(f) for f in _load("enmap_l2a_stac.json")["features"]]
    assert len(ss) == 2
    s = ss[0]
    assert s.datatake == "0000002446" and s.version == "01.05.02"
    assert s.datetime.date().isoformat() == "2022-08-10"
    assert len(s.footprint) == 4 and s.cloud is not None
    assert s.view_angle_kind == "off_nadir" and s.view_angle >= abs(s.across_off_nadir) - 1e-9
    assert 0 < s.sun_elevation < 90


def test_parse_s2_fixture():
    ss = [P.scene_from_s2(f) for f in _load("s2_l2a_earthsearch.json")["features"]]
    ule = next(s for s in ss if s.extra["tile"] == "32ULE")
    assert ule.datetime == datetime(2022, 8, 10, 10, 46, 11, 18000, tzinfo=timezone.utc)
    assert ule.cloud == pytest.approx(0.274936) and ule.version == "04.00"
    assert ule.view_angle is None  # Earth Search carries no view angles


def test_parse_desis_fixture():
    s = P.scene_from_desis(_load("desis_l2a_stac.json")["features"][0])
    assert s.sensor == "desis" and s.view_angle_kind == "incidence"
    assert s.datatake and s.version and len(s.footprint) == 4


def test_parse_emit_fixture_and_version_dedup():
    items = _load("emit_l2a_cmr_umm.json")["items"]
    ss = [P.scene_from_emit(it) for it in items]
    assert {s.version.split("/")[0] for s in ss} == {"001", "002"}
    s = ss[0]
    assert s.sun_elevation == pytest.approx(90 - 15.61)
    assert s.cloud is not None and len(s.footprint) == 4
    assert s.view_angle is None
    # the same acquisition is published as V001 and V002 → one scene, V002 kept
    kept = P.dedup(ss)
    assert len(kept) == len(ss) - 1
    same = [k for k in kept if "20230602T115522" in k.id]
    assert len(same) == 1 and same[0].version.startswith("002")


def test_reference_pair_enmap_2446_with_s2b_32ule():
    en = [P.scene_from_enmap(f) for f in _load("enmap_l2a_stac.json")["features"]]
    s2 = [P.scene_from_s2(f) for f in _load("s2_l2a_earthsearch.json")["features"]]
    got = P.find_pairs(en, s2, max_gap_hours=2, max_cloud=20, min_overlap=0.25)
    ule = [p for p in got if p.b.id == "S2B_32ULE_20220810_0_L2A"]
    assert ule and all(p.tier == "≤1h" for p in ule)
    assert all(-40 < p.gap_minutes < -37 for p in ule)  # S2 tile time 10:46, EnMAP 11:24


def test_dedup_keeps_highest_rank_and_drops_repeats():
    ring = _square(0, 0, 0.1)
    a = P.Scene("s2", "x_0", T0, ring, dedup_key="k", rank=(0,))
    b = P.Scene("s2", "x_1", T0, ring, dedup_key="k", rank=(1,))
    c = P.Scene("s2", "y", T0, ring, dedup_key="k2")
    assert [s.id for s in P.dedup([a, b, c, c])] == ["x_1", "y"]


def test_client_cache_hit_needs_no_network(tmp_path):
    client = P.CatalogueClient(tmp_path, max_requests=0)
    url = "https://example.invalid/items?x=1"
    path = client._cache_path(url, {})
    path.write_text(json.dumps({"url": url, "headers": {}, "body": {"features": []}}))
    body, _ = client.get(url, P._trim_stac)
    assert body == {"features": []} and client.n_cache_hits == 1
    with pytest.raises(P.RequestCapReached):
        client.get(url + "&y=2", P._trim_stac)
