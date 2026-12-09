# Cross-sensor pair lists

Pairs of hyperspectral scenes from two sensors that see the same ground within a short
time gap, found from public catalogues only (no accounts, no imagery downloaded). These
lists are the data basis for the alignment ladder; the imagery itself is not
redistributed (EnMAP licence).

| file | pair | region (W S E N) | period | max gap |
|---|---|---|---|---|
| `enmap-emit.csv` | EnMAP L2A × EMIT L2A reflectance | -10 36 19 46 (Iberia, S. France, Italy) | 2022-08-01 → 2026-11-30 | 24 h |
| `enmap-desis.csv` | EnMAP L2A × DESIS L2A | -10 36 19 46 | 2022-08-01 → 2026-11-30 | 24 h |
| `enmap-s2.csv` | EnMAP L2A × Sentinel-2 L2A | 3.2 50.7 7.3 53.6 (Netherlands) | 2022-06-01 → 2026-11-30 | 2 h |

Each CSV has a `<pair>.summary.json` with the query, run date, scene counts per
catalogue, pairs and distinct sites per tier, the gap distribution and the 15 best
candidates. All three listings completed within the request cap (run on 2026-12-09).

## Selection criteria

- `|gap| ≤ max gap`, where gap = time(B) − time(A).
- Cloud cover ≤ 20 % for both scenes, when the catalogue gives a value (all scenes in
  these runs had one).
- Footprint overlap fraction ≥ 0.25, where fraction = intersection area / area of the
  smaller footprint.
- Tier by `|gap|`: `≤1h`, `≤6h`, `≤24h` (exclusive classes).

Footprints are intersected with Sutherland–Hodgman clipping in a local equirectangular
projection centred on the pair (error well below 1 % at these sizes). Non-convex
footprints are replaced by their convex hull and flagged in `hull_used`; none occurred
in these runs (all footprints were 4-vertex quads).

## Columns

| column | meaning |
|---|---|
| `pair_id` | `<pair>-NNNNN`, ordered by time of A |
| `sensor_a/b`, `id_a/b` | sensor and catalogue item id (EMIT: granule UR) |
| `datetime_a/b` | acquisition time used for the gap, UTC (see caveats) |
| `catalogue_a/b` | catalogue and collection the scene came from |
| `version_a/b` | product version: EnMAP `version`, DESIS `processing:version`, EMIT `collection version/PGE version`, S2 processing baseline |
| `datatake_a/b` | EnMAP `enmap:datatakeID`; DESIS `desis:datatakeID`; EMIT `ORBIT_SCENE`; S2 `s2:datatake_id` |
| `gap_minutes` | signed, B − A |
| `tier` | `≤1h` / `≤6h` / `≤24h` |
| `overlap_km2`, `overlap_fraction` | intersection area, and intersection / smaller footprint |
| `area_a_km2`, `area_b_km2` | footprint areas |
| `cloud_a/b` | catalogue cloud cover, % (empty if absent) |
| `sun_elevation_a/b`, `sun_azimuth_a/b` | degrees; EMIT elevation = 90 − `SOLAR_ZENITH` |
| `view_angle_a/b`, `view_angle_kind_a/b` | EnMAP: total off-nadir from the across/along components (`off_nadir`); DESIS: `desis:sceneIncidenceAngle` (`incidence`); EMIT and S2: not in the catalogue, empty |
| `across_off_nadir_a`, `along_off_nadir_a` | EnMAP raw off-nadir components |
| `centroid_lon/lat` | centroid of the overlap polygon |
| `site` | overlap centroid snapped to 0.25°, e.g. `E006.50_N53.25` |
| `hull_used` | 1 if a footprint was replaced by its convex hull |

One row per (scene A, scene B). EnMAP datatakes are cut into ~30 × 30 km tiles, so one
acquisition event usually yields several rows (consecutive tiles, and for S2 several
overlapping MGRS tiles). `datatakes_a_per_tier` in the summary counts events;
`best_candidates` keeps at most one row per site and per (EnMAP datatake, B scene).
Ranking: tier, then the worse cloud cover of the two, then larger overlap fraction,
then smaller |gap|.

## Regenerate

Standard library only:

```sh
PYTHONPATH=src python3 scripts/find_pairs.py --pair enmap-emit \
  --bbox -10 36 19 46 --start 2022-08-01 --end 2026-11-30 \
  --max-gap-hours 24 --max-cloud 20 --min-overlap 0.25 --out docs/pairs
PYTHONPATH=src python3 scripts/find_pairs.py --pair enmap-desis \
  --bbox -10 36 19 46 --start 2022-08-01 --end 2026-11-30 --out docs/pairs
PYTHONPATH=src python3 scripts/find_pairs.py --pair enmap-s2 \
  --bbox 3.2 50.7 7.3 53.6 --start 2022-06-01 --end 2026-11-30 \
  --max-gap-hours 2 --out docs/pairs
```

Raw (trimmed) catalogue responses are cached under `--cache` (default
`docs/pairs/_cache/`, git-ignored); a rerun with a warm cache makes no network
requests. Months are listed newest first; if `--max-requests` (default 3000) is hit the
run stops cleanly, pairs what it has and records `listing.complete = false` and the
months covered. Requests are sequential, with a generic User-Agent and backoff on
429/5xx. The three runs above took 156, 104 and 160 requests.

## Catalogues and caveats

- **EnMAP L2A** — DLR EOC STAC, collection `ENMAP_HSI_L2A`. Time = item `datetime`
  (tile mid-time). The server answers HTTP 500 when the request carries
  `Accept: application/json`; the client sends no Accept header. Products in these runs
  are versions 01.05.02, 01.05.05, 01.05.06 and 01.06.01.
- **DESIS L2A** — DLR EOC STAC, collection `DESIS_HSI_L2A`. On 2026-12-09 the
  catalogue held DESIS L2A items only up to 2021-12-30 (no item at all from 2022 onwards,
  globally), while EnMAP starts 2022-04-27. The EnMAP × DESIS list is therefore empty;
  it is kept to document the null result. DLR STAC has no other DESIS collection.
- **EMIT L2A reflectance** — NASA CMR, collections `C2408750690-LPCLOUD` (V001) and
  `C4079844428-LPCLOUD` (V002). Both are queried. V002 is a reprocessing still being
  filled: for this region it has about as many granules as V001 for 2022–2025 but only
  194 for 2026-01 → 11 (V001: 1426). The same acquisition published in both versions is
  kept once (V002 wins, matched by the acquisition timestamp in the granule UR). Cloud
  cover is the UMM-G top-level `CloudCover` and can differ between versions for the
  same acquisition (e.g. 74 % in V001 and 100 % in V002 for 2023-06-02T11:55:22), so
  the cloud filter depends on which version is kept. Time = midpoint of the granule's
  temporal range. CMR has no view-angle attribute for EMIT. EMIT (and DESIS) are on the
  ISS and see nothing beyond about ±52° latitude, so there is no EnMAP × EMIT list for
  the Netherlands. No EMIT granules exist in this region for 2022-09 → 2022-12.
- **Sentinel-2 L2A** — Element84 Earth Search v1, collection `sentinel-2-l2a`. Time =
  item `datetime`, the tile sensing time, which is ~10 min later than the datatake start
  in the product name (e.g. reference pair: S2B datatake 10:36, tile 32ULE `datetime`
  10:46:11, so its gap to EnMAP 2446 at 11:24 is −38 min, not −48). Pages above ~280
  items exceed the service's response-size limit and return HTTP 502; the client uses
  200. Reprocessed copies of a tile (`s2:sequence` 0/1) are deduplicated, keeping the
  highest sequence. The catalogue gives sun angles but no view angles.
- Cloud covers are catalogue scene-level values, not values over the overlap.
- Catalogues change (reprocessing, new versions); rerunning will not reproduce these
  files exactly.
