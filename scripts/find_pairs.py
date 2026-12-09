#!/usr/bin/env python3
"""List cross-sensor scene pairs (same ground, short time gap) from public catalogues.

Writes ``<out>/<pair>.csv`` (one row per scene pair) and ``<out>/<pair>.summary.json``.
Catalogues are listed month by month, newest month first, so that a run stopped by the
request cap still covers a contiguous, most-recent part of the period (recorded in the
summary). Standard library only: ``PYTHONPATH=src python3 scripts/find_pairs.py ...``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from hsi_harmonise import pairs as P


def _day(s: str, end: bool = False) -> datetime:
    d = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return d.replace(hour=23, minute=59, second=59) if end else d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pair", required=True, choices=sorted(P.PAIRINGS))
    ap.add_argument("--bbox", required=True, nargs=4, type=float, metavar=("W", "S", "E", "N"))
    ap.add_argument("--start", required=True, help="YYYY-MM-DD (UTC, inclusive)")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD (UTC, inclusive)")
    ap.add_argument("--max-gap-hours", type=float, default=24.0)
    ap.add_argument("--max-cloud", type=float, default=20.0,
                    help="percent; scenes without a cloud value are kept")
    ap.add_argument("--min-overlap", type=float, default=0.25,
                    help="intersection / smaller footprint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None, help="raw-response cache (default <out>/_cache)")
    ap.add_argument("--max-requests", type=int, default=3000)
    ap.add_argument("--n-best", type=int, default=15)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache) if args.cache else out / "_cache"
    sa, sb = P.PAIRINGS[args.pair]
    bbox = tuple(args.bbox)
    t0, t1 = _day(args.start), _day(args.end, end=True)

    def log(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    client = P.CatalogueClient(cache, max_requests=args.max_requests, log=log)
    raw = {sa: [], sb: []}
    months_done: list[str] = []
    incomplete, stop_reason = False, ""
    for w0, w1 in P.month_windows(t0, t1, newest_first=True):
        try:
            got_a = P.SENSORS[sa].lister(client, bbox, w0, w1)
            got_b = P.SENSORS[sb].lister(client, bbox, w0, w1)
        except P.RequestCapReached as e:
            incomplete, stop_reason = True, f"{e} while listing {w0:%Y-%m}"
            log(stop_reason)
            break
        raw[sa] += got_a
        raw[sb] += got_b
        months_done.append(f"{w0:%Y-%m}")
        log(f"{w0:%Y-%m}: {sa} {len(got_a)}, {sb} {len(got_b)} "
            f"(requests {client.n_requests}, cache hits {client.n_cache_hits})")

    scenes = {k: P.dedup(v) for k, v in raw.items()}
    pairs = P.find_pairs(scenes[sa], scenes[sb], max_gap_hours=args.max_gap_hours,
                         max_cloud=args.max_cloud, min_overlap=args.min_overlap)
    rows = P.pair_rows(pairs, args.pair)

    csv_path = out / f"{args.pair}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=P.CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    def scene_stats(name: str) -> dict:
        ss = scenes[name]
        return {
            "listed_raw": len(raw[name]),
            "after_dedup": len(ss),
            "cloud_known": sum(s.cloud is not None for s in ss),
            "passing_cloud_filter": sum(P.cloud_ok(s, args.max_cloud) for s in ss),
            "by_catalogue": dict(Counter(s.catalogue for s in ss)),
            "by_version": dict(Counter(s.version for s in ss)),
            "first": P.fmt_time(ss[0].datetime) if ss else None,
            "last": P.fmt_time(ss[-1].datetime) if ss else None,
        }

    covered = sorted(months_done)
    summary = {
        "pair": args.pair,
        "run_utc": P.fmt_time(datetime.now(timezone.utc)),
        "query": {"bbox_wsen": list(bbox), "start": args.start, "end": args.end,
                  "max_gap_hours": args.max_gap_hours, "max_cloud": args.max_cloud,
                  "min_overlap": args.min_overlap, "max_requests": args.max_requests},
        "listing": {"complete": not incomplete, "stop_reason": stop_reason,
                    "months_covered": [covered[0], covered[-1]] if covered else None,
                    "n_months_covered": len(covered),
                    "network_requests": client.n_requests, "cache_hits": client.n_cache_hits,
                    "retries": client.n_retries},
        "scenes": {sa: scene_stats(sa), sb: scene_stats(sb)},
        **P.summarise(rows),
        "hull_used_pairs": sum(r["hull_used"] for r in rows),
        "best_candidates_rule": "tier, then worse cloud of the two, then larger overlap "
                                "fraction, then smaller |gap|; at most one per site and one per (datatake A, scene B)",
        "best_candidates": P.best_candidates(rows, args.n_best),
    }
    (out / f"{args.pair}.summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"{len(rows)} pairs → {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
