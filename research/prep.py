#!/usr/bin/env python3
"""Collect the derived artefacts the research-space manifest registers.

Reads the outputs of ``scripts/run_ladder.py``, ``scripts/run_fm_ladder.py`` and
``scripts/find_pairs.py`` (plus the earlier densification run) and writes, next to the
manifest: ``runs/<node>/metrics.json``, ``figures/``, ``results/``, ``split/``, and copies
of the evaluator code under ``src/`` and ``scripts/``. No imagery is copied.

    python research/prep.py --ladder out/groningen

The densification metrics and the ``block-folds-v1`` split were produced under the earlier
design and are kept in ``carried/``.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def dump(node: str, metrics: dict) -> None:
    d = HERE / "runs" / node
    d.mkdir(parents=True, exist_ok=True)
    metrics = {k: v for k, v in metrics.items() if v is not None}
    (d / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False) + "\n")


def r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladder", required=True)
    ap.add_argument("--repo", default=str(HERE.parent), help="repository root (default: the parent of this directory)")
    ap.add_argument("--pairs", default=None, help="pair lists (default: <repo>/docs/pairs)")
    ap.add_argument("--old", default=str(HERE / "carried"), help="densification metrics and split carried over from the earlier design")
    a = ap.parse_args()
    ladder_dir, repo, old = Path(a.ladder), Path(a.repo), Path(a.old)
    pairs_dir = Path(a.pairs) if a.pairs else repo / "docs" / "pairs"

    lad = json.loads((ladder_dir / "ladder.json").read_text())
    fm = json.loads((ladder_dir / "fm_ladder.json").read_text())
    cfg = lad["configs"]
    before, after = lad["local_shift"]["before"], lad["local_shift"]["after"]
    shift = (lad["shift"]["dy_px"] ** 2 + lad["shift"]["dx_px"] ** 2) ** 0.5

    def xs(name: str, **extra) -> dict:
        c = cfg[name]
        return {"xs_rmse": r(c["rmse_mean"]), "xs_bias_abs": r(c["bias_abs_mean"]), "xs_sam_deg": r(c["sam_deg"], 2), **extra}

    # geometric / spectral / radiometric: each cell's baseline is the previous rung
    dump("g0", xs("0-as-delivered", shift_px=r(shift, 2), shift_residual_px=r(before["radial_median"], 2)))
    dump("g1", xs("1-geometric", shift_px=r(shift, 2), shift_residual_px=r(after["radial_median"], 2)))
    dump("s0", xs("1-geometric"))
    dump("s1", xs("2-spectral"))
    dump("r0", xs("2-spectral"))
    dump("r1", xs("3-radiometric"))

    # representation: one node per rung
    for node, name in (("f0", "0-as-delivered"), ("f1", "1-geometric"), ("f2", "2-spectral"), ("f3", "3-radiometric")):
        s = fm["same_bands"][name]
        d = fm["different_bands"].get(name)
        dump(node, {"retrieval_same_raw": r(s["raw"]["retrieval_top1"], 3),
                    "retrieval_same_centred": r(s["centred"]["retrieval_top1"], 3),
                    "retrieval_diff_bands": r(d["centred"]["retrieval_top1"], 3) if d else None,
                    "sensor_offset_ratio": r(s["sensor_offset_ratio"], 2)})

    # densification: carried over unchanged from the earlier design
    for node, src in (("d1", "04"), ("d2", "05"), ("d3", "06")):
        m = json.loads((old / "runs" / src / "metrics.json").read_text())
        keep = {"rmse", "sam_deg", "coverage_2sigma_raw", "coverage_2sigma_calibrated", "calibration_factor"}
        m = {k: v for k, v in m.items() if k in keep}
        if node == "d3":  # recalibration rescales sigma only: the model and its errors are those of d2
            m2 = json.loads((old / "runs" / "05" / "metrics.json").read_text())
            m = {"rmse": m2.get("rmse"), "sam_deg": m2.get("sam_deg"), **m}
        dump(node, m)

    # pairs: one node per sensor pair, straight from the finder's summaries
    for node, pair in (("p-s2", "enmap-s2"), ("p-emit", "enmap-emit"), ("p-desis", "enmap-desis")):
        f = pairs_dir / f"{pair}.summary.json"
        if not f.exists():
            print("no pair summary yet:", f)
            continue
        s = json.loads(f.read_text())
        dump(node, pair_metrics(s))
        (HERE / "results").mkdir(exist_ok=True)
        for ext in ("csv", "summary.json"):
            shutil.copy2(pairs_dir / f"{pair}.{ext}", HERE / "results" / f"pairs-{pair}.{ext}")

    (HERE / "figures").mkdir(exist_ok=True)
    for f in (ladder_dir / "figures").glob("*.png"):
        shutil.copy2(f, HERE / "figures" / f.name)
    for name in ("fusion_cv.png", "dense_series.png", "quicklooks.png"):
        shutil.copy2(repo / "docs" / "figures" / name, HERE / "figures" / name)
    (HERE / "results").mkdir(exist_ok=True)
    for name in ("ladder.json", "ladder_per_band.csv", "fm_ladder.json"):
        shutil.copy2(ladder_dir / name, HERE / "results" / name)
    (HERE / "split").mkdir(exist_ok=True)
    shutil.copy2(ladder_dir / "ladder_blocks.json", HERE / "split" / "ladder-blocks-v1.json")
    shutil.copy2(old / "split" / "block-folds-v1.json", HERE / "split" / "block-folds-v1.json")
    for rel in ("src/hsi_harmonise/ladder.py", "src/hsi_harmonise/harmonise.py", "src/hsi_harmonise/fm.py", "src/hsi_harmonise/srf.py",
                "src/hsi_harmonise/fusion.py", "src/hsi_harmonise/pairs.py", "scripts/run_ladder.py",
                "scripts/run_fm_ladder.py", "scripts/run_fusion.py", "scripts/find_pairs.py"):
        if (repo / rel).exists():
            (HERE / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / rel, HERE / rel)
        else:
            print("missing in repo:", rel)
    print("prepared:", sorted(p.name for p in (HERE / "runs").iterdir()))


def pair_metrics(s: dict) -> dict:
    """Map a finder summary onto the manifest's metric keys."""
    tiers, sites, gap = s["pairs_per_tier"], s["sites_cumulative"], s["gap_minutes"] or {}
    widest = list(sites)[-1]  # tiers are ordered from tightest to widest
    return {"pairs_total": s["n_pairs"], "pairs_sites": sites[widest],
            "pairs_within_1h": tiers.get("≤1h", 0), "gap_median_min": gap.get("abs_median")}


if __name__ == "__main__":
    main()
