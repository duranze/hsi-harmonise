"""``hsih`` command line. Pipeline stages live in ``scripts/``; the CLI wraps the interactive parts."""
from __future__ import annotations

import argparse
import sys

from . import __version__


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="hsih", description="Hyperspectral harmonisation toolkit")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("ask", help="ask the Claude agent a question about a processed run")
    a.add_argument("question")
    a.add_argument("--run", required=True, help="stage-1 output directory")
    a.add_argument("--s2", help="S2 time-series zarr (enables the time-series tool)")
    a.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    a.add_argument("--trace", help="write the tool-call trace (JSON) here")

    i = sub.add_parser("info", help="print the STAC summary of a cube")
    i.add_argument("cube")

    args = ap.parse_args(argv)
    if args.cmd == "ask":
        import json

        from .agent import CubeTools, ask

        tools = CubeTools.from_run(args.run, args.s2)
        print(ask(args.question, tools, effort=args.effort))
        if args.trace:
            with open(args.trace, "w") as f:
                json.dump(tools.calls, f, indent=1)
    elif args.cmd == "info":
        import json
        from pathlib import Path

        item = json.loads(Path(args.cube.rstrip("/") + ".stac.json").read_text())
        p = item["properties"]
        print(json.dumps({"id": item["id"], "bbox": item["bbox"], "platform": p.get("platform"),
                          "bands": p.get("hsih:band_status_counts"),
                          "steps": [s["step"] for s in p.get("hsih:provenance", [])]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
