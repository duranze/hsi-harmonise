#!/usr/bin/env bash
# Two-phase Sentinel-2 fetch for the Groningen EnMAP footprint (run on the processing server).
# Phase 1: the same-day scene used for cross-sensor validation (2022-08-10).
# Phase 2: the 2022 series (tile cloud cover < 40 %) for the 10 x 10 km cropland window chosen by
#          scripts/pick_window.py on the phase-1 scene (bbox below).
# Set HTTPS_PROXY/HTTP_PROXY beforehand if the server needs a proxy to reach Planetary Computer.
set -u
cd "$(dirname "$0")/.."
ARGS="--bbox 315705 5903895 355755 5942535 --epsg 32632 --res 20 --tile 32ULE"
uv run python scripts/fetch_s2.py $ARGS --start 2022-08-10 --end 2022-08-10 --max-cloud 40 \
  --out data/raw/s2_groningen_20220810.zarr > data/raw/s2_0810.log 2>&1
uv run python scripts/fetch_s2.py --bbox 342580 5920780 352820 5931020 --epsg 32632 --res 20 --tile 32ULE \
  --start 2022-01-01 --end 2022-12-31 --max-cloud 40 --workers 8 \
  --out data/raw/s2_groningen_2022_aoi.zarr > data/raw/s2_aoi.log 2>&1
echo finished > data/raw/s2.done
