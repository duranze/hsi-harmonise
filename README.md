# hsi-harmonise

Harmonise spaceborne imaging spectroscopy (EnMAP) with Sentinel-2 into **CHIME-like,
uncertainty-annotated, temporally dense data cubes**, and probe the result with a
wavelength-aware foundation model and a tool-using LLM agent.

This is a compact, end-to-end demonstration of the processing chain that future
CHIME/FLEX-era analysis needs: read heterogeneous sensors into one data model,
align them geometrically and spectrally, say how well they agree and how uncertain
each value is, and fill the time axis that sparse hyperspectral acquisitions leave
empty. Everything runs on openly downloadable data.

> Status: a two-day demonstrator (December 2026), single EnMAP scene. Results are in
> [`docs/report.md`](docs/report.md). Not production software.

## Main line since December 2026: aligning data from several sensors

The project now asks how far apart several hyperspectral sensors are over the same
ground, and which alignment step removes how much of the difference. Three parts:

- **Matched pairs** from public catalogues, no account needed: `scripts/find_pairs.py`,
  lists in [`docs/pairs/`](docs/pairs/README.md). 153 EnMAP × Sentinel-2 pairs and 63
  EnMAP × EMIT pairs so far.
- **Alignment ladder**: one cross-sensor residual measured on held-out blocks after each
  step (as delivered → geometric → spectral → radiometric): `scripts/run_ladder.py`.
  On the Groningen pair the RMSE goes 0.038 → 0.021 → 0.023 → 0.017.
- **Representation probe**: whether a pretrained foundation model retrieves the same
  place across sensors at each rung: `scripts/run_fm_ladder.py`. With DOFA, raw-embedding
  retrieval goes from 33 % to 97 %; with different band sets it stays at chance.

Results: [`docs/alignment.md`](docs/alignment.md). Design:
[`docs/design/2026-12-09-multi-sensor-alignment-design.md`](docs/design/2026-12-09-multi-sensor-alignment-design.md).
The reconstruction of CHIME-like cubes described below is kept as a downstream use of
aligned data.

## What it does

```
EnMAP L2A (224 bands, 30 m) ──read──► data model ──co-register (phase correlation, NIR)──┐
                                                                                         │
Sentinel-2 L2A (12 bands, 20 m, 2022) ──read──► data model ──────────────────────────────┤
                                                                                         ▼
          ┌───────────────────── same-day validation ─────────────────────┐   CHIME-like grid
          │ EnMAP ⊗ S2 spectral response functions  vs  observed S2       │   400–2500 nm, 10 nm,
          │ per band: bias, RMSE, R², band-adjustment coefficients        │   on the S2 20 m grid,
          └───────────────────────────────────────────────────────────────┘   + per-band σ
                                                                                         │
     S2 → CHIME-like mapping (PLS / MLP ensembles, spatial block CV, calibrated σ) ◄─────┘
                         │
                         ▼
     dense pseudo-hyperspectral series for every clear S2 date ('inferred' bands, σ)
     + NDVI smoothing (Whittaker), harmonic fit, BFAST-Lite-style breakpoints
                         │
     DOFA embeddings (wavelength-conditioned ViT): do sensors agree in feature space?
     Claude agent with tools over the cubes: questions → numbers → short analysis
```

## Data model

Every module exchanges one `xarray.Dataset` layout: `reflectance` (float32, NaN = missing)
with dims `(band, y, x)` or `(time, band, y, x)`; band coordinates `wavelength`, `fwhm`
and **`band_status`** (`observed` | `resampled` | `inferred` | `masked`); optional
`uncertainty` and `quality`; CRS via rioxarray; and a JSON `provenance` log of every
processing step. Cubes are written as chunked Zarr with a STAC Item (`eo` + `proj`
extensions; band status and provenance in the properties).

## Layout

| Path | Purpose |
|---|---|
| `src/hsi_harmonise/srf.py` | spectral response functions; Gaussian and tabulated (ESA S2) convolution matrices; CHIME grid |
| `src/hsi_harmonise/io/` | EnMAP L2A (ENVI/BSQ + METADATA.XML + quality layers), Sentinel-2 Zarr readers |
| `src/hsi_harmonise/harmonise.py` | NaN-aware spectral resampling, absorption-band masking, S2 simulation, band adjustment, shift estimation, regridding, noise estimate |
| `src/hsi_harmonise/cube.py` | Zarr + STAC writer |
| `src/hsi_harmonise/temporal.py` | Whittaker smoother, harmonic regression, breakpoint search; R `bfast::bfastlite` wrapper |
| `src/hsi_harmonise/fusion.py` | bootstrap ensembles, spatial block CV, calibration metrics |
| `src/hsi_harmonise/fm.py` | DOFA embeddings, cross-sensor similarity |
| `src/hsi_harmonise/agent.py` | Claude tool-use agent over the cubes |
| `scripts/` | data download (`fetch_s2.py`) and the pipeline stages |
| `tests/` | unit tests on synthetic spectra and fixtures (`pytest`) |

## Reproduce

```bash
uv sync --extra dev --extra fetch           # core + download deps
uv run pytest                               # unit tests

# data (no account needed)
curl -LO https://www.enmap.org/data/example_data/Groningen_Netherlands_L2A.zip   # EnMAP Data License
#   + ESA S2 SRF table: https://sentiwiki.copernicus.eu/web/s2-documents (v5 xlsx)
bash scripts/fetch_s2_groningen.sh          # S2 L2A from Microsoft Planetary Computer

uv run python scripts/run_harmonise.py --enmap data/enmap --s2 data/raw/s2_groningen_20220810.zarr \
    --srf data/raw/s2-srf-v5.xlsx --date 2022-08-10 --out out/groningen
uv run python scripts/run_fusion.py --run out/groningen --s2-day data/raw/s2_groningen_20220810.zarr \
    --s2-year data/raw/s2_groningen_2022_aoi.zarr
uv sync --extra fm && uv run python scripts/run_fm.py --run out/groningen \
    --s2-day data/raw/s2_groningen_20220810.zarr --srf data/raw/s2-srf-v5.xlsx --weights dofa_base_patch16_224-a0275954.pth
uv sync --extra agent && uv run hsih ask "Which fields look water-stressed?" --run out/groningen
```

Data are not redistributed here (the EnMAP licence does not allow it); the scripts fetch them.

## Honest limits

- One EnMAP scene and one site; the cross-sensor statistics describe this pair only.
- L2A products from two different atmospheric-correction chains are compared as delivered;
  no BRDF normalisation; global (not local) co-registration.
- Densified spectra are model predictions trained on one date: features without a
  Sentinel-2 counterpart are not recoverable, and other phenological states are extrapolation.
  They are labelled `inferred` and carry an uncertainty calibrated on held-out blocks.
- The breakpoint search follows the BFAST Lite model but is an independent NumPy
  implementation; the R reference is wrapped in `temporal.bfast_lite` when R is available.

## Licence

Apache-2.0 for the code. Data keep their own licences (EnMAP Data License; Copernicus
Sentinel data; ESA SRF tables; DOFA weights CC-BY-4.0).

The figures in `docs/figures/` contain modified EnMAP data © DLR 2022 and modified
Copernicus Sentinel data 2022, processed by the author. Sentinel-2 L2A was accessed
through Microsoft Planetary Computer.
