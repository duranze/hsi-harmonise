# Aligning hyperspectral data from several sensors: first results

Zhuoran Du · December 2026 · design: [`design/2026-12-09-multi-sensor-alignment-design.md`](design/2026-12-09-multi-sensor-alignment-design.md)
· numbers from `scripts/run_ladder.py`, `scripts/run_fm_ladder.py` and `scripts/find_pairs.py`

## Question

Several hyperspectral sensors look at the same ground almost at the same time. How far
apart are their reflectances, which alignment step removes how much of the difference,
and at which step does a pretrained foundation model start to treat the two sensors as
the same place?

Recent hyperspectral foundation models pool many sensors for pretraining, but align them
only at the input: resampling to a common band grid, or wavelength-conditioned embedding
layers, with per-sensor normalisation. Among the papers read for this project, only the
OFA-HSI dataset paper reports cross-sensor agreement on matched samples; none measures
how much each alignment step removes, or whether a model's representation agrees across
sensors over the same ground. This document measures both, starting with the one pair
already on disk.

## Matched pairs from public catalogues

`scripts/find_pairs.py` lists scenes from public catalogues (DLR EOC STAC for EnMAP and
DESIS, NASA CMR for EMIT, Earth Search for Sentinel-2), intersects footprints and keeps
pairs with both scenes at most 20 % cloudy and an overlap of at least a quarter of the
smaller footprint. No account is needed and no imagery is downloaded. Lists, summaries
and column definitions are in [`pairs/`](pairs/README.md); catalogue state of 2026-12-09.

| Pair | Region and period | Scenes listed | Pairs | Within 1 h | Sites (0.25°) |
|---|---|---|---|---|---|
| EnMAP × Sentinel-2 | Netherlands and surroundings, 2022-06 to 2026-11, gap ≤ 2 h | 808 / 15,288 | 153 | 153, from 29 EnMAP overpasses | 53 |
| EnMAP × EMIT | Iberia to northern Italy (10° W–19° E, 36–46° N), 2022-08 to 2026-11, gap ≤ 24 h | 8,246 / 4,848 | 63 | 7, from 4 EnMAP overpasses | 57 |
| EnMAP × DESIS | same as EMIT | 8,246 / 0 | 0 | 0 | 0 |

**EnMAP × Sentinel-2 pairs are plentiful and tight.** Every pair is within an hour
(median 25 minutes), because both satellites cross in the late morning. 38 pairs at 15
sites have both scenes at most 5 % cloudy and overlap above 90 %: enough to test whether
the Groningen adjustment coefficients transfer to other sites and dates.

**EnMAP × EMIT is sparse but workable.** Both sensors are tasked and narrow-swathed, and
EMIT's overpass time drifts with the ISS orbit. Four EnMAP overpasses have an EMIT scene
within an hour; 43 pairs are within six hours; 27 pairs are nearly cloud-free with more
than half overlap. The best is 2023-08-07 over the Rhône delta: 27 minutes apart, both
scenes cloud-free, 99.7 % overlap. EMIT does not reach beyond about 52° latitude, so it
never sees Groningen.

**EnMAP × DESIS cannot be paired from the public catalogue.** The DLR STAC collection of
DESIS L2A ends on 2021-12-30; EnMAP started acquiring in 2022.

The Groningen pair is in the list with a gap of 38 minutes, from the sensing times of
the two tiles. The earlier report said 48 minutes, counted from the start of the
Sentinel-2 datatake.

Downloading new scenes needs accounts (DLR for EnMAP, NASA Earthdata for EMIT), so the
ladder has so far run on the one pair already on disk.

## Alignment ladder: EnMAP × Sentinel-2, Groningen, 2022-08-10

One residual, measured the same way after each step: per-band bias, RMSE and spectral
angle between EnMAP brought to the 12 Sentinel-2 bands and Sentinel-2 observed 38 minutes
earlier, on 554,122 clear land pixels, every pixel scored as held-out data (5 folds of
32 × 32-pixel blocks, 960 m). The pixel set is identical for every configuration.

| Rung | What is added | RMSE (12-band mean) | \|bias\| | Spectral angle |
|---|---|---|---|---|
| 0 as delivered | product georeference, nearest pixel, linear interpolation at band centres | 0.0382 ± 0.0008 | 0.0112 | 5.32° |
| 1 geometric | sub-pixel shift (−0.90, −0.35 px = 27 m, 10.5 m) and averaging Sentinel-2 over the EnMAP pixel | 0.0214 ± 0.0010 | 0.0110 | 3.14° |
| 2 spectral | convolution with the tabulated Sentinel-2B response functions | 0.0225 ± 0.0010 | 0.0127 | 3.20° |
| 3 radiometric | per-band linear adjustment, fitted on the other four folds | 0.0168 ± 0.0012 | 0.0000 | 2.23° |

± is the standard deviation over the five folds.

![Alignment ladder](figures/ladder.png)

**Geometry is the largest term.** It removes 44 % of the RMSE. Removing one fix from the
full pipeline costs +0.0100 for the shift, +0.0059 for footprint averaging and +0.0057
for the radiometric adjustment.

**The spectral rung does not help in this pair.** With response functions the RMSE is
0.0011 higher than with band-centre interpolation, about one fold standard deviation, and
after the radiometric adjustment the two are indistinguishable (0.0168 vs 0.0169). The
response functions do change the bias (B06 0.010 → 0.019, B12 0.009 → 0.018) and raise
R² slightly (B12 0.952 → 0.960): the spectra track Sentinel-2 better, but the offset
between the two L2A products grows. Sentinel-2 bands are broad and sit on smooth parts
of the spectrum, so this pair cannot test the spectral rung; a pair of two imaging
spectrometers can.

**A per-band linear adjustment removes the bias and a quarter of the remaining RMSE**
on blocks it was not fitted on. Fitted slopes run from 0.80 (B01) to 1.07 (B12), offsets
from 0.007 to 0.047. With one scene, whether these coefficients hold at another site or
date is untested.

**0.017 is left**, an order of magnitude above the sensor-noise bound (0.0012). It is
largest in B09 (0.029) and B08 (0.025). Vegetation ends at 0.0155, bare soil at 0.0180.

**One global translation is enough here.** Shifts estimated on 23 tiles of 128 px have a
median length of 0.99 px before registration and 0.10 px after, with a spread of 0.07 px
in both directions, which is at the resolution of the estimator (0.05 px).

![Tile shifts](figures/ladder_shifts.png)

A side result: the phase-correlation shift estimate is biased towards zero on smooth,
non-periodic crops (a true 0.6 px reads as 0.4 px at a 5 px correlation length). Removing
the mean and applying a Hann taper fixes it (`estimate_shift(..., taper=True)`). On this
scene both estimators agree, so the earlier numbers stand.

## Does alignment make a foundation model see the same place?

DOFA (ViT-B/16, MAE weights) embeds 246 patches of 224 × 224 EnMAP pixels (6.7 km, stride
960 m, so neighbours overlap by 86 %) from both sensors. Retrieval asks whether the
nearest neighbour of an EnMAP patch among all Sentinel-2 patches is the same location;
chance is 0.004. The radiometric rung is cross-fitted on the same spatial folds.

| Input | Retrieval, raw embeddings | Retrieval, per-sensor mean removed | Sensor offset / within-sensor spread |
|---|---|---|---|
| Same 12 bands, as delivered | 0.33 | 0.91 | 0.61 |
| Same 12 bands, geometric | 0.64 | 0.95 | 0.39 |
| Same 12 bands, spectral | 0.65 | 0.96 | 0.44 |
| Same 12 bands, radiometric | **0.97** | 1.00 | 0.19 |
| CHIME-like 169 bands vs 12 bands, as delivered | 0.004 | 0.008 | 6.3 |
| CHIME-like 169 bands vs 12 bands, registered | 0.004 | 0.016 | 6.4 |

![Foundation-model probe](figures/fm_ladder.png)

**Aligning the inputs does what feature-space centring does.** With the same band set,
raw retrieval rises from 33 % to 97 % along the ladder. The radiometric rung contributes
most (65 % → 97 %), although it is only a per-band gain and offset.

**Wavelength conditioning does not bridge band sets.** With different band sets the
offset between the two sensors' mean embeddings is six times the spread within a sensor,
and retrieval stays at chance whether or not the data are registered. A common band
definition is a precondition for mixing sensors in this model, not something the
wavelength-aware input layer provides.

Caveats: one model, one scene, overlapping patches.

## Limits

- One pair, one site, one date. Block folds inside one scene share the atmosphere and the
  acquisition geometry; site hold-out needs the pairs listed above.
- Level-2A products as delivered: the radiometric rung absorbs differences between two
  atmospheric-correction chains without attributing them.
- No angular rung yet. Both sensors view near nadir here.
- One foundation model. SpectralEarth ViT, Panopticon, HyperSIGMA and SpecAware are next,
  subject to their weights being downloadable.

## Reproduce

```bash
python scripts/find_pairs.py --help        # pair lists; exact commands in docs/pairs/README.md
uv run python scripts/run_ladder.py --enmap data/enmap --s2 data/raw/s2_groningen_20220810.zarr \
    --srf data/raw/s2-srf-v5.xlsx --date 2022-08-10 --out out/groningen
uv sync --extra fm && uv run python scripts/run_fm_ladder.py --enmap data/enmap \
    --s2 data/raw/s2_groningen_20220810.zarr --srf data/raw/s2-srf-v5.xlsx --date 2022-08-10 \
    --ladder out/groningen/ladder.json --weights dofa_base_patch16_224-a0275954.pth \
    --out out/groningen --stride 32
```

Figures contain modified EnMAP data © DLR 2022 and modified Copernicus Sentinel data 2022.
