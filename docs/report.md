# EnMAP → CHIME-like harmonisation with Sentinel-2: a two-day demonstrator

Zhuoran Du · December 2026 · code: this repository · all numbers from `out/groningen/metrics.json`

## Question

Can a single, openly available EnMAP L2A scene be turned into an analysis-ready,
CHIME-like data cube that (1) agrees quantitatively with Sentinel-2, (2) says how
uncertain every band is, and (3) can be extended in time using the Sentinel-2 series?
And do current foundation models treat the harmonised sensors as "the same view"?

## Data

| Item | Value |
|---|---|
| Hyperspectral | EnMAP L2A, Groningen (NL), 2022-08-10 11:24 UTC, processor v01.05.06; 224 bands, 418–2446 nm, 30 m; 0 % scene cloud cover |
| Multispectral | Sentinel-2B L2A, tile 32ULE, 2022-08-10, datatake start 10:36 UTC, tile sensed 10:46 UTC (same day, 38 min earlier), baseline 05.10; 2022 series over a 10 × 10 km window |
| Response functions | ESA S2 SRF table v5 (S2B curves for the S2B scene) |
| Target grid | CHIME MRD v3.0: 400–2500 nm, 10 nm sampling and FWHM, on the Sentinel-2 20 m grid |
| Foundation model | DOFA ViT-B/16, MAE pretraining (torchgeo weights, CC-BY-4.0) |

Figures contain modified EnMAP data © DLR 2022 and modified Copernicus Sentinel data 2022.

## Stage 1 — geometric and spectral harmonisation

**Method.** EnMAP is convolved with the tabulated S2B spectral response functions
to simulate Sentinel-2 bands. Observed Sentinel-2 is averaged onto the EnMAP 30 m grid
(fine → coarse). A global sub-pixel shift is estimated by phase correlation on B8A over
the central clear block, applied to the EnMAP georeference, and the comparison is
repeated. Statistics use clear **land** pixels (S2 scene classes vegetation and bare
soil, EnMAP quality layers clear): the Wadden Sea tidal flats in the scene change
between the two overpasses and would otherwise inflate the disagreement.

**Co-registration.** EnMAP was offset from Sentinel-2 by −0.90 px in rows and −0.35 px in
columns (27 m and 10.5 m). Correcting it lowered the mean RMSE over the 12 bands from
0.032 to 0.022 reflectance (−29 %) and raised R² in every band, most in the red edge,
NIR and SWIR (e.g. B8A 0.82 → 0.95, B11 0.82 → 0.95), where field-boundary contrast is strongest.

![Band agreement](figures/band_agreement.png)

**Agreement after co-registration** (556,951 land pixels):

| Band | B01 | B02 | B03 | B04 | B05 | B06 | B07 | B08 | B8A | B09 | B11 | B12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bias (S2 − EnMAP) | .010 | .014 | .011 | .010 | .022 | .019 | .016 | .008 | .011 | .000 | .015 | .018 |
| RMSE | .015 | .018 | .016 | .018 | .025 | .025 | .026 | .027 | .024 | .028 | .023 | .024 |
| R² | .84 | .90 | .91 | .95 | .95 | .94 | .95 | .92 | .95 | .89 | .95 | .96 |
| slope | .84 | .99 | .99 | 1.02 | 1.02 | 1.02 | .99 | .97 | .95 | .91 | 1.03 | 1.09 |

**Reading.** The two L2A products differ mainly by an **additive offset**: Sentinel-2 is
0.008–0.022 brighter, with slopes close to 1 in the visible-to-SWIR bands. An offset of
this kind is what different aerosol and adjacency handling in two atmospheric-correction
chains would produce; it is also what a per-band linear adjustment removes. The lower
slope in B01 and B09 is consistent with aerosol and water-vapour bands where both
processors rely most on their atmospheric models. Including water and tidal flats
(618,930 pixels) increases RMSE by about 0.004 in the visible bands.

![Scatter B8A](figures/scatter_B8A.png)

**CHIME-like cube.** 211 target bands, of which 169 are formed and 42 masked: outside the
EnMAP range, inside the 1340–1460 and 1790–1960 nm water-vapour windows, or with no valid
source support (EnMAP L2A blanks 1331–1390 nm). The cube is written as Zarr with a STAC
Item that records each band's status and the processing provenance.

**Uncertainty.** Each band carries σ = √(noise² + residual²): noise from adjacent-pixel
differences (an upper bound on sensor noise, median 0.0012) and the cross-sensor residual
after band adjustment, interpolated between S2 band centres (median 0.017). The
cross-sensor term dominates by an order of magnitude, so for this pair **harmonisation,
not sensor noise, limits consistency**.

![Spectra](figures/spectra.png)

![Uncertainty](figures/uncertainty.png)

## Stage 2 — temporal densification

**Method.** On the same-day pair, learn a mapping from the 12 Sentinel-2 bands to the
169 valid CHIME-like bands (1.46 million clear pixels). Two bootstrap ensembles are
compared, PLS regression (5 members, 12 components) and an MLP (3 members, 2 × 128 units),
with **spatial block cross-validation**: 32 × 32-pixel blocks (640 m) are assigned to 5 folds,
so held-out pixels are never neighbours of training pixels. The selected model is then
applied to every Sentinel-2 date of 2022 in a 5 × 5 km cropland window (30 of 37 dates with
> 60 % clear pixels), giving a (time, band, y, x) cube with band status `inferred`.

| Model | held-out RMSE | spectral angle | 2σ coverage of raw ensemble spread | factor to reach 95 % |
|---|---|---|---|---|
| PLS ensemble | 0.018 | 6.7° | 4 % | 89 |
| MLP ensemble | **0.015** | **3.2°** | 51 % | 6.4 |

![Fusion CV](figures/fusion_cv.png)

**Reading.** The MLP halves the spectral-angle error of the linear model. Error is lowest
in the visible (mean RMSE 0.010), where S2 samples densely, and highest across the
750–1300 nm NIR plateau (0.018, maximum 0.022 at the 1120 nm water band), where a single
broad S2 band (B08) and B8A must explain the whole shape. The more important result is
about uncertainty: **bootstrap ensemble spread underestimates the real error by a factor of
6 (MLP) to 90 (PLS)**. Resampling the training data captures model variance, not the
information Sentinel-2 never measured. The σ written to the cube is therefore recalibrated
on held-out blocks (one global factor); a per-band and per-land-cover error model is the
obvious next step.

![Dense series](figures/dense_series.png)

**Temporal analysis.** On the NDVI series of 400 random pixels (median 30 clear
observations), a Whittaker smoother (λ = 1000) fills cloud gaps; a seasonal model
(mean + trend + one harmonic per segment) is fitted with an optimal break search
(dynamic programming, BIC, minimum segment 20 % of the observations), following the
BFAST Lite model. 57 % of pixels show at least one break, with break dates clustered at
day 122–225 (median 180). With a single year these are **management events (emergence,
harvest, mowing)**, not land-cover change; detecting change proper needs several years,
which is exactly where BFAST-type methods are used.

![NDVI breaks](figures/ndvi_breaks.png)

## Stage 3 — does a wavelength-aware foundation model see the same place?

**Method.** DOFA generates its patch-embedding weights from each band's wavelength, so it
accepts the 169-band CHIME-like cube and 12-band Sentinel-2 alike. For 60 patches of
224 × 224 px (4.5 km, stride 112 px) I compare embeddings of (A) the CHIME-like cube,
(B) EnMAP simulated as Sentinel-2, and (C) observed Sentinel-2. Retrieval = share of
patches whose nearest neighbour in the other sensor's set is the same location
(chance = 1/60 = 0.017). "Centred" subtracts each sensor's mean embedding.

| Pair | cos matched (raw) | retrieval (raw) | cos matched / mismatched (centred) | retrieval (centred) |
|---|---|---|---|---|
| S2 simulated from EnMAP vs S2 observed (same 12 wavelengths) | 0.998 | 0.43 | 0.91 / 0.06 | **1.00** |
| CHIME-like (169 bands) vs S2 observed | 0.933 | 0.017 | 0.05 / 0.00 | 0.07 |
| CHIME-like vs S2 simulated (same pixels, different bands) | 0.941 | 0.017 | 0.05 / 0.00 | 0.05 |

**Reading.** With the same band set, EnMAP-derived and Sentinel-2 patches are
unambiguous matches once a per-sensor offset is removed: the harmonised data are
consistent in feature space as well as in reflectance. With different band sets, the
embedding is dominated by the band configuration: the offset between the two sensor
means is 5.7 times the within-sensor spread, and even after centring retrieval is barely
above chance. Wavelength conditioning lets one model ingest any sensor, but **does not
by itself make representations sensor-invariant**; spectral harmonisation to a common
band definition (or cross-sensor fine-tuning) remains a precondition for using such
models across EnMAP, PRISMA, EMIT and CHIME. Caveat: 60 overlapping patches from one scene.

## Stage 4 — an LLM agent over the cubes

`hsih ask` runs a Claude tool-use loop. The model never sees arrays; it calls typed
tools (`get_spectrum`, `vegetation_indices`, `ndvi_time_series`, `sensor_agreement`,
`describe_data`) that return compact JSON with uncertainties and band status, and it is
instructed to cite those numbers and to say whether a value was observed or inferred.
The tools are unit-tested offline; a live run needs an Anthropic API key.

## Limits and next steps

- **One scene, one site.** Next: the Demmin (DE) calibration site, which has five
  low-cloud EnMAP acquisitions in 2024 and same-day Sentinel-2 on two of them, to test
  whether the band offsets are stable over time (registration with DLR required).
- **L2A as delivered.** The offset could be traced to the atmospheric correction by
  re-processing both from top-of-atmosphere radiance with one algorithm (e.g. EnPT/SICOR
  for EnMAP, or ISOFIT for both).
- **Global shift only.** AROSICS local co-registration would handle non-rigid offsets.
- **No BRDF normalisation.** Both sensors view near-nadir here; for DESIS/PRISMA off-nadir
  acquisitions this becomes the main term.
- **Uncertainty.** The per-band σ is spatially constant; a pixel-wise budget (radiometric
  noise model, registration error × local gradient) is the next refinement.
