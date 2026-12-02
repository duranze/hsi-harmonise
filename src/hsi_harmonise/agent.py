"""A tool-using Claude agent that answers questions about the harmonised cubes.

The model never sees raw arrays. It calls small, typed tools that read the cubes on
disk and return compact JSON (a spectrum sampled every 20 nm, a time series, the
cross-sensor validation table), then writes an answer that cites those numbers.
The tools are plain functions in :class:`CubeTools`, so they are tested without the API.

Run: ``hsih ask "Which fields look water-stressed, and how sure are we?" --run out/groningen``
Requires ``ANTHROPIC_API_KEY`` (or an ``ant auth login`` profile).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from . import temporal as T

MODEL = "claude-opus-5-5"

SYSTEM = """You are a remote-sensing analyst working with harmonised hyperspectral data:
an EnMAP L2A scene (Groningen, NL, 2022-08-10) resampled to a CHIME-like grid
(400-2500 nm, 10 nm) on the Sentinel-2 20 m grid, the Sentinel-2 L2A series for 2022,
and a same-day EnMAP-vs-Sentinel-2 validation table.

Use the tools to get numbers; do not invent values. Coordinates are WGS84 lon/lat.
Each spectrum value comes with a 1-sigma uncertainty and a band status: 'resampled'
(from EnMAP observations) or 'inferred' (predicted from Sentinel-2). Say which you used.
Answer in concise English for a scientist: state the finding, the evidence (numbers
with units), and the main caveat. Keep it under 250 words."""


@dataclass
class CubeTools:
    """Data access for the agent. Paths point at outputs of ``scripts/run_harmonise.py``."""

    chime: xr.Dataset
    s2: xr.Dataset | None = None
    comparison: pd.DataFrame | None = None
    calls: list = field(default_factory=list)

    @classmethod
    def from_run(cls, run_dir: str | Path, s2_zarr: str | Path | None = None) -> "CubeTools":
        from .io.s2 import read_s2_zarr

        run_dir = Path(run_dir)
        chime = xr.open_zarr(run_dir / "enmap_chime_s2grid.zarr", consolidated=True)
        comp = pd.read_csv(run_dir / "s2_comparison.csv") if (run_dir / "s2_comparison.csv").exists() else None
        s2 = read_s2_zarr(s2_zarr) if s2_zarr else None
        return cls(chime=chime, s2=s2, comparison=comp)

    # -- helpers -------------------------------------------------------------
    def _xy(self, ds: xr.Dataset, lon: float, lat: float) -> tuple[float, float]:
        from pyproj import Transformer

        epsg = ds.rio.crs.to_epsg() if ds.rio.crs else 32632
        return Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)

    def _log(self, name: str, **kw) -> None:
        self.calls.append({"tool": name, **kw})

    # -- tools ---------------------------------------------------------------
    def describe_data(self) -> str:
        self._log("describe_data")
        c = self.chime
        x, y = c.x.values, c.y.values
        from pyproj import Transformer

        epsg = c.rio.crs.to_epsg() if c.rio.crs else 32632
        tr = Transformer.from_crs(epsg, 4326, always_xy=True)
        lon0, lat0 = tr.transform(x.min(), y.min())
        lon1, lat1 = tr.transform(x.max(), y.max())
        info = {
            "chime_cube": {"bands": int(c.sizes["band"]), "pixels": [int(c.sizes["y"]), int(c.sizes["x"])],
                           "status_counts": {str(k): int(v) for k, v in zip(*np.unique(c.band_status.values, return_counts=True))},
                           "bbox_lonlat": [round(lon0, 4), round(lat0, 4), round(lon1, 4), round(lat1, 4)]},
            "s2_dates": [str(t)[:10] for t in self.s2.time.values] if self.s2 is not None else [],
        }
        return json.dumps(info)

    def get_spectrum(self, lon: float, lat: float, step_nm: int = 20) -> str:
        self._log("get_spectrum", lon=lon, lat=lat)
        x, y = self._xy(self.chime, lon, lat)
        px = self.chime.sel(x=x, y=y, method="nearest")
        wl = px.wavelength.values
        keep = (np.round(wl) % step_nm == 0)
        refl = px.reflectance.values
        unc = px.uncertainty.values if "uncertainty" in px else np.full_like(refl, np.nan)
        rows = [{"nm": int(w), "refl": None if not np.isfinite(r) else round(float(r), 4),
                 "sigma": None if not np.isfinite(u) else round(float(u), 4), "status": str(s)}
                for w, r, u, s, k in zip(wl, refl, unc, px.band_status.values, keep) if k]
        return json.dumps({"lon": lon, "lat": lat, "spectrum": rows})

    def vegetation_indices(self, lon: float, lat: float) -> str:
        """NDVI, NDRE, red-edge inflection (nm), NDWI(860/1240) and a 970 nm water-band depth."""
        self._log("vegetation_indices", lon=lon, lat=lat)
        x, y = self._xy(self.chime, lon, lat)
        px = self.chime.sel(x=x, y=y, method="nearest")
        r = pd.Series(px.reflectance.values, index=px.wavelength.values)

        def at(w):
            return float(r.iloc[int(np.argmin(np.abs(r.index.values - w)))])

        red, nir, re705, re740 = at(670), at(860), at(710), at(740)
        rededge = 700 + 40 * ((red + nir) / 2 - re705) / (re740 - re705) if re740 != re705 else float("nan")
        out = {
            "ndvi": (nir - red) / (nir + red),
            "ndre": (nir - at(720)) / (nir + at(720)),
            "red_edge_inflection_nm": rededge,
            "ndwi_860_1240": (nir - at(1240)) / (nir + at(1240)),
            "water_band_depth_970": 1 - at(970) / ((at(900) + at(1040)) / 2),
        }
        return json.dumps({k: round(float(v), 4) for k, v in out.items()})

    def ndvi_time_series(self, lon: float, lat: float) -> str:
        """Sentinel-2 NDVI for clear dates, Whittaker-smoothed curve summary and breakpoints."""
        self._log("ndvi_time_series", lon=lon, lat=lat)
        if self.s2 is None:
            return json.dumps({"error": "no Sentinel-2 series loaded"})
        x, y = self._xy(self.s2, lon, lat)
        px = self.s2.sel(x=x, y=y, method="nearest")
        nd = T.ndvi(px.reflectance.sel(band="B08").values, px.reflectance.sel(band="B04").values)
        nd = np.where(px.quality.values == 0, nd, np.nan)
        doy = pd.DatetimeIndex(px.time.values).dayofyear.values.astype(float)
        ok = np.isfinite(nd)
        res = {"dates": [str(t)[:10] for t, k in zip(px.time.values, ok) if k],
               "ndvi": [round(float(v), 3) for v in nd[ok]]}
        if ok.sum() >= 6:
            grid, z = T.whittaker(doy[ok], nd[ok], lam=1e3)
            res["smoothed_peak"] = {"doy": int(grid[np.argmax(z)]), "ndvi": round(float(z.max()), 3)}
            bp = T.breakpoints(doy[ok], nd[ok], order=1, h=0.25, max_breaks=1)
            res["breakpoint_doy"] = [int(b) for b in bp["break_times"]]
        return json.dumps(res)

    def sensor_agreement(self) -> str:
        """Same-day EnMAP (simulated S2) vs Sentinel-2: per band bias, RMSE, R² after co-registration."""
        self._log("sensor_agreement")
        if self.comparison is None:
            return json.dumps({"error": "no comparison table"})
        d = self.comparison[self.comparison.stage == "after_shift"]
        return d[["band", "wavelength_nm", "n", "bias", "rmse", "r2", "slope", "offset"]].round(4).to_json(orient="records")


def ask(question: str, tools: CubeTools, *, model: str = MODEL, effort: str = "high") -> str:
    """Run the tool loop and return the final answer text."""
    import anthropic
    from anthropic import beta_tool

    @beta_tool
    def describe_data() -> str:
        """List the loaded cubes: band counts, band status, bounding box (lon/lat), Sentinel-2 dates."""
        return tools.describe_data()

    @beta_tool
    def get_spectrum(lon: float, lat: float) -> str:
        """Harmonised CHIME-like reflectance spectrum at a point, every 20 nm, with 1-sigma uncertainty and band status.

        Args:
            lon: Longitude in degrees (WGS84).
            lat: Latitude in degrees (WGS84).
        """
        return tools.get_spectrum(lon, lat)

    @beta_tool
    def vegetation_indices(lon: float, lat: float) -> str:
        """Hyperspectral indices at a point: NDVI, NDRE, red-edge inflection (nm), NDWI(860/1240), 970 nm water-band depth.

        Args:
            lon: Longitude in degrees (WGS84).
            lat: Latitude in degrees (WGS84).
        """
        return tools.vegetation_indices(lon, lat)

    @beta_tool
    def ndvi_time_series(lon: float, lat: float) -> str:
        """Sentinel-2 NDVI time series (2022, clear dates) at a point, smoothed peak and detected breakpoint (day of year).

        Args:
            lon: Longitude in degrees (WGS84).
            lat: Latitude in degrees (WGS84).
        """
        return tools.ndvi_time_series(lon, lat)

    @beta_tool
    def sensor_agreement() -> str:
        """Per-band agreement between EnMAP (convolved to Sentinel-2 bands) and same-day Sentinel-2: bias, RMSE, R²."""
        return tools.sensor_agreement()

    client = anthropic.Anthropic()
    runner = client.beta.messages.tool_runner(
        model=model,
        max_tokens=16000,
        system=SYSTEM,
        thinking={"type": "adaptive"},
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        tools=[describe_data, get_spectrum, vegetation_indices, ndvi_time_series, sensor_agreement],
        messages=[{"role": "user", "content": question}],
    )
    final = runner.until_done()
    if final.stop_reason == "refusal":
        return "The request was declined by the model."
    return "".join(b.text for b in final.content if b.type == "text")
