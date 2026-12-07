"""Step 5-3: static terrain / land-cover features per station, coastal flag, and final target sampling.

Needs rasterio and GeoTIFF tiles: Copernicus DEM 30 m (RAW['dem']) and ESA WorldCover 10 m (RAW['landcover']);
coastline as a CSV of lon,lat points (RAW['coast']). Without rasters, columns come from the bundled
datasets/station_static/terrain_station_kr.parquet; otherwise missing sources stay NaN.
Run after s01_data: it adds coastal descriptors while preserving the frozen target IDs and folds.

Outputs (WORK): terrain_station.parquet, stations_master.parquet (updated)
Usage: python -m final.s04_terrain
"""
from pathlib import Path

import numpy as np
import pandas as pd

from final import config as C

URBAN, GREEN = (50,), (10, 20, 30)          # WorldCover classes: built-up; tree, shrub, grass
COASTAL_KM = 10.0


class Raster:
    """Point sampler over a folder of GeoTIFF tiles (nearest pixel)."""

    def __init__(self, folder):
        import rasterio
        self.tiles = [rasterio.open(p) for p in sorted(Path(folder).glob("*.tif"))]
        assert self.tiles, f"no .tif in {folder}"

    def sample(self, lon, lat):
        lon, lat = np.atleast_1d(lon).astype(float), np.atleast_1d(lat).astype(float)
        out = np.full(lon.shape, np.nan)
        for t in self.tiles:
            b = t.bounds
            m = (lon >= b.left) & (lon < b.right) & (lat > b.bottom) & (lat <= b.top) & np.isnan(out)
            if m.any():
                v = np.array([x[0] for x in t.sample(zip(lon[m], lat[m]))], float)
                if t.nodata is not None:
                    v[v == t.nodata] = np.nan
                out[m] = v
        return out


def disc(lon, lat, km, n=13):
    """Regular sample grid of points inside a disc of radius km around (lon, lat)."""
    r = np.linspace(-km, km, n)
    dx, dy = np.meshgrid(r, r)
    keep = dx ** 2 + dy ** 2 <= km ** 2
    return lon + dx[keep] / (111.32 * np.cos(np.radians(lat))), lat + dy[keep] / 110.57


def line(lon1, lat1, lon2, lat2, step_km=0.1):
    n = max(2, int(C.haversine(lon1, lat1, lon2, lat2) / step_km) + 1)
    f = np.linspace(0, 1, n)
    return lon1 + f * (lon2 - lon1), lat1 + f * (lat2 - lat1)


def build():
    m = pd.read_parquet(C.work("stations_master.parquet"))
    kr = m[m.country.eq("KR")]
    t = pd.DataFrame({"station_key": kr.station_key})
    if any(Path(C.RAW["dem"]).glob("*.tif")):
        dem = Raster(C.RAW["dem"])
        t["elev"] = dem.sample(kr.lon, kr.lat)
        rows = []
        for lo, la in zip(kr.lon, kr.lat):
            z1 = dem.sample(*disc(lo, la, 1.0))
            z5 = dem.sample(*disc(lo, la, 5.0))
            dzx = np.nanmean(dem.sample(lo + 0.0005, la) - dem.sample(lo - 0.0005, la)) / (0.001 * 111320 * np.cos(np.radians(la)))
            dzy = np.nanmean(dem.sample(lo, la + 0.0005) - dem.sample(lo, la - 0.0005)) / (0.001 * 110570)
            rows.append((np.nanstd(z1), np.nanstd(z5), np.degrees(np.arctan(np.hypot(dzx, dzy)))))
        t[["relief_1km", "relief_5km", "slope_deg"]] = rows
    if any(Path(C.RAW["landcover"]).glob("*.tif")):
        lc = Raster(C.RAW["landcover"])
        for km in (1.0, 3.0):
            frac = [(np.isin(c := lc.sample(*disc(lo, la, km, 25)), URBAN).mean(), np.isin(c, GREEN).mean())
                    for lo, la in zip(kr.lon, kr.lat)]
            t[[f"urban_{km:g}km", f"green_{km:g}km"]] = frac
    bundled = C.STATIC / "terrain_station_kr.parquet"   # same build() output, made once from the rasters
    if bundled.exists() and len(t.columns) == 1:
        t = t.merge(pd.read_parquet(bundled).drop(columns="coast_km", errors="ignore"), on="station_key", how="left")
    if Path(C.RAW["coast"]).exists():
        cst = pd.read_csv(C.RAW["coast"])
        t["coast_km"] = [C.haversine(lo, la, cst.lon.to_numpy(), cst.lat.to_numpy()).min() for lo, la in zip(kr.lon, kr.lat)]
    from final.runtime import atomic_parquet
    atomic_parquet(C.work("terrain_station.parquet"), t)
    if "coast_km" in t:
        m["coastal"] = m.station_key.map(t.set_index("station_key").coast_km <= COASTAL_KM).astype("boolean")
        # Coast/terrain is a descriptor added after cohort freezing, not a reason to redraw targets.
        atomic_parquet(C.work("stations_master.parquet"), m)
    return t


def barrier(dem, lon1, lat1, lon2, lat2):
    """Highest terrain between two stations minus the higher end point (m); <= 0 means no ridge in between."""
    z = dem.sample(*line(lon1, lat1, lon2, lat2))
    return np.nanmax(z[1:-1]) - np.nanmax(z[[0, -1]]) if len(z) > 2 else 0.0


if __name__ == "__main__":
    from final.runtime import LowDiskSpace
    try:
        print(build().describe().T.to_string())
    except LowDiskSpace as error:
        print(f"STOPPED: {error}")
        raise SystemExit(3)
