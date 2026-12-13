"""Sensor-off what-if: the map with some stations removed, next to the same map with every station on.

    from service import whatif; whatif.compute(origin_unix, ["KR:111121", "KR:111123"])

Targets: grid cells within 30 km of an off station, plus the off stations' own locations. Each target is computed
twice with the unchanged feature code: all stations (before) and without the off stations (after), as
F.location_table(..., F.point_candidates(lon, lat, exclude=off), F.point_static(lon, lat), method, k) -> map model.
Time axis: the 72-hour window ending at the origin, as in service.live (final.config.HOURS / origins replaced in the
worker processes only). 2024 origins get a window work dir cut from TSA_WORK's panel.npz and the bundled ASOS
(service/store/whatif/<origin>/); the live origin uses service/store/live/{work,asos}. final/ is not modified.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from service import live as L

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
STORE = Path(os.environ.get("TSA_SERVICE_STORE", HERE / "store"))
ASOS_BUNDLE = REPO / "datasets" / "asos_national_2021_2024" / "stations"
RADIUS_KM = 30.0
WORKERS = 4
QS = (0.1, 0.5, 0.9)
_CACHE = {}                    # (origin, sorted off keys, model) -> result; ponytail: unbounded, add LRU if memory matters


def _km(lon, lat, lons, lats):
    p1, p2 = np.radians(lat), np.radians(lats)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lons - lon) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(a))


@lru_cache(1)
def _panel(path):
    z = np.load(path)
    return list(z["keys"]), z["pm25"], pd.to_datetime(z["hours_utc"] * 3600, unit="s", utc=True).tz_convert(L.TZ)


def _src_work():
    return Path(os.environ.get("TSA_WORK", REPO / "work" / "shared_prepared_inputs"))


def _window_dirs(origin):
    """(work, asos) dirs whose 72-hour window ends at origin: the live dirs for the live hour, else cut from 2024."""
    now = pd.Timestamp(origin, unit="s", tz="UTC").tz_convert(L.TZ)
    latest = STORE / "live" / "latest.npz"
    if latest.exists() and int(np.load(latest)["origin"]) == origin:
        return STORE / "live" / "work", STORE / "live" / "asos", now
    root = STORE / "whatif" / now.strftime("%Y%m%d%H")
    if not (root / "work" / "panel.npz").exists():
        keys, pm, hours = _panel(str(_src_work() / "panel.npz"))
        j = hours.get_loc(now)
        if j < L.WINDOW_H - 1:
            raise ValueError("origin outside the stored panel")
        sl = slice(j - L.WINDOW_H + 1, j + 1)
        long = pd.DataFrame(pm[sl], index=hours[sl], columns=keys).rename_axis("time_kst").reset_index() \
            .melt(id_vars="time_kst", var_name="station_key", value_name="pm25")
        cols = ["station_id", "time_kst", "temperature_c", "relative_humidity_pct", "station_pressure_hpa",
                "sea_level_pressure_hpa", "wind_u_mps", "wind_v_mps", "rain_3h_mm", "rain_6h_mm", "rain_3h_mm_strict",
                "rain_3h_coverage_hours", "rain_3h_complete", "rain_3h_assumed_zero_interval_count"]
        a0 = now - pd.Timedelta(hours=L.WINDOW_H + 6)
        # ponytail: the live column set (cleaned values, no per-variable QC flags), same as the live map
        asos = pd.concat([pd.read_parquet(f, columns=cols, filters=[("time_kst", ">=", a0), ("time_kst", "<=", now)])
                          for f in sorted(ASOS_BUNDLE.glob("ASOS_*.parquet"))], ignore_index=True)
        asos["station_id"] = asos.station_id.astype(str)
        old, L.SRC_WORK = L.SRC_WORK, _src_work()                 # live.prepare copies static files from SRC_WORK
        try:
            L.prepare(long, asos, now, work=root / "work", adir=root / "asos")
        finally:
            L.SRC_WORK = old
    return root / "work", root / "asos", now


_W = {}


def _init(work, asos, now_iso, model_path):
    os.environ["TSA_WORK"], os.environ["TSA_ASOS"] = str(work), str(asos)     # before final/ is imported
    L._patch(now_iso)
    import pickle
    _W["m"] = pickle.loads(Path(model_path).read_bytes())
    _W["setting"] = json.loads((STORE / "meta.json").read_text(encoding="utf-8")).get("setting", "wind_k64")


def _job(batch):
    """Locations [(lon, lat, exclude)] -> q [location, horizon, quantile] at the origin (NaN: no donor within 50 km)."""
    from final import config as C
    from final import data as D
    from final import features as F
    from final.experiments import parse
    models, cols = _W["m"]
    cfg = parse(_W["setting"])
    f = pd.concat([F.location_table("WHATIF", lon, lat, F.point_candidates(lon, lat, exclude=frozenset(ex)),
                                    F.point_static(lon, lat), cfg["method"], cfg["k"])[0].iloc[-1:]
                   for lon, lat, ex in batch], ignore_index=True)
    for c in cols:                                       # same column handling as service.build._point
        if c not in f:
            f[c] = np.nan
    x = D.to_lgb(f, cols)
    q = np.stack([np.stack([models[(h, a)].predict(x) for a in QS], 1) for h in C.HORIZONS], 1)
    q = np.maximum.accumulate(np.clip(q, 0, None), axis=2)
    q[~np.isfinite(f.nearest_valid_km.to_numpy(float))] = np.nan
    return q


_POOL = {}


def _pool(init):
    """Keep one warm pool per (window, model): spawning workers costs ~10 s, a what-if on warm workers a few s."""
    if _POOL.get("init") != init:
        if "ex" in _POOL:
            _POOL["ex"].shutdown()
        _POOL.update(init=init, ex=ProcessPoolExecutor(WORKERS, initializer=_init, initargs=init))
    return _POOL["ex"]


def compute(origin, off, model="model.pkl"):
    """origin: UNIX seconds; off: station keys to switch off. Returns cells / sites with q10/q50/q90 per horizon."""
    off = tuple(sorted(set(off)))
    key = (int(origin), off, model)
    if key in _CACHE:
        return _CACHE[key]
    work, asos, now = _window_dirs(int(origin))
    m = pd.read_parquet(work / "stations_master.parquet").set_index("station_key")
    g = pd.read_parquet(STORE / "grid.parquet")
    glon, glat = g.lon.to_numpy(), g.lat.to_numpy()
    near = np.zeros(len(g), bool)
    for k in off:
        near |= _km(m.lon[k], m.lat[k], glon, glat) <= RADIUS_KM
    cells = np.flatnonzero(near)
    pts = [(glon[i], glat[i]) for i in cells] + [tuple(m.loc[k, ["lon", "lat"]].astype(float)) for k in off]
    jobs = [(lon, lat, ()) for lon, lat in pts] + [(lon, lat, off) for lon, lat in pts]
    ex = _pool((work, asos, now.isoformat(), STORE / model))
    step = -(-len(jobs) // WORKERS)                                # contiguous chunks keep the order
    out = np.concatenate(list(ex.map(_job, [jobs[i:i + step] for i in range(0, len(jobs), step)])))
    before, after = out[:len(pts)], out[len(pts):]
    z = np.load(work / "panel.npz")
    obs_row = dict(zip(z["keys"], z["pm25"][-1]))                  # the window ends at the origin hour
    n = len(cells)
    res = {"origin": int(origin), "off": list(off), "cells": cells, "before": before[:n], "after": after[:n],
           "site_before": before[n:], "site_after": after[n:],
           "site_obs": np.array([obs_row.get(k, np.nan) for k in off], float)}
    _CACHE[key] = res
    return res
