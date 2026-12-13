"""Map service API (phase 1 demo): serves service/store built by service.build.

    python -m uvicorn service.app:app --port 8000      # then open http://localhost:8000

GET /api/meta                      grid points, origins, horizons, quantiles, grade breaks, now
GET /api/field?origin=I&h=H&band=q50  one quantile band (q10|q50|q90, default q50) per grid point (null = no estimate)
GET /api/stations?time=UNIX        Korean stations' observed PM2.5 at that hour (null = missing)
GET /api/point?lon=&lat=&origin=I  nearest grid point: q10/q50/q90 per horizon, nearest-station distance
Live AirKorea / KMA readers are phase 2; keys would only ever be read from AIRKOREA_KEY / KMA_AUTH_KEY.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
STORE = HERE / "store"
app = FastAPI(title="PM2.5 map (demo)")
_S = {}


def store():
    if not _S:
        if not (STORE / "fields.npz").exists():
            raise HTTPException(503, "store not built: run python -m service.build all")
        f, s = np.load(STORE / "fields.npz"), np.load(STORE / "stations.npz")
        g = pd.read_parquet(STORE / "grid.parquet")
        _S.update(q=f["q"], near=f["nearest_km"], origins=f["origins"], lon=g.lon.to_numpy(), lat=g.lat.to_numpy(),
                  spm=s["pm"], skeys=s["keys"], slon=s["lon"], slat=s["lat"], shours=s["hours"],
                  meta=json.loads((STORE / "meta.json").read_text(encoding="utf-8")))
    return _S


def _clean(a):
    a = np.asarray(a, float)
    return [None if not np.isfinite(v) else round(float(v), 1) for v in a]


@app.get("/api/meta")
def meta():
    s = store()
    return {**s["meta"], "origins": s["origins"].tolist(), "now": int(s["origins"][-1]),
            "lon": np.round(s["lon"], 4).tolist(), "lat": np.round(s["lat"], 4).tolist()}


def _origin(i):
    s = store()
    if not 0 <= i < len(s["origins"]):
        raise HTTPException(404, "origin index out of range")
    return s


@app.get("/api/field")
def field(origin: int, h: int = 0, band: str = "q50"):
    s = _origin(origin)
    hs, bands = s["meta"]["horizons"], [f"q{round(a * 100)}" for a in s["meta"]["quantiles"]]
    if h not in hs:
        raise HTTPException(400, f"h must be one of {hs}")
    if band not in bands:
        raise HTTPException(400, f"band must be one of {bands}")
    return {"origin": int(s["origins"][origin]), "h": h, "band": band,
            band: _clean(s["q"][origin, hs.index(h), bands.index(band)])}


@app.get("/api/stations")
def stations(time: int):
    s = store()
    j = np.searchsorted(s["shours"], time)
    if j >= len(s["shours"]) or s["shours"][j] != time:
        raise HTTPException(404, "no station data for that hour")
    return {"time": time, "keys": s["skeys"].tolist(), "lon": np.round(s["slon"], 4).tolist(),
            "lat": np.round(s["slat"], 4).tolist(), "pm25": _clean(s["spm"][j])}


@app.get("/api/point")
def point(lon: float, lat: float, origin: int):
    s = _origin(origin)
    d = np.hypot((s["lon"] - lon) * np.cos(np.radians(lat)), s["lat"] - lat) * 111.0
    i = int(np.argmin(d))
    hs, qs = s["meta"]["horizons"], s["meta"]["quantiles"]
    q = s["q"][origin, :, :, i]
    return {"grid_km_away": round(float(d[i]), 1), "nearest_station_km": _clean([s["near"][origin, i]])[0],
            "origin": int(s["origins"][origin]),
            "horizons": {str(h): {f"q{int(a * 100)}": _clean([q[k, j]])[0] for j, a in enumerate(qs)} for k, h in enumerate(hs)},
            "too_far": bool(d[i] > s["meta"]["grid_km"])}


app.mount("/static", StaticFiles(directory=HERE / "web"), name="static")


@app.get("/")
def index():
    return FileResponse(HERE / "web" / "index.html")
