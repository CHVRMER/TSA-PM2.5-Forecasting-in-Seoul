"""Map service API (phase 1 demo): serves service/store built by service.build.

    python -m uvicorn service.app:app --port 8000      # then open http://localhost:8000

GET /api/meta                      grid points, origins, horizons, quantiles, grade breaks, now
GET /api/field?origin=I&h=H&band=q50  one quantile band (q10|q50|q90, default q50) per grid point (null = no estimate)
GET /api/stations?time=UNIX        Korean stations' observed PM2.5 at that hour (null = missing)
GET /api/r1?origin=I&h=H            team model R1 at the 64 evaluation sites (out-of-sample), if r1_points.npz exists
GET /api/point?lon=&lat=&origin=I  nearest grid point: q10/q50/q90 per horizon, nearest-station distance
GET /api/whatif?origin=I&exclude=KR:1,KR:2&h=0  switch up to 5 stations off (service.whatif): cells within 30 km
    [grid index, q50 all on, q50 off, difference] and sites [key, observed, q50 without it, error]; one at a time (429)
Live mode: when service.live has written store/live/latest.npz, that hour is appended as the last origin ("now")
and its station values as the last hours; /api/meta carries live/status.json. The app never reads API keys.
"""
import json
import threading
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


def _live_stamp():
    p = STORE / "live" / "latest.npz"
    return p.stat().st_mtime if p.exists() else None


def store():
    if not _S or _S.get("live_stamp") != _live_stamp():    # reload when the live updater writes a new hour
        if not (STORE / "fields.npz").exists():
            raise HTTPException(503, "store not built: run python -m service.build all")
        f, s = np.load(STORE / "fields.npz"), np.load(STORE / "stations.npz")
        g = pd.read_parquet(STORE / "grid.parquet")
        _S.clear()
        _S.update(q=f["q"], near=f["nearest_km"], origins=f["origins"], lon=g.lon.to_numpy(), lat=g.lat.to_numpy(),
                  spm=s["pm"], skeys=s["keys"], slon=s["lon"], slat=s["lat"], shours=s["hours"],
                  meta=json.loads((STORE / "meta.json").read_text(encoding="utf-8")), live_stamp=_live_stamp())
        if _S["live_stamp"] is not None:
            _add_live(_S)
    return _S


def _add_live(s):
    """Append the live hour as the last origin and the live station hours after the stored ones."""
    live = STORE / "live"
    z = np.load(live / "latest.npz")
    s["q"] = np.concatenate([s["q"], z["q"][None].astype(s["q"].dtype)])
    s["near"] = np.concatenate([s["near"], z["nearest_km"][None].astype(s["near"].dtype)])
    s["origins"] = np.append(s["origins"], z["origin"])
    if (live / "pm.parquet").exists():
        pm = pd.read_parquet(live / "pm.parquet")
        wide = pm.pivot_table(index="time_kst", columns="station_key", values="pm25").reindex(columns=s["skeys"])
        hours = pd.DatetimeIndex(wide.index).tz_convert("UTC").as_unit("s").asi8
        s["spm"] = np.concatenate([s["spm"], wide.to_numpy(s["spm"].dtype)])
        s["shours"] = np.append(s["shours"], hours)
    if (live / "status.json").exists():
        s["meta"] = {**s["meta"], "live": json.loads((live / "status.json").read_text(encoding="utf-8"))}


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


@app.get("/api/r1")
def r1(origin: int, h: int = 0):
    """Team model R1 at the 64 evaluation sites (held out of its training); empty if absent for that origin."""
    s = _origin(origin)
    path, hs = STORE / "r1_points.npz", s["meta"]["horizons"]
    if h not in hs:
        raise HTTPException(400, f"h must be one of {hs}")
    if "r1" not in s and path.exists():
        s["r1"] = dict(np.load(path))
    r = s.get("r1")
    if r is None or origin >= len(r["y_hat"]):              # no file, or the live hour (R1 needs China inputs)
        return {"keys": [], "names": [], "lon": [], "lat": [], "y_hat": []}
    return {"keys": r["keys"].tolist(), "names": r["names"].tolist(), "lon": np.round(r["lon"], 4).tolist(),
            "lat": np.round(r["lat"], 4).tolist(), "y_hat": _clean(r["y_hat"][origin, hs.index(h)])}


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


WHATIF_MODEL = "model_kr.pkl"       # KR-only live model (R1 split, 64 sites held out)
MAX_OFF = 5
_whatif_lock = threading.Lock()


def _round(v):
    return None if not np.isfinite(v) else round(float(v), 1)


@app.get("/api/whatif")
def whatif(origin: int, exclude: str, h: int = 0):
    s = _origin(origin)
    off = sorted({k.strip() for k in exclude.split(",") if k.strip()})
    hs = s["meta"]["horizons"]
    if h not in hs:
        raise HTTPException(400, f"h must be one of {hs}")
    if not 1 <= len(off) <= MAX_OFF:
        raise HTTPException(400, f"switch off 1 to {MAX_OFF} stations")
    unknown = sorted(set(off) - set(s["skeys"].tolist()))
    if unknown:
        raise HTTPException(400, f"unknown station: {', '.join(unknown)}")
    if not _whatif_lock.acquire(blocking=False):
        raise HTTPException(429, "계산 중: 다른 센서 끄기 계산이 끝난 뒤 다시 시도하세요")
    try:
        from service import whatif as W
        r = W.compute(int(s["origins"][origin]), off, WHATIF_MODEL)
    finally:
        _whatif_lock.release()
    k, j = hs.index(h), 1                                                   # q50
    b, a = r["before"][:, k, j], r["after"][:, k, j]
    sa, so = r["site_after"][:, k, j], r["site_obs"]
    if h:                                                                   # compare with the verifying hour
        t = np.searchsorted(s["shours"], r["origin"] + 3600 * h)
        row = s["spm"][t] if t < len(s["shours"]) and s["shours"][t] == r["origin"] + 3600 * h else None
        so = [np.nan if row is None else float(row[list(s["skeys"]).index(key)]) for key in r["off"]]
    return {"origin": r["origin"], "h": h, "off": r["off"],
            "cells": [[int(i), _round(x), _round(y), _round(y - x)] for i, x, y in zip(r["cells"], b, a)],
            "sites": [[key, _round(o), _round(y), _round(y - o)] for key, o, y in zip(r["off"], so, sa)]}


app.mount("/static", StaticFiles(directory=HERE / "web"), name="static")


_V = {}


def _verify_df():
    """service.verify output (64 held-out sites, post-2024); reloaded when the file changes."""
    path = STORE / "live" / "verify.parquet"
    if not path.exists():
        return None
    if _V.get("mtime") != path.stat().st_mtime:
        d = pd.read_parquet(path)
        _V.update(mtime=path.stat().st_mtime, d=d[np.isfinite(d.y) & np.isfinite(d.q50) & np.isfinite(d.idw)])
    return _V["d"]


@app.get("/api/verify")
def verify(h: int = 0):
    """Post-2024 check at the 64 held-out sites: MAE per horizon (model vs IDW / persistence) and per-site MAE."""
    from service.verify import summary
    d = _verify_df()
    if d is None or d.empty:
        return {"ready": False}
    dh = d[d.h.eq(h)]
    per = dh.assign(e=(dh.q50 - dh.y).abs(), b=(dh.idw - dh.y).abs()).groupby("station_key")[["e", "b"]].mean()
    t = pd.DatetimeIndex(d.time_kst)
    return {"ready": True, "period": [str(t.min()), str(t.max())], "h": h,
            "summary": summary(d).reset_index().to_dict("records"),
            "sites": {k: [round(float(r.e), 2), round(float(r.b), 2)] for k, r in per.iterrows()}}


@app.get("/api/verify/site")
def verify_site(key: str, h: int = 0):
    d = _verify_df()
    if d is None:
        raise HTTPException(404, "no verification yet")
    x = d[d.station_key.eq(key) & d.h.eq(h)].sort_values("time_kst")
    if x.empty:
        raise HTTPException(404, "unknown site or horizon")
    t = pd.DatetimeIndex(x.time_kst) + pd.Timedelta(hours=h)        # plot at the valid time
    return {"t": (t.tz_convert("UTC").asi8 // 1_000_000_000).tolist(),
            **{c: _clean(x[c].to_numpy()) for c in ("y", "q10", "q50", "q90", "idw")}}


@app.get("/")
def index():
    return FileResponse(HERE / "web" / "index.html")
