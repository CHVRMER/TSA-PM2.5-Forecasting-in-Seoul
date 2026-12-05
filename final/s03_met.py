"""Step 4: weather at every station location and origin - GDAS1 (bilinear) + optional ASOS residual correction.

GDAS1: NOAA ARL packed files (global 1 deg, 360 x 181, 3-hourly). Surface variable names in GDAS_VARS must be
checked against the first file (`python -m final.s03_met --inventory`); precipitation accumulation length too.
ASOS: KMA hourly CSV exports (cp949) in RAW['asos'] plus a station list with columns 지점, 위도, 경도.
Residual correction: residual = ASOS - GDAS1 at the ASOS site; IDW (power 2, up to 5 sites within 50 km) of residuals
added to GDAS1 at the target. ASOS sites within 1 km of the target are never used (target has no weather sensor).
Wind is corrected as u, v components. Selector wind always uses raw GDAS1 (sel_u, sel_v).

Outputs (WORK): met_at_station.parquet [station_key, time_kst, gdas_kind, raw gdas vars, corrected vars, derived]
                met_asos_loso.csv  ASOS leave-one-site-out check (2023) to decide MET_MODE
Usage: python -m final.s03_met [--inventory FILE] [--no-asos]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from final import config as C

GDAS_VARS = {"u10": "U10M", "v10": "V10M", "t2m": "T02M", "rh2m": "RH2M", "pblh": "PBLH", "psfc": "PRSS", "prcp": "TPP6"}
GRID = dict(nx=360, ny=181, lon0=0.0, lat0=-90.0, d=1.0)      # GDAS1 lat-lon grid, point (1,1) at 0E 90S
MET_MODE = "gdas"                                             # (val) "gdas" or "gdas+asos" after met_asos_loso.csv
VARS = ("u10", "v10", "t2m", "rh2m", "pblh", "psfc", "prcp")


# --------------------------------------------------------------------------------------- ARL reader
def _label(b):
    s = b[:50].decode("ascii")
    return dict(yy=int(s[0:2]), mm=int(s[2:4]), dd=int(s[4:6]), hh=int(s[6:8]), fc=int(s[8:10]), lev=int(s[10:12]),
                var=s[14:18], exp=int(s[18:22]), var1=float(s[36:50]))


def _unpack(packed, exp, var1, nx, ny):
    d = (np.frombuffer(packed, np.uint8).astype(np.float64) - 127.0) / 2.0 ** (7 - exp)
    d = d.reshape(ny, nx)
    col0 = var1 + np.cumsum(d[:, 0])
    out = np.empty_like(d)
    out[:, 0] = col0
    out[:, 1:] = col0[:, None] + np.cumsum(d[:, 1:], axis=1)
    return out


def read_arl(path, want=None, inventory=False):
    """Yield (time_utc, var, 2-D field) for surface (level 0) records of one ARL file."""
    raw = Path(path).read_bytes()
    nxy = GRID["nx"] * GRID["ny"]
    rec = 50 + nxy
    assert len(raw) % rec == 0, f"{path}: size not a multiple of {rec}; grid is not GDAS1 1 deg"
    want = set(want or GDAS_VARS.values())
    seen = set()
    for i in range(0, len(raw), rec):
        lab = _label(raw[i:i + 50])
        if lab["var"] == "INDX":
            continue
        t = pd.Timestamp(2000 + lab["yy"], lab["mm"], lab["dd"], lab["hh"], tz="UTC")
        if inventory and lab["lev"] == 0:
            seen.add(lab["var"])
            continue
        if lab["lev"] == 0 and lab["var"] in want:
            yield t, lab["var"], _unpack(raw[i + 50:i + rec], lab["exp"], lab["var1"], GRID["nx"], GRID["ny"])
    if inventory:
        print("surface variables:", sorted(seen))


def bilinear(field, lon, lat):
    x = (np.mod(lon, 360) - GRID["lon0"]) / GRID["d"]
    y = (lat - GRID["lat0"]) / GRID["d"]
    i0, j0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - i0, y - j0
    i1 = (i0 + 1) % GRID["nx"]
    f = field
    return ((1 - fx) * (1 - fy) * f[j0, i0] + fx * (1 - fy) * f[j0, i1] + (1 - fx) * fy * f[j0 + 1, i0] + fx * fy * f[j0 + 1, i1])


def gdas_at(points):
    """points: DataFrame[key, lon, lat] -> long table [key, time_utc, var columns] for 2021-2024 origins."""
    files = sorted(C.RAW["gdas1"].glob("gdas1.*"))
    assert files, f"no GDAS1 files in {C.RAW['gdas1']}"
    rows = {}
    inv = {v: k for k, v in GDAS_VARS.items()}
    for f in files:
        for t, var, fld in read_arl(f):
            rows.setdefault(t, {})[inv[var]] = bilinear(fld, points.lon.to_numpy(), points.lat.to_numpy())
    out = []
    for t, d in sorted(rows.items()):
        out.append(pd.DataFrame({"key": points.key.to_numpy(), "time_utc": t, **d}))
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------------------- ASOS
def load_asos():
    meta = pd.read_csv(C.RAW["asos_meta"], encoding="cp949")
    meta = meta.rename(columns={meta.columns[0]: "stn"})
    lat = next(c for c in meta.columns if "위도" in c)
    lon = next(c for c in meta.columns if "경도" in c)
    meta = meta.groupby("stn")[[lon, lat]].last().rename(columns={lon: "lon", lat: "lat"}).reset_index()
    frames = []
    for f in sorted(C.RAW["asos"].rglob("*.csv")):
        if f == C.RAW["asos_meta"]:
            continue
        d = pd.read_csv(f, encoding="cp949")
        c = d.columns   # KMA order: 지점,지점명,일시,기온,QC,강수량,QC,풍속,QC,풍향,QC,습도,QC,증기압,이슬점,현지기압,QC,해면기압,...
        spd, wd = pd.to_numeric(d[c[7]], errors="coerce"), pd.to_numeric(d[c[9]], errors="coerce")
        frames.append(pd.DataFrame({
            "stn": d[c[0]], "time_kst": pd.to_datetime(d[c[2]]).dt.tz_localize(C.TZ),
            "t2m": pd.to_numeric(d[c[3]], errors="coerce"), "prcp": pd.to_numeric(d[c[5]], errors="coerce").fillna(0.0),
            "u10": np.where(spd.eq(0), 0.0, -spd * np.sin(np.radians(wd))),
            "v10": np.where(spd.eq(0), 0.0, -spd * np.cos(np.radians(wd))),
            "rh2m": pd.to_numeric(d[c[11]], errors="coerce"), "psfc": pd.to_numeric(d[c[15]], errors="coerce")}))
    obs = pd.concat(frames, ignore_index=True).drop_duplicates(["stn", "time_kst"])
    return meta, obs


def idw_weights(tlon, tlat, slon, slat, exclude_km=1.0, radius=C.RADIUS_KM, k=5):
    """Static weights [targets x sites]: the k nearest sites within radius, sites closer than exclude_km dropped."""
    d = C.haversine(np.asarray(tlon)[:, None], np.asarray(tlat)[:, None], np.asarray(slon)[None], np.asarray(slat)[None])
    d = np.where((d > exclude_km) & (d <= radius), d, np.inf)
    keep = np.argsort(d, 1)[:, :k]
    w = np.zeros_like(d)
    rows = np.arange(len(d))[:, None]
    w[rows, keep] = 1 / np.maximum(d[rows, keep], 1e-6) ** C.IDW_POWER
    w[~np.isfinite(d)] = 0.0
    return w


def idw_apply(R, W):
    """R [times x sites] residuals (NaN allowed), W [targets x sites] -> [times x targets], 0 where nothing usable."""
    ok = np.isfinite(R)
    num = np.nan_to_num(R) @ W.T
    den = ok.astype(float) @ W.T
    return np.where(den > 0, num / np.where(den > 0, den, 1), 0.0)


# --------------------------------------------------------------------------------------- build
def derive(df, u="u10", v="v10", pre=""):
    ws = np.hypot(df[u], df[v])
    wd = (np.degrees(np.arctan2(-df[u], -df[v])) + 360) % 360           # direction the wind blows FROM
    df[pre + "ws"], df[pre + "wd"] = ws, wd
    df[pre + "calm"] = ws < C.CALM_MS
    sector = np.select([(wd >= 225) & (wd < 315), (wd >= 315) | (wd < 45), (wd >= 45) & (wd < 135)], ["W", "N", "E"], "S")
    df[pre + "wind_sector"] = np.where(df[pre + "calm"], "calm", sector)
    df[pre + "westerly"] = df[u]                                         # wind from the west -> u > 0
    return df


def build(use_asos=True):
    m = pd.read_parquet(C.work("stations_master.parquet"))
    pts = m[m.country.eq("KR")].rename(columns={"station_key": "key"})[["key", "lon", "lat"]]
    g = gdas_at(pts)
    g["time_kst"] = pd.DatetimeIndex(g.time_utc).tz_convert(C.TZ)
    g["gdas_kind"] = np.where(np.isin(pd.DatetimeIndex(g.time_utc).hour, C.GDAS_ANALYSIS_UTC), "analysis", "forecast3h")
    for v in VARS:
        g["c_" + v] = g[v]
    if use_asos and C.RAW["asos_meta"].exists():
        meta, obs = load_asos()
        sites = meta.rename(columns={"stn": "key"})
        gs = gdas_at(sites.assign(key=sites.key.astype(str)))
        gs["time_kst"] = pd.DatetimeIndex(gs.time_utc).tz_convert(C.TZ)
        res = gs.merge(obs.assign(key=obs.stn.astype(str)), on=["key", "time_kst"], suffixes=("_g", ""))
        for v in VARS:
            res[v] = res[v] - res[v + "_g"]
        site_xy = sites.set_index(sites.key.astype(str))[["lon", "lat"]]
        W = idw_weights(pts.lon, pts.lat, site_xy.lon, site_xy.lat)
        for v in VARS:
            R = res.pivot(index="time_kst", columns="key", values=v).reindex(columns=site_xy.index)
            est = pd.DataFrame(idw_apply(R.to_numpy(float), W), index=R.index, columns=pts.key.to_numpy())
            est = est.stack().rename("r_" + v).reset_index().rename(columns={"level_1": "key"})
            g = g.merge(est, on=["key", "time_kst"], how="left")
            g["c_" + v] = g[v] + g["r_" + v].fillna(0.0)
        asos_loso(res, site_xy).to_csv(C.work("met_asos_loso.csv"), index=False)
    pre = "c_" if MET_MODE == "gdas+asos" else ""
    out = g[["key", "time_kst", "gdas_kind"]].rename(columns={"key": "station_key"})
    for v in VARS:
        out[v] = g[pre + v]
    out = derive(out)
    out["sel_u"], out["sel_v"] = g["u10"].to_numpy(), g["v10"].to_numpy()             # selector wind: raw GDAS1
    out = derive(out, "sel_u", "sel_v", pre="sel_")
    out.to_parquet(C.work("met_at_station.parquet"), index=False)
    return out


def asos_loso(res, site_xy):
    """2023 check: MAE of GDAS1 alone vs GDAS1 + residual IDW at each held-out ASOS site."""
    r = res[pd.DatetimeIndex(res.time_kst).year == 2023]
    W = idw_weights(site_xy.lon, site_xy.lat, site_xy.lon, site_xy.lat, exclude_km=0.001)   # own site excluded
    out = []
    for v in VARS:
        R = r.pivot(index="time_kst", columns="key", values=v).reindex(columns=site_xy.index).to_numpy(float)
        est = idw_apply(R, W)
        ok = np.isfinite(R)
        out.append({"var": v, "mae_gdas": np.abs(R[ok]).mean(), "mae_gdas_asos": np.abs(R - est)[ok].mean(), "n": int(ok.sum())})
    return pd.DataFrame(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory")
    ap.add_argument("--no-asos", action="store_true")
    a = ap.parse_args()
    if a.inventory:
        for _ in read_arl(a.inventory, inventory=True):
            pass
    else:
        print(build(not a.no_asos).describe().T.to_string())
