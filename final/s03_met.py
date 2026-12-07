"""ASOS-only weather interpolation for targets without local weather sensors.

Reads the audited national 96-site preprocessing output directly, or legacy tidy/KMA exports. Time is KST;
wind is interpolated as u/v; all donors within 1 km of each target are excluded. Audited causal 3/6-hour rain,
QC, assumed-zero indicators and historical coordinates are retained. No missing/failed observations are
silently relabelled dry, and no boundary-layer height is invented. GDAS1/HYSPLIT execution is deferred.

Default: <repo>/datasets/asos_national_2021_2024 (independent of the working directory).
TSA_ASOS overrides the data directory; TSA_ASOS_META optionally overrides metadata_snapshot/stations.csv.
Outputs: met_at_station.parquet, met_asos_loso.csv (2023 only), met_asos_provenance.json.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from final import config as C
from final.runtime import atomic_parquet, atomic_csv, atomic_json

GDAS_VARS = {"u10": "U10M", "v10": "V10M", "t2m": "T02M", "rh2m": "RH2M", "pblh": "PBLH", "psfc": "PRSS", "prcp": "TPP6"}
GRID = dict(nx=360, ny=181, lon0=0.0, lat0=-90.0, d=1.0)      # GDAS1 lat-lon grid, point (1,1) at 0E 90S
MET_MODE = "asos"                     # GDAS1/HYSPLIT are deferred; the old reader is retained for inspection only.
ASOS_RADIUS_KM, ASOS_K = 100.0, 5
VARS = ("u10", "v10", "t2m", "rh2m", "pblh", "psfc", "prcp")
ASOS_VARS = ("u10", "v10", "t2m", "rh2m", "psfc", "mslp", "prcp", "prcp6h", "prcp_strict",
             "rain3h_complete", "rain3h_assumedzero_count", "rain3h_coverage_hours")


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
def _check_asos_file(path):
    """Report absent files and unresolved Git LFS placeholders before parsing source data."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"ASOS input file not found: {path}; restore the dataset or set TSA_ASOS/TSA_ASOS_META")
    with path.open("rb") as stream:
        header = stream.read(128)
    if header.lstrip().startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise ValueError(f"ASOS input is a Git LFS pointer, not data: {path}; fetch the actual file before running")


def _read_csv(path):
    _check_asos_file(path)
    for encoding in ("utf-8-sig", "cp949"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            pass
    raise ValueError(f"cannot decode ASOS CSV: {path}")


def kst_index(values):
    """Naive KMA time is already KST; aware time is converted, never shifted by another nine hours."""
    t = pd.DatetimeIndex(pd.to_datetime(values))
    return t.tz_localize(C.TZ) if t.tz is None else t.tz_convert(C.TZ)


def _numeric(d, names, default=np.nan):
    for name in names:
        if name in d:
            x = pd.to_numeric(d[name], errors="coerce").astype(float)
            return x.where(np.isfinite(x))
    return pd.Series(default, index=d.index, dtype=float)


def normalize_asos(d):
    """Adapt the audited 96-site training output or legacy tidy/KMA tables without changing sources.

    prcp is a causal THREE-HOUR accumulation in mm, not a mixture of hourly and winter three-hour reports.
    The audited conditional-zero values are accepted; remaining missing/failed-QC values are not zero-filled.
    QC-blank numerical readings remain usable but are not relabelled 'QC normal'.
    """
    d = d.copy()
    clean = "temperature_c" in d
    out = pd.DataFrame(index=d.index)
    for name in ("station_id", "stn", "stnId", "지점"):
        if name in d:
            out["stn"] = d[name].astype(str).str.replace(r"\.0$", "", regex=True)
            break
    else:
        raise ValueError("ASOS table needs station_id/stn/지점")
    name = next((c for c in ("time_kst", "tm", "일시") if c in d), None)
    if name is None:
        raise ValueError("ASOS table needs time_kst/tm/일시")
    out["time_kst"] = kst_index(d[name])
    mapping = {"t2m": ("temperature_c", "t2m", "ta", "기온(°C)"),
               "rh2m": ("relative_humidity_pct", "rh2m", "hm", "습도(%)"),
               "psfc": ("station_pressure_hpa", "psfc", "pa", "현지기압(hPa)"),
               "mslp": ("sea_level_pressure_hpa", "mslp", "ps", "해면기압(hPa)"),
               "u10": ("wind_u_mps", "u10"), "v10": ("wind_v_mps", "v10")}
    for target, names in mapping.items():
        out[target] = _numeric(d, names)
    for target, lo, hi in (("t2m", -80, 60), ("rh2m", 0, 100), ("psfc", 500, 1100), ("mslp", 800, 1100),
                           ("u10", -100, 100), ("v10", -100, 100)):
        out[target] = out[target].where(out[target].between(lo, hi))
    if not any(c in d for c in ("wind_u_mps", "u10")):
        spd = _numeric(d, ("wind_speed_mps", "ws", "풍속(m/s)"))
        wd = _numeric(d, ("wind_direction_deg", "wd", "풍향(16방위)"))
        spd = spd.where(spd >= 0)
        # KMA wd is degrees in the API and hourly exports (360=N; 0 is the calm code).
        wd = wd.where((wd > 0) & (wd <= 360))
        out["u10"] = np.where(spd.eq(0), 0.0, -spd * np.sin(np.radians(wd)))
        out["v10"] = np.where(spd.eq(0), 0.0, -spd * np.cos(np.radians(wd)))
    if clean:
        out["prcp"] = _numeric(d, ("rain_3h_mm",))
        out["prcp6h"] = _numeric(d, ("rain_6h_mm",))
        out["prcp_strict"] = _numeric(d, ("rain_3h_mm_strict",))
        for source, target in (("rain_3h_complete", "rain3h_complete"),
                               ("rain_3h_assumed_zero_interval_count", "rain3h_assumedzero_count"),
                               ("rain_3h_coverage_hours", "rain3h_coverage_hours")):
            out[target] = pd.to_numeric(d[source], errors="coerce").astype(float) if source in d else np.nan
        for prefix, target in (("ta", "t2m"), ("hm", "rh2m"), ("pa", "psfc"), ("ps", "mslp")):
            if prefix + "_valid" in d:
                out.loc[~d[prefix + "_valid"].fillna(False).astype(bool), target] = np.nan
    else:
        # QC aliases on raw/tidy sources. Unknown codes are not silently accepted.
        for prefix, targets in (("ta", ("t2m",)), ("hm", ("rh2m",)), ("pa", ("psfc",)),
                                ("ps", ("mslp",)), ("ws", ("u10", "v10")), ("wd", ("u10", "v10"))):
            qc = next((c for c in (prefix + "Qcflag", prefix + "Qcflg") if c in d), None)
            if qc:
                code = d[qc].fillna("").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
                out.loc[~code.isin(["", "0"]), list(targets)] = np.nan
        rain = _numeric(d, ("prcp", "rn", "강수량(mm)"))
        qc = next((c for c in ("rnQcflag", "rnQcflg") if c in d), None)
        if qc:
            code = d[qc].fillna("").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
            rain = rain.where(code.isin(["", "0"]))
        # Legacy sources lack audited interval/QC context. Never infer dry weather from blank alone.
        out["_native_rain"] = rain.where(rain >= 0)
        out["prcp"] = np.nan
        out["prcp6h"] = np.nan
        out["prcp_strict"] = np.nan
        out["rain3h_complete"] = np.nan
        out["rain3h_assumedzero_count"] = np.nan
        out["rain3h_coverage_hours"] = np.nan
    for source, target in (("longitude", "lon"), ("latitude", "lat")):
        if source in d:
            out[target] = _numeric(d, (source,))
        elif target in d:
            out[target] = _numeric(d, (target,))
    good = pd.Series(True, index=d.index)
    for c in ("source_row_present", "station_operating"):
        if c in d:
            good &= d[c].fillna(False).astype(bool)
    if "station_metadata_unknown" in d:
        good &= ~d.station_metadata_unknown.fillna(True).astype(bool)
    out.loc[~good, [c for c in out if c not in ("stn", "time_kst", "lon", "lat")]] = np.nan
    out["source_row_present"] = d.source_row_present.fillna(False).astype(bool) if "source_row_present" in d else True
    out["weather_qc_unverified"] = d[[c for c in ("ta_unverified", "hm_unverified", "ws_unverified", "wd_unverified") if c in d]].any(axis=1) if clean else True
    return out


def _legacy_rain_intervals(obs):
    if "_native_rain" not in obs:
        return obs
    # Winter reports cover three hours, warm reports one hour, including month transitions at 00 KST.
    frames = []
    for _, z in obs.groupby("stn", sort=False):
        z = z.sort_values("time_kst").set_index("time_kst")
        grid = pd.date_range(z.index.min(), z.index.max(), freq="h")
        rain = z._native_rain.reindex(grid)
        prev = grid - pd.Timedelta(seconds=1)
        duration = pd.Series(np.where(np.isin(prev.month, (11, 12, 1, 2, 3)), 3, 1), index=grid)
        scheduled = (duration == 1) | (grid.hour % 3 == 0)
        # Unscheduled numeric reports have ambiguous intervals and contaminate windows containing them.
        unknown = rain.notna() & ~scheduled
        native = rain.where(scheduled)
        for span, col in ((3, "prcp"), (6, "prcp6h")):
            total, coverage = pd.Series(0.0, index=grid), pd.Series(0.0, index=grid)
            for lag in range(span):
                value, dur = native.shift(lag), duration.shift(lag)
                ok = value.notna() & dur.le(span - lag)
                total += value.where(ok, 0)
                coverage += dur.where(ok, 0)
            complete = coverage.eq(span) & ~unknown.rolling(span, min_periods=1).max().astype(bool)
            z[col] = total.where(complete).reindex(z.index)
            if span == 3:
                z["prcp_strict"] = z[col]
                z["rain3h_complete"] = complete.reindex(z.index).astype(float)
                z["rain3h_coverage_hours"] = coverage.reindex(z.index)
                z["rain3h_assumedzero_count"] = 0.0
        frames.append(z.reset_index())
    return pd.concat(frames, ignore_index=True).drop(columns="_native_rain")


def load_asos(asos_dir=None, metadata_path=None, start=None, end=None):
    """Load bundled audited Parquet or external legacy exports, preserving all observation rules.

    Metadata precedence is an explicit argument, TSA_ASOS_META, the selected data directory's
    snapshot, its legacy asos_stations.csv, then the configured metadata path for the default root.
    """
    root = Path(asos_dir or C.RAW["asos"])
    if not root.is_dir():
        raise FileNotFoundError(f"ASOS data directory not found: {root}; restore datasets/asos_national_2021_2024 or set TSA_ASOS")
    manifest = root / "dataset_manifest.json"
    if manifest.is_file():
        _check_asos_file(manifest)
        entries = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        expected, seen = [], set()
        root_abs = root.resolve()
        for item in entries:
            relative = item["path"]
            path = (root / relative).resolve()
            if path == root_abs or not path.is_relative_to(root_abs) or path in seen:
                raise ValueError(f"Invalid or repeated ASOS manifest path: {relative}")
            seen.add(path)
            if relative.startswith("stations/") and relative.endswith(".parquet"):
                expected.append(path)
        missing = [str(f.relative_to(root_abs)) for f in expected if not f.is_file()]
        if missing:
            raise FileNotFoundError(f"ASOS station files missing from dataset manifest in {root}: {', '.join(missing)}; restore the complete dataset")
    localmeta = root / "metadata_snapshot" / "stations.csv"
    legacymeta = root / "asos_stations.csv"
    defaultmeta = localmeta if localmeta.is_file() else legacymeta
    if root == Path(C.RAW["asos"]) and not defaultmeta.is_file():
        defaultmeta = C.RAW["asos_meta"]
    mp = Path(metadata_path or os.environ.get("TSA_ASOS_META") or defaultmeta)
    if not mp.exists():
        raise FileNotFoundError(f"ASOS metadata not found: {mp}; set TSA_ASOS_META")
    rawmeta = _read_csv(mp)
    aliases = {"station_id": "stn", "latitude": "lat", "longitude": "lon", "지점": "stn", "위도": "lat", "경도": "lon"}
    meta = rawmeta.rename(columns=aliases)
    if not {"stn", "lon", "lat"}.issubset(meta):
        raise ValueError("ASOS metadata requires station_id/latitude/longitude or 지점/위도/경도")
    meta["stn"] = meta.stn.astype(str).str.replace(r"\.0$", "", regex=True)
    meta = meta.groupby("stn", as_index=False)[["lon", "lat"]].last()
    files = sorted((root / "stations").glob("ASOS_*.parquet")) if (root / "stations").exists() else sorted(root.glob("asos_hourly_*.parquet"))
    frames = []
    for f in files:
        _check_asos_file(f)
        import pyarrow.parquet as pq
        names = pq.read_schema(f).names
        cleaned = "temperature_c" in names
        keep = [c for c in names if not c.startswith("raw_") and (not cleaned or c in {
            "station_id", "time_kst", "source_row_present", "station_operating", "station_metadata_unknown",
            "longitude", "latitude", "temperature_c", "relative_humidity_pct", "station_pressure_hpa", "sea_level_pressure_hpa",
            "wind_u_mps", "wind_v_mps", "rain_3h_mm", "rain_6h_mm", "rain_3h_mm_strict", "rain_3h_complete",
            "rain_3h_assumed_zero_interval_count", "rain_3h_coverage_hours", "ta_valid", "hm_valid", "pa_valid", "ps_valid",
            "ta_unverified", "hm_unverified", "ws_unverified", "wd_unverified"})]
        filters = []
        if start is not None:
            filters.append(("time_kst", ">=", kst_index([start])[0]))
        if end is not None:
            filters.append(("time_kst", "<=", kst_index([end])[0]))
        frames.append(normalize_asos(pd.read_parquet(f, columns=keep, filters=filters or None)))
    if not files:
        for f in sorted(root.rglob("*.csv")):
            if f.resolve() == mp.resolve() or "metadata" in f.parts:
                continue
            d = _read_csv(f)
            if not any(c in d for c in ("time_kst", "tm", "일시")):
                continue
            # Assign adjacent QC columns by the variable they follow in standard KMA exports.
            for source, prefix in (("기온(°C)", "ta"), ("강수량(mm)", "rn"), ("풍속(m/s)", "ws"), ("풍향(16방위)", "wd"),
                                   ("습도(%)", "hm"), ("현지기압(hPa)", "pa"), ("해면기압(hPa)", "ps")):
                if source in d:
                    pos = list(d).index(source) + 1
                    if pos < len(d.columns) and "QC" in str(d.columns[pos]).upper():
                        d[prefix + "Qcflag"] = d.iloc[:, pos]
            frames.append(normalize_asos(d))
    if not frames:
        raise FileNotFoundError(f"No supported ASOS observations in {root}")
    obs = pd.concat(frames, ignore_index=True)
    if obs.duplicated(["stn", "time_kst"]).any():
        dup = obs[obs.duplicated(["stn", "time_kst"], keep=False)]
        if dup.groupby(["stn", "time_kst"]).nunique(dropna=False).gt(1).any().any():
            raise ValueError("conflicting duplicate ASOS station/time records")
        obs = obs.drop_duplicates(["stn", "time_kst"])
    obs = _legacy_rain_intervals(obs)
    if "lon" not in obs:
        obs = obs.merge(meta, on="stn", how="left", validate="many_to_one")
    # Audited data already carry historical coordinates. Never backfill its unknown metadata from latest coordinates.
    if start is not None:
        obs = obs[obs.time_kst >= kst_index([start])[0]]
    if end is not None:
        obs = obs[obs.time_kst <= kst_index([end])[0]]
    return meta, obs.sort_values(["stn", "time_kst"]).reset_index(drop=True)


def idw_weights(tlon, tlat, slon, slat, exclude_km=1.0, radius=C.RADIUS_KM, k=5):
    """Static weights [targets x sites]: the k nearest sites within radius, sites closer than exclude_km dropped."""
    d = C.haversine(np.asarray(tlon)[:, None], np.asarray(tlat)[:, None], np.asarray(slon)[None], np.asarray(slat)[None])
    d = np.where(np.isfinite(d) & (d > exclude_km) & (d <= radius), d, np.inf)
    keep = np.argsort(d, 1)[:, :k]
    w = np.zeros_like(d)
    rows = np.arange(len(d))[:, None]
    w[rows, keep] = 1 / np.maximum(d[rows, keep], 1e-6) ** C.IDW_POWER
    w[~np.isfinite(d)] = 0.0
    return w


def idw_apply(R, W, empty=0.0):
    """R [times x sites] (NaN allowed), W [targets x sites] -> [times x targets]; `empty` where nothing usable
    (0 suits residuals; raw values need NaN)."""
    ok = np.isfinite(R)
    num = np.nan_to_num(R) @ W.T
    den = ok.astype(float) @ W.T
    return np.where(den > 0, num / np.where(den > 0, den, 1), empty)


# --------------------------------------------------------------------------------------- build
def derive(df, u="u10", v="v10", pre=""):
    ws = np.hypot(df[u], df[v])
    wd = (np.degrees(np.arctan2(-df[u], -df[v])) + 360) % 360
    valid = np.isfinite(ws)
    df[pre + "ws"], df[pre + "wd"] = ws, wd.where(valid)
    df[pre + "calm"] = valid & (ws < C.CALM_MS)
    sector = np.select([(wd >= 225) & (wd < 315), (wd >= 315) | (wd < 45), (wd >= 45) & (wd < 135)], ["W", "N", "E"], "S")
    df[pre + "wind_sector"] = np.where(~valid, "missing", np.where(df[pre + "calm"], "calm", sector))
    df[pre + "westerly"] = df[u]  # positive = eastward flow, i.e. a westerly component
    return df


def build_gdas(use_asos=True):
    raise RuntimeError("GDAS1/HYSPLIT are deferred. Use the ASOS-only pipeline; no GDAS1 download is required.")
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
        correctable = [v for v in VARS if v in obs and v + "_g" in res]
        for v in correctable:
            res[v] = res[v] - res[v + "_g"]
        site_xy = sites.set_index(sites.key.astype(str))[["lon", "lat"]]
        W = idw_weights(pts.lon, pts.lat, site_xy.lon, site_xy.lat)
        for v in correctable:
            R = res.pivot(index="time_kst", columns="key", values=v).reindex(columns=site_xy.index)
            est = pd.DataFrame(idw_apply(R.to_numpy(float), W), index=R.index, columns=pts.key.to_numpy())
            est = est.stack().rename("r_" + v).reset_index().rename(columns={"level_1": "key"})
            g = g.merge(est, on=["key", "time_kst"], how="left")
            g["c_" + v] = g[v] + g["r_" + v].fillna(0.0)
        atomic_csv(C.work("met_asos_loso.csv"), asos_loso(res, site_xy), index=False)
    pre = "c_" if MET_MODE == "gdas+asos" else ""
    out = g[["key", "time_kst", "gdas_kind"]].rename(columns={"key": "station_key"})
    for v in VARS:
        out[v] = g[pre + v]
    out = derive(out)
    out["sel_u"], out["sel_v"] = g["u10"].to_numpy(), g["v10"].to_numpy()             # selector wind: raw GDAS1
    out = derive(out, "sel_u", "sel_v", pre="sel_")
    atomic_parquet(C.work("met_at_station.parquet"), out)
    return out


_ASOS = {}


def asos_at_origins():
    """Audited hourly ASOS sampled at experiment origins; historical location is retained per time."""
    o = C.origins()
    signature = (str(C.RAW["asos"]), str(C.RAW["asos_meta"]), str(o[0]), str(o[-1]), len(o))
    if _ASOS.get("signature") != signature:
        meta, obs = load_asos()
        obs = obs[obs.time_kst.isin(o)]
        xy = meta.assign(stn=meta.stn.astype(str)).set_index("stn")[["lon", "lat"]]
        obs = obs[obs.stn.isin(xy.index)]
        sites = sorted(obs.stn.unique())
        _ASOS.clear()
        _ASOS["signature"], _ASOS["xy"] = signature, xy.loc[sites]
        _ASOS["vars"] = {v: obs.pivot(index="time_kst", columns="stn", values=v).reindex(index=o, columns=sites)
                         for v in ASOS_VARS if v in obs}
        _ASOS["coords"] = {v: obs.pivot(index="time_kst", columns="stn", values=v).reindex(index=o, columns=sites)
                           for v in ("lon", "lat")}
    return _ASOS


def met_at_points(points, asos=None):
    """ASOS IDW to arbitrary coordinates, excluding donors within 1 km, using only observations at t.

    Cleaned rain uses causal 3/6-hour totals and retains coverage/assumed-zero indicators. No PBLH is invented.
    Historical ASOS coordinate changes alter donor weights from their effective time onward.
    """
    a = asos if asos is not None else asos_at_origins()
    o = next(iter(a["vars"].values())).index
    coords = a.get("coords")
    if coords is None:
        lon = np.tile(a["xy"].lon.to_numpy(), (len(o), 1))
        lat = np.tile(a["xy"].lat.to_numpy(), (len(o), 1))
    else:
        lon, lat = coords["lon"].to_numpy(float), coords["lat"].to_numpy(float)
    # There are only a few historical coordinate states; compute each geometry once, not once per hour.
    geometry = np.concatenate([lon, lat], axis=1)
    states, inv = np.unique(np.nan_to_num(geometry, nan=-999.0), axis=0, return_inverse=True)
    out = pd.DataFrame({"station_key": np.repeat(points.key.to_numpy(), len(o)), "time_kst": np.tile(o, len(points))})
    arrays = {v: np.full((len(o), len(points)), np.nan) for v in a["vars"]}
    donor_count = np.zeros((len(o), len(points)), dtype=np.int16)
    nsites = lon.shape[1]
    for state, row in enumerate(states):
        ix = np.where(inv == state)[0]
        slon, slat = row[:nsites], row[nsites:]
        valid_xy = np.isfinite(slon) & np.isfinite(slat) & (np.abs(slon) <= 180) & (np.abs(slat) <= 90)
        slon, slat = np.where(valid_xy, slon, np.nan), np.where(valid_xy, slat, np.nan)
        W = idw_weights(points.lon, points.lat, slon, slat, exclude_km=1.0, radius=ASOS_RADIUS_KM, k=ASOS_K)
        for v, R in a["vars"].items():
            arrays[v][ix] = idw_apply(R.to_numpy(float)[ix], W, np.nan)
        wind_ok = np.isfinite(a["vars"]["u10"].to_numpy(float)[ix]) & np.isfinite(a["vars"]["v10"].to_numpy(float)[ix])
        donor_count[ix] = wind_ok.astype(np.int16) @ (W > 0).T.astype(np.int16)
    for v, value in arrays.items():
        out[v] = value.T.reshape(-1)
    out["weather_donor_count"] = donor_count.T.reshape(-1)
    out = derive(out)
    out["sel_u"], out["sel_v"] = out.u10, out.v10
    return derive(out, "sel_u", "sel_v", pre="sel_")


def build():
    if MET_MODE != "asos":
        return build_gdas(MET_MODE == "gdas+asos")
    m = pd.read_parquet(C.work("stations_master.parquet"))
    pts = m[m.country.eq("KR")].rename(columns={"station_key": "key"})[["key", "lon", "lat"]]
    out = met_at_points(pts)
    dest = C.work("met_at_station.parquet")
    atomic_parquet(dest, out)
    a = asos_at_origins()
    atomic_csv(C.work("met_asos_loso.csv"), asos_loso_only(a), index=False)
    atomic_json(C.work("met_asos_provenance.json"), {"mode": "asos", "source": str(C.RAW["asos"]), "rain_policy": "audited_conditional_zero_no_extra_fill", "prcp": "trailing_complete_3h_mm", "prcp6h": "trailing_complete_6h_mm", "target_exclusion_km": 1.0, "psfc": "station_pressure_hpa", "mslp": "sea_level_pressure_hpa", "pblh": "unavailable_not_invented"})
    return out


def asos_loso_only(a):
    """2023 ASOS-only interpolation check; weather-site truth is not used in its interpolated estimate."""
    o = next(iter(a["vars"].values())).index
    rows = []
    # Use each station's historical location at every geometry interval, matching production interpolation.
    for stn in a["xy"].index:
        if "coords" in a:
            pairs = pd.DataFrame({"lon": a["coords"]["lon"][stn], "lat": a["coords"]["lat"][stn]}).dropna()
            geometries = pairs.drop_duplicates()
        else:
            geometries = a["xy"].loc[[stn]]
        for _, loc in geometries.iterrows():
            est = met_at_points(pd.DataFrame({"key": [str(stn)], "lon": [loc.lon], "lat": [loc.lat]}), a)
            mask = o.year == 2023
            if "coords" in a:
                mask &= a["coords"]["lon"][stn].eq(loc.lon).to_numpy() & a["coords"]["lat"][stn].eq(loc.lat).to_numpy()
            for v, R in a["vars"].items():
                if v not in ("u10", "v10", "t2m", "rh2m", "psfc", "mslp", "prcp", "prcp6h"):
                    continue
                y, yh = R[stn].to_numpy(float), est[v].to_numpy(float)
                ok = mask & np.isfinite(y) & np.isfinite(yh)
                rows.append({"stn": stn, "var": v, "mae_idw": float(np.abs(y[ok] - yh[ok]).mean()) if ok.any() else np.nan,
                             "n": int(ok.sum()), "n_available_truth": int((mask & np.isfinite(y)).sum())})
    d = pd.DataFrame(rows)
    if d.empty:
        return pd.DataFrame(columns=["var", "mae_idw", "n", "n_stations", "coverage"])
    d["sum_ae"] = d.mae_idw * d.n
    st = d.groupby(["var", "stn"]).agg(sum_ae=("sum_ae", "sum"), n=("n", "sum"), n_truth=("n_available_truth", "sum"))
    st["mae"] = st.sum_ae / st.n.replace(0, np.nan)
    g = st.groupby("var")
    out = g.agg(mae_idw=("mae", "mean"), n=("n", "sum"), n_available_truth=("n_truth", "sum"), n_stations=("mae", "count"))
    out["coverage"] = out.n / out.n_available_truth.replace(0, np.nan)
    return out.reset_index()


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
    from final.runtime import LowDiskSpace
    try:
        ap = argparse.ArgumentParser()
        ap.add_argument("--inventory")
        ap.add_argument("--no-asos", action="store_true", help="GDAS1 modes only: skip the ASOS correction")
        a = ap.parse_args()
        if a.inventory:
            for _ in read_arl(a.inventory, inventory=True):
                pass
        else:
            print(build().describe().T.to_string())
    except LowDiskSpace as error:
        print(f"STOPPED: {error}")
        raise SystemExit(3)
