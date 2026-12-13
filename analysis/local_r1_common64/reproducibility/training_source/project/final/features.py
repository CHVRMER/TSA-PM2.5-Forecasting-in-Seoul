"""Steps 5-7: static neighbour pairs, per-origin neighbour selection, and the feature table of one target.

A sample is (target station, origin t). The target's own PM2.5 never enters any feature: it is not a candidate.
`exclude` removes more stations from the candidates (the held-out fold in training, the target's block in the
sparse scenario). Only exclusions inside the target's 50 km pool change its features, so FeatureStore caches one
table per (target, method, K, excluded-neighbours) and LOSO rounds recompute only the stations near the held-out one.

Methods: full (aggregates + cells only), nearest, wind, optimized (cells allowed per condition, nearest inside).
Usage: python -m final.features --pairs            (build pairs_kr.parquet)
       python -m final.features --target KR:111121 (print one table summary)
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from final import config as C

_CACHE = {}
warnings.filterwarnings("ignore", "Mean of empty slice")
warnings.filterwarnings("ignore", "Degrees of freedom")
warnings.filterwarnings("ignore", "All-NaN slice")


# ------------------------------------------------------------------------------------------- loading
def panel():
    if "panel" not in _CACHE:
        z = np.load(C.work("panel.npz"))
        pm = z["pm25"]
        if "hours_utc" in z:
            assert pd.Timestamp(int(z["hours_utc"][0]) * 3600, unit="s", tz="UTC") == C.HOURS[0], "panel must start at C.HOURS[0]"
        if len(pm) < len(C.HOURS):            # panel ends before the HOURS margin: pad so C.HOURS masks line up
            pm = np.vstack([pm, np.full((len(C.HOURS) - len(pm), pm.shape[1]), np.nan, pm.dtype)])
        _CACHE["panel"] = (list(z["keys"]), pm)
    return _CACHE["panel"]


def master():
    if "master" not in _CACHE:
        table = pd.read_parquet(C.work("stations_master.parquet"))
        if "cohort_id" not in table:
            raise ValueError("stations_master.parquet is missing cohort_id; regenerate it with "
                             "python -m final.s01_data using the frozen pre-2024 cohort before running experiments")
        from final.cohort import validate_assembled_master
        validate_assembled_master(table)
        _CACHE["master"] = table
    return _CACHE["master"]


def optional(name):
    if name not in _CACHE:
        p = C.work(name)
        _CACHE[name] = pd.read_parquet(p) if p.exists() else None
    return _CACHE[name]


def build_pairs():
    """Every KR station (as a possible target) x KR input stations within RADIUS_KM, itself excluded."""
    from final.runtime import ensure_disk_space, atomic_parquet
    ensure_disk_space(C.WORK)
    m = master()
    kr, inp = m[m.country.eq("KR")], m[m.country.eq("KR") & m.is_input]
    d = C.haversine(kr.lon.to_numpy()[:, None], kr.lat.to_numpy()[:, None], inp.lon.to_numpy()[None], inp.lat.to_numpy()[None])
    b = C.bearing(kr.lon.to_numpy()[:, None], kr.lat.to_numpy()[:, None], inp.lon.to_numpy()[None], inp.lat.to_numpy()[None])
    ti, ni = np.where((d <= C.RADIUS_KM) & (kr.station_key.to_numpy()[:, None] != inp.station_key.to_numpy()[None]))
    p = pd.DataFrame({"target": kr.station_key.to_numpy()[ti], "neighbor": inp.station_key.to_numpy()[ni],
                      "dist_km": d[ti, ni], "bearing_deg": b[ti, ni]})
    p["dir8"] = (((p.bearing_deg + 22.5) % 360) // 45).astype(int)                  # 0 = N, 1 = NE, ... 7 = NW
    p["dist_band"] = np.digitize(p.dist_km, C.DIST_BANDS[1:-1])                       # 0..3
    p["cell"] = p.dir8 * (len(C.DIST_BANDS) - 1) + p.dist_band
    terr = optional("terrain_station.parquet")
    if terr is not None and "elev" in terr:
        z = terr.set_index("station_key").elev
        p["dz_m"] = p.neighbor.map(z).to_numpy() - p.target.map(z).to_numpy()
        # Point elevations support an end-point difference, not the terrain
        # between stations. Keep that unknown when only bundled point data exist.
        p["barrier_m"] = np.nan
        if any(Path(C.RAW["dem"]).glob("*.tif")):
            from final.s04_terrain import Raster, barrier
            dem = Raster(C.RAW["dem"])
            xy = m.set_index("station_key")[["lon", "lat"]]
            p["barrier_m"] = [barrier(dem, *xy.loc[t], *xy.loc[n]) for t, n in zip(p.target, p.neighbor)]
        else:
            # Bundled point elevations cannot recover the terrain between two sites.
            p["barrier_m"] = np.nan
            warnings.warn("Raw DEM tiles unavailable: pair barrier_m remains missing; station terrain is retained.")
    atomic_parquet(C.work("pairs_kr.parquet"), p.sort_values(["target", "dist_km"]))
    return p


def pairs():
    if "pairs" not in _CACHE:
        _CACHE["pairs"] = pd.read_parquet(C.work("pairs_kr.parquet"))
    return _CACHE["pairs"]


# ------------------------------------------------------------------------------------------- selection
def _idw(V, w):
    ok = np.isfinite(V)
    den = (ok * w).sum(1)
    return np.where(den > 0, (np.nan_to_num(V) * w).sum(1) / np.where(den > 0, den, 1), np.nan)


def select(valid0, dist, bear, method, k, wind_from=None, calm=None, allowed=None):
    """Return slot -> candidate-column index [n_origins x k] (-1 = empty) for one target."""
    n, c = valid0.shape
    if k < 1:
        raise ValueError("k must be positive")
    if c == 0:
        return np.full((n, k), -1, dtype=np.int64)
    if method in ("nearest", "optimized"):
        ok = valid0 if allowed is None else valid0 & allowed
        score = np.where(ok, dist[None, :], np.inf)
    elif method == "wind":
        wind_from = np.full(n, np.nan) if wind_from is None else np.asarray(wind_from, float)
        calm = np.ones(n, bool) if calm is None else np.asarray(calm, bool)
        rank = np.cumsum(valid0, 1)
        pool = valid0 & (rank <= C.POOL_FACTOR * k)
        dth = np.radians(bear[None, :] - wind_from[:, None])
        score = dist[None, :] * (1 + C.WIND_LAMBDA * (1 - np.cos(dth)))
        use_dist = calm | ~np.isfinite(wind_from)                        # calm or missing wind -> nearest-K
        score = np.where(use_dist[:, None], dist[None, :], score)
        score = np.where(np.where(use_dist[:, None], valid0, pool), score, np.inf)
    else:
        raise ValueError(method)
    order = np.argsort(score, 1, kind="stable")[:, :k]
    hit = np.take_along_axis(score, order, 1) < np.inf
    S = np.where(hit, order, -1)
    return np.pad(S, ((0, 0), (0, k - S.shape[1])), constant_values=-1)       # fewer candidates than k


# ------------------------------------------------------------------------------------------- features
def point_candidates(lon, lat, exclude=frozenset()):
    """Candidate neighbours of an arbitrary point: KR input stations within RADIUS_KM (same columns as pairs)."""
    m = master()
    inp = m[m.country.eq("KR") & m.is_input & ~m.station_key.isin(exclude)]
    d = C.haversine(lon, lat, inp.lon.to_numpy(), inp.lat.to_numpy())
    b = C.bearing(lon, lat, inp.lon.to_numpy(), inp.lat.to_numpy())
    p = pd.DataFrame({"neighbor": inp.station_key.to_numpy(), "dist_km": d, "bearing_deg": b})
    p = p[(p.dist_km <= C.RADIUS_KM) & (p.dist_km > 1e-3)].sort_values("dist_km")
    p["dir8"] = (((p.bearing_deg + 22.5) % 360) // 45).astype(int)
    p["dist_band"] = np.digitize(p.dist_km, C.DIST_BANDS[1:-1])
    p["cell"] = p.dir8 * (len(C.DIST_BANDS) - 1) + p.dist_band
    return p


def point_static(lon, lat):
    """density_tier / region_group for a location that is not a station (same rules as s01_data)."""
    m = master()
    kin = m[m.country.eq("KR") & m.is_input]
    d = C.haversine(lon, lat, kin.lon.to_numpy(), kin.lat.to_numpy())
    q = np.nanquantile(kin.n20, [1 / 3, 2 / 3])
    n20 = (d <= 20).sum()
    tier = "sparse" if n20 < q[0] else "normal" if n20 < q[1] else "dense"
    return {"density_tier": tier, "region_group": kin.region_group.iat[int(np.argmin(d))], "coastal": pd.NA}


def target_table(tkey, exclude=frozenset(), method="nearest", k=C.K, allowed_fn=None):
    """One target; its own concentration is excluded even if the caller omits it."""
    m = master().set_index("station_key")
    exclude = frozenset(exclude) | {tkey}
    p = pairs()
    p = p[p.target.eq(tkey) & ~p.neighbor.isin(exclude)]
    st = {c_: m.loc[tkey, c_] for c_ in ("density_tier", "region_group", "coastal")}
    return location_table(tkey, *m.loc[tkey, ["lon", "lat"]].to_numpy(float), p, st,
                          method, k, allowed_fn, label=True, exclude=exclude)


def _slot_values(v, slots):
    """Gather safely, including an empty candidate axis; -1 is always missing."""
    if v.shape[1] == 0:
        return np.full(slots.shape, np.nan)
    return np.where(slots >= 0, np.take_along_axis(v, np.maximum(slots, 0), 1), np.nan)


def location_table(tkey, t_lon, t_lat, p, static, method="nearest", k=C.K, allowed_fn=None,
                   label=False, values=None, exclude=()):
    """Build every concentration-derived feature from the SAME selected donors.

    Selection is determined at origin t and held fixed for all historical lags. Full
    uses every available allowed donor; K methods never retain excluded donors via
    cell aggregates, rolling means, extrema, or virtual-group diagnostics.
    ``values`` supplies virtual-donor concentrations and selection then uses local
    candidate indices rather than physical panel indices.
    """
    keys, pm = panel()
    col = {kk: i for i, kk in enumerate(keys)}
    m = master().set_index("station_key")
    p = p.reset_index(drop=True)  # callers provide distance order; keep virtual values aligned
    cidx = p.neighbor.map(col).to_numpy(dtype=int) if values is None else np.arange(len(p))
    base_values = (lambda hi: pm[hi][:, cidx].astype(np.float64)) if values is None else values

    def vals_at(hi):
        hi = np.asarray(hi, dtype=int)
        out = np.full((len(hi), len(p)), np.nan)
        ok = (hi >= 0) & (hi < len(pm))
        if ok.any():
            out[ok] = base_values(hi[ok])
        return out

    dist, bear = p.dist_km.to_numpy(float), p.bearing_deg.to_numpy(float)
    cell = p.cell.to_numpy(int)
    o = C.origins()
    oi = C.HOURS.get_indexer(o)
    n, nc = len(o), len(p)
    f = {"station_key": np.full(n, tkey), "time_kst": o}
    doy = o.day_of_year.to_numpy() / 365.25 * 2 * np.pi
    f["doy_sin"], f["doy_cos"] = np.sin(doy), np.cos(doy)
    f["doy2_sin"], f["doy2_cos"] = np.sin(2 * doy), np.cos(2 * doy)
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * o.hour / 24), np.cos(2 * np.pi * o.hour / 24)
    f["month"], f["weekend"] = o.month.to_numpy(), o.day_of_week.to_numpy() >= 5
    f["season"] = C.season_of(o.month.to_numpy())
    for c_ in ("density_tier", "region_group", "coastal"):
        f[c_] = np.full(n, static.get(c_, pd.NA), dtype=object)

    # Current ASOS-interpolated wind only. Missing/weak wind falls back to distance.
    met = optional("met_at_station.parquet")
    wind_from, calm = np.full(n, np.nan), np.ones(n, bool)
    if met is not None:
        mt = met[met.station_key.eq(tkey)].set_index("time_kst")
        if mt.empty:
            from final.s03_met import met_at_points
            mt = met_at_points(pd.DataFrame({"key": [tkey], "lon": [t_lon], "lat": [t_lat]})).set_index("time_kst")
        now = mt.reindex(o)
        for c_ in ("u10", "v10", "t2m", "rh2m", "pblh", "psfc", "prcp", "ws", "wd", "westerly", "mslp", "prcp6h", "prcp_strict", "rain3h_complete",
                   "rain3h_assumedzero_count", "rain3h_coverage_hours", "weather_donor_count"):
            if c_ in now:
                f[c_] = now[c_].to_numpy()
        for c_ in ("t2m", "psfc", "mslp", "pblh"):
            if c_ in now and now[c_].notna().any():
                f[f"d3_{c_}"] = (now[c_].to_numpy() - mt.reindex(o - pd.Timedelta(hours=3))[c_].to_numpy())
        if "calm" in now:
            f["calm"] = now.calm.fillna(True).to_numpy(bool)
        if "wind_sector" in now:
            f["wind_sector"] = now.wind_sector.fillna("missing").to_numpy()
        if "sel_wd" in now:
            wind_from = now.sel_wd.to_numpy(float)
        elif "wd" in now:
            wind_from = now.wd.to_numpy(float)
        if "sel_calm" in now:
            calm = now.sel_calm.fillna(True).to_numpy(bool)
        elif "calm" in now:
            calm = now.calm.fillna(True).to_numpy(bool)
        # CALM_MS is tuned in validation. Recompute from components rather than
        # trusting flags baked into an earlier meteorology cache at another threshold.
        def wind_fields(u, v):
            u, v = np.asarray(u, float), np.asarray(v, float)
            valid = np.isfinite(u) & np.isfinite(v)
            speed = np.hypot(u, v)
            direction = np.where(valid, (np.degrees(np.arctan2(-u, -v)) + 360) % 360, np.nan)
            weak = valid & (speed < C.CALM_MS)
            sector = np.array(["N", "E", "S", "W"])[((np.nan_to_num(direction) + 45) % 360 // 90).astype(int)]
            sector = np.where(~valid, "missing", np.where(weak, "calm", sector))
            return speed, direction, weak, sector
        if {"u10", "v10"} <= set(now):
            speed, direction, weak, sector = wind_fields(now.u10, now.v10)
            f.update(ws=speed, wd=direction, calm=weak, wind_sector=sector, westerly=now.u10.to_numpy(float))
        if {"sel_u", "sel_v"} <= set(now):
            _, wind_from, calm, _ = wind_fields(now.sel_u, now.sel_v)
        elif {"u10", "v10"} <= set(now):
            _, wind_from, calm, _ = wind_fields(now.u10, now.v10)

    raw = {lag: vals_at(oi - lag) for lag in C.LAGS}
    valid0 = np.isfinite(raw[0])
    if method == "full":
        S = np.where(valid0, np.broadcast_to(np.arange(nc), (n, nc)), -1)
        selected = valid0.copy()
    else:
        if method == "optimized" and allowed_fn is None:
            raise ValueError("optimized selection requires a frozen validation rule")
        allowed = allowed_fn(pd.DataFrame(f), cell) if method == "optimized" else None
        S = select(valid0, dist, bear, method, k, wind_from, calm, allowed)
        selected = np.zeros((n, nc), bool)
        rr, ss = np.where(S >= 0)
        selected[rr, S[rr, ss]] = True
    V = {lag: np.where(selected, v, np.nan) for lag, v in raw.items()}
    w = 1 / np.maximum(dist, 0.1) ** C.IDW_POWER
    M = np.zeros((nc, C.N_CELLS))
    M[np.arange(nc), cell] = 1.0
    for lag, v in V.items():
        ok = np.isfinite(v)
        den = (ok * w) @ M
        num = (np.nan_to_num(v) * w) @ M
        cellv = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
        f.update({f"cell{j:02d}_l{lag}": cellv[:, j] for j in range(C.N_CELLS)})
        f[f"idw_all_l{lag}"] = _idw(v, w)  # compatibility name; SAME selected set for every policy
        f[f"idw_k_l{lag}"] = f[f"idw_all_l{lag}"]
    cnt = selected @ M
    f.update({f"cell{j:02d}_n": cnt[:, j] for j in range(C.N_CELLS)})
    sums, counts = np.zeros((n, nc)), np.zeros((n, nc))
    for h in range(24):
        v = np.where(selected, vals_at(oi - h), np.nan)
        sums += np.nan_to_num(v)
        counts += np.isfinite(v)
    hist = np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)
    f["idw_all_24h"] = _idw(hist, w)
    if nc:
        f["nb_std"] = np.nanstd(V[0], 1)
        f["nb_min"], f["nb_max"] = np.nanmin(V[0], 1), np.nanmax(V[0], 1)
        near = np.where(selected, dist[None], np.inf).min(1)
        f["nearest_valid_km"] = np.where(np.isfinite(near), near, np.nan)
    else:
        f.update({c: np.full(n, np.nan) for c in ("nb_std", "nb_min", "nb_max", "nearest_valid_km")})
    for r in (10, 20, 50):
        f[f"n_valid_{r}km"] = (selected & (dist[None] <= r)).sum(1)
    f["n_selected"] = selected.sum(1)
    sel_cols = _slot_values(np.broadcast_to(cidx, (n, nc)), S)
    sel_cols = np.where(np.isfinite(sel_cols), sel_cols, -1).astype(np.int32)

    if method != "full":
        has = S >= 0
        ref = np.where(np.isfinite(wind_from), wind_from, 0.0)[:, None]
        for lag in C.LAGS:
            vals = _slot_values(V[lag], S)
            for slot in range(k):
                f[f"slot{slot}_l{lag}"] = vals[:, slot]
        dd = _slot_values(np.broadcast_to(dist, (n, nc)), S)
        bb = _slot_values(np.broadcast_to(bear, (n, nc)), S)
        cc = _slot_values(np.broadcast_to(cell, (n, nc)), S)
        rel = np.radians(bb - ref)
        for slot in range(k):
            f[f"slot{slot}_km"] = dd[:, slot]
            f[f"slot{slot}_cos"] = np.cos(rel[:, slot])
            f[f"slot{slot}_sin"] = np.sin(rel[:, slot])
            f[f"slot{slot}_cell"] = np.where(has[:, slot], cc[:, slot], -1)

    # Chinese blocks are a separately controlled input, never an optimization shortcut.
    cn = m[m.country.eq("CN") & ~m.index.isin(set(exclude) | {tkey})]
    if "is_input" in cn:
        cn = cn[cn.is_input]
    for r in C.CN_REGIONS:
        region = cn[cn.region_group.eq(r)]
        ri = [col[s] for s in region.index if s in col]
        for lag in C.CN_LAGS:
            hi = oi - lag
            ok = (hi >= 0) & (hi < len(pm))
            value = np.full(n, np.nan)
            if ri and ok.any():
                value[ok] = np.nanmean(pm[hi[ok]][:, ri], 1)
            f[f"{r}_l{lag}"] = value
        f[f"{r}_n"] = np.isfinite(pm[oi][:, ri]).sum(1) if ri else np.zeros(n)
        cxy = region[["lon", "lat"]].mean().to_numpy()
        f[f"{r}_km"] = np.full(n, C.haversine(t_lon, t_lat, *cxy))
        f[f"{r}_bearing"] = np.full(n, C.bearing(t_lon, t_lat, *cxy))

    terr = optional("terrain_station.parquet")
    if terr is not None and tkey in set(terr.station_key):
        for c_, v in terr.set_index("station_key").loc[tkey].items():
            f[c_] = np.full(n, v)
    if "dz_m" in p:
        for j in range(C.N_CELLS):
            chosen = selected & (cell[None] == j)
            den = chosen.sum(1)
            dz = np.where(chosen, p.dz_m.to_numpy()[None], np.nan)
            f[f"cell{j:02d}_dz"] = np.nanmean(dz, 1) if nc else np.full(n, np.nan)
            if "barrier_m" in p:
                ba = np.where(chosen, p.barrier_m.to_numpy()[None], np.nan)
                f[f"cell{j:02d}_barrier"] = np.nanmax(ba, 1) if nc else np.full(n, np.nan)
    yr = o.year.to_numpy()
    for h in C.HORIZONS:
        hi = oi + h
        ok = (hi >= 0) & (hi < len(pm)) & (hi < len(C.HOURS))
        y = np.full(n, np.nan)
        if label and ok.any():
            ok[ok] &= C.HOURS[hi[ok]].year == yr[ok]
            y[ok] = pm[hi[ok], col[tkey]]
        f[f"y_h{h}"] = y
    f["year"], f["split"] = yr, C.split_of(yr)
    return pd.DataFrame(f), sel_cols


CACHE_INPUTS = ("panel.npz", "stations_master.parquet", "pairs_kr.parquet", "met_at_station.parquet", "terrain_station.parquet")


CACHE_VERSION = "asos-selected-donors-v3"


def file_signature(path, hash_small=True):
    """Nanosecond timestamps + content digest for small manifests/configuration."""
    path = Path(path)
    if not path.exists():
        return [str(path), None]
    stat = path.stat()
    if hash_small and stat.st_size <= 2_000_000:
        # Rewriting an identical small rule / manifest during resume must not
        # invalidate its matching validation-round checkpoint.
        return [str(path.resolve()), stat.st_size, "sha256", hashlib.sha256(path.read_bytes()).hexdigest()]
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def inputs_fingerprint(optimized=False, extra=None, source_signature=None):
    files = [C.work(n) for n in CACHE_INPUTS]
    if optimized:
        files.append(C.RESULTS / "optimal_groups.parquet")
    settings = {k: getattr(C, k, None) for k in (
        "WIND_LAMBDA", "CALM_MS", "IDW_POWER", "POOL_FACTOR", "RADIUS_KM", "DIST_BANDS",
        "N_DIR", "N_CELLS", "LAGS", "CN_LAGS", "CN_REGIONS", "HORIZONS", "ORIGINS_UTC_HOURS",
        "SPLIT_YEARS", "SEED")}
    settings["hours"] = [str(C.HOURS[0]), str(C.HOURS[-1]), len(C.HOURS)]
    origin_array = C.origins().tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[s]")
    settings["origins_digest"] = hashlib.sha256(origin_array.tobytes()).hexdigest()
    settings["pipeline_version"] = getattr(C, "PIPELINE_VERSION", None)
    payload = {"version": CACHE_VERSION, "settings": settings, "inputs": [file_signature(f) for f in files],
               "code": file_signature(__file__) if source_signature is None else source_signature, "extra": extra}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:20]


def atomic_cache(path, frame, selection):
    """Interrupted writes never leave a completed-looking parquet/selection pair."""
    # Local import avoids runtime -> features -> runtime import cycles.
    from final.runtime import ensure_disk_space, guarded_binary_file

    path = Path(path)
    tmp = path.with_suffix(".parquet.tmp")
    stmp = path.with_suffix(".sel.npy.tmp")
    selected = selection.astype(np.int32, copy=False)
    # A single station table is small relative to the disk floor. Budget the
    # uncompressed table plus the NPY before either temporary output is written.
    reserve = int(frame.memory_usage(index=True, deep=True).sum()) + selected.nbytes + 1024 * 1024
    ensure_disk_space(path, additional_bytes=reserve)
    with guarded_binary_file(tmp, expected_bytes=reserve) as stream:
        frame.to_parquet(stream, index=False)
    ensure_disk_space(path, additional_bytes=selected.nbytes + 128)
    with guarded_binary_file(stmp, expected_bytes=selected.nbytes + 128) as f:
        np.save(f, selected)
    ensure_disk_space(path)
    os.replace(stmp, path.with_suffix(".sel.npy"))
    os.replace(tmp, path)
    ensure_disk_space(path)


class FeatureStore:
    """Cache identity includes selector values, frozen rules, inputs, and feature code."""

    def __init__(self, method="nearest", k=C.K, allowed_fn=None, tag=None, horizon=None, cache_extra=None):
        self.method, self.k, self.allowed_fn = method, k, allowed_fn
        self.requested_horizon = horizon
        # Full/Nearest/Wind features already contain every C.HORIZONS label and
        # their donor selection does not depend on the forecast horizon. Store
        # one exact table for all horizons. Optimized rules CAN depend on h.
        self.horizon = horizon if method == "optimized" else None
        if method == "optimized" and allowed_fn is None:
            raise ValueError("optimized selection requires validation rules")
        rule = getattr(allowed_fn, "fingerprint", None)
        if method == "optimized" and rule is None:
            raise ValueError("optimized callback must expose its frozen-rule fingerprint")
        hz = ("all" if horizon is None else str(horizon)) if method == "optimized" else "shared"
        extra = {"rule": rule, "horizon": self.horizon, "extra": cache_extra}
        self.fingerprint = inputs_fingerprint(method == "optimized", extra)
        self.dir = C.work(f"features/{tag or method}_k{k}_h{hz}_{self.fingerprint}")
        from final.resume_compat import compatible_feature_dir
        previous = compatible_feature_dir(method, k, extra, method == "optimized", tag, horizon)
        if previous is not None:
            self.dir = previous
        self.dir.mkdir(parents=True, exist_ok=True)

    def exclusions(self, tkey, exclude):
        # Distant KR exclusions cannot change this target. CN exclusions CAN change
        # the separate country block even when outside the domestic radius.
        relevant = set(pairs().neighbor[pairs().target.eq(tkey)])
        mm = master()
        relevant.update(mm.loc[mm.country.eq("CN"), "station_key"])
        return sorted((set(exclude) & relevant) | {tkey})

    def path_for(self, tkey, exclude=()):
        ex = self.exclusions(tkey, exclude)
        h = hashlib.sha256(json.dumps(ex).encode()).hexdigest()[:16]
        return self.dir / f"{tkey.replace(':', '_')}__{h}.parquet"

    def get(self, tkey, exclude=()):
        ex = self.exclusions(tkey, exclude)
        path = self.path_for(tkey, ex)
        if path.exists() and path.with_suffix(".sel.npy").exists():
            try:
                frame = pd.read_parquet(path)
                selected = np.load(path.with_suffix(".sel.npy"), allow_pickle=False)
                if len(frame) == len(C.origins()) and len(selected) == len(frame):
                    return frame
            except (OSError, ValueError, EOFError):
                pass  # rebuild this derived cache, never modify the input panel
        f, sel = target_table(tkey, frozenset(ex), self.method, self.k, self.allowed_fn)
        atomic_cache(path, f, sel)
        return f

    def selection(self, tkey, exclude=()):
        self.get(tkey, exclude)
        return np.load(self.path_for(tkey, exclude).with_suffix(".sel.npy"), allow_pickle=False)


def train_targets(eval_targets):
    """KR input stations that may serve as training targets when `eval_targets` are held out."""
    m = master()
    return m.station_key[m.country.eq("KR") & m.is_input & ~m.station_key.isin(eval_targets)].tolist()


def block_mates(tkey):
    m = master()
    b = m.set_index("station_key").block_id
    return set(b.index[b.eq(b[tkey])])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", action="store_true")
    ap.add_argument("--target")
    ap.add_argument("--method", default="nearest")
    a = ap.parse_args()
    if a.pairs:
        p = build_pairs()
        print(len(p), "pairs;", p.groupby("target").size().describe().round(1).to_dict())
    if a.target:
        f, _ = target_table(a.target, method=a.method)
        print(f.shape)
        print(f.filter(regex="^(cell0[0-3]_l0|idw_|slot0_|n_valid|y_h|CN_LIAONING_l)").describe().T.round(2).to_string())
