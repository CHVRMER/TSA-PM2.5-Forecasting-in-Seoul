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
        _CACHE["master"] = pd.read_parquet(C.work("stations_master.parquet"))
    return _CACHE["master"]


def optional(name):
    if name not in _CACHE:
        p = C.work(name)
        _CACHE[name] = pd.read_parquet(p) if p.exists() else None
    return _CACHE[name]


def build_pairs():
    """Every KR station (as a possible target) x KR input stations within RADIUS_KM, itself excluded."""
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
        from final.s04_terrain import Raster, barrier
        dem = Raster(C.RAW["dem"])
        xy = m.set_index("station_key")[["lon", "lat"]]
        p["barrier_m"] = [barrier(dem, *xy.loc[t], *xy.loc[n]) for t, n in zip(p.target, p.neighbor)]
    p.sort_values(["target", "dist_km"]).to_parquet(C.work("pairs_kr.parquet"), index=False)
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
    if method in ("nearest", "optimized"):
        ok = valid0 if allowed is None else valid0 & allowed
        score = np.where(ok, dist[None, :], np.inf)
    elif method == "wind":
        assert wind_from is not None, "wind selection needs met_at_station.parquet (selector wind)"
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
    """Feature table for one station target (labels included), plus the selection matrix (panel columns)."""
    m = master().set_index("station_key")
    p = pairs()
    p = p[p.target.eq(tkey) & ~p.neighbor.isin(exclude)]
    st = {c_: m.loc[tkey, c_] for c_ in ("density_tier", "region_group", "coastal")}
    return location_table(tkey, *m.loc[tkey, ["lon", "lat"]].to_numpy(float), p, st, method, k, allowed_fn, label=True)


def location_table(tkey, t_lon, t_lat, p, static, method="nearest", k=C.K, allowed_fn=None, label=False, values=None):
    """Features of any location (station or grid point) over all origins; `p` = its candidate neighbours.
    values(hour_idx) -> [len(hour_idx) x len(p)] overrides the candidates' PM2.5 (virtual stations, network.py);
    the selection matrix then holds candidate row numbers instead of panel columns."""
    keys, pm = panel()
    col = {kk: i for i, kk in enumerate(keys)}
    m = master().set_index("station_key")
    cidx = p.neighbor.map(col).to_numpy() if values is None else np.arange(len(p))
    vals_at = (lambda hi: pm[hi][:, cidx].astype(np.float64)) if values is None else values
    dist, bear, cell = p.dist_km.to_numpy(), p.bearing_deg.to_numpy(), p.cell.to_numpy()
    o = C.origins()
    oi = C.HOURS.get_indexer(o)
    f = {"station_key": np.full(len(o), tkey), "time_kst": o}
    w = 1 / np.maximum(dist, 0.1) ** C.IDW_POWER
    M = np.zeros((len(cidx), C.N_CELLS))
    M[np.arange(len(cidx)), cell] = 1.0
    V = {lag: vals_at(oi - lag) for lag in C.LAGS}
    valid0 = np.isfinite(V[0])

    # cells: IDW mean per direction x distance cell, per lag
    for lag in C.LAGS:
        ok = np.isfinite(V[lag])
        den = (ok * w) @ M
        num = (np.nan_to_num(V[lag]) * w) @ M
        cellv = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
        f.update({f"cell{j:02d}_l{lag}": cellv[:, j] for j in range(C.N_CELLS)})
    cnt = valid0 @ M
    f.update({f"cell{j:02d}_n": cnt[:, j] for j in range(C.N_CELLS)})

    # full-pool aggregates and network density
    for lag in C.LAGS:
        f[f"idw_all_l{lag}"] = _idw(V[lag], w)
    f["idw_all_24h"] = _idw(np.nanmean(np.stack([vals_at(oi - h) for h in range(24)]), 0), w)
    with np.errstate(all="ignore"):
        f["nb_std"], f["nb_min"], f["nb_max"] = np.nanstd(V[0], 1), np.nanmin(V[0], 1), np.nanmax(V[0], 1)
    for r in (10, 20, 50):
        f[f"n_valid_{r}km"] = (valid0 & (dist[None] <= r)).sum(1)
    f["nearest_valid_km"] = np.where(valid0.any(1), np.where(valid0, dist[None], np.inf).min(1), np.nan)

    # met at the target (selector wind = raw GDAS1)
    met = optional("met_at_station.parquet")
    wind_from = calm = None
    if met is not None:
        mt = met[met.station_key.eq(tkey)].set_index("time_kst").reindex(o)
        if mt.u10.isna().all():                                            # grid point: interpolate on the fly
            from final.s03_met import met_at_points
            mt = met_at_points(pd.DataFrame({"key": [tkey], "lon": [t_lon], "lat": [t_lat]})).set_index("time_kst").reindex(o)
        for c_ in ("u10", "v10", "t2m", "rh2m", "pblh", "psfc", "prcp", "ws", "westerly"):
            if c_ in mt:
                f[c_] = mt[c_].to_numpy()
        for c_ in ("t2m", "psfc", "pblh"):
            if c_ in mt and mt[c_].notna().any():
                f[f"d3_{c_}"] = pd.Series(f[c_]).diff().to_numpy()                                   # previous origin is 3 h earlier
        f["calm"], f["wind_sector"] = mt.calm.to_numpy(), mt.wind_sector.to_numpy()
        wind_from, calm = mt.sel_wd.to_numpy(float), mt.sel_calm.to_numpy(bool)

    # slots
    if method != "full":
        allowed = None
        if method == "optimized":
            allowed = allowed_fn(pd.DataFrame(f), cell)                                  # [origins x candidates] bool
        S = select(valid0, dist, bear, method, k, wind_from, calm, allowed)
        has = S >= 0
        Sc = np.where(has, S, 0)
        ref = np.where(np.isfinite(wind_from), wind_from, 0.0)[:, None] if wind_from is not None else 0.0
        for lag in C.LAGS:
            vals = np.where(has, np.take_along_axis(V[lag], Sc, 1), np.nan)
            for s in range(k):
                f[f"slot{s}_l{lag}"] = vals[:, s]
            f[f"idw_k_l{lag}"] = _idw(vals, np.where(has, w[Sc], 0.0))
        rel = np.radians(bear[Sc] - ref)
        for s in range(k):
            f[f"slot{s}_km"] = np.where(has[:, s], dist[Sc[:, s]], np.nan)
            f[f"slot{s}_cos"] = np.where(has[:, s], np.cos(rel[:, s]), np.nan)
            f[f"slot{s}_sin"] = np.where(has[:, s], np.sin(rel[:, s]), np.nan)
            f[f"slot{s}_cell"] = np.where(has[:, s], cell[Sc[:, s]], -1)
        f["n_selected"] = has.sum(1)
        sel_cols = np.where(has, cidx[Sc], -1)
    else:
        sel_cols = None

    # China block: region means with transport lags + static distance / bearing
    cn = m[m.country.eq("CN")]
    t_xy = np.array([t_lon, t_lat])
    for r in C.CN_REGIONS:
        ri = [col[s] for s in cn.index[cn.region_group.eq(r)]]
        for lag in C.CN_LAGS:
            with np.errstate(all="ignore"):
                f[f"{r}_l{lag}"] = np.nanmean(pm[oi - lag][:, ri], 1)
        f[f"{r}_n"] = np.isfinite(pm[oi][:, ri]).sum(1)
        cxy = cn.loc[cn.region_group.eq(r), ["lon", "lat"]].mean().to_numpy()
        f[f"{r}_km"] = np.full(len(o), C.haversine(*t_xy, *cxy))
        f[f"{r}_bearing"] = np.full(len(o), C.bearing(*t_xy, *cxy))

    # calendar / season / GDAS kind
    doy = o.dayofyear.to_numpy() / 365.25 * 2 * np.pi
    f["doy_sin"], f["doy_cos"], f["doy2_sin"], f["doy2_cos"] = np.sin(doy), np.cos(doy), np.sin(2 * doy), np.cos(2 * doy)
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * o.hour / 24), np.cos(2 * np.pi * o.hour / 24)
    f["month"], f["weekend"] = o.month.to_numpy(), o.dayofweek.to_numpy() >= 5
    f["season"] = C.season_of(o.month.to_numpy())

    # static target attributes
    terr = optional("terrain_station.parquet")
    if terr is not None and tkey in set(terr.station_key):
        for c_, v in terr.set_index("station_key").loc[tkey].items():
            f[c_] = np.full(len(o), v)
    for c_ in ("density_tier", "region_group", "coastal"):
        f[c_] = np.full(len(o), static[c_], dtype=object)
    if "dz_m" in p:
        for j in range(C.N_CELLS):
            q = p[p.cell.eq(j)]
            f[f"cell{j:02d}_dz"] = np.full(len(o), q.dz_m.mean() if len(q) else np.nan)
            f[f"cell{j:02d}_barrier"] = np.full(len(o), q.barrier_m.max() if len(q) else np.nan)

    # labels: the target's own values at t + h (never used as inputs); cross-year horizons dropped
    yr = o.year.to_numpy()
    for h in C.HORIZONS:
        y = pm[oi + h, col[tkey]].astype(np.float64) if label else np.full(len(o), np.nan)
        f[f"y_h{h}"] = np.where(C.HOURS[oi + h].year == yr, y, np.nan)
    f["year"], f["split"] = yr, C.split_of(yr)
    return pd.DataFrame(f), sel_cols


CACHE_INPUTS = ("panel.npz", "stations_master.parquet", "pairs_kr.parquet", "met_at_station.parquet", "terrain_station.parquet")


def inputs_fingerprint(optimized=False):
    """Short hash of the cached inputs (name, size, mtime; missing files count too) so a rebuilt input -
    e.g. weather added later - never reuses feature tables made without it."""
    files = [C.work(n) for n in CACHE_INPUTS] + ([C.RESULTS / "optimal_groups.parquet"] if optimized else [])
    sig = [(f.name, f.stat().st_size, int(f.stat().st_mtime)) if f.exists() else (f.name, 0, 0) for f in files]
    return hashlib.sha1(repr(sig).encode()).hexdigest()[:8]


class FeatureStore:
    """Disk cache of target tables keyed by (target, method, k, excluded neighbours inside the 50 km pool)."""

    def __init__(self, method="nearest", k=C.K, allowed_fn=None, tag=None):
        self.method, self.k, self.allowed_fn = method, k, allowed_fn
        hz = "" if C.HORIZONS == (0, 3, 6, 12) else "_h" + "-".join(map(str, C.HORIZONS))
        self.dir = C.work(f"features/{tag or method}_k{k}{hz}_{inputs_fingerprint(method == 'optimized')}")
        self.dir.mkdir(parents=True, exist_ok=True)

    def get(self, tkey, exclude=()):
        cand = set(pairs().neighbor[pairs().target.eq(tkey)])
        ex = sorted(set(exclude) & cand)
        h = hashlib.sha1(",".join(ex).encode()).hexdigest()[:10] if ex else "none"
        path = self.dir / f"{tkey.replace(':', '_')}__{h}.parquet"
        if path.exists():
            return pd.read_parquet(path)
        f, sel = target_table(tkey, frozenset(ex), self.method, self.k, self.allowed_fn)
        f.to_parquet(path, index=False)
        if sel is not None:
            np.save(path.with_suffix(".sel.npy"), sel.astype(np.int32))
        return f

    def selection(self, tkey, exclude=()):
        self.get(tkey, exclude)
        cand = set(pairs().neighbor[pairs().target.eq(tkey)])
        ex = sorted(set(exclude) & cand)
        h = hashlib.sha1(",".join(ex).encode()).hexdigest()[:10] if ex else "none"
        return np.load(self.dir / f"{tkey.replace(':', '_')}__{h}.sel.npy")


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
