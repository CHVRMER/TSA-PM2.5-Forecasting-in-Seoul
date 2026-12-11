"""Map service, phase 1 (demo): train the map model, compute the grid, write the store the API serves.

    TSA_WORK=work/asos_final_v3 python -X utf8 -m service.build all          # model -> grid -> fields -> stations
    TSA_WORK=work/asos_final_v3 python -X utf8 -m service.build fields --start 2024-12-18 --end 2024-12-31

Map model: LightGBM quantiles (q10, q50, q90) per horizon on EVERY Korean input station, 2021-23, nearest_k8 cells.
Nothing is held out, so its 2024 output is a map, never a score (scores: docs/ANALYSIS_COMMON12_*.md).
Store (service/store/, not committed): model.pkl, grid.parquet, fields.npz, stations.npz, meta.json.
"""
import argparse
import json
import os
import pickle
from multiprocessing import Pool
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from final import config as C
from final import data as D
from final import features as F
from final.experiments import parse, store_for
from final.model_b import PARAMS
from final.unmonitored import make_grid

SETTING = "nearest_k8"
QS = (0.1, 0.5, 0.9)
ROUNDS = 400
STORE = Path(os.environ.get("TSA_SERVICE_STORE", Path(__file__).resolve().parent / "store"))


def _station(key):
    store = store_for(parse(SETTING))
    f = store.get(key, exclude=(key,))
    f = f[f.split.isin(D.PHASE["final"][0])]
    hour = pd.DatetimeIndex(f.time_kst).hour
    f = f[(hour % 6) == 0].reset_index(drop=True)      # ponytail: half the origins to fit 16 GB RAM; use all on a bigger box
    cfg = parse(SETTING)
    keep = D.model_columns(f, cfg["drop"], cfg["rep"]) + [f"y_h{h}" for h in C.HORIZONS]
    f = f[keep]
    num = f.select_dtypes("float64").columns
    f[num] = f[num].astype(np.float32)
    return f


def train(workers=6):
    keys = F.train_targets(())
    with Pool(workers) as pool:
        parts = list(pool.imap(_station, keys, chunksize=2))
    cfg = parse(SETTING)
    cols = D.model_columns(parts[0], cfg["drop"], cfg["rep"])
    tr = pd.concat(parts, ignore_index=True)
    del parts
    x = D.to_lgb(tr, cols)
    models = {}
    for h in C.HORIZONS:
        ok = np.isfinite(tr[f"y_h{h}"]).to_numpy()
        for q in QS:
            models[(h, q)] = lgb.train(dict(PARAMS, objective="quantile", alpha=q, seed=11),
                                       lgb.Dataset(x[ok], tr.loc[ok, f"y_h{h}"]), ROUNDS)
            print(f"trained h={h} q={q}", flush=True)
    STORE.mkdir(exist_ok=True)
    (STORE / "model.pkl").write_bytes(pickle.dumps((models, cols)))
    print(f"model: {len(tr):,} rows, {len(keys)} stations, {len(cols)} columns")


def grid(km):
    g = make_grid(km)
    STORE.mkdir(exist_ok=True)
    g.to_parquet(STORE / "grid.parquet")
    print(f"grid: {len(g)} points at {km} km")


_W = {}


def _point(args):
    i, lon, lat, start, end = args
    if "m" not in _W:
        _W["m"] = pickle.loads((STORE / "model.pkl").read_bytes())
    models, cols = _W["m"]
    cfg = parse(SETTING)
    f, _ = F.location_table(f"G{i:06d}", lon, lat, F.point_candidates(lon, lat), F.point_static(lon, lat),
                            cfg["method"], cfg["k"])
    t = pd.DatetimeIndex(f.time_kst)
    f = f[(t >= start) & (t <= end)].reset_index(drop=True)
    for c in cols:                                       # grid points have no station terrain row: missing, not zero
        if c not in f:
            f[c] = np.nan
    x = D.to_lgb(f, cols)
    q = np.stack([np.stack([models[(h, a)].predict(x) for a in QS], 1) for h in C.HORIZONS], 1)   # [origin, h, q]
    q = np.maximum.accumulate(np.clip(q, 0, None), axis=2)                                         # no crossing
    q[~np.isfinite(f.nearest_valid_km.to_numpy())] = np.nan                                        # no donor within 50 km
    return i, pd.DatetimeIndex(f.time_kst), q, f.nearest_valid_km.to_numpy()


def fields(start, end, workers=6):
    g = pd.read_parquet(STORE / "grid.parquet")
    s = pd.Timestamp(start, tz=C.TZ)
    e = pd.Timestamp(end, tz=C.TZ) + pd.Timedelta(hours=23)
    with Pool(workers) as pool:
        out = pool.map(_point, [(i, r.lon, r.lat, s, e) for i, r in enumerate(g.itertuples())], chunksize=8)
    origins = out[0][1]
    arr = np.full((len(origins), len(C.HORIZONS), len(QS), len(g)), np.nan, np.float32)
    near = np.full((len(origins), len(g)), np.nan, np.float32)
    for i, t, q, d in out:
        j = origins.get_indexer(t)
        arr[j, :, :, i], near[j, i] = q, d
    np.savez_compressed(STORE / "fields.npz", q=arr.astype(np.float16), nearest_km=near.astype(np.float16),
                        origins=origins.as_unit("s").tz_convert("UTC").asi8)
    print(f"fields: {len(origins)} origins x {len(g)} points")


def stations(start, end):
    keys, pm = F.panel()
    m = F.master().set_index("station_key")
    hours = C.HOURS[:len(pm)]
    s = pd.Timestamp(start, tz=C.TZ) - pd.Timedelta(hours=24)
    e = pd.Timestamp(end, tz=C.TZ) + pd.Timedelta(hours=23)
    sel = (hours >= s) & (hours <= e)
    kr = [i for i, k in enumerate(keys) if k in m.index and m.loc[k, "country"] == "KR"]
    np.savez_compressed(STORE / "stations.npz", pm=pm[sel][:, kr].astype(np.float16),
                        keys=np.array([keys[i] for i in kr]), lon=m.loc[[keys[i] for i in kr], "lon"].to_numpy(),
                        lat=m.loc[[keys[i] for i in kr], "lat"].to_numpy(),
                        hours=hours[sel].as_unit("s").tz_convert("UTC").asi8)
    print(f"stations: {len(kr)} KR stations, {sel.sum()} hours")


def meta(km):
    (STORE / "meta.json").write_text(json.dumps({
        "setting": SETTING, "quantiles": QS, "horizons": list(C.HORIZONS), "grid_km": km, "rounds": ROUNDS,
        "note": "map model trained on all KR input stations 2021-23; 2024 output is a map, not an evaluation",
        "grade_breaks": [15, 35, 75]}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["all", "model", "grid", "fields", "stations"])
    ap.add_argument("--km", type=float, default=10.0)
    ap.add_argument("--start", default="2024-12-18")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if a.step in ("all", "model"):
        train(a.workers)
    if a.step in ("all", "grid"):
        grid(a.km)
    if a.step in ("all", "fields"):
        fields(a.start, a.end, a.workers)
    if a.step in ("all", "stations"):
        stations(a.start, a.end)
    meta(a.km)
