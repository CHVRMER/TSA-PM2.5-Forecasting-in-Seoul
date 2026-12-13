"""Map service, phase 1 (demo): train the map model, compute the grid, write the store the API serves.

    TSA_WORK=work/asos_final_v3 python -X utf8 -m service.build all          # model -> grid -> fields -> stations
    TSA_WORK=work/asos_final_v3 python -X utf8 -m service.build fields --start 2024-12-18 --end 2024-12-31

Live model (model_kr.pkl): LightGBM quantiles (q10, q50, q90) per horizon, wind_k64 cells, China block dropped
(no live China feed), trained 2021-23 on R1's 440 outer-training stations; the 64 evaluation sites are excluded
from labels AND neighbour PM, so live comparisons at those sites are out-of-sample in space and time.
The replay grid uses this same model. The team model R1 is shown only at the 64 sites (r1 step): its cell features
come from the network-imbalance builder (ni_*.py, same-source cluster means) that is not in this repo, so R1 cannot
be evaluated at grid points here (checked: our wind_k64 cells match R1 inputs on ~80 % of values only).
Store (service/store/, not committed): model_kr.pkl, grid.parquet, fields.npz, stations.npz, r1_points.npz, meta.json.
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

SETTING = "wind_k64"
DROP = ("china",)                  # no live China feed: one KR-only model for replay and live
QS = (0.1, 0.5, 0.9)
ROUNDS = 400
STORE = Path(os.environ.get("TSA_SERVICE_STORE", Path(__file__).resolve().parent / "store"))
R1 = Path(__file__).resolve().parent.parent / "models" / "b_wind_k64_common64"
SPLIT = json.loads((R1 / "evidence" / "internal_validation_split.json").read_text(encoding="utf-8-sig"))
T64 = tuple(json.loads((R1 / "evidence" / "target_keys64.json").read_text(encoding="utf-8-sig"))["targets"])
KR_MODEL = "model_kr.pkl"
LEVELS = (0, 15, 35, 75, np.inf)                   # R1 band table: predicted-level bins (AirKorea grade breaks)


def _station(key):
    store = store_for(parse(SETTING))
    f = store.get(key, exclude=(key, *T64))            # R1 contract: evaluation sites never feed training
    f = f[f.split.isin(D.PHASE["final"][0])]
    hour = pd.DatetimeIndex(f.time_kst).hour
    f = f[(hour % 6) == 0].reset_index(drop=True)      # ponytail: half the origins to fit 16 GB RAM; use all on a bigger box
    cfg = parse(SETTING)
    keep = D.model_columns(f, cfg["drop"] + DROP, cfg["rep"]) + [f"y_h{h}" for h in C.HORIZONS]
    f = f[keep]
    num = f.select_dtypes("float64").columns
    f[num] = f[num].astype(np.float32)
    return f


def train(workers=6):
    keys = sorted(SPLIT["outer_train_keys"])
    with Pool(workers) as pool:
        parts = list(pool.imap(_station, keys, chunksize=2))
    cfg = parse(SETTING)
    cols = D.model_columns(parts[0], cfg["drop"] + DROP, cfg["rep"])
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
    (STORE / KR_MODEL).write_bytes(pickle.dumps((models, cols)))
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
        _W["m"] = pickle.loads((STORE / KR_MODEL).read_bytes())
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


def fields(start, end, workers=6, part="0/1"):
    """Grid predictions for every n-th point (part "i/n"), saved as fields_part_i_of_n.npz; merge() joins them."""
    i0, n = map(int, part.split("/"))
    out_path = STORE / f"fields_part_{i0}_of_{n}.npz"
    if out_path.exists():                                    # a preempted run keeps finished parts
        return
    g = pd.read_parquet(STORE / "grid.parquet")
    s = pd.Timestamp(start, tz=C.TZ)
    e = pd.Timestamp(end, tz=C.TZ) + pd.Timedelta(hours=23)
    idx = list(range(i0, len(g), n))
    with Pool(workers) as pool:
        out = pool.map(_point, [(i, g.lon.iat[i], g.lat.iat[i], s, e) for i in idx], chunksize=4)
    origins = out[0][1]
    arr = np.full((len(origins), len(C.HORIZONS), len(QS), len(idx)), np.nan, np.float32)
    near = np.full((len(origins), len(idx)), np.nan, np.float32)
    for k, (_, t, q, d) in enumerate(out):
        j = origins.get_indexer(t)
        arr[j, :, :, k], near[j, k] = q, d
    np.savez_compressed(out_path, idx=np.array(idx), q=arr, nearest_km=near,
                        origins=origins.as_unit("s").tz_convert("UTC").asi8)
    print(f"fields part {part}: {len(origins)} origins x {len(idx)} points", flush=True)


def merge():
    parts = sorted(STORE.glob("fields_part_*_of_*.npz"))
    n = int(parts[0].stem.split("_of_")[1])
    assert len(parts) == n and all(p.stem.endswith(f"_of_{n}") for p in parts), f"{len(parts)} of {n} parts"
    g = pd.read_parquet(STORE / "grid.parquet")
    z = [np.load(p) for p in parts]
    origins = z[0]["origins"]
    assert all(np.array_equal(x["origins"], origins) for x in z)
    arr = np.full((len(origins), len(C.HORIZONS), len(QS), len(g)), np.nan, np.float32)
    near = np.full((len(origins), len(g)), np.nan, np.float32)
    for x in z:
        arr[..., x["idx"]], near[:, x["idx"]] = x["q"], x["nearest_km"]
    np.savez_compressed(STORE / "fields.npz", q=arr.astype(np.float16), nearest_km=near.astype(np.float16), origins=origins)
    print(f"fields: {len(origins)} origins x {len(g)} points from {n} parts")


def r1_points():
    """Canonical R1 (team model) 2024 predictions at the 64 evaluation sites, on the store's origins.

    Those sites were held out of R1 training, so these points are genuine out-of-sample estimates."""
    origins = np.load(STORE / "fields.npz")["origins"]
    p = pd.read_parquet(R1 / "final" / "predictions.parquet")
    p["o"] = pd.DatetimeIndex(p.time_kst).tz_convert("UTC").as_unit("s").asi8
    keys = sorted(p.station_key.unique())
    arr = np.full((len(origins), len(C.HORIZONS), len(keys)), np.nan, np.float32)
    oi, ki = pd.Index(origins).get_indexer(p.o), pd.Index(keys).get_indexer(p.station_key)
    hi = pd.Index(list(C.HORIZONS)).get_indexer(p.h)
    ok = oi >= 0
    arr[oi[ok], hi[ok], ki[ok]] = p.y_hat.to_numpy()[ok]
    m = F.master().set_index("station_key").loc[keys]
    np.savez_compressed(STORE / "r1_points.npz", y_hat=arr.astype(np.float16), keys=np.array(keys),
                        names=m.station_name.to_numpy().astype(str), lon=m.lon.to_numpy(), lat=m.lat.to_numpy())
    print(f"r1 points: {len(keys)} sites x {ok.sum():,} predictions on {len(origins)} origins")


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
        "setting": SETTING, "drop": list(DROP), "quantiles": QS, "horizons": list(C.HORIZONS), "grid_km": km, "rounds": ROUNDS,
        "train_stations": len(SPLIT["outer_train_keys"]), "held_out": len(T64),
        "note": "KR-only map model, 2021-23, R1 split: 440 training stations, the 64 evaluation sites held out of "
                "labels and neighbour PM; 2024 output is a map, not an evaluation",
        "grade_breaks": [15, 35, 75]}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["all", "model", "grid", "fields", "merge", "stations", "r1"])
    ap.add_argument("--km", type=float, default=10.0)
    ap.add_argument("--start", default="2024-12-18")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--part", default="0/1", help="i/n: grid points i, i+n, ... (fields step)")
    a = ap.parse_args()
    # "all" skips a finished model / grid so a preempted container does not redo an hour of work
    if a.step == "model" or (a.step == "all" and not (STORE / KR_MODEL).exists()):
        train(a.workers)
    if a.step == "grid" or (a.step == "all" and not (STORE / "grid.parquet").exists()):
        grid(a.km)
    if a.step in ("all", "fields"):
        fields(a.start, a.end, a.workers, a.part)
    if a.step == "all" or a.step == "merge":
        merge()
    if a.step in ("all", "stations"):
        stations(a.start, a.end)
    if a.step == "r1":
        r1_points()
    elif a.step != "fields":
        meta(a.km)
