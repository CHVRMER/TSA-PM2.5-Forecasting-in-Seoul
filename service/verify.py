"""Post-2024 check at the 64 evaluation sites: the KR live model against AirKorea observations, IDW as baseline.

    TSA_WORK=work/shared_prepared_inputs python -X utf8 -m service.verify          # after service.backfill

The 64 sites are held out of model_kr.pkl's labels and neighbour PM, and the period is after training, so this is
out-of-sample in space and time. AirKorea real-time values are unconfirmed (확정 전) data.
Output: service/store/live/verify.parquet [station_key, time_kst, h, q10, q50, q90, idw, y].
"""
import os
import pickle
import subprocess
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

from service.live import LIVE, REPO, SRC_WORK, STORE, TZ, prepare

VER = LIVE / "verify"
HIST = LIVE / "history"


def run(workers=6):
    m = pd.read_parquet(SRC_WORK / "stations_master.parquet")
    by_code = dict(zip(m.station_id.astype(str), m.station_key))
    pm = pd.concat([pd.read_parquet(p) for p in sorted((HIST / "ak").glob("*.parquet"))], ignore_index=True)
    pm = pm.assign(station_key=pm.station_code.astype(str).map(by_code)).dropna(subset=["station_key", "time_kst"])
    pm = pm.drop_duplicates(["station_key", "time_kst"], keep="last")
    hours = pd.date_range(pm.time_kst.min(), pm.time_kst.max(), freq="h")
    prepare(pm, pd.read_parquet(HIST / "asos.parquet"), hours[-1], hours, VER / "work", VER / "asos")
    env = {**os.environ, "TSA_WORK": str(VER / "work"), "TSA_ASOS": str(VER / "asos"), "PYTHONPATH": str(REPO)}
    subprocess.run([sys.executable, "-X", "utf8", "-m", "service.verify", "_run", hours[0].isoformat(),
                    hours[-1].isoformat(), str(workers)], check=True, cwd=REPO, env=env)


def _patch(start, end):
    """This process only: the backfill window replaces the 2021-24 axis; 3-hourly origins as in training."""
    from final import config as C
    C.HOURS = pd.date_range(pd.Timestamp(start).tz_convert(TZ), pd.Timestamp(end).tz_convert(TZ), freq="h")
    C.origins = lambda: C.HOURS[np.isin(C.utc_hour(C.HOURS), C.ORIGINS_UTC_HOURS)]


def _site(key):
    from final import config as C
    from final import data as D
    from final.experiments import parse, store_for
    from service import build as B
    models, cols = pickle.loads((STORE / B.KR_MODEL).read_bytes())
    f = store_for(parse(B.SETTING)).get(key, exclude=(key, *B.T64))   # same view of the network as training
    for c in cols:
        if c not in f:
            f[c] = np.nan
    x = D.to_lgb(f, cols)
    out = []
    for h in C.HORIZONS:
        q = np.maximum.accumulate(np.clip(np.stack([models[(h, a)].predict(x) for a in B.QS], 1), 0, None), axis=1)
        out.append(pd.DataFrame({"station_key": key, "time_kst": f.time_kst.to_numpy(), "h": h,
                                 "q10": q[:, 0], "q50": q[:, 1], "q90": q[:, 2],
                                 "idw": f.idw_k_l0.to_numpy(), "y": f[f"y_h{h}"].to_numpy()}))
    return pd.concat(out)


def _init(start, end):
    _patch(start, end)


def _run(start, end, workers):
    _patch(start, end)
    from service import build as B
    with Pool(workers, initializer=_init, initargs=(start, end)) as pool:
        d = pd.concat(pool.map(_site, B.T64), ignore_index=True)
    d.to_parquet(LIVE / "verify.parquet", index=False)
    s = summary(d)
    print(s.to_string(), flush=True)


def summary(d):
    """Station-equal MAE per horizon for the model (q50) and the IDW / persistence baseline, plus 80 % coverage."""
    d = d[np.isfinite(d.y) & np.isfinite(d.q50) & np.isfinite(d.idw)]
    per = d.assign(e_m=(d.q50 - d.y).abs(), e_b=(d.idw - d.y).abs(),
                   cov=(d.y >= d.q10) & (d.y <= d.q90)).groupby(["h", "station_key"])[["e_m", "e_b", "cov"]].mean()
    s = per.groupby("h").mean().rename(columns={"e_m": "mae_model", "e_b": "mae_idw", "cov": "coverage80"})
    s["ratio"] = s.mae_model / s.mae_idw
    s["sites"] = per.groupby("h").size()
    return s.round(3)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_run":
        _run(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        run()
