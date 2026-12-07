"""Estimation at locations that never had a sensor: prediction grid, applicability (AOA), intervals, reliability.

Layers of evidence (all with the same spatial rounds as data.rounds):
  loso -> buffer<r> (5/10/20/50 km) -> matched (grid-distance-matched holdout, NNDM-style)
Extra evaluation beyond point accuracy:
  reliability          PICP of the conformal 80 % interval, mean width, pinball loss per quantile, CRPS (quantile approx.)
  spatial generalization  error-distance curve (station-equal MAE by nearest-station distance) and its slope,
                       degradation MAE(buffer r) / MAE(loso), share of grid points inside the AOA

Usage:
  python -m final.unmonitored grid [--km 5]                        prediction grid + nearest-station distances
  python -m final.unmonitored intervals --setting nearest_k8 --scheme fold --scenario matched --phase val
  python -m final.unmonitored aoa --setting nearest_k8               dissimilarity index on the grid
  python -m final.unmonitored predict-grid --setting nearest_k8 --day 2024-01-15
  python -m final.unmonitored report
"""
import argparse
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd

from final import config as C
from final import data as D
from final import features as F
from final.experiments import COND_COLS, parse, store_for
from final.model_b import PARAMS
from final.runtime import DiskSpaceCallback, atomic_bytes, atomic_csv, atomic_parquet

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
ALPHA = 0.2                                     # 80 % interval from the 0.1 / 0.9 models, conformally widened
DIST_BINS = (0, 2, 5, 10, 20, 50)
BUFFERS = (5, 10, 20, 50)
GRID_REACH_KM = 30.0                            # grid points farther than this from any input station are dropped


# ------------------------------------------------------------------------------------------ grid
def make_grid(km=5.0):
    """Regular grid over the KR station hull; points with no input station within GRID_REACH_KM are dropped
    (a coarse land proxy - replace with a land mask when a coastline polygon is available)."""
    check = DiskSpaceCallback()
    check(None)
    m = F.master()
    kin = m[m.country.eq("KR") & m.is_input]
    lat = np.arange(kin.lat.min(), kin.lat.max(), km / 110.57)
    lon = np.arange(kin.lon.min(), kin.lon.max(), km / (111.32 * np.cos(np.radians(36))))
    LO, LA = np.meshgrid(lon, lat)
    LO, LA = LO.ravel(), LA.ravel()
    d = C.haversine(LO[:, None], LA[:, None], kin.lon.to_numpy()[None], kin.lat.to_numpy()[None]).min(1)
    g = pd.DataFrame({"key": [f"G{i:06d}" for i in range(len(LO))], "lon": LO, "lat": LA, "nearest_km": d})
    g = g[g.nearest_km <= GRID_REACH_KM].reset_index(drop=True)
    atomic_parquet(C.work("grid.parquet"), g)
    return g


# ------------------------------------------------------------------------------------------ intervals
def fit_quantiles(tr, cols, seed, rounds=500):
    check = DiskSpaceCallback()
    check(None)
    models = {}
    for h in C.HORIZONS:
        check(None)
        t = tr[np.isfinite(tr[f"y_h{h}"])]
        x = D.to_lgb(t, cols)
        for q in QUANTILES:
            check(None)
            models[(h, q)] = lgb.train(dict(PARAMS, objective="quantile", alpha=q, seed=seed),
                                      lgb.Dataset(x, t[f"y_h{h}"]), rounds, callbacks=[check])
    check(None)
    return models


def predict_quantiles(models, ev, cols):
    check = DiskSpaceCallback()
    check(None)
    x = D.to_lgb(ev, cols)
    out = []
    for h in C.HORIZONS:
        predictions = []
        for q in QUANTILES:
            check(None)
            predictions.append(models[(h, q)].predict(x))
        q = np.column_stack(predictions)
        q = np.maximum.accumulate(np.clip(q, 0, None), axis=1)                  # no quantile crossing
        out.append(pd.DataFrame({"station_key": ev.station_key.to_numpy(), "time_kst": ev.time_kst.to_numpy(), "h": h,
                                 **{f"q{int(a * 100):02d}": q[:, j] for j, a in enumerate(QUANTILES)}}))
    p = pd.concat(out, ignore_index=True)
    p["y_hat"] = p.q50
    return p


def conformal_table(cal):
    """CQR correction per horizon x distance bin from calibration rows with truth y (2023, held-out targets)."""
    lo, hi = f"q{int(ALPHA / 2 * 100):02d}", f"q{int((1 - ALPHA / 2) * 100):02d}"
    c = cal.dropna(subset=["y"]).copy()
    c["score"] = np.maximum(c[lo] - c.y, c.y - c[hi])
    c["dbin"] = pd.cut(c.nearest_valid_km, DIST_BINS, include_lowest=True).astype(str)
    q = c.groupby(["h", "dbin"]).score.apply(lambda s: np.quantile(s, min(1.0, (1 - ALPHA) * (1 + 1 / len(s)))))
    return q.rename("corr").reset_index()


def apply_conformal(p, table):
    lo, hi = f"q{int(ALPHA / 2 * 100):02d}", f"q{int((1 - ALPHA / 2) * 100):02d}"
    p = p.copy()
    p["dbin"] = pd.cut(p.nearest_valid_km, DIST_BINS, include_lowest=True).astype(str)
    p = p.merge(table, on=["h", "dbin"], how="left")
    p["corr"] = p["corr"].fillna(table["corr"].max())
    p["pi_lo"], p["pi_hi"] = np.clip(p[lo] - p["corr"], 0, None), p[hi] + p["corr"]
    return p


def run_intervals(setting, scheme, phase, scenario, seed=11, quick=False):
    """Quantile LightGBM per round; in phase 'final' the conformal table comes from the matching 'val' run."""
    from final.evaluate import truth
    check = DiskSpaceCallback()
    check(None)
    cfg = parse(setting)
    store = store_for(cfg)
    preds = []
    for held in D.rounds(scheme)[: 1 if quick else None]:
        check(None)
        trs = F.train_targets(held)[:15] if quick else None
        tr = D.train_table(store, held, phase, trs)
        cols = D.model_columns(tr, cfg["drop"], cfg["rep"])
        ev = D.eval_table(store, held, phase, scenario)
        p = predict_quantiles(fit_quantiles(tr, cols, seed, 100 if quick else 500), ev, cols)
        preds.append(p.merge(ev[["station_key", "time_kst"] + [c for c in COND_COLS if c in ev]], on=["station_key", "time_kst"]))
    p = pd.concat(preds, ignore_index=True)
    p["y"] = truth(p)
    name = C.RESULTS / "intervals" / f"B_quantile__{setting}__{scheme}__{scenario}"
    name.parent.mkdir(parents=True, exist_ok=True)
    if phase == "val":
        table = conformal_table(p)
        atomic_csv(f"{name}__conformal.csv", table, index=False)
    else:
        table = pd.read_csv(f"{name}__conformal.csv")
    p = apply_conformal(p, table)
    atomic_parquet(f"{name}__{phase}.parquet", p.assign(setting=setting, scheme=scheme, scenario=scenario, phase=phase))
    return p


# ------------------------------------------------------------------------------------------ metrics
def reliability(p):
    """PICP and width of [pi_lo, pi_hi], pinball loss per quantile and a quantile-based CRPS, per horizon."""
    p = p.dropna(subset=["y"])
    rows = []
    for h, d in p.groupby("h"):
        r = {"h": h, "picp": ((d.y >= d.pi_lo) & (d.y <= d.pi_hi)).mean(), "target_coverage": 1 - ALPHA,
             "width": (d.pi_hi - d.pi_lo).mean()}
        pin = []
        for a in QUANTILES:
            e = d.y - d[f"q{int(a * 100):02d}"]
            pin.append(np.mean(np.maximum(a * e, (a - 1) * e)))
            r[f"pinball_q{int(a * 100):02d}"] = pin[-1]
        r["crps_approx"] = 2 * np.mean(pin)
        rows.append(r)
    return pd.DataFrame(rows)


def error_distance(p):
    """Station-equal MAE by nearest-valid-station distance bin, and the slope of station MAE on mean distance."""
    p = p.dropna(subset=["y", "y_hat"]).assign(ae=lambda d: (d.y_hat - d.y).abs())
    p["dbin"] = pd.cut(p.nearest_valid_km, DIST_BINS, include_lowest=True)
    curve = p.groupby(["h", "dbin"], observed=True).apply(
        lambda d: pd.Series({"mae_station_equal": d.groupby("station_key").ae.mean().mean(), "n": len(d)}),
        include_groups=False).reset_index()
    st = p.groupby(["h", "station_key"]).agg(mae=("ae", "mean"), km=("nearest_valid_km", "mean")).reset_index()
    slope = st.groupby("h").apply(lambda d: np.polyfit(d.km, d.mae, 1)[0] if d.km.nunique() > 1 else np.nan,
                                  include_groups=False).rename("mae_per_km").reset_index()
    return curve, slope


def degradation(files):
    """MAE(scenario) / MAE(loso) per horizon from prediction files of one model/setting in several scenarios."""
    from final.evaluate import score
    s = pd.concat([score(pd.read_parquet(f)).assign(scenario=pd.read_parquet(f, columns=["scenario"]).scenario.iat[0])
                   for f in files])
    base = s[s.scenario.eq("loso")].set_index("h").mae_station_equal
    s["ratio_to_loso"] = s.mae_station_equal / s.h.map(base)
    return s[["scenario", "h", "mae_station_equal", "ratio_to_loso"]]


# ------------------------------------------------------------------------------------------ AOA
def location_descriptor(df):
    """Time-mean of the numeric inputs per location (2021-22): what 'similar location' means for the AOA."""
    num = [c for c in df.columns if df[c].dtype.kind in "fi" and not c.startswith(("y_", "slot", "cell"))]
    return df.groupby("station_key")[num].mean()


def aoa(setting="nearest_k8", n_grid=None):
    """Dissimilarity index (Meyer & Pebesma 2021) of grid points against training stations, importance-weighted."""
    check = DiskSpaceCallback()
    check(None)
    cfg = parse(setting)
    store = store_for(cfg)
    held = F.master().station_key[F.master().is_target].tolist()
    trs = F.train_targets(held)
    tr = D.train_table(store, held, "val")
    cols = D.model_columns(tr, cfg["drop"], cfg["rep"])
    t = tr[np.isfinite(tr.y_h0)]
    b = lgb.train(dict(PARAMS, seed=11), lgb.Dataset(D.to_lgb(t, cols), t.y_h0), 300, callbacks=[check])
    check(None)
    imp = pd.Series(b.feature_importance("gain"), cols)
    X = location_descriptor(tr)
    feats = [c for c in X.columns if c in imp.index and imp[c] > 0]
    mu, sd = X[feats].mean(), X[feats].std().replace(0, 1)
    w = imp[feats] / imp[feats].sum()
    Z = ((X[feats] - mu) / sd * w).to_numpy()
    dtr = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1))
    np.fill_diagonal(dtr, np.inf)
    dbar = dtr[np.isfinite(dtr)].mean()
    di_train = dtr.min(1) / dbar                                         # leave-one-location-out DI
    thr = np.quantile(di_train, 0.95)
    g = pd.read_parquet(C.work("grid.parquet"))
    g = g.iloc[:n_grid] if n_grid else g
    rows = []
    for _, r in g.iterrows():
        check(None)
        f, _ = F.location_table(r.key, r.lon, r.lat, F.point_candidates(r.lon, r.lat), F.point_static(r.lon, r.lat),
                                cfg["method"], cfg["k"])
        f = f[f.split.eq("train")]
        x = ((location_descriptor(f).reindex(columns=feats) - mu) / sd * w).to_numpy()
        di = np.sqrt(((x - Z) ** 2).sum(-1)).min() / dbar
        rows.append((r.key, di, di <= thr))
    out = g.merge(pd.DataFrame(rows, columns=["key", "di", "inside_aoa"]), on="key")
    atomic_parquet(C.RESULTS / "aoa_grid.parquet", out)
    return out, thr


# ------------------------------------------------------------------------------------------ grid inference
def train_full(setting, seed=11):
    """Quantile models on every KR input station, 2021-23 (nothing held out) - for maps only, never for scores."""
    check = DiskSpaceCallback()
    check(None)
    cfg = parse(setting)
    store = store_for(cfg)
    tr = D.train_table(store, (), "final")
    cols = D.model_columns(tr, cfg["drop"], cfg["rep"])
    models = fit_quantiles(tr, cols, seed)
    path = C.work(f"grid_models_{setting}.pkl")
    check(None)
    atomic_bytes(path, pickle.dumps((models, cols)))
    return path


def predict_grid(setting, day):
    check = DiskSpaceCallback()
    check(None)
    cfg = parse(setting)
    models, cols = pickle.loads(C.work(f"grid_models_{setting}.pkl").read_bytes())
    g = pd.read_parquet(C.work("grid.parquet"))
    conf = C.RESULTS / "intervals" / f"B_quantile__{setting}__fold__matched__conformal.csv"
    out = []
    for _, r in g.iterrows():
        check(None)
        f, _ = F.location_table(r.key, r.lon, r.lat, F.point_candidates(r.lon, r.lat), F.point_static(r.lon, r.lat),
                                cfg["method"], cfg["k"])
        f = f[pd.DatetimeIndex(f.time_kst).normalize() == pd.Timestamp(day, tz=C.TZ)]
        p = predict_quantiles(models, f, cols).merge(f[["station_key", "time_kst", "nearest_valid_km"]])
        out.append(p.assign(lon=r.lon, lat=r.lat))
    p = pd.concat(out, ignore_index=True)
    if conf.exists():
        p = apply_conformal(p, pd.read_csv(conf))
    atomic_parquet(C.RESULTS / f"grid_{setting}_{day}.parquet", p)
    return p


def report():
    d = C.RESULTS / "intervals"
    for f in sorted(d.glob("*__val.parquet")) + sorted(d.glob("*__final.parquet")):
        p = pd.read_parquet(f)
        print(f"\n== {f.name}")
        print(reliability(p).round(3).to_string(index=False))
        curve, slope = error_distance(p)
        print(curve.round(3).to_string(index=False))
        print(slope.round(4).to_string(index=False))
    if (C.RESULTS / "aoa_grid.parquet").exists():
        a = pd.read_parquet(C.RESULTS / "aoa_grid.parquet")
        print(f"\nAOA: {a.inside_aoa.mean():.1%} of {len(a)} grid points inside the area of applicability")


if __name__ == "__main__":
    from final.runtime import LowDiskSpace
    try:
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd", choices=["grid", "intervals", "aoa", "train-grid", "predict-grid", "report"])
        ap.add_argument("--km", type=float, default=5.0)
        ap.add_argument("--setting", default="nearest_k8")
        ap.add_argument("--scheme", default="fold")
        ap.add_argument("--scenario", default="matched")
        ap.add_argument("--phase", default="val")
        ap.add_argument("--day")
        ap.add_argument("--quick", action="store_true")
        a = ap.parse_args()
        if a.cmd == "grid":
            g = make_grid(a.km)
            print(len(g), "grid points; nearest-station km quantiles:", g.nearest_km.quantile([.1, .5, .9]).round(1).tolist())
        elif a.cmd == "intervals":
            print(reliability(run_intervals(a.setting, a.scheme, a.phase, a.scenario, quick=a.quick)).round(3).to_string(index=False))
        elif a.cmd == "aoa":
            out, thr = aoa(a.setting)
            print(f"threshold {thr:.3f}; inside AOA {out.inside_aoa.mean():.1%}")
        elif a.cmd == "train-grid":
            print(train_full(a.setting))
        elif a.cmd == "predict-grid":
            print(predict_grid(a.setting, a.day).describe().T.round(2).to_string())
        else:
            report()
    except LowDiskSpace as error:
        print(f"STOPPED: {error}")
        raise SystemExit(3)
