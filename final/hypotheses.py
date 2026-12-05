"""Judgement tables for the hypotheses in docs/hypotheses.md that no other module computes.

  coverage  H1-3  80 % interval PICP and width per horizon x nearest-station distance bin     (interval file)
  decay     H2-2  per target: slope of station |SHAP| on distance, cold vs warm (Wilcoxon)    (importance_by_station)
  jaccard   H2-3  overlap of the kept cell sets between conditions                            (optimal_groups.parquet)
  geometry  A-3   station error predicted from network geometry vs nearest distance alone     (prediction files)
  trend     B-2   2024 monthly MAE trend, targets near an input that lost >20 pts of data vs rest (final [+ val])
  dropout   C-2   [MAE(C drop)/MAE(C loso)] / [MAE(B drop)/MAE(B loso)] with 7-day block CI   (4 prediction files)

Usage: python -m final.hypotheses CMD FILE [FILE ...] [--model NAME]   -> RESULTS/hypotheses/<cmd>__<file>.csv
  --model picks one model from files holding several (model A: A_idw, A_persist, A_kriging, A_sarima_idw)
  dropout order: C_loso C_drop B_loso B_drop;  trend: FINAL [VAL];  geometry: files of one model, any scenarios
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from final import config as C
from final import data as D
from final import features as F
from final.evaluate import truth
from final.unmonitored import DIST_BINS, reliability

NEAR_CHANGED_KM = 20.0
COVERAGE_DROP = 0.2          # 2023 -> 2024 fall in an input station's data share that counts as a network change
BLOCK = 7 * 86400 * 10 ** 9


def one_model(p, model=None):
    if model is not None:
        names = sorted(p.model.unique())
        p = p[p.model.eq(model)]
        if p.empty:
            raise ValueError(f"no model {model!r} in this file; it holds {names}")
    if "model" in p and p.model.nunique() > 1:
        raise ValueError(f"file holds several models {sorted(p.model.unique())}: pass --model")
    return p


def _block(t):
    return pd.DatetimeIndex(t).tz_convert("UTC").asi8 // BLOCK


# ------------------------------------------------------------------------------------------ H1-3
def coverage(p):
    p = p.assign(dbin=pd.cut(p.nearest_valid_km, DIST_BINS, include_lowest=True).astype(str))
    out = [reliability(g).assign(dbin=b) for b, g in p.groupby("dbin")]
    r = pd.concat(out, ignore_index=True)[["h", "dbin", "picp", "width"]]
    r["within_075_085"] = r.picp.between(0.75, 0.85)
    return r.sort_values(["h", "dbin"])


# ------------------------------------------------------------------------------------------ H2-2
def decay(imp):
    """Per target and season: OLS slope of station mean |SHAP| on dist_km; paired cold - warm over targets."""
    st = imp.groupby(["target", "season", "neighbor"]).agg(shap=("mean_abs_shap", "mean"), km=("dist_km", "first"))
    st = st.reset_index().dropna()
    sl = st.groupby(["target", "season"]).apply(
        lambda d: np.polyfit(d.km, d.shap, 1)[0] if d.km.nunique() > 2 else np.nan, include_groups=False)
    w = sl.unstack("season").dropna()
    if not {"cold", "warm"} <= set(w):
        return pd.DataFrame()
    diff = w.cold - w.warm                     # slopes are negative; > 0 = flatter (slower decay) in the cold season
    return pd.DataFrame([{"n_targets": len(w), "median_slope_cold": w.cold.median(), "median_slope_warm": w.warm.median(),
                          "median_diff": diff.median(), "share_cold_flatter": (diff > 0).mean(),
                          "p_wilcoxon": wilcoxon(diff).pvalue if len(w) >= 10 and diff.ne(0).any() else np.nan}])


# ------------------------------------------------------------------------------------------ H2-3
def jaccard(opt):
    """Kept-cell Jaccard for every pair of conditions sharing density_tier (and coastal), differing in season/wind."""
    keys = [c for c in ("season", "wind_sector", "density_tier", "coastal") if c in opt]
    fixed = [c for c in ("density_tier", "coastal") if c in keys]
    kept = opt[opt.group.str.startswith("cell")]
    sets = {c if isinstance(c, tuple) else (c,): set(g.group[g.kept]) for c, g in kept.groupby(keys)}
    rows = []
    items = list(sets.items())
    for i, (a, sa) in enumerate(items):
        for b, sb in items[i + 1:]:
            da, db = dict(zip(keys, a)), dict(zip(keys, b))
            if any(da[f] != db[f] for f in fixed):
                continue
            u = sa | sb
            rows.append({**{f"{k}_a": da[k] for k in keys}, **{f"{k}_b": db[k] for k in keys},
                         "jaccard": len(sa & sb) / len(u) if u else 1.0})
    r = pd.DataFrame(rows)
    if len(r):
        print(f"condition pairs: {len(r)}, share with Jaccard < 0.7: {(r.jaccard < 0.7).mean():.2f}")
    return r


# ------------------------------------------------------------------------------------------ A-3
def geometry_features(k, exclude):
    """Nearest remaining input (km, 50 if none in the pool), inputs within 20 km, empty directions of 8 (50 km)."""
    p = F.pairs()
    p = p[p.target.eq(k) & ~p.neighbor.isin(exclude)]
    return {"nearest_km": p.dist_km.min() if len(p) else C.RADIUS_KM, "n_within_20": int((p.dist_km <= 20).sum()),
            "empty_dirs": 8 - p.dir8.nunique()}


def _cv_spearman(X, y, fold):
    pred = np.empty(len(y))
    for f in np.unique(fold):
        tr = fold != f
        beta = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        pred[~tr] = X[~tr] @ beta
    return pred


def geometry(rows, n_boot=1000, seed=C.SEED):
    """rows: station x scenario with mae, nearest_km, n_within_20, empty_dirs, fold. Fold-CV OLS on log MAE."""
    y = np.log(rows.mae.to_numpy())
    one = np.ones(len(rows))
    ln = np.log1p(rows.nearest_km.to_numpy())
    full = _cv_spearman(np.c_[one, ln, rows.n_within_20, rows.empty_dirs], y, rows.fold.to_numpy())
    base = _cv_spearman(np.c_[one, ln], y, rows.fold.to_numpy())
    rng = np.random.default_rng(seed)
    st = rows.station_key.to_numpy()
    u = np.unique(st)
    idx = {s: np.where(st == s)[0] for s in u}
    bs = []
    for _ in range(n_boot):
        i = np.concatenate([idx[s] for s in rng.choice(u, len(u))])
        bs.append(spearmanr(full[i], y[i])[0] - spearmanr(base[i], y[i])[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return pd.DataFrame([{"n": len(rows), "rho_geometry": spearmanr(full, y)[0], "rho_nearest_only": spearmanr(base, y)[0],
                          "diff_ci_lo": lo, "diff_ci_hi": hi}])


def geometry_rows(files, h=0, model=None):
    m = F.master().set_index("station_key")
    out = []
    for f in files:
        p = one_model(pd.read_parquet(f), model)
        p = p[p.h.eq(h)].assign(y=lambda d: truth(d)).dropna(subset=["y", "y_hat"])
        sc = p.scenario.iat[0]
        mae = p.assign(ae=(p.y_hat - p.y).abs()).groupby(["station_key", "time_kst"]).ae.mean().groupby("station_key").mean()
        for k, v in mae.items():
            out.append({"station_key": k, "scenario": sc, "mae": v, "fold": m.target_fold.get(k, -1),
                        **geometry_features(k, D.eval_exclusion(k, sc))})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------ B-2
def near_changed(drop=COVERAGE_DROP, km=NEAR_CHANGED_KM):
    """Targets within `km` of an input station whose 2024 data share fell by more than `drop` vs 2023 - the network
    change the model actually feels (relocated monitors are not inputs at all, so they cannot be used here)."""
    keys, pm = F.panel()
    col = {k: i for i, k in enumerate(keys)}
    m = F.master()
    inp = m[m.country.eq("KR") & m.is_input]
    yr = C.HOURS.year
    cov = lambda y: np.isfinite(pm[yr == y][:, [col[k] for k in inp.station_key]]).mean(0)
    lost = inp[(cov(2023) - cov(2024)) > drop]
    t = m[m.is_target]
    if lost.empty:
        return set()
    d = C.haversine(t.lon.to_numpy()[:, None], t.lat.to_numpy()[:, None], lost.lon.to_numpy()[None], lost.lat.to_numpy()[None])
    return set(t.station_key[(d <= km).any(1)])


def _station_month(p):
    p = (p if "y" in p else p.assign(y=truth(p))).dropna(subset=["y", "y_hat"])
    if "seed" in p:
        p = p.groupby(["station_key", "time_kst", "h", "y"], observed=True).y_hat.mean().reset_index()
    p["ae"] = (p.y_hat - p.y).abs()
    p["month"] = pd.DatetimeIndex(p.time_kst).month
    return p.groupby(["h", "station_key", "month"]).ae.mean().rename("mae").reset_index()


def trend(final, val=None, n_boot=1000, seed=C.SEED, near=None):
    """Per horizon and group: OLS slope of station-equal monthly MAE (per month) with a station bootstrap CI;
    with val, also MAE(final)/MAE(val) per group."""
    near = near_changed() if near is None else near
    sm = _station_month(final)
    sm["group"] = np.where(sm.station_key.isin(near), "near_network_change", "other")
    vm = None
    if val is not None:
        vm = _station_month(val).groupby(["h", "station_key"]).mae.mean()
    rng = np.random.default_rng(seed)
    rows = []
    for (h, g), d in sm.groupby(["h", "group"]):
        w = d.pivot_table(index="station_key", columns="month", values="mae")
        months = w.columns.to_numpy(float)

        def slope(ww):
            c = ww.mean(0).to_numpy()
            ok = np.isfinite(c)
            return np.polyfit(months[ok], c[ok], 1)[0] if ok.sum() > 2 else np.nan

        bs = [slope(w.iloc[rng.integers(0, len(w), len(w))]) for _ in range(n_boot)]
        r = {"h": h, "group": g, "n_stations": len(w), "slope_per_month": slope(w),
             "ci_lo": np.nanpercentile(bs, 2.5), "ci_hi": np.nanpercentile(bs, 97.5)}
        if vm is not None:
            fin = w.mean(1)
            ref = vm.loc[h].reindex(fin.index)
            r["mae_final_over_val"] = fin.mean() / ref.mean()
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ C-2
def _block_errors(p):
    p = (p if "y" in p else p.assign(y=truth(p))).dropna(subset=["y", "y_hat"])
    if "seed" in p:
        p = p.groupby(["station_key", "time_kst", "h", "y"], observed=True).y_hat.mean().reset_index()
    p["ae"], p["blk"] = (p.y_hat - p.y).abs(), _block(p.time_kst)
    return p.groupby(["h", "blk"]).ae.agg(["sum", "count"])


def dropout(c_loso, c_drop, b_loso, b_drop, n_boot=1000, seed=C.SEED):
    """Ratio of degradations, C over B; < 1 means C loses less when inputs go missing. Blocks resampled jointly."""
    parts = [_block_errors(x) for x in (c_loso, c_drop, b_loso, b_drop)]
    rng = np.random.default_rng(seed)
    rows = []
    for h in sorted(set.intersection(*[set(x.index.get_level_values("h")) for x in parts])):
        tabs = [x.loc[h] for x in parts]
        blks = np.array(sorted(set.intersection(*[set(t.index) for t in tabs])))
        S = np.stack([t.reindex(blks)["sum"].to_numpy() for t in tabs])
        N = np.stack([t.reindex(blks)["count"].to_numpy() for t in tabs])

        def ratio(i):
            mae = S[:, i].sum(1) / N[:, i].sum(1)
            return (mae[1] / mae[0]) / (mae[3] / mae[2]), mae[1] / mae[0], mae[3] / mae[2]

        r, rc, rb = ratio(np.arange(len(blks)))
        bs = [ratio(rng.integers(0, len(blks), len(blks)))[0] for _ in range(n_boot)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append({"h": h, "degr_C": rc, "degr_B": rb, "ratio_C_over_B": r, "ci_lo": lo, "ci_hi": hi,
                     "n_blocks": len(blks)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------ CLI
def main(cmd, files, model=None):
    rd = lambda f: one_model(pd.read_parquet(f), model) if cmd in ("geometry", "trend") else pd.read_parquet(f)
    if cmd == "coverage":
        out = coverage(rd(files[0]))
    elif cmd == "decay":
        out = decay(rd(files[0]))
    elif cmd == "jaccard":
        out = jaccard(rd(files[0] if files else C.RESULTS / "optimal_groups.parquet"))
    elif cmd == "geometry":
        rows = geometry_rows(files, model=model)
        out = geometry(rows[rows.fold >= 0])
    elif cmd == "trend":
        out = trend(rd(files[0]), rd(files[1]) if len(files) > 1 else None)
    elif cmd == "dropout":
        assert len(files) == 4, "dropout needs C_loso C_drop B_loso B_drop"
        out = dropout(*[one_model(pd.read_parquet(f)) for f in files])
    d = C.RESULTS / "hypotheses"
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / f"{cmd}__{Path(files[0]).stem if files else 'optimal_groups'}.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["coverage", "decay", "jaccard", "geometry", "trend", "dropout"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--model")
    a = ap.parse_args()
    main(a.cmd, a.files, a.model)
