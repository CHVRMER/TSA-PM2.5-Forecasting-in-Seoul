"""Which neighbour STATIONS matter for each held-out target (LOSO), and does removing them actually hurt?

For every spatial round a LightGBM (slots representation) is trained without the held-out targets. On each target's
evaluation rows TreeSHAP (LightGBM pred_contrib, label-free) is summed over every column of a slot
(slot{s}_l*, _km, _cos, _sin); the selection matrix tells which station sat in that slot at that origin, so the
slot contributions become per-station contributions. Aggregated per target x neighbour x season x wind_sector:
  mean_abs_shap  how much the model leaned on that station (mean |contribution| over rows where it was selected)
  mean_shap      direction (raises / lowers the estimate)
  share_selected how often the station was among the K selected
Removal check (the question SHAP cannot answer): for the top-N stations of a target, rebuild the target's features
with that station also excluded, re-predict with the same model and report the MAE change on the target's rows.

Upwind / downwind (hypothesis H2-1): each row also gets wind_rel - upwind when the neighbour lies within 45 deg of
the direction the wind blows FROM (wind_sector centre), downwind within 45 deg of the opposite, side otherwise, calm.
upwind_test() compares upwind vs downwind contribution per target and distance band (Wilcoxon over targets,
Holm-adjusted across bands and seasons).

Outputs (RESULTS): importance_by_station.parquet (+ upwind_test.csv), removal_check.parquet
Usage: python -m final.importance --setting nearest_k8_slots --scheme loso [--top 5] [--quick]
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

from final import config as C
from final import data as D
from final import features as F
from final.experiments import parse, store_for
from final.model_b import PARAMS
from final.runtime import DiskSpaceCallback, atomic_csv, atomic_parquet


SECTOR_FROM = {"N": 0.0, "E": 90.0, "S": 180.0, "W": 270.0}              # s03_met.derive sector centres


def wind_rel(bearing_deg, wind_sector):
    """Neighbour bearing (from the target) vs wind sector -> 'upwind' | 'side' | 'downwind' | 'calm'."""
    frm = pd.Series(wind_sector).map(SECTOR_FROM).to_numpy(float)
    diff = np.abs((np.asarray(bearing_deg, float) - frm + 180) % 360 - 180)
    out = np.where(diff <= 45, "upwind", np.where(diff >= 135, "downwind", "side")).astype(object)
    out[~np.isfinite(frm)] = "calm"
    return out


def upwind_test(imp):
    """Per distance band (and season): upwind minus downwind mean |SHAP| per target, Wilcoxon over targets."""
    d = imp[imp.wind_rel.isin(["upwind", "downwind"])].assign(
        dist_band=lambda x: np.digitize(x.dist_km, C.DIST_BANDS[1:-1]))
    rows = []
    for keys, g in d.groupby(["dist_band", *(["season"] if "season" in d else [])]):
        w = g.pivot_table(index="target", columns="wind_rel", values="mean_abs_shap", aggfunc="mean").dropna()
        if len(w) < 10 or not {"upwind", "downwind"} <= set(w):
            continue
        diff = w.upwind - w.downwind
        keys = keys if isinstance(keys, tuple) else (keys,)
        rows.append({"dist_band": f"{C.DIST_BANDS[keys[0]]:g}-{C.DIST_BANDS[keys[0] + 1]:g} km", **dict(zip(["season"], keys[1:])),
                     "n_targets": len(w), "median_diff": diff.median(), "share_up_gt_down": (diff > 0).mean(),
                     "p_wilcoxon": wilcoxon(diff).pvalue if diff.ne(0).any() else 1.0})
    r = pd.DataFrame(rows)
    if len(r):
        r["p_holm"] = multipletests(r.p_wilcoxon, method="holm")[1]
    return r


def slot_contributions(b, ev, cols, k):
    """[rows x k] contribution of each slot (sum over its columns) and the row-wise total of the other features."""
    check = DiskSpaceCallback()
    check(None)
    contrib = b.predict(D.to_lgb(ev, cols), pred_contrib=True)[:, :-1]
    check(None)
    ci = {c: i for i, c in enumerate(cols)}
    return np.column_stack([contrib[:, [ci[c] for c in cols if c.startswith(f"slot{s}_")]].sum(1) for s in range(k)])


def run(setting="nearest_k8_slots", scheme="loso", phase="val", h=0, top=5, quick=False, seed=11):
    check = DiskSpaceCallback()
    check(None)
    cfg = parse(setting)
    assert cfg["rep"] == "slots", "station importance needs a slot setting (nearest/wind/optimized)"
    store = store_for(cfg, horizon=h)
    keys, _ = F.panel()
    pairs = F.pairs()
    o = C.origins()
    imp, rem = [], []
    for held in D.rounds(scheme)[: 1 if quick else None]:
        check(None)
        trs = F.train_targets(held)[:15] if quick else None
        tr = D.train_table(store, held, phase, trs)
        cols = D.model_columns(tr, cfg["drop"], cfg["rep"])
        t = tr[np.isfinite(tr[f"y_h{h}"])]
        b = lgb.train(dict(PARAMS, seed=seed), lgb.Dataset(D.to_lgb(t, cols), t[f"y_h{h}"]), 200 if quick else 800,
                      callbacks=[check])
        for k in held[:1] if quick else held:
            check(None)
            ex = D.eval_exclusion(k, "loso")
            ev = D.eval_table(store, [k], phase, "loso")
            S = store.selection(k, ex)[o.get_indexer(pd.DatetimeIndex(ev.time_kst))]      # [rows x K] panel cols
            sc = slot_contributions(b, ev, cols, cfg["k"])
            long = pd.DataFrame({"row": np.repeat(np.arange(len(ev)), cfg["k"]), "col": S.ravel(), "shap": sc.ravel()})
            long = long[long.col >= 0]
            long["neighbor"] = np.asarray(keys)[long.col]
            for c in ("season", "wind_sector"):
                if c in ev:
                    long[c] = ev[c].to_numpy()[long.row]
            by = ["neighbor"] + [c for c in ("season", "wind_sector") if c in long]
            g = long.groupby(by).agg(mean_abs_shap=("shap", lambda s: s.abs().mean()), mean_shap=("shap", "mean"),
                                     n_rows=("shap", "size")).reset_index()
            g["share_selected"] = g.n_rows / len(ev)
            g["target"] = k
            pk = pairs[pairs.target.eq(k)].set_index("neighbor")[["dist_km", "bearing_deg", "cell"]]
            g = g.join(pk, on="neighbor")
            if "wind_sector" in g:
                g["wind_rel"] = wind_rel(g.bearing_deg, g.wind_sector)
            imp.append(g)

            # removal check for the stations the model leaned on most overall
            y = ev[f"y_h{h}"].to_numpy()
            ok = np.isfinite(y)
            base = np.abs(b.predict(D.to_lgb(ev, cols)) - y)[ok].mean()
            overall = long.groupby("neighbor").shap.apply(lambda s: s.abs().mean()).sort_values(ascending=False)
            for n in overall.index[:top]:
                check(None)
                f = store.get(k, exclude=tuple(ex) + (n,))
                f = f[f.split.eq(D.PHASE[phase][1])]
                mae = np.abs(b.predict(D.to_lgb(f, cols)) - f[f"y_h{h}"].to_numpy())[np.isfinite(f[f"y_h{h}"])].mean()
                rem.append({"target": k, "neighbor": n, "mean_abs_shap": overall[n], "mae_base": base, "mae_without": mae,
                            "delta_mae": mae - base, "dist_km": pk.dist_km.get(n), "bearing_deg": pk.bearing_deg.get(n)})
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    imp, rem = pd.concat(imp, ignore_index=True), pd.DataFrame(rem)
    atomic_parquet(C.RESULTS / f"importance_by_station__{setting}__{scheme}.parquet", imp)
    if "wind_rel" in imp:
        atomic_csv(C.RESULTS / f"upwind_test__{setting}__{scheme}.csv", upwind_test(imp), index=False)
    atomic_parquet(C.RESULTS / f"removal_check__{setting}__{scheme}.parquet", rem)
    return imp, rem


if __name__ == "__main__":
    from final.runtime import LowDiskSpace
    try:
        ap = argparse.ArgumentParser()
        ap.add_argument("--setting", default="nearest_k8_slots")
        ap.add_argument("--scheme", default="loso")
        ap.add_argument("--phase", default="val")
        ap.add_argument("--h", type=int, default=0)
        ap.add_argument("--top", type=int, default=5)
        ap.add_argument("--quick", action="store_true")
        a = ap.parse_args()
        imp, rem = run(a.setting, a.scheme, a.phase, a.h, a.top, a.quick)
        print(rem.round(3).to_string(index=False))
    except LowDiskSpace as error:
        print(f"STOPPED: {error}")
        raise SystemExit(3)
