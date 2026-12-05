"""Step 8: condition-wise station optimisation with ONE general model (season enters as features, not as models).

1. Train LightGBM (h=0) on training stations' 2021-22 rows with the 'cells' representation (32 direction x distance
   cells + China block + met + season + terrain); during training each group is hidden with probability DROPOUT, so
   hiding a group later approximates retraining without it.
2. Mean |TreeSHAP| per group and condition (season x wind_sector x site_type) on training stations' 2023 rows:
   what the model leans on (explanation; also the starting order).
3. Greedy backward elimination per condition on the same 2023 rows: remove the group whose hiding costs least,
   keep the smallest group set whose MAE stays within KEEP_TOL of the best one. Conditions with fewer than
   MIN_COND_ROWS rows use the season x wind_sector rule.
4. Stability: repeat 3 on N_BOOT 7-day block bootstrap resamples -> keep frequency per group.
Never reads 2024 and never uses held-out targets' labels (rule level only).

Outputs (RESULTS): optimal_groups.parquet, shap_groups.parquet
Usage: python -m final.s08_optimize [--targets N] (N = training stations used, for a quick run)
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd

from final import config as C
from final import data as D
from final import features as F
from final.model_b import PARAMS

N_BOOT = 10
GROUP_NAMES = [f"cell{j:02d}" for j in range(C.N_CELLS)] + ["china"]


def group_cols(cols):
    g = {f"cell{j:02d}": [c for c in cols if c.startswith(f"cell{j:02d}_")] for j in range(C.N_CELLS)}
    g["china"] = [c for c in cols if c.startswith("CN_")]
    return g


def condition_keys(df):
    k = ["season"] + [c for c in ("wind_sector",) if c in df] + ["density_tier"] + (["coastal"] if df.coastal.notna().any() else [])
    return k


def masked(x, groups, hide, rows=None):
    x = x.copy()
    for g in hide:
        cols = groups[g]
        if rows is None:
            x[cols] = np.nan
        else:
            x.loc[rows, cols] = np.nan
    return x


def train_dropout(tr, cols, groups, seed):
    rng = np.random.default_rng(seed)
    t = tr[np.isfinite(tr.y_h0)].reset_index(drop=True)
    x = D.to_lgb(t, cols)
    for g, gc in groups.items():
        hide = rng.random(len(x)) < C.DROPOUT
        x.loc[hide, gc] = np.nan
    return lgb.train(dict(PARAMS, seed=seed), lgb.Dataset(x, t.y_h0), 800)


def backward(b, x, y, groups, rows):
    """Greedy elimination on `rows`; returns (kept groups, mae path)."""
    xr, yr = x.loc[rows], y[rows]
    kept, hidden = list(groups), []
    mae = [np.abs(b.predict(xr) - yr).mean()]
    while len(kept) > 1:
        cost = {g: np.abs(b.predict(masked(xr, groups, hidden + [g])) - yr).mean() for g in kept}
        g = min(cost, key=cost.get)
        hidden.append(g)
        kept.remove(g)
        mae.append(cost[g])
    best = min(mae)
    n_hide = max(i for i, v in enumerate(mae) if v <= best * (1 + C.KEEP_TOL))
    return [g for g in groups if g not in hidden[:n_hide]], mae


def run(n_targets=None, seed=C.SEED):
    store = F.FeatureStore("full")
    held = F.master().station_key[F.master().is_target].tolist()
    trk = F.train_targets(held)[:n_targets] if n_targets else None
    tr = D.train_table(store, held, "val", train_subset=trk)
    va = pd.concat([store.get(k, exclude=held) for k in (trk or F.train_targets(held))])
    va = va[va.split.eq("validation") & np.isfinite(va.y_h0)].reset_index(drop=True)
    cols = D.model_columns(tr, representation="cells")
    groups = group_cols(cols)
    b = train_dropout(tr, cols, groups, seed)
    x, y = D.to_lgb(va, cols), va.y_h0.to_numpy()

    contrib = b.predict(x, pred_contrib=True)[:, :-1]
    ci = {c: i for i, c in enumerate(cols)}
    keys = condition_keys(va)
    shap = pd.DataFrame({g: np.abs(contrib[:, [ci[c] for c in gc]].sum(1)) for g, gc in groups.items()})
    shap = pd.concat([va[keys], shap], axis=1).groupby(keys).mean().reset_index()

    rows_out = []
    rng = np.random.default_rng(seed)
    week = (pd.DatetimeIndex(va.time_kst).dayofyear // 7).to_numpy()
    for cond, idx in va.groupby(keys).groups.items():
        idx = np.asarray(idx)
        level = "full"
        if len(idx) < C.MIN_COND_ROWS:                                  # fall back to season x wind_sector
            coarse = keys[:2] if "wind_sector" in keys else keys[:1]
            sel = np.ones(len(va), bool)
            for k_, v_ in zip(coarse, cond if isinstance(cond, tuple) else (cond,)):
                sel &= va[k_].to_numpy() == v_
            idx, level = np.where(sel)[0], "fallback"
        kept, path = backward(b, x, y, groups, idx)
        freq = pd.Series(0.0, index=list(groups))
        for _ in range(N_BOOT):
            wk = rng.choice(np.unique(week[idx]), len(np.unique(week[idx])), replace=True)
            bi = np.concatenate([idx[week[idx] == w_] for w_ in wk])
            freq[backward(b, x, y, groups, bi)[0]] += 1 / N_BOOT
        rows_out += [dict(zip(keys, cond if isinstance(cond, tuple) else (cond,)), group=g, kept=g in kept,
                          keep_freq=freq[g], level=level, n_rows=len(idx), mae_all=path[0], mae_kept=min(path))
                     for g in groups]
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    opt = pd.DataFrame(rows_out)
    opt.to_parquet(C.RESULTS / "optimal_groups.parquet", index=False)
    shap.to_parquet(C.RESULTS / "shap_groups.parquet", index=False)
    return opt, shap


def allowed_fn_from(opt):
    """FeatureStore hook for method 'optimized': candidates whose cell is kept for the row's condition."""
    keys = [c for c in opt.columns if c in ("season", "wind_sector", "density_tier", "coastal")]
    kept = opt[opt.kept & opt.group.str.startswith("cell")]
    table = {}
    for cond, g in kept.groupby(keys):
        table[cond if isinstance(cond, tuple) else (cond,)] = {int(s[4:]) for s in g.group}

    def fn(df, cell):
        out = np.zeros((len(df), len(cell)), bool)
        conds = list(zip(*[df[k].to_numpy() for k in keys]))
        for i, c in enumerate(conds):
            allowed = table.get(tuple(c))
            out[i] = np.isin(cell, list(allowed)) if allowed else True           # unseen condition -> no restriction
        return out
    return fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int)
    a = ap.parse_args()
    opt, shap = run(a.targets)
    print(opt.groupby(["group"]).kept.mean().sort_values().round(2).to_string())
