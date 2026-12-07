"""Horizon-specific domestic cell selection on INTERNAL unseen stations in 2023.

One general predictor per horizon, not one predictor per season or target. TreeSHAP explains
prediction contributions; station-equal validation MAE chooses candidate groups. Masking is only
a screening approximation. The selected rule must be refit with real selected-donor features by
experiments.py / network.py before making any accuracy or efficiency claim.
China blocks are fixed common inputs in this stage; foreign on/off is a separate experiment.
No 2024 labels or final evaluation target labels are used to choose a rule.
"""
import argparse
import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from final import config as C
from final import data as D
from final import features as F
from final.evaluate import calendar_blocks, station_equal_mean as station_equal_mae
from final.model_b import PARAMS
from final.runtime import RunCache, DiskSpaceCallback, ensure_disk_space, atomic_parquet, atomic_json

DEFAULT_MODEL_SEED = 11
# Optional date-block selection-stability repetitions. Zero keeps the ordinary
# backward selection and SHAP calculation, without estimating keep frequencies.
N_BOOT = 0
TERRAIN_COLUMNS = ("elev", "relief_1km", "relief_5km", "slope_deg", "urban_1km",
                   "green_1km", "urban_3km", "green_3km", "coast_km")
GROUP_NAMES = [f"cell{j:02d}" for j in range(C.N_CELLS)]


def group_cols(cols):
    return {g: [c for c in cols if c.startswith(g + "_")] for g in GROUP_NAMES
            if any(c.startswith(g + "_") for c in cols)}


def condition_keys(df):
    return [c for c in ("season", "wind_sector", "density_tier", "coastal")
            if c in df and df[c].notna().any()]


def masked(x, groups, hide, rows=None):
    z = x.copy()
    for g in hide:
        if rows is None:
            z[groups[g]] = np.nan
        else:
            z.loc[rows, groups[g]] = np.nan
    return z


def train_dropout(tr, cols, groups, seed, horizon=0, num_rounds=800):
    rng = np.random.default_rng(seed)
    y = f"y_h{horizon}"
    t = tr[np.isfinite(tr[y])].reset_index(drop=True)
    if t.empty:
        raise ValueError(f"No training labels for h={horizon}")
    x = D.to_lgb(t, cols)
    for g, gc in groups.items():
        x.loc[rng.random(len(x)) < C.DROPOUT, gc] = np.nan
    return lgb.train(dict(PARAMS, seed=seed), lgb.Dataset(x, t[y]), num_rounds,
                     callbacks=[DiskSpaceCallback()])


def backward(b, x, y, groups, rows, stations=None):
    """Screening only: return kept groups and the entire path; equal weight per station."""
    rows = np.asarray(rows, dtype=int)
    xr, yr = x.iloc[rows], np.asarray(y)[rows]
    st = np.asarray(stations)[rows] if stations is not None else np.repeat("all", len(rows))

    def error(hide):
        ensure_disk_space(C.WORK)
        ensure_disk_space(C.RESULTS)
        yh = np.maximum(b.predict(masked(xr, groups, hide)), 0)
        return station_equal_mae(np.abs(yh - yr), st)

    kept, hidden = list(groups), []
    path = [error([])]
    while len(kept) > 1:
        cost = {g: error(hidden + [g]) for g in kept}
        g = min(cost, key=cost.get)
        hidden.append(g)
        kept.remove(g)
        path.append(cost[g])
    best = min(path)
    n_hide = max(i for i, value in enumerate(path) if value <= best * (1 + C.KEEP_TOL))
    return [g for g in groups if g not in hidden[:n_hide]], path, n_hide


def _levels(keys):
    levels = [("global", [])]
    if "season" in keys:
        levels.append(("season", ["season"]))
    if "wind_sector" in keys:
        levels.append(("season_wind", [c for c in ("season", "wind_sector") if c in keys]))
    if keys and keys not in [k for _, k in levels]:
        levels.append(("primary", keys))
    return levels


def run(n_targets=None, seed=DEFAULT_MODEL_SEED, horizons=None, n_boot=N_BOOT, num_rounds=800):
    store = F.FeatureStore("full")
    held = F.master().station_key[F.master().is_target].tolist()
    candidates = F.train_targets(held)
    if n_targets is not None:
        candidates = candidates[:n_targets]
    tr, va, manifest = D.internal_validation_tables(store, held, candidates)
    cols = D.model_columns(tr, representation="cells")
    groups = group_cols(cols)
    if not groups:
        raise ValueError("No domestic cell features")
    keys = condition_keys(va)
    # Stable string keys, including unknown coastal/wind conditions. No NaN tuple dictionary keys.
    for key in keys:
        va[key] = va[key].astype("string").fillna("unknown")
        tr[key] = tr[key].astype("string").fillna("unknown")
    rows_out, shap_out = [], []
    checkpoint = RunCache({"task": "s08", "method": "full", "n_targets": n_targets, "seed": seed,
                           "horizons": tuple(C.HORIZONS if horizons is None else horizons),
                           "n_boot": n_boot, "rounds": num_rounds})
    for h in C.HORIZONS if horizons is None else horizons:
        saved = checkpoint.load({"h": int(h)})
        if saved is not None:
            frame, info = saved
            restored_rule = frame.loc[frame._kind.eq("rule"), info["rule_columns"]].astype(info["rule_dtypes"])
            restored_shap = frame.loc[frame._kind.eq("shap"), info["shap_columns"]].astype(info["shap_dtypes"])
            rows_out.extend(restored_rule.to_dict("records"))
            shap_out.append(restored_shap.reset_index(drop=True))
            print(f"h={h}: reused completed screening checkpoint")
            continue
        before_rules = len(rows_out)
        rng = np.random.default_rng(seed + int(h))
        vv = va[np.isfinite(va[f"y_h{h}"])].reset_index(drop=True)
        if vv.empty:
            raise ValueError(f"No internal validation labels for h={h}")
        b = train_dropout(tr, cols, groups, seed, h, num_rounds)
        x, y = D.to_lgb(vv, cols), vv[f"y_h{h}"].to_numpy()
        contrib = b.predict(x, pred_contrib=True)[:, :-1]
        ci = {c: i for i, c in enumerate(cols)}
        sh = pd.DataFrame({g: np.abs(contrib[:, [ci[c] for c in gc]].sum(1)) for g, gc in groups.items()})
        sh = pd.concat([vv[["station_key", *keys]], sh], axis=1)
        # First average within station / condition, then across stations.
        by_station = sh.groupby(keys + ["station_key"], observed=True, dropna=False)[list(groups)].mean()
        sh = by_station.groupby(level=keys, observed=True, dropna=False).mean().reset_index()
        shap_out.append(sh.assign(h=h))
        week = calendar_blocks(vv.time_kst)
        for level, level_keys in _levels(keys):
            items = [((), np.arange(len(vv)))] if not level_keys else vv.groupby(level_keys, observed=True, dropna=False).indices.items()
            for cond, idx in items:
                ensure_disk_space(C.WORK)
                ensure_disk_space(C.RESULTS)
                idx = np.asarray(idx, dtype=int)
                if level != "global" and (len(idx) < C.MIN_COND_ROWS or vv.iloc[idx].station_key.nunique() < 2):
                    continue             # explicit hierarchy: unseen / sparse cases use a coarser saved rule
                kept, path, n_hide = backward(b, x, y, groups, idx, vv.station_key)
                freq = pd.Series(0.0, index=list(groups))
                blocks = np.unique(week[idx])
                for _ in range(n_boot):
                    ensure_disk_space(C.RESULTS)
                    sampled = rng.choice(blocks, len(blocks), replace=True)
                    bi = np.concatenate([idx[week[idx] == block] for block in sampled])
                    chosen, _, _ = backward(b, x, y, groups, bi, vv.station_key)
                    freq.loc[chosen] += 1 / n_boot
                vals = cond if isinstance(cond, tuple) else (cond,)
                condition = dict(zip(level_keys, vals))
                rows_out.extend({**{key: condition.get(key, "*") for key in keys}, "h": h,
                                 "rule_level": level, "group": g, "kept": g in kept,
                                 "keep_freq": freq[g] if n_boot else np.nan, "n_rows": len(idx),
                                 "n_stations": vv.iloc[idx].station_key.nunique(), "n_blocks": len(blocks),
                                 "mae_all": path[0], "mae_kept": path[n_hide], "mae_best": min(path),
                                 "screening_only": True} for g in groups)
        print(f"h={h}: internal validation {len(vv):,} rows; screened condition rules (actual refit still required)")
        rule_frame = pd.DataFrame(rows_out[before_rules:])
        shap_frame = shap_out[-1]
        checkpoint.save({"h": int(h)}, pd.concat([rule_frame.assign(_kind="rule"),
                        shap_frame.assign(_kind="shap")], ignore_index=True),
                        {"rule_columns": rule_frame.columns.tolist(), "shap_columns": shap_frame.columns.tolist(),
                         "rule_dtypes": {c: str(t) for c, t in rule_frame.dtypes.items()},
                         "shap_dtypes": {c: str(t) for c, t in shap_frame.dtypes.items()}})
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    opt, shap = pd.DataFrame(rows_out), pd.concat(shap_out, ignore_index=True)
    # Resume protection uses a content fingerprint. Never load an old h=0-only rule for another horizon.
    atomic_parquet(C.RESULTS / "optimal_groups.parquet", opt)
    atomic_parquet(C.RESULTS / "shap_groups.parquet", shap)
    atomic_json(C.RESULTS / "optimization_manifest.json", {**manifest, "pipeline_version": C.PIPELINE_VERSION,
        "seed": seed, "horizons": sorted(opt.h.unique().tolist()), "n_boot": n_boot, "rounds": num_rounds,
        "objective": "station_equal_mae", "domestic_cells_only": True, "requires_actual_refit": True,
        "note": "fixed-model masking is not evidence of accuracy after removing stations"})
    return opt, shap


def allowed_fn_from(opt, horizon=None):
    """Make a feature-selection hook for one horizon with explicit coarse-condition fallbacks."""
    if "h" not in opt or "rule_level" not in opt or "screening_only" not in opt:
        raise ValueError("Legacy optimisation rules are incompatible; rerun s08_optimize with internal spatial validation")
    if horizon is None:
        if opt.h.nunique() != 1:
            raise ValueError("Select a horizon when loading multi-horizon optimisation rules")
        horizon = int(opt.h.iloc[0])
    opt = opt[opt.h.eq(horizon)].copy()
    if opt.empty:
        raise ValueError(f"No optimisation rules for h={horizon}")
    keys = [c for c in ("season", "wind_sector", "density_tier", "coastal") if c in opt]
    rules = []
    for (level, *cond), g in opt.groupby(["rule_level", *keys], observed=True, dropna=False):
        condition = {k: str(v) for k, v in zip(keys, cond) if str(v) != "*"}
        allowed = {int(s[4:]) for s in g.loc[g.kept, "group"] if s.startswith("cell")}
        rules.append((len(condition), condition, allowed))
    rules.sort(key=lambda r: r[0])         # global first, most-specific matching condition last
    if not any(not cond for _, cond, _ in rules):
        raise ValueError("Optimisation rules require a global fallback")

    def fn(df, cell):
        out = np.zeros((len(df), len(cell)), bool)
        for _, condition, allowed in rules:
            match = np.ones(len(df), bool)
            for key, value in condition.items():
                if key not in df:
                    match[:] = False
                    break
                match &= df[key].astype("string").fillna("unknown").eq(value).to_numpy(bool)
            out[match] = np.isin(cell, sorted(allowed))
        return out

    fn.fingerprint = hashlib.sha256(opt.sort_values(["rule_level", *keys, "group"]).to_json(orient="records").encode()).hexdigest()
    fn.horizon = horizon
    return fn


def require_terrain_inputs():
    """Read-only preflight for the shared terrain-inclusive run.

    Source-only/ablation callers may still use run() directly. This check refuses
    an old no-terrain work directory instead of altering it in place.
    """
    terrain_path = C.WORK / "terrain_station.parquet"
    master_path = C.WORK / "stations_master.parquet"
    if not terrain_path.is_file() or not master_path.is_file():
        raise ValueError("Terrain-inclusive s08 requires terrain_station.parquet and stations_master.parquet "
                         "in TSA_WORK. Prepare the GitHub bundled terrain in a NEW work/results directory; "
                         "do not overwrite the old no-terrain experiment.")
    terrain = pd.read_parquet(terrain_path)
    master = pd.read_parquet(master_path)
    required_terrain = {"station_key", *TERRAIN_COLUMNS}
    required_master = {"station_key", "country", "is_input", "is_target", "coastal"}
    if not required_terrain <= set(terrain):
        raise ValueError("Incomplete terrain columns: " + ", ".join(sorted(required_terrain - set(terrain))))
    if not required_master <= set(master):
        raise ValueError("Incomplete station master columns: " + ", ".join(sorted(required_master - set(master))))
    if terrain.station_key.isna().any() or terrain.station_key.duplicated().any():
        raise ValueError("Terrain station_key must be nonmissing and unique")
    if master.station_key.isna().any() or master.station_key.duplicated().any():
        raise ValueError("Station master station_key must be nonmissing and unique")
    needed = master.loc[master.country.eq("KR") &
                        (master.is_input.fillna(False) | master.is_target.fillna(False))].copy()
    if needed.empty:
        raise ValueError("No domestic input/evaluation stations in the terrain-inclusive master")
    keys = needed.station_key.astype(str)
    terrain = terrain.set_index(terrain.station_key.astype(str))
    missing = sorted(set(keys) - set(terrain.index))
    if missing:
        raise ValueError("Missing terrain rows for domestic input/evaluation stations: " + ", ".join(missing[:5]))
    values = terrain.loc[keys, list(TERRAIN_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Domestic input/evaluation terrain values must all be finite; regenerate terrain "
                         "from the GitHub bundle in the NEW work directory")
    if needed.coastal.isna().any():
        raise ValueError("Domestic input/evaluation coastal flags are missing; run s04_terrain in the NEW "
                         "work directory before terrain-inclusive s08")


def main(argv=None):
    from final.runtime import LowDiskSpace
    try:
        ap = argparse.ArgumentParser()
        ap.add_argument("--targets", type=int, help="development station cap for a smoke run")
        ap.add_argument("--seed", type=int, default=DEFAULT_MODEL_SEED,
                        help="model/dropout seed (separate from the frozen station-split seed)")
        ap.add_argument("--horizons", nargs="+", type=int, choices=list(C.HORIZONS))
        ap.add_argument("--n-boot", type=int, default=N_BOOT,
                        help="optional date-block selection-stability repetitions; 0 keeps selection/SHAP")
        ap.add_argument("--rounds", type=int, default=800)
        ap.add_argument("--require-terrain", action="store_true",
                        help="refuse old/incomplete no-terrain prepared inputs before training")
        a = ap.parse_args(argv)
        if a.n_boot < 0 or a.rounds < 1 or (a.targets is not None and a.targets < 1):
            ap.error("--n-boot must be nonnegative; --rounds and --targets must be positive")
        if a.require_terrain:
            require_terrain_inputs()
        opt, _ = run(a.targets, seed=a.seed, horizons=a.horizons, n_boot=a.n_boot, num_rounds=a.rounds)
        print(opt.groupby(["h", "rule_level"]).kept.mean().round(2).to_string())
    except LowDiskSpace as error:
        print(f"STOPPED: {error}")
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
