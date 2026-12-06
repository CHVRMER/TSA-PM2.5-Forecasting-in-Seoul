"""Assemble training / evaluation tables from the FeatureStore for one spatial round.

Spatial rounds (`rounds(scheme)`): 'loso' = one round per target; 'fold' = N_TARGET_FOLDS rounds of target groups.
In a round the held-out targets are removed from training rows AND from every neighbour pool (exclude=held-out);
at evaluation only the target itself is removed (scenario 'loso') or its whole 25 km block ('sparse').
Phases: 'val' = train 2021-22, score 2023 (settings chosen here); 'final' = train 2021-23, score 2024 once.
"""
import re

import numpy as np
import pandas as pd

from final import config as C
from final import features as F

PHASE = {"val": (("train",), "validation"), "final": (("train", "validation"), "test")}
ID_COLS = ["station_key", "time_kst", "year", "split"]
CAT_COLS = ["season", "wind_sector", "density_tier", "region_group", "coastal"]

GROUPS = {  # feature groups for ablation (E3); regex on column names
    "nb_hist": r"^(cell\d\d_l(1|3|6)|slot\d+_l(1|3|6)|idw_(all|k)_l(1|3|6)|idw_all_24h)$",
    "wind": r"^(u10|v10|wd|ws|westerly|calm|wind_sector|sel_\w+|d3_(u10|v10|ws)|slot\d+_(cos|sin))$",
    "mixing": r"^(pblh|psfc|mslp|d3_(pblh|psfc|mslp))$",
    "thermo": r"^(t2m|rh2m|prcp\w*|rain\w*|d3_t2m)$",
    "terrain": r"^(elev|slope_deg|relief_\w+|urban_\w+|green_\w+|coast_km|cell\d\d_(dz|barrier))$",
    "density": r"^(n_valid_\d+km|nearest_valid_km|density_tier|n_selected|cell\d\d_n)$",
    "time": r"^(doy\w*|hour_\w+|month|weekend|season)$",
    "china": r"^CN_",
}


def rounds(scheme):
    m = F.master()
    t = m[m.is_target]
    if scheme == "loso":
        return [[k] for k in t.station_key]
    return [t.station_key[t.target_fold.eq(f)].tolist() for f in range(C.N_TARGET_FOLDS)]


def internal_validation_keys(held_out=(), candidates=None):
    """One reproducible station holdout among development sites, independent of outer targets/2024 labels.

    This is NOT a spatial-block outage. Only these individual stations are withheld. Their labels and PM
    donor values are excluded from tuning training; their 2023 labels are used only for validation.
    """
    m = F.master()
    final_targets = set(m.loc[m.is_target, "station_key"])
    available = sorted(set(candidates or F.train_targets(held_out)) - final_targets - set(held_out))
    if len(available) < 3:
        raise ValueError("Need at least 3 development stations, separate from final targets, for internal validation")
    rng = np.random.default_rng(C.SEED)
    n = min(len(available) - 1, max(1, int(np.ceil(len(available) * C.INNER_VALID_SHARE))))
    return sorted(rng.choice(available, n, replace=False).tolist())


def internal_validation_tables(store, held_out=(), train_subset=None):
    """Return tuning-train (2021-22), unseen-station validation (2023), and a provenance manifest.

    All final targets are excluded even if the current outer round is LOSO. Thus the common settings are
    never tuned on another round's final target. Final outer refitting may subsequently use all sites except s.
    """
    m = F.master()
    final_targets = set(m.loc[m.is_target, "station_key"])
    candidates = sorted(set(train_subset or F.train_targets(held_out)) - final_targets - set(held_out))
    inner = internal_validation_keys(held_out, candidates)
    excluded = sorted(final_targets | set(held_out) | set(inner))
    train_keys = sorted(set(candidates) - set(inner))
    tr = train_table(store, excluded, "val", train_keys)
    parts = [store.get(k, exclude=excluded) for k in inner]
    va = pd.concat(parts, ignore_index=True)
    va = va[va.split.eq("validation")].reset_index(drop=True)
    if tr.empty or va.empty:
        raise ValueError("Internal training/validation table is empty")
    manifest = {"train_keys": train_keys, "validation_keys": inner, "excluded": excluded,
                "train_years": [2021, 2022], "validation_year": 2023}
    return tr.reset_index(drop=True), va, manifest


def train_table(store, held_out, phase, train_subset=None):
    splits, _ = PHASE[phase]
    keys = train_subset or F.train_targets(held_out)
    parts = [store.get(k, exclude=held_out) for k in keys]
    df = pd.concat(parts, ignore_index=True)
    return df[df.split.isin(splits)]


def eval_exclusion(k, scenario):
    """Stations hidden at evaluation for target k.
    loso      only k (a broken sensor; neighbours keep working)
    sparse    k's whole 25 km block
    buffer<r> every input station within r km of k (error-distance curve)
    matched   a radius drawn so that k's nearest remaining station follows the distance distribution of the
              prediction grid (grid.parquet) - an NNDM-style stand-in for a truly unmonitored location
    drop<p>[_<rep>]  k plus p % of all Korean input stations, one random set per (p, rep) shared by every target -
              live data that did not arrive (hypothesis C-2: robustness to missing inputs at inference)
    """
    if scenario == "loso":
        return (k,)
    if m := re.match(r"^drop(\d+)(?:_(\d+))?$", scenario):
        # ponytail: the same stations are missing all year; per-hour outages would need a time-varying mask in the store
        mm = F.master()
        inp = mm.station_key[mm.country.eq("KR") & mm.is_input].sort_values().to_numpy()
        rng = np.random.default_rng(C.SEED + 1000 * int(m[1]) + int(m[2] or 0))
        return tuple(set(rng.choice(inp, round(len(inp) * int(m[1]) / 100), replace=False)) | {k})
    if scenario == "sparse":
        return tuple(F.block_mates(k))
    m = F.master().set_index("station_key")
    inp = m[m.country.eq("KR") & m.is_input]
    d = pd.Series(C.haversine(*m.loc[k, ["lon", "lat"]].to_numpy(float), inp.lon.to_numpy(), inp.lat.to_numpy()), inp.index)
    if scenario.startswith("buffer"):
        r = float(scenario[6:])
    elif scenario == "matched":
        g = pd.read_parquet(C.work("grid.parquet")).nearest_km.to_numpy()
        u = np.random.default_rng(C.SEED + int.from_bytes(k.encode(), "little") % 10 ** 6).random()
        r = float(np.quantile(g, u))
    else:
        raise ValueError(scenario)
    return tuple(set(d.index[d <= r]) | {k})


def eval_table(store, targets, phase, scenario="loso"):
    _, split = PHASE[phase]
    parts = []
    for k in targets:
        f = store.get(k, exclude=eval_exclusion(k, scenario))
        parts.append(f[f.split.eq(split)].assign(scenario=scenario))
    return pd.concat(parts, ignore_index=True)


def model_columns(df, drop_groups=(), representation="slots"):
    """Numeric + categorical model inputs; representation 'slots' (K selected) or 'cells' (all 32 cells)."""
    skip = re.compile(r"^(y_h\d+|slot\d+_cell|scenario)$")
    diagnostic = re.compile(r"^(group_(std|valid)_mean|nearest_valid_km|n_valid_\d+km|n_selected|selection_\w+)$")
    cols = [c for c in df.columns if c not in ID_COLS and not skip.match(c) and not diagnostic.match(c)]
    if representation == "slots":
        cols = [c for c in cols if not re.match(r"^(cell\d\d_|idw_all_|nb_(std|min|max))", c)]
    else:
        # All selection policies use the same 32-cell encoding. Aggregate concentration shortcuts would
        # bypass cell masking during selection; retain them only for diagnostics and the IDW baseline.
        cols = [c for c in cols if not re.match(r"^(slot\d+_|idw_(all|k)_|nb_(std|min|max))", c)]
    for g in drop_groups:
        cols = [c for c in cols if not re.match(GROUPS[g], c)]
    return cols


def to_lgb(df, cols):
    x = df[cols].copy()
    for c in CAT_COLS:
        if c in x:
            x[c] = x[c].astype("category")
    for c in x.columns:
        if x[c].dtype == bool:
            x[c] = x[c].astype(np.int8)
    return x
