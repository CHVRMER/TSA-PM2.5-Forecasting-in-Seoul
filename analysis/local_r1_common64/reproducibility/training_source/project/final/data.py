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
    if scheme == "common":
        # experiments.py intersects this single round with twelve explicit targets.
        # Training removes all of them; evaluation still uses scenario='loso'.
        return [t.station_key.tolist()]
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


def internal_validation_manifest(held_out=(), train_subset=None):
    """The same deterministic split, without allocating tabular data for graph models."""
    m = F.master()
    final_targets = set(m.loc[m.is_target, "station_key"])
    candidates = sorted(set(train_subset or F.train_targets(held_out)) - final_targets - set(held_out))
    inner = internal_validation_keys(held_out, candidates)
    excluded = sorted(final_targets | set(held_out) | set(inner))
    train_keys = sorted(set(candidates) - set(inner))
    return {"train_keys": train_keys, "validation_keys": inner, "excluded": excluded,
            "train_years": [2021, 2022], "validation_year": 2023}


def internal_validation_tables(store, held_out=(), train_subset=None, *, columns=None, horizons=None,
                               label_horizon=None):
    """Return tuning-train, unseen-station validation and the unchanged split manifest."""
    manifest = internal_validation_manifest(held_out, train_subset)
    train_keys, inner, excluded = (manifest[k] for k in ("train_keys", "validation_keys", "excluded"))
    tr = train_table(store, excluded, "val", train_keys, columns=columns, horizons=horizons,
                     label_horizon=label_horizon)
    va = station_table(store, inner, ("validation",), lambda key: excluded,
                       columns=columns, horizons=horizons)
    if tr.empty or va.empty:
        raise ValueError("Internal training/validation table is empty")
    return tr, va, manifest


def _project_columns(frame, columns=None, horizons=None):
    """Preserve source order, identifiers and requested labels without changing their values."""
    if columns is None:
        keep = set(frame.columns)
    else:
        requested = list(columns)
        keep = set(requested) | set(ID_COLS)
        keep.update(c for c in frame if re.fullmatch(r"y_h\d+", c))
    if horizons is not None:
        labels = {f"y_h{int(h)}" for h in horizons}
        keep = {c for c in keep if not re.fullmatch(r"y_h\d+", c) or c in labels}
    present = [c for c in frame.columns if c in keep]
    # A station with no valid weather can lack d3_* columns entirely. The old
    # all-station concat supplied NaN through its column union; retain that rule.
    return present + [c for c in (columns or ()) if c in keep and c not in frame]


def station_table(store, keys, splits, exclusions, *, columns=None, horizons=None, scenario=None,
                  label_horizon=None):
    """Filter each station BEFORE concatenation; never materialize unwanted years globally.

    Float data retain their exact dtype and values. Repeated text metadata are stored as
    categoricals with common categories across station slices, so concat cannot expand
    them back to millions of Python string references. Only requested model columns and
    horizons need be materialized by callers; feature-cache files remain untouched.
    """
    parts, levels = [], {}
    for key in keys:
        from final.runtime import ensure_disk_space
        ensure_disk_space(C.WORK)
        frame = store.get(key, exclude=exclusions(key))
        names = _project_columns(frame, columns, horizons)
        present = [c for c in names if c in frame]
        mask = frame.split.isin(splits)
        if label_horizon is not None:
            mask &= np.isfinite(frame[f"y_h{int(label_horizon)}"])
        part = frame.loc[mask, present].reset_index(drop=True)
        for col in names:
            if col not in part:
                part[col] = np.nan
        del frame
        if scenario is not None:
            part["scenario"] = scenario
        for col in part:
            dtype = part[col].dtype
            if (isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(dtype)
                    or pd.api.types.is_string_dtype(dtype)):
                # Codes are an in-memory representation only; their numerical values are
                # never model inputs. Missing values stay missing, not string "nan".
                part[col] = part[col].astype("category")
                values = levels.setdefault(col, {})
                for value in part[col].cat.categories:
                    values.setdefault(value, None)
        parts.append(part)
    if not parts:
        raise ValueError("No station tables to assemble")
    for col, values in levels.items():
        dtype = pd.CategoricalDtype(list(values))
        for part in parts:
            if col in part:
                part[col] = part[col].astype(dtype)
    ensure_disk_space(C.WORK)
    return pd.concat(parts, ignore_index=True)


def train_table(store, held_out, phase, train_subset=None, *, columns=None, horizons=None,
                label_horizon=None):
    splits, _ = PHASE[phase]
    keys = train_subset or F.train_targets(held_out)
    return station_table(store, keys, splits, lambda key: held_out, columns=columns, horizons=horizons,
                         label_horizon=label_horizon)


def training_categories(store, held_out, phase, train_subset=None, *, columns=None, schema_out=None):
    """Find exact outer-training category levels without retaining a combined table.

    The LightGBM tuning/refitting stages can use the same category universe even
    when their large tables are assembled sequentially rather than simultaneously.
    Optional schema_out receives the original first-appearance column union,
    including empty station frames, exactly as the previous concat assembled it.
    """
    splits, _ = PHASE[phase]
    keys = train_subset or F.train_targets(held_out)
    requested = set(CAT_COLS if columns is None else set(columns) & set(CAT_COLS))
    values = {}
    seen = set(schema_out) if schema_out is not None else None
    for key in keys:
        from final.runtime import ensure_disk_space
        ensure_disk_space(C.WORK)
        frame = store.get(key, exclude=held_out)
        if schema_out is not None:
            for col in frame:
                if col not in seen:
                    schema_out.append(col)
                    seen.add(col)
        mask = frame.split.isin(splits)
        for col in requested & set(frame.columns):
            levels = frame.loc[mask, col].dropna().astype(str).unique()
            values.setdefault(col, set()).update(levels)
        del frame
    return {col: sorted(levels) for col, levels in values.items()}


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


def eval_table(store, targets, phase, scenario="loso", *, columns=None, horizons=None):
    _, split = PHASE[phase]
    return station_table(store, targets, (split,), lambda key: eval_exclusion(key, scenario),
                         columns=columns, horizons=horizons, scenario=scenario)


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
    # Category/bool normalization below replaces whole columns; no numeric buffer
    # is mutated in place. Avoid a second deep copy of millions of float64 rows.
    x = df.loc[:, cols].copy(deep=False)
    for c in CAT_COLS:
        if c in x:
            x[c] = x[c].astype("category")
    for c in x.columns:
        if x[c].dtype == bool:
            x[c] = x[c].astype(np.int8)
    return x
