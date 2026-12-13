"""Paired, fixed-site evaluation for the targets64 feature-group ablations.

This module reads prediction tables only. It never loads models or starts training.
The primary contrast is minus-group MAE minus reference MAE (positive is worse).
"""
from functools import lru_cache
import hashlib

import numpy as np
import pandas as pd


KEYS = ["station_key", "time_kst", "h", "phase", "seed"]
YEARS = {"val": 2023, "final": 2024}
SEASONS = (("annual", "all"), ("season2", "cold"), ("season2", "warm"),
           ("season4", "spring"), ("season4", "summer"),
           ("season4", "autumn"), ("season4", "winter"))


def calendar_blocks(times):
    """KST calendar blocks; independent of pandas ns/us timestamp storage."""
    dates = pd.DatetimeIndex(times)
    if dates.tz is None or dates.hasnans:
        raise ValueError("Dates must be non-missing and timezone-aware")
    days = dates.tz_convert("Asia/Seoul").normalize().tz_localize(None)
    return days.to_numpy(dtype="datetime64[D]").astype(np.int64) // 7


def _times(values):
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        dates = pd.DatetimeIndex(values)
    else:
        try:
            dates = pd.DatetimeIndex(values)
        except (ValueError, TypeError):
            parsed = [pd.Timestamp(x) for x in values]
            if any(pd.isna(x) or x.tzinfo is None for x in parsed):
                raise ValueError("time_kst must be timezone-aware, never naive") from None
            dates = pd.DatetimeIndex(pd.to_datetime(parsed, utc=True))
    if dates.tz is None or dates.hasnans:
        raise ValueError("time_kst must be non-missing and timezone-aware")
    return dates.tz_convert("Asia/Seoul")


def _normalise(frame, ablation):
    required = set(KEYS + ["y_hat"] + (["group", "y"] if ablation else []))
    missing = required-set(frame.columns)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    out = frame.copy(deep=False).reset_index(drop=True)
    out["station_key"] = out.station_key.astype(str)
    if out.station_key.isin(["nan", "None", ""]).any():
        raise ValueError("Missing station_key")
    out["phase"] = out.phase.replace({"test": "final"})
    if not set(out.phase) <= set(YEARS):
        raise ValueError("phase must be val or final")
    for name in ("h", "seed"):
        values = pd.to_numeric(out[name], errors="raise").to_numpy(float)
        if not np.isfinite(values).all() or (values != np.floor(values)).any():
            raise ValueError(f"{name} must be finite integers")
        out[name] = values.astype(int)
    if not set(out.h) <= {0, 3, 6, 12}:
        raise ValueError("Only h=0/3/6/12 is supported")
    dates = _times(out.time_kst)
    if ((dates.minute != 0) | (dates.second != 0) | (dates.microsecond != 0) |
            (dates.hour % 3 != 0)).any():
        raise ValueError("Origins must follow the three-hourly KST grid")
    out["time_kst"] = dates
    out["target_time_kst"] = dates + pd.to_timedelta(out.h.to_numpy(), unit="h")
    for name in ("y", "y_hat"):
        if name in out:
            out[name] = pd.to_numeric(out[name], errors="raise").astype(float)
    if ablation:
        if out.group.isna().any():
            raise ValueError("Missing ablation group")
        out["group"] = out.group.astype(str)
    dup_keys = (["group"] if ablation else [])+KEYS
    if out.duplicated(dup_keys).any():
        raise ValueError(f"Duplicate prediction keys: {dup_keys}")
    expected_year = out.phase.map(YEARS).to_numpy(int)
    valid_year = (dates.year == expected_year) & (pd.DatetimeIndex(out.target_time_kst).year == expected_year)
    excluded = out.loc[~valid_year, dup_keys].copy()
    excluded["reason"] = "origin_or_target_outside_phase_year"
    out = out.loc[valid_year].copy()
    month = pd.DatetimeIndex(out.target_time_kst).month
    out["season2_target"] = np.where(np.isin(month, [11, 12, 1, 2, 3]), "cold", "warm")
    out["season4_target"] = np.select([np.isin(month, [3, 4, 5]), np.isin(month, [6, 7, 8]),
                                      np.isin(month, [9, 10, 11])],
                                     ["spring", "summer", "autumn"], default="winter")
    return out, excluded


def _mask(frame, scheme, label):
    if scheme == "annual":
        return np.ones(len(frame), bool)
    return frame[f"{scheme}_target"].eq(label).to_numpy()


@lru_cache(maxsize=128)
def _expected(year, h, scheme, label):
    origins = pd.date_range(f"{year}-01-01", f"{year+1}-01-01", freq="3h",
                            inclusive="left", tz="Asia/Seoul")
    target = origins + pd.Timedelta(hours=int(h))
    target = target[target.year == year]
    month = target.month
    if scheme == "season2":
        cold = np.isin(month, [11, 12, 1, 2, 3])
        target = target[cold if label == "cold" else ~cold]
    elif scheme == "season4":
        months = {"spring": [3, 4, 5], "summer": [6, 7, 8],
                  "autumn": [9, 10, 11], "winter": [12, 1, 2]}[label]
        target = target[np.isin(month, months)]
    return len(target), np.unique(calendar_blocks(target))


def _metrics(y, pred):
    ok = np.isfinite(y) & np.isfinite(pred)
    if not ok.any():
        return dict(mae=np.nan, rmse=np.nan, mbe=np.nan, n_valid=0)
    error = pred[ok]-y[ok]
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                mbe=float(error.mean()), n_valid=int(ok.sum()))


def _average(values):
    a = np.asarray(values, float)
    return float(a[np.isfinite(a)].mean()) if np.isfinite(a).any() else np.nan


def _ratio_increase(numerator, denominator):
    return 100*(numerator/denominator-1) if np.isfinite(denominator) and denominator > 0 else np.nan


def _scopes(stations, metadata):
    result = {"__all__":dict(stations=stations, aggregation_level="all_targets")}
    if metadata is None:
        return result
    if 'station_key' not in metadata or metadata.station_key.duplicated().any():
        raise ValueError("Metadata needs unique station_key")
    m=metadata.copy(deep=False).assign(station_key=metadata.station_key.astype(str)).set_index('station_key')
    if not set(stations)<=set(m.index):
        raise ValueError("Metadata does not cover all requested targets")
    m=m.loc[stations]
    found=False
    for col,level,prefix in [('region_group','region','__region__:'),('sido','sido','__sido__:')]:
        if col not in m:
            continue
        found=True
        if m[col].isna().any():
            raise ValueError(f"Missing target metadata: {col}")
        for label,part in m.groupby(col,sort=True,observed=True):
            result[prefix+str(label)] = dict(stations=part.index.tolist(), aggregation_level=level, **{col:str(label)})
    if not found:
        raise ValueError("Metadata needs region_group or sido")
    return result


def _scope_meta(identifier, scope):
    return dict(station_key=identifier, **{k:v for k,v in scope.items() if k!='stations'})


def _bootstrap(paired, stations, year, h, scheme, label, n_boot, seed, scopes=None):
    """All site intervals plus macro, from one shared date draw per replicate."""
    nsites = len(stations)
    empty = dict(delta_mae_ci_lo=np.nan, delta_mae_ci_hi=np.nan,
                 relative_increase_ci_lo=np.nan, relative_increase_ci_hi=np.nan,
                 n_boot_valid=0, n_blocks=0, ci_status="disabled" if n_boot == 0 else "insufficient_blocks")
    scopes = scopes or _scopes(stations,None)
    answer = {s: dict(empty) for s in list(stations)+list(scopes)}
    if paired.empty:
        return answer
    for station in stations:
        part = paired.loc[paired.station_key.eq(station)]
        answer[station]["n_blocks"] = len(np.unique(calendar_blocks(part.target_time_kst))) if len(part) else 0
    for name,scope in scopes.items():
        part=paired.loc[paired.station_key.isin(scope['stations'])]
        answer[name]["n_blocks"] = len(np.unique(calendar_blocks(part.target_time_kst))) if len(part) else 0
    if not n_boot:
        return answer
    _, blocks = _expected(year, h, scheme, label)
    if not len(blocks):
        return answer
    si = pd.Categorical(paired.station_key, categories=stations).codes
    if (si < 0).any():
        raise ValueError("Unknown station in paired data")
    bvals = calendar_blocks(paired.target_time_kst)
    bi = np.searchsorted(blocks, bvals)
    if (bi >= len(blocks)).any() or not np.array_equal(blocks[bi], bvals):
        raise ValueError("Unexpected verification date block")
    count = np.zeros((nsites, len(blocks)), float)
    sum_ref = np.zeros_like(count)
    sum_minus = np.zeros_like(count)
    np.add.at(count, (si, bi), 1)
    np.add.at(sum_ref, (si, bi), np.abs(paired.y_hat_reference.to_numpy()-paired.y.to_numpy()))
    np.add.at(sum_minus, (si, bi), np.abs(paired.y_hat.to_numpy()-paired.y.to_numpy()))
    # group is deliberately absent: matching groups use identical calendar draws.
    tag = f"{seed}|{year}|{h}|{scheme}|{label}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(tag).digest()[:8], "little"))
    weights = rng.multinomial(len(blocks), np.full(len(blocks), 1/len(blocks)), size=n_boot)
    den = weights @ count.T
    with np.errstate(divide="ignore", invalid="ignore"):
        ref = (weights @ sum_ref.T)/den
        minus = (weights @ sum_minus.T)/den
        delta = minus-ref
        rel = 100*(minus/ref-1)
    nblocks = np.count_nonzero(count, axis=1)

    def interval(delta_draws, relative_draws, actual_blocks):
        valid = np.isfinite(delta_draws)
        result = dict(empty, n_blocks=int(actual_blocks), n_boot_valid=int(valid.sum()))
        if actual_blocks < 5:
            return result
        if valid.sum() < 900:
            result["ci_status"] = "insufficient_valid_resamples"
            return result
        result.update(delta_mae_ci_lo=float(np.quantile(delta_draws[valid], .025)),
                      delta_mae_ci_hi=float(np.quantile(delta_draws[valid], .975)), ci_status="ok_pointwise_fixed_sites_dates")
        rv = np.isfinite(relative_draws)
        if rv.sum() >= 900:
            result.update(relative_increase_ci_lo=float(np.quantile(relative_draws[rv], .025)),
                          relative_increase_ci_hi=float(np.quantile(relative_draws[rv], .975)))
        return result

    for j, station in enumerate(stations):
        answer[station] = interval(delta[:, j], rel[:, j], nblocks[j])
    station_index={s:i for i,s in enumerate(stations)}
    for name,scope in scopes.items():
        indices=[station_index[s] for s in scope['stations']]
        sr,sm=ref[:,indices],minus[:,indices]
        valid_all = np.isfinite(sr).all(1) & np.isfinite(sm).all(1)
        dr, rr = np.full(n_boot, np.nan), np.full(n_boot, np.nan)
        if valid_all.any():
            mr, mm = sr[valid_all].mean(1), sm[valid_all].mean(1)
            dr[valid_all] = mm-mr
            with np.errstate(divide="ignore", invalid="ignore"):
                rr[valid_all] = 100*(mm/mr-1)
        actual = int(np.count_nonzero(count[indices].sum(0)))
        answer[name] = interval(dr, rr, actual)
        if np.any(count[indices].sum(1) == 0):
            answer[name]["ci_status"] = "missing_target_data"
    return answer


def _baseline_scores(part, stations, meta, expected, scopes=None):
    """Point scores for A, reference B and minus-group B on identical rows."""
    rows = []
    for station in stations:
        sp = part.loc[part.station_key.eq(station)]
        row = dict(meta, station_key=station, aggregation_level="site", sample_scope="triple_common_baseline",
                   n_expected=expected, n_common=len(sp), coverage=len(sp)/expected if expected else np.nan,
                   reference_model="A_idw" if meta['h']==0 else "A_persist", reference_setting="full")
        for method, column in [('baseline','y_hat_baseline'),('reference','y_hat_reference'),('minus','y_hat')]:
            metrics = _metrics(sp.y.to_numpy(), sp[column].to_numpy())
            row.update({f'{metric}_{method}':metrics[metric] for metric in ('mae','rmse','mbe')})
        row.update(skill_reference_pct=-_ratio_increase(row['mae_reference'],row['mae_baseline']),
                   skill_minus_pct=-_ratio_increase(row['mae_minus'],row['mae_baseline']),
                   status="ok" if len(sp) else "no_common_predictions")
        rows.append(row)
    result=list(rows)
    for name,scope in (scopes or _scopes(stations,None)).items():
        members=scope['stations']
        sites=[r for r in rows if r['station_key'] in members]
        ncommon=sum(r['n_common'] for r in sites)
        macro = dict(meta, **_scope_meta(name,scope), sample_scope="triple_common_baseline",
                     n_expected=expected*len(members), n_common=ncommon,
                     reference_model="A_idw" if meta['h']==0 else "A_persist", reference_setting="full",
                     n_stations_expected=len(members), n_stations_valid=sum(x['n_common']>0 for x in sites))
        for method in ('baseline','reference','minus'):
            for metric in ('mae','rmse','mbe'):
                macro[f'{metric}_{method}'] = _average([r[f'{metric}_{method}'] for r in sites])
        macro.update(skill_reference_pct=-_ratio_increase(macro['mae_reference'],macro['mae_baseline']),
                     skill_minus_pct=-_ratio_increase(macro['mae_minus'],macro['mae_baseline']),
                     coverage=ncommon/macro['n_expected'] if macro['n_expected'] else np.nan,
                     status="ok" if macro['n_stations_valid']==len(members) else "partial_target_coverage")
        result.append(macro)
    return result


def compare(ablations, reference=None, *, baseline=None, metadata=None, n_boot=1000, seed=11, targets=None):
    """Return own/paired scores, optional A skill, status and excluded rows.

    Tables require station_key/time_kst/h/phase/seed/y_hat; ablations also group/y.
    The optional reference y, when present, must match both values and missingness.
    Optional baseline requires model/setting, with A_idw/full at h=0 and
    A_persist/full at future h. Its seed can differ; joining ignores that seed.
    `targets` is a list of requested site keys. Missing sites remain visible as
    empty rows; macro point estimates report their actual contributing site count.
    """
    if not isinstance(n_boot, (int, np.integer)) or n_boot < 0:
        raise ValueError("n_boot must be a nonnegative integer")
    a, excluded_a = _normalise(ablations, True)
    r = None
    excluded_r = pd.DataFrame()
    if reference is not None:
        r, excluded_r = _normalise(reference, False)
    b = None
    excluded_b = pd.DataFrame()
    if baseline is not None:
        if not {'model','setting'} <= set(baseline.columns):
            raise ValueError("A baseline requires model and setting columns")
        b, excluded_b = _normalise(baseline, False)
        wanted = np.where(b.h.eq(0), 'A_idw', 'A_persist')
        if not (b.model.eq(wanted) & b.setting.eq('full')).all():
            raise ValueError("A baseline must be A_idw/full at h=0 and A_persist/full at h>0")
        if b.duplicated([k for k in KEYS if k!='seed']).any():
            raise ValueError("Duplicate A baseline keys after ignoring its seed")
    stations = sorted(set(map(str, targets)) if targets is not None else set(a.station_key))
    if not stations:
        raise ValueError("No requested evaluation targets")
    if not set(a.station_key) <= set(stations):
        raise ValueError("Ablation predictions contain targets outside the requested roster")
    scopes=_scopes(stations,metadata)
    own, paired_rows, baseline_rows, statuses = [], [], [], []
    for (group, phase, model_seed, h), d in a.groupby(["group", "phase", "seed", "h"], sort=True, observed=True):
        year = YEARS[phase]
        reference_part = None if r is None else r.loc[r.phase.eq(phase) & r.seed.eq(model_seed) & r.h.eq(h)]
        present_reference = reference_part is not None and not reference_part.empty
        if present_reference:
            right = reference_part[KEYS+["y_hat"]+(["y"] if "y" in reference_part else [])].rename(columns={"y_hat":"y_hat_reference", "y":"y_reference"})
            joined = d.merge(right, on=KEYS, how="inner", validate="one_to_one")
            if "y_reference" in joined:
                left_y, right_y = joined.y.to_numpy(), joined.y_reference.to_numpy()
                if ((np.isfinite(left_y) != np.isfinite(right_y)).any() or
                    not np.allclose(left_y[np.isfinite(left_y)], right_y[np.isfinite(right_y)], rtol=0, atol=1e-8)):
                    raise ValueError("Reference and ablation truth values/missingness differ")
            joint_ok = np.isfinite(joined.y) & np.isfinite(joined.y_hat) & np.isfinite(joined.y_hat_reference)
            joined = joined.loc[joint_ok].copy()
        else:
            joined = None
        baseline_part = None if b is None else b.loc[b.phase.eq(phase) & b.h.eq(h)]
        present_baseline = baseline_part is not None and not baseline_part.empty
        trio = None
        if joined is not None and present_baseline:
            bkeys = [k for k in KEYS if k!='seed']
            right = baseline_part[bkeys+['y_hat']+(['y'] if 'y' in baseline_part else [])].rename(
                columns={'y_hat':'y_hat_baseline','y':'y_baseline'})
            trio = joined.merge(right,on=bkeys,how='inner',validate='one_to_one')
            if 'y_baseline' in trio:
                left_y, right_y = trio.y.to_numpy(), trio.y_baseline.to_numpy()
                if ((np.isfinite(left_y)!=np.isfinite(right_y)).any() or
                    not np.allclose(left_y[np.isfinite(left_y)],right_y[np.isfinite(right_y)],rtol=0,atol=1e-8)):
                    raise ValueError("A baseline and B truth values/missingness differ")
            trio = trio.loc[np.isfinite(trio.y_hat_baseline)].copy()
        statuses.append(dict(group=group, phase=phase, seed=int(model_seed), h=int(h),
                             status="ready" if present_reference else "pending_reference",
                             baseline_status=("ready" if present_baseline else "pending_baseline") if present_reference else "pending_reference",
                             n_paired=0 if joined is None else len(joined),
                             n_baseline_common=0 if trio is None else len(trio)))
        for scheme, label in SEASONS:
            part = d.loc[_mask(d, scheme, label)]
            expected, _ = _expected(year, int(h), scheme, label)
            meta = dict(group=group, year=year, phase=phase, seed=int(model_seed), h=int(h),
                        season_scheme=scheme, season_label=label)
            site_own = []
            for station in stations:
                p = part.loc[part.station_key.eq(station)]
                score = _metrics(p.y.to_numpy(), p.y_hat.to_numpy())
                ntruth = int(np.isfinite(p.y).sum())
                row = dict(meta, station_key=station, aggregation_level="site", sample_scope="own_valid",
                           n_expected=expected, n_rows_present=len(p), n_truth=ntruth, **score)
                row.update(coverage=score['n_valid']/expected if expected else np.nan,
                           prediction_rate=score['n_valid']/ntruth if ntruth else np.nan,
                           status="ok" if score['n_valid'] else "no_valid_predictions",
                           truth_coverage_status="full_calendar_rows" if len(p)==expected else "observed_rows_only")
                own.append(row)
                site_own.append(row)
            for name,scope in scopes.items():
                members=scope['stations']
                sites=[r for r in site_own if r['station_key'] in members]
                macro = dict(meta, **_scope_meta(name,scope), sample_scope="own_valid",
                             n_expected=expected*len(members), n_rows_present=sum(x['n_rows_present'] for x in sites),
                             n_truth=sum(x['n_truth'] for x in sites), n_valid=sum(x['n_valid'] for x in sites),
                             n_stations_expected=len(members), n_stations_valid=sum(x['n_valid']>0 for x in sites))
                macro.update({metric:_average([x[metric] for x in sites]) for metric in ('mae','rmse','mbe')})
                macro.update(coverage=macro['n_valid']/macro['n_expected'] if macro['n_expected'] else np.nan,
                             status="ok" if macro['n_stations_valid']==len(members) else "partial_target_coverage")
                own.append(macro)
            if trio is not None:
                baseline_rows.extend(_baseline_scores(trio.loc[_mask(trio,scheme,label)],stations,meta,expected,scopes))
            if joined is None:
                continue
            p = joined.loc[_mask(joined, scheme, label)]
            intervals = _bootstrap(p, stations, year, int(h), scheme, label, n_boot, seed,scopes)
            sites = []
            for station in stations:
                sp = p.loc[p.station_key.eq(station)]
                rm = _metrics(sp.y.to_numpy(), sp.y_hat_reference.to_numpy())
                am = _metrics(sp.y.to_numpy(), sp.y_hat.to_numpy())
                row = dict(meta, station_key=station, aggregation_level="site", sample_scope="paired_common",
                           n_expected=expected, n_common=len(sp), n_dates=sp.target_time_kst.dt.normalize().nunique(),
                           mae_reference=rm['mae'], mae_minus=am['mae'], rmse_reference=rm['rmse'], rmse_minus=am['rmse'],
                           mbe_reference=rm['mbe'], mbe_minus=am['mbe'], delta_mae=am['mae']-rm['mae'],
                           delta_rmse=am['rmse']-rm['rmse'], delta_mbe=am['mbe']-rm['mbe'],
                           relative_increase_pct=_ratio_increase(am['mae'], rm['mae']),
                           coverage=len(sp)/expected if expected else np.nan,
                           status="ok" if len(sp) else "no_common_predictions", **intervals[station])
                paired_rows.append(row)
                sites.append(row)
            for name,scope in scopes.items():
                members=scope['stations']
                memberscores=[x for x in sites if x['station_key'] in members]
                pp=p.loc[p.station_key.isin(members)]
                mm = dict(meta, **_scope_meta(name,scope), sample_scope="paired_common",
                          n_expected=expected*len(members), n_common=len(pp), n_dates=pp.target_time_kst.dt.normalize().nunique(),
                          n_stations_expected=len(members), n_stations_valid=sum(x['n_common']>0 for x in memberscores), **intervals[name])
                for method in ('reference','minus'):
                    for metric in ('mae','rmse','mbe'):
                        mm[f'{metric}_{method}'] = _average([x[f'{metric}_{method}'] for x in memberscores])
                for metric in ('mae','rmse','mbe'):
                    mm[f'delta_{metric}'] = mm[f'{metric}_minus']-mm[f'{metric}_reference']
                mm.update(relative_increase_pct=_ratio_increase(mm['mae_minus'], mm['mae_reference']),
                          coverage=len(pp)/mm['n_expected'] if mm['n_expected'] else np.nan,
                          status="ok" if mm['n_stations_valid']==len(members) else "partial_target_coverage")
                paired_rows.append(mm)
    excluded_a["source"] = "ablation"
    excluded_r["source"] = "reference"
    excluded_b["source"] = "baseline"
    return {"own_scores":pd.DataFrame(own), "paired_scores":pd.DataFrame(paired_rows),
            "baseline_skill_scores":pd.DataFrame(baseline_rows),
            "comparison_status":pd.DataFrame(statuses),
            "excluded_rows":pd.concat([excluded_a, excluded_r, excluded_b], ignore_index=True)}
