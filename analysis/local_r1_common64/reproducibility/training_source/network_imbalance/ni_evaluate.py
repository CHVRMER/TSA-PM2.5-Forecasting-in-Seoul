"""Prediction-only fixed-site evaluation for the six network conditions.

No model fitting, feature generation, or edits to reference experiments occur here.
Each contrast uses only its own paired or four-method common cases.  Seven-day
calendar blocks remain actual KST dates, including non-contiguous winter dates.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib

import numpy as np
import pandas as pd

from final import ablation_evaluate as E


CONDITIONS = ('R0', 'R1', 'S0', 'S1', 'P0', 'P1')
KEYS = E.KEYS
HORIZONS = (0, 3, 6, 12)
CONTRASTS = (
    ('cn_R', ('R0', 'R1'), 'gain'),
    ('cn_S', ('S0', 'S1'), 'gain'),
    ('cn_P', ('P0', 'P1'), 'gain'),
    ('I_source', ('R0', 'R1', 'S0', 'S1'), 'interaction'),
    ('I_pool', ('R0', 'R1', 'P0', 'P1'), 'interaction'),
    ('cost_source_with_CN', ('R1', 'S1'), 'cost'),
    ('cost_source_without_CN', ('R0', 'S0'), 'cost'),
    ('cost_pool_with_CN', ('R1', 'P1'), 'cost'),
    ('cost_pool_without_CN', ('R0', 'P0'), 'cost'),
)


def _normalise(frame, condition, targets):
    if condition not in CONDITIONS:
        raise ValueError(f'Unknown network condition: {condition}')
    frame = frame.copy(deep=False).assign(group=condition)
    value, excluded = E._normalise(frame, True)
    if not value.phase.eq('final').all() or not value.seed.eq(11).all():
        raise ValueError('Network evaluation requires final predictions and model seed 11')
    if not set(value.station_key) <= set(targets):
        raise ValueError('Prediction contains a station outside the requested targets')
    return value, excluded


def _assert_truth(left, right):
    joined = left[KEYS+['y']].merge(right[KEYS+['y']], on=KEYS, how='inner', validate='one_to_one', suffixes=('_a', '_b'))
    a, b = joined.y_a.to_numpy(float), joined.y_b.to_numpy(float)
    ok_a, ok_b = np.isfinite(a), np.isfinite(b)
    if not np.array_equal(ok_a, ok_b) or not np.allclose(a[ok_a], b[ok_b], rtol=0, atol=1e-8):
        raise ValueError('Truth values or missingness differ between network conditions')


def _truth_union(frames):
    result = None
    keep = KEYS+['y', 'target_time_kst', 'season2_target', 'season4_target']
    for frame in frames.values():
        part = frame[keep]
        if result is None:
            result = part.copy()
        else:
            _assert_truth(result, part)
            known = pd.MultiIndex.from_frame(result[KEYS])
            extra = ~pd.MultiIndex.from_frame(part[KEYS]).isin(known)
            if extra.any():
                result = pd.concat([result, part.loc[extra]], ignore_index=True)
    return result if result is not None else pd.DataFrame(columns=keep)


def _scopes(targets, metadata):
    scopes = [{'station_key': s, 'aggregation_level': 'site', 'members': [s]} for s in targets]
    scopes.append({'station_key': '__all__', 'aggregation_level': 'all_targets', 'members': list(targets)})
    if metadata is None:
        return scopes
    if 'station_key' not in metadata or metadata.station_key.astype(str).duplicated().any():
        raise ValueError('Metadata requires unique station_key')
    meta = metadata.copy(deep=False).assign(station_key=metadata.station_key.astype(str)).set_index('station_key')
    if not set(targets) <= set(meta.index):
        raise ValueError('Metadata does not cover every requested target')
    meta = meta.loc[targets]
    for column, level in [('region_group', 'region'), ('sido', 'sido'), ('density_tier', 'density'), ('coastal', 'coastal')]:
        if column not in meta:
            continue
        labels = meta[column].astype('string').fillna('missing')
        for label in sorted(labels.unique()):
            members = meta.index[labels.eq(label)].tolist()
            scopes.append({'station_key': f'__{level}__:{label}', 'aggregation_level': level,
                           'members': members, column: str(label)})
    return scopes


def _diagnostics(diagnostics):
    if diagnostics is None:
        return None
    parts = diagnostics if isinstance(diagnostics, dict) else {'R': diagnostics}
    result = None
    aliases = {'sel_wd': ('sel_wd', 'wind_from', 'wd'), 'sel_ws': ('sel_ws', 'ws'),
               'n_R': ('n_R', 'n_r', 'n_selected_R', 'r_count'),
               'n_P_groups': ('n_P_groups', 'n_p_groups', 'n_groups', 'active_groups', 'p_groups')}
    for policy, frame in parts.items():
        if frame is None or frame.empty:
            continue
        if not {'station_key', 'time_kst'} <= set(frame):
            raise ValueError('Diagnostics require station_key/time_kst')
        item = frame[['station_key', 'time_kst']].copy()
        item['station_key'] = item.station_key.astype(str)
        item['time_kst'] = E._times(item.time_kst)
        for canonical, candidates in aliases.items():
            for name in candidates:
                if name in frame:
                    item[canonical] = pd.to_numeric(frame[name], errors='raise').to_numpy(float)
                    break
        if 'n_R' not in item and policy == 'R' and 'n_selected' in frame:
            item['n_R'] = pd.to_numeric(frame['n_selected'], errors='raise').to_numpy(float)
        if 'n_P_groups' not in item and policy == 'P' and 'n_policy' in frame:
            item['n_P_groups'] = pd.to_numeric(frame['n_policy'], errors='raise').to_numpy(float)
        item = item.drop_duplicates()
        if item.duplicated(['station_key', 'time_kst']).any():
            raise ValueError('Conflicting diagnostics at the same station/origin')
        if result is None:
            result = item
            continue
        common = [c for c in item if c not in ('station_key', 'time_kst') and c in result]
        if common:
            overlap = result.merge(item, on=['station_key', 'time_kst'], how='inner', suffixes=('_a', '_b'), validate='one_to_one')
            for column in common:
                a, b = overlap[column+'_a'].to_numpy(float), overlap[column+'_b'].to_numpy(float)
                if not np.allclose(a, b, equal_nan=True, rtol=1e-10, atol=1e-10):
                    raise ValueError(f'Network diagnostic differs between policies: {column}')
        new = [c for c in item if c not in result or c in ('station_key', 'time_kst')]
        # Evaluation diagnostics have the same calendar.  Missing rows remain
        # unknown rather than being inferred from predictions or labels.
        result = result.merge(item[new], on=['station_key', 'time_kst'], how='outer', validate='one_to_one')
    return result


def _daily(daily_pollution):
    if daily_pollution is None:
        return None
    value = daily_pollution.copy(deep=False)
    if not {'station_key', 'date_kst', 'valid_hours'} <= set(value):
        raise ValueError('Daily pollution requires station_key/date_kst/valid_hours')
    mean = 'daily_mean' if 'daily_mean' in value else 'mean'
    if mean not in value:
        raise ValueError('Daily pollution requires mean or daily_mean')
    dates = pd.DatetimeIndex(pd.to_datetime(value.date_kst))
    if dates.hasnans:
        raise ValueError('Daily pollution has missing dates')
    dates = dates.tz_localize('Asia/Seoul') if dates.tz is None else dates.tz_convert('Asia/Seoul')
    if not (dates == dates.normalize()).all():
        raise ValueError('date_kst must identify a calendar day at midnight')
    hours = pd.to_numeric(value.valid_hours, errors='raise').to_numpy(float)
    concentration = pd.to_numeric(value[mean], errors='raise').to_numpy(float)
    if ((np.isfinite(hours) & ((hours < 0) | (hours > 24) | (hours != np.floor(hours))))).any():
        raise ValueError('Daily valid_hours must be integer hourly observation counts between 0 and 24')
    out = pd.DataFrame({'station_key': value.station_key.astype(str).to_numpy(), 'date_kst': dates,
                        '_daily_bad': np.isfinite(hours) & (hours >= 18) & np.isfinite(concentration) & (concentration >= 36),
                        '_daily_known': np.isfinite(hours) & (hours >= 18) & np.isfinite(concentration)})
    if out.duplicated(['station_key', 'date_kst']).any():
        raise ValueError('Duplicate daily pollution keys')
    return out


def _enrich(truth, diagnostics, daily_pollution):
    out = truth
    if diagnostics is not None:
        out = out.merge(diagnostics, on=['station_key', 'time_kst'], how='left', validate='many_to_one')
    if daily_pollution is not None:
        out = out.assign(date_kst=out.target_time_kst.dt.normalize())
        out = out.merge(daily_pollution, on=['station_key', 'date_kst'], how='left', validate='many_to_one')
    return out


def _strata(frame):
    result = [(scheme, label, 'all', E._mask(frame, scheme, label)) for scheme, label in E.SEASONS]
    availability = []
    if {'sel_wd', 'sel_ws'} <= set(frame):
        wind = np.isfinite(frame.sel_wd) & np.isfinite(frame.sel_ws) & frame.sel_wd.ge(225) & frame.sel_wd.lt(315) & frame.sel_ws.ge(1.5)
        result.extend([('annual', 'all', 'westerly', wind.to_numpy()),
                       ('annual', 'all', 'cold_and_westerly', (wind & frame.season2_target.eq('cold')).to_numpy())])
    else:
        availability.append(('westerly', 'pending_origin_wind_diagnostics'))
        availability.append(('cold_and_westerly', 'pending_origin_wind_diagnostics'))
    result.append(('annual', 'all', 'high_pollution', (np.isfinite(frame.y) & frame.y.ge(36)).to_numpy()))
    if '_daily_bad' in frame:
        result.append(('annual', 'all', 'high_pollution_day', frame._daily_bad.fillna(False).astype(bool).to_numpy()))
    else:
        availability.append(('high_pollution_day', 'pending_hourly_truth_daily_summary'))
    if 'n_R' in frame:
        result.append(('annual', 'all', 'source_reduction_exposed', (np.isfinite(frame.n_R) & frame.n_R.gt(32)).to_numpy()))
    else:
        availability.append(('source_reduction_exposed', 'pending_R_source_counts'))
    if {'n_R', 'n_P_groups'} <= set(frame):
        result.append(('annual', 'all', 'pooling_exposed', (np.isfinite(frame.n_R) & np.isfinite(frame.n_P_groups) & frame.n_P_groups.lt(frame.n_R)).to_numpy()))
    else:
        availability.append(('pooling_exposed', 'pending_P_group_counts'))
    return result, availability


def _join(truth, frames, methods):
    joined = truth
    for method in methods:
        pred = frames[method][KEYS+['y_hat']].rename(columns={'y_hat': 'pred_'+method})
        pred['_present_'+method] = True
        joined = joined.merge(pred, on=KEYS, how='left', validate='one_to_one')
    return joined


def _site_arrays(frame, methods, targets):
    codes = pd.Categorical(frame.station_key, categories=targets).codes
    if (codes < 0).any():
        raise ValueError('Unexpected target in comparison')
    y = frame.y.to_numpy(float)
    result = {'n_rows': np.bincount(codes, minlength=len(targets)),
              'n_truth': np.bincount(codes, weights=np.isfinite(y), minlength=len(targets))}
    for method in methods:
        pred = frame['pred_'+method].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(pred)
        counts = np.bincount(codes[ok], minlength=len(targets))
        err = pred[ok]-y[ok]
        with np.errstate(divide='ignore', invalid='ignore'):
            mae = np.bincount(codes[ok], weights=np.abs(err), minlength=len(targets))/counts
            mse = np.bincount(codes[ok], weights=err**2, minlength=len(targets))/counts
            mbe = np.bincount(codes[ok], weights=err, minlength=len(targets))/counts
        result[method] = dict(n=counts, mae=mae, rmse=np.sqrt(mse), mbe=mbe)
    return result


def _mean_finite(values):
    values = np.asarray(values, float)
    ok = np.isfinite(values)
    return float(values[ok].mean()) if ok.any() else np.nan


def _estimates(mae, kind, methods):
    mae = {key: np.asarray(value, dtype=float) for key, value in mae.items()}
    if kind == 'gain':
        no, yes = mae[methods[0]], mae[methods[1]]
        with np.errstate(divide='ignore', invalid='ignore'):
            return {'delta_cn': no-yes, 'cn_gain_pct': np.where(no > 0, 100*(1-yes/no), np.nan),
                    'ratio_without_with': np.where(yes > 0, no/yes, np.nan)}
    if kind == 'interaction':
        r0, r1, other0, other1 = (mae[m] for m in methods)
        return {'interaction': (other0-other1)-(r0-r1), 'delta_cn_reference_common4': r0-r1,
                'delta_cn_treatment_common4': other0-other1, 'cost_with_cn_common4': other1-r1,
                'cost_without_cn_common4': other0-r0}
    if kind == 'cost':
        reference, treatment = mae[methods[0]], mae[methods[1]]
        with np.errstate(divide='ignore', invalid='ignore'):
            return {'cost_mae': treatment-reference,
                    'relative_cost_pct': np.where(reference > 0, 100*(treatment/reference-1), np.nan)}
    if kind == 'baseline':
        baseline, model = mae[methods[0]], mae[methods[1]]
        with np.errstate(divide='ignore', invalid='ignore'):
            return {'mae_skill_pct': np.where(baseline > 0, 100*(1-model/baseline), np.nan)}
    raise ValueError(kind)


@lru_cache(maxsize=96)
def _weights(blocks_tuple, n_boot, seed, h, scheme, label, filter_name):
    tag = f'{seed}|2024|{h}|{scheme}|{label}|{filter_name}'.encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(tag).digest()[:8], 'little'))
    return rng.multinomial(len(blocks_tuple), np.full(len(blocks_tuple), 1/len(blocks_tuple)), size=n_boot).astype(np.int32)


def _bootstrap_arrays(common, methods, targets, h, scheme, label, filter_name, n_boot, seed):
    _, blocks = E._expected(2024, h, scheme, label)
    count = np.zeros((len(targets), len(blocks)), float)
    sums = {method: np.zeros_like(count) for method in methods}
    if not common.empty:
        si = pd.Categorical(common.station_key, categories=targets).codes
        actual = E.calendar_blocks(common.target_time_kst)
        bi = np.searchsorted(blocks, actual)
        if (bi >= len(blocks)).any() or not np.array_equal(blocks[bi], actual):
            raise ValueError('Unexpected target calendar block')
        np.add.at(count, (si, bi), 1)
        for method in methods:
            np.add.at(sums[method], (si, bi), np.abs(common['pred_'+method].to_numpy(float)-common.y.to_numpy(float)))
    if not n_boot:
        return count, None
    weights = _weights(tuple(blocks.tolist()), int(n_boot), int(seed), int(h), scheme, label, filter_name)
    den = weights @ count.T
    with np.errstate(divide='ignore', invalid='ignore'):
        draws = {method: (weights @ values.T)/den for method, values in sums.items()}
    return count, draws


def _intervals(count, draws, indices, methods, kind, n_boot):
    actual_blocks = int(np.count_nonzero(count[indices].sum(0)))
    blank = {'n_blocks': actual_blocks, 'n_boot_valid': 0,
             'ci_status': 'disabled' if not n_boot else 'insufficient_blocks'}
    names = _estimates({m: np.nan for m in methods}, kind, methods)
    for name in names:
        blank[name+'_ci_lo'] = np.nan
        blank[name+'_ci_hi'] = np.nan
    if not n_boot or actual_blocks < 5:
        return blank
    if np.any(count[indices].sum(1) == 0):
        blank['ci_status'] = 'missing_target_data'
        return blank
    available = np.ones(n_boot, bool)
    means = {}
    for method in methods:
        values = draws[method][:, indices]
        available &= np.isfinite(values).all(1)
        means[method] = values.mean(1)
    blank['n_boot_valid'] = int(available.sum())
    if available.sum() < 900:
        blank['ci_status'] = 'insufficient_valid_resamples'
        return blank
    estimates = _estimates(means, kind, methods)
    blank['ci_status'] = 'ok_pointwise_fixed_sites_dates'
    for name, values in estimates.items():
        valid = available & np.isfinite(values)
        if valid.sum() >= 900:
            blank[name+'_ci_lo'], blank[name+'_ci_hi'] = map(float, np.quantile(values[valid], [.025, .975]))
    return blank


def _summary_rows(part, common, methods, scopes, targets, meta, kind=None, n_boot=0, seed=11):
    stats = _site_arrays(common if kind else part, methods, targets)
    population = _site_arrays(part, methods, targets)
    index = {key: i for i, key in enumerate(targets)}
    expected, _ = E._expected(2024, int(meta['h']), meta['season_scheme'], meta['season_label'])
    count, draws = (None, None) if kind is None else _bootstrap_arrays(common, methods, targets, int(meta['h']),
        meta['season_scheme'], meta['season_label'], meta['filter_name'], n_boot, seed)
    rows = []
    for scope in scopes:
        indices = [index[k] for k in scope['members']]
        pp = part.loc[part.station_key.isin(scope['members'])]
        cc = common.loc[common.station_key.isin(scope['members'])] if kind else pp.loc[
            np.isfinite(pp.y) & np.isfinite(pp['pred_'+methods[0]])]
        ntruth = int(population['n_truth'][indices].sum())
        first = methods[0]
        nvalid = int(stats[first]['n'][indices].sum())
        row = dict(meta, **{k: v for k, v in scope.items() if k != 'members'},
                   sample_scope=('common4' if len(methods) == 4 else 'paired_common') if kind else 'own_valid',
                   n_expected_calendar=int(expected*len(indices)), expected_denominator_scope='calendar_before_condition_filter',
                   n_rows_present=len(pp), n_truth=ntruth, n_valid=nvalid, n_common=nvalid if kind else np.nan,
                   n_stations_expected=len(indices), n_stations_valid=int((stats[first]['n'][indices] > 0).sum()),
                   n_dates=int(cc.target_time_kst.dt.normalize().nunique()) if len(cc) else 0,
                   coverage_calendar=nvalid/(expected*len(indices)) if expected else np.nan,
                   prediction_rate=nvalid/ntruth if ntruth else np.nan)
        if kind:
            mae = {}
            for method in methods:
                for metric in ('mae', 'rmse', 'mbe'):
                    row[metric+'_'+method] = _mean_finite(stats[method][metric][indices])
                mae[method] = row['mae_'+method]
            values = _estimates(mae, kind, methods)
            row.update({k: float(v) for k, v in values.items()})
            row.update(_intervals(count, draws, indices, methods, kind, n_boot))
            if kind == 'gain':
                row.update(mae_without_cn=mae[methods[0]], mae_with_cn=mae[methods[1]])
                upper = row['ratio_without_with_ci_hi']
                row['within_5pct_status'] = ('within_margin' if np.isfinite(upper) and upper <= 1.05
                                             else 'not_established' if np.isfinite(upper) else 'ci_unavailable')
        else:
            pred = pp['pred_'+first].to_numpy(float)
            truth = pp.y.to_numpy(float)
            finite = np.isfinite(pred) & np.isfinite(truth)
            for metric in ('mae', 'rmse', 'mbe'):
                row[metric] = _mean_finite(stats[first][metric][indices])
            row['rmse_pooled'] = float(np.sqrt(np.mean((pred[finite]-truth[finite])**2))) if finite.any() else np.nan
            row['n_prediction_rows_present'] = int(pp['_present_'+first].fillna(False).astype(bool).sum())
            row['n_blocks'] = int(len(np.unique(E.calendar_blocks(pp.loc[finite, 'target_time_kst'])))) if finite.any() else 0
        row['status'] = 'ok' if row['n_stations_valid'] == len(indices) else ('partial_target_coverage' if nvalid else 'no_valid_predictions')
        rows.append(row)
    return rows


def evaluate(frames, targets, metadata=None, n_boot=1000, seed=11, diagnostics=None, daily_pollution=None, baseline=None):
    """Return compact DataFrames; inputs may contain one or all horizons.

    `frames` maps condition identifiers to final prediction DataFrames. Missing
    R1 does not suppress S/P own scores or their China on/off comparisons.
    Diagnostics are evaluation-only station/origin frames with optional
    sel_wd/sel_ws, n_R, n_P_groups. Daily high-pollution flags require a genuine
    hourly-truth daily summary (date_kst, mean/daily_mean, valid_hours).
    """
    if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 0:
        raise ValueError('n_boot must be a nonnegative integer')
    targets = list(map(str, targets))
    if not targets or len(targets) != len(set(targets)):
        raise ValueError('targets must be nonempty unique station keys')
    scopes = _scopes(targets, metadata)
    normalised, excluded = {}, []
    for condition, frame in frames.items():
        if frame is None:
            continue
        part, omitted = _normalise(frame, condition, targets)
        normalised[condition] = part
        if len(omitted):
            excluded.append(omitted.assign(condition=condition))
    truth = _truth_union(normalised)
    if truth.empty:
        return {name: pd.DataFrame() for name in ('own_scores', 'cn_gains', 'interactions', 'policy_costs',
                                                 'baseline_skill', 'comparison_status', 'coverage', 'excluded_rows')}
    truth = _enrich(truth, _diagnostics(diagnostics), _daily(daily_pollution))
    horizons = sorted(truth.h.unique().tolist())
    baseline_normal = None
    if baseline is not None:
        if not {'model', 'setting'} <= set(baseline):
            raise ValueError('A baseline requires model and setting')
        baseline_normal, _ = E._normalise(baseline, False)
        wanted = np.where(baseline_normal.h.eq(0), 'A_idw', 'A_persist')
        if not (baseline_normal.model.eq(wanted) & baseline_normal.setting.eq('full') & baseline_normal.phase.eq('final')).all():
            raise ValueError('A baseline must be Local-Full(50km) A_idw/A_persist final')
        if baseline_normal.duplicated([k for k in KEYS if k != 'seed']).any():
            raise ValueError('Duplicate baseline keys after ignoring seed')
        baseline_normal = baseline_normal.assign(seed=11)
        if 'y' in baseline_normal:
            _assert_truth(truth, baseline_normal)
    output = {name: [] for name in ('own_scores', 'cn_gains', 'interactions', 'policy_costs', 'baseline_skill', 'comparison_status')}
    for h in horizons:
        ht = truth.loc[truth.h.eq(h)]
        present = {c: f.loc[f.h.eq(h)] for c, f in normalised.items() if f.h.eq(h).any()}
        strata, pending_filters = _strata(ht)
        for filter_name, status in pending_filters:
            output['comparison_status'].append(dict(h=int(h), phase='final', seed=11, contrast='stratification',
                                                     filter_name=filter_name, status=status))
        for condition, frame in present.items():
            joined = _join(ht, {condition: frame}, (condition,))
            for scheme, label, filter_name, mask in strata:
                part = joined.loc[mask]
                meta = dict(condition=condition, h=int(h), year=2024, phase='final', seed=11,
                            season_scheme=scheme, season_label=label, filter_name=filter_name)
                output['own_scores'].extend(_summary_rows(part, part, (condition,), scopes, targets, meta))
        for name, methods, kind in CONTRASTS:
            missing = [c for c in methods if c not in present]
            if missing:
                output['comparison_status'].append(dict(h=int(h), phase='final', seed=11, contrast=name,
                    status='pending_reference' if 'R1' in missing else 'missing_condition', missing_conditions=','.join(missing)))
                continue
            joined = _join(ht, present, methods)
            good = np.isfinite(joined.y.to_numpy(float))
            for method in methods:
                good &= np.isfinite(joined['pred_'+method].to_numpy(float))
            output['comparison_status'].append(dict(h=int(h), phase='final', seed=11, contrast=name,
                status='ready' if good.any() else 'no_common_predictions', missing_conditions='', n_common=int(good.sum())))
            for scheme, label, filter_name, mask in strata:
                part = joined.loc[mask]
                common = joined.loc[mask & good]
                meta = dict(contrast=name, methods=','.join(methods), h=int(h), year=2024, phase='final', seed=11,
                            season_scheme=scheme, season_label=label, filter_name=filter_name)
                destination = {'gain': 'cn_gains', 'interaction': 'interactions', 'cost': 'policy_costs'}[kind]
                output[destination].extend(_summary_rows(part, common, methods, scopes, targets, meta, kind, n_boot, seed))
        if baseline_normal is not None:
            bh = baseline_normal.loc[baseline_normal.h.eq(h)]
            if not bh.empty:
                for condition, frame in present.items():
                    joined = _join(ht, {'A': bh, condition: frame}, ('A', condition))
                    good = np.isfinite(joined.y) & np.isfinite(joined.pred_A) & np.isfinite(joined['pred_'+condition])
                    for scheme, label, filter_name, mask in strata:
                        meta = dict(condition=condition, reference_model='A_idw' if h == 0 else 'A_persist',
                            reference_setting='full', h=int(h), year=2024, phase='final', seed=11,
                            season_scheme=scheme, season_label=label, filter_name=filter_name)
                        output['baseline_skill'].extend(_summary_rows(joined.loc[mask], joined.loc[mask & good.to_numpy()],
                            ('A', condition), scopes, targets, meta, 'baseline', n_boot, seed))
    result = {name: pd.DataFrame(rows) for name, rows in output.items()}
    counts = ['condition', 'h', 'season_scheme', 'season_label', 'filter_name', 'station_key', 'aggregation_level',
              'n_expected_calendar', 'n_rows_present', 'n_truth', 'n_valid', 'n_stations_expected', 'n_stations_valid',
              'coverage_calendar', 'prediction_rate', 'status']
    result['coverage'] = result['own_scores'][counts].copy() if not result['own_scores'].empty else pd.DataFrame(columns=counts)
    result['excluded_rows'] = pd.concat(excluded, ignore_index=True) if excluded else pd.DataFrame()
    return result
