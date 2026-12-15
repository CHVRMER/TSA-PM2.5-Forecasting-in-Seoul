"""Reaggregate frozen local-R1 SHAP; never train, predict or change source files.

Wind comes from original X, NOT from the identically named SHAP columns.
Cell-centre bearings approximate the directions of aggregated PM cells.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd

VERSION = 'r1-wind-distance-shap-v1'
ANALYSIS_ID = 'e54f74205ddc09ac64e53e0dd49d5a04746442848ec84b45693242f9a9a2d98e'
DEFAULT_PROJECT = Path('C:/Users/kimjy/Desktop/Time Series Analysis/Project/Git_clone')
LAGS = (0, 1, 3, 6)
COMPASS = ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')
RELATIVE = ('upwind', 'crosswind_right', 'downwind', 'crosswind_left')
BANDS = ('0-5', '5-15', '15-30', '30-50')
SEASONS = ('annual', 'cold', 'warm', 'spring', 'summer', 'autumn', 'winter')
METRICS = ('I_net', 'signed', 'I_activity', 'available_feature_fraction',
           'any_pm_available_rate', 'abs_net_on_available_sum')
PM_COLS = [f'cell{cell:02d}_l{lag}' for lag in LAGS for cell in range(32)]
ANCHOR = pd.Timestamp('1970-01-01', tz='Asia/Seoul')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(4 * 1024**2), b''):
            h.update(part)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def atomic_frame(path, frame):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp' + path.suffix)
    if path.suffix == '.parquet':
        frame.to_parquet(tmp, index=False)
    else:
        frame.to_csv(tmp, index=False, encoding='utf-8-sig', float_format='%.10g')
    os.replace(tmp, path)


@contextmanager
def output_lock(out):
    """OS-released lock: interruption never leaves a stale process lock."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.run.lock').open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError('This output directory already has an active analysis') from error
            try:
                yield
            finally:
                stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def dictionary():
    return pd.DataFrame([
        dict(key=len_previous + (l * len(directions) + d) * 4 + b,
             view=view, pm_group=lag_group, direction=direction, distance_km=band,
             n_cell_features=(1 if view == 'absolute' else 2) * (1, 3, 4)[l])
        for view, directions, len_previous in [('absolute', COMPASS, 0), ('relative', RELATIVE, 96)]
        for l, lag_group in enumerate(('current', 'history', 'all_pm'))
        for d, direction in enumerate(directions) for b, band in enumerate(BANDS)
    ]).sort_values('key').reset_index(drop=True)


def seasons(tau):
    months = tau.dt.month.to_numpy()
    return ((~((months >= 4) & (months <= 10))).astype(np.int8),
            np.array([3, 0, 1, 2], dtype=np.int8)[months // 3 % 4])


def wind_codes(ws, wd, calm_ms=1.5):
    ws, wd = np.asarray(ws, float), np.asarray(wd, float)
    require(not (np.isfinite(ws) & (ws < 0)).any(), 'Negative wind speed')
    require(not (np.isfinite(wd) & ((wd < 0) | (wd >= 360))).any(), 'Wind direction outside [0,360)')
    code = np.full(len(ws), -2, dtype=np.int8)  # unknown
    code[np.isfinite(ws) & (ws < calm_ms)] = -1
    good = np.isfinite(ws) & (ws >= calm_ms) & np.isfinite(wd)
    code[good] = (((wd[good] + 22.5) % 360) // 45).astype(np.int8)
    return code


def relative_membership(wd):
    """Four 90-degree sectors; each always contains two 45-degree cell centres.

    Wind direction is meteorological FROM bearing. Upwind is [-45,45),
    clockwise crosswind [45,135), downwind [135,225), other crosswind [225,315).
    """
    wd = np.asarray(wd, float)
    angle = (np.arange(8)[None, :] * 45. - wd[:, None] + 45.) % 360
    quadrant = (angle // 90).astype(int)
    member = np.arange(4)[None, :, None] == quadrant[:, None, :]
    require(np.all(member.sum(axis=1) == 1) and np.all(member.sum(axis=2) == 2),
            'Relative sectors do not partition the 8 absolute directions')
    return member


def pm_metrics(phi, available, wd, wind_ok):
    """Return 144 group contributions and availability measures for every row.

    phi/available order: lag, absolute direction, distance. NaN inputs remain
    informative missing-value branches; their SHAP is never set to zero.
    """
    n = len(phi)
    p = np.asarray(phi, float).reshape(n, 4, 8, 4)
    a = np.asarray(available, bool).reshape(n, 4, 8, 4)
    net = np.stack((p[:, 0], p[:, 1:].sum(1), p.sum(1)), axis=1)
    activity = np.stack((np.abs(p[:, 0]), np.abs(p[:, 1:]).sum(1), np.abs(p).sum(1)), axis=1)
    count = np.stack((a[:, 0], a[:, 1:].sum(1), a.sum(1)), axis=1).astype(float)
    # wd for calm/unknown rows is replaced solely to permit array construction.
    # Those rows are NEVER included in relative summaries.
    member = relative_membership(np.where(wind_ok, wd, 0.))
    rn = np.einsum('nrd,nldb->nlrb', member, net, optimize=True)
    ra = np.einsum('nrd,nldb->nlrb', member, activity, optimize=True)
    rc = np.einsum('nrd,nldb->nlrb', member, count, optimize=True)
    np.testing.assert_allclose(rn.sum((2, 3)), net.sum((2, 3)), rtol=1e-10, atol=1e-10)
    net = np.concatenate((net.reshape(n, 96), rn.reshape(n, 48)), axis=1)
    activity = np.concatenate((activity.reshape(n, 96), ra.reshape(n, 48)), axis=1)
    count = np.concatenate((count.reshape(n, 96), rc.reshape(n, 48)), axis=1)
    width = dictionary().n_cell_features.to_numpy(float)
    has = count > 0
    return np.stack((np.abs(net), net, activity, count / width, has,
                     np.abs(net) * has), axis=2)


def collapse(keys, values):
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    sums = np.zeros((len(unique), *values.shape[1:]), float)
    # Sorting makes the reduction linear-time and avoids one large row-level cache.
    order = np.argsort(inverse, kind='stable')
    starts = np.r_[0, np.flatnonzero(np.diff(inverse[order])) + 1]
    sums[inverse[order[starts]]] = np.add.reduceat(values[order], starts, axis=0)
    return unique, np.bincount(inverse), sums


def checked_chunk(path, sidecar, expected_sha, h, site, columns, inputs, calm_ms):
    require(sha(path) == expected_sha == sidecar['sha256'], f'Raw checksum mismatch: {path}')
    f = pd.read_parquet(path)
    require(len(f) == sidecar['n'] and f.station_key.eq(site).all() and f.h.eq(h).all(),
            f'Raw site/horizon scope mismatch: {path}')
    require(not f.duplicated(['station_key', 'time_kst']).any(), 'Duplicate SHAP keys')
    require(str(f.time_kst.dt.tz) == str(f.tau.dt.tz) == 'Asia/Seoul', 'Non-KST timestamps')
    require(f.time_kst.dt.year.eq(2024).all() and f.tau.dt.year.eq(2024).all(), 'Non-2024 evaluation')
    require((f.tau == f.time_kst + pd.Timedelta(hours=h)).all(), 'Target-time/horizon mismatch')
    feature_phi = f[columns].to_numpy(float)
    require(np.isfinite(feature_phi).all(), 'Non-finite SHAP contributions')
    np.testing.assert_allclose(f.base + feature_phi.sum(1), f.raw, rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(np.maximum(f.raw, 0.), f.y_hat, rtol=0., atol=1e-6)
    two, four = seasons(f.tau)
    require(np.array_equal(np.where(two == 1, 'cold', 'warm'), f.two), 'Wrong two-season labels')
    require(np.array_equal(np.array(SEASONS[3:])[four], f.four), 'Wrong four-season labels')
    idx = pd.MultiIndex.from_frame(f[['station_key', 'time_kst']])
    positions = inputs.index.get_indexer(idx)
    require((positions >= 0).all(), 'SHAP key missing from original inputs')
    x = inputs.iloc[positions]
    np.testing.assert_allclose(x[f'y_h{h}'], f.y, rtol=0., atol=1e-6)
    ws, wd = x.ws.to_numpy(float), x.wd.to_numpy(float)
    codes = wind_codes(ws, wd, calm_ms)
    finite = np.isfinite(ws)
    require(np.array_equal(x.calm.to_numpy()[finite], (ws[finite] < calm_ms).astype(float)),
            'Original calm flag differs from model wind threshold')
    values = pm_metrics(f[PM_COLS].to_numpy(float), np.isfinite(x[PM_COLS].to_numpy(float)), wd, codes >= 0)
    blocks = ((f.tau.dt.normalize() - ANCHOR).dt.days // 7).to_numpy(np.int64)
    keys, counts, sums = collapse(np.column_stack((blocks, two, four, codes)), values)
    return keys, counts, sums, dict(rows=len(f), noncalm=int((codes >= 0).sum()),
        calm=int((codes == -1).sum()), unknown_wind=int((codes == -2).sum()),
        max_additivity_error=float(np.max(np.abs(f.base + feature_phi.sum(1) - f.raw))))


def bootstrap_sites(sums, counts, weights, min_blocks=5, batch=50):
    """Shared date-block draws for every site/direction/season; sites remain fixed.

    Return site-level replicates so a season comparison can select the SAME
    intersection of sites on both sides. A replicate missing any fixed site
    is invalid, not an average over the surviving sites.
    """
    n_boot = len(weights); _, n_sites, n_keys = sums.shape
    reps = np.full((n_boot, n_sites, n_keys), np.nan)
    if n_sites == 0:
        return reps
    enough_blocks = (counts > 0).sum(0) >= min_blocks
    for start in range(0, n_boot, batch):
        w = weights[start:start + batch]
        numerator = (w @ sums.reshape(len(sums), -1)).reshape(len(w), n_sites, n_keys)
        denominator = w @ counts
        np.divide(numerator, denominator[:, :, None], out=reps[start:start + len(w)],
                  where=denominator[:, :, None] > 0)
    reps[:, ~enough_blocks] = np.nan
    return reps


def interval(reps, min_valid):
    valid = np.isfinite(reps)
    out = []
    for j in range(reps.shape[1]):
        values = reps[valid[:, j], j]
        out.append((*np.quantile(values, [.025, .975]), len(values)) if len(values) >= min_valid
                   else (np.nan, np.nan, len(values)))
    return np.asarray(out)


def reduce_horizon(h, parts, sites, n_boot, seed, min_blocks):
    keydict = dictionary()
    blocks = np.unique(np.concatenate([p['keys'][:, 0] for p in parts]))
    positions = {int(b): i for i, b in enumerate(blocks)}
    weights = np.random.default_rng(seed + h).multinomial(len(blocks), np.ones(len(blocks)) / len(blocks), size=n_boot).astype(float)
    profiles, site_tables, contrasts, coverage = [], [], [], []
    season_reps = {}
    relkeys = np.arange(96, 144)
    min_valid = int(np.ceil(.9 * n_boot))
    for season in SEASONS:
        for condition in ('all', 'noncalm', 'calm'):
            keys_selected = np.arange(144) if condition == 'noncalm' else np.arange(96)
            totals = np.zeros((len(sites), len(keys_selected), len(METRICS)))
            counts = np.zeros((len(blocks), len(sites)))
            abs_sums = np.zeros((len(blocks), len(sites), 48)) if condition == 'noncalm' else None
            for i, p in enumerate(parts):
                k, nn, ss = p['keys'], p['counts'], p['sums']
                mask = np.ones(len(k), bool)
                if season in ('cold', 'warm'):
                    mask &= k[:, 1] == (1 if season == 'cold' else 0)
                elif season != 'annual':
                    mask &= k[:, 2] == SEASONS[3:].index(season)
                if condition == 'noncalm': mask &= k[:, 3] >= 0
                if condition == 'calm': mask &= k[:, 3] == -1
                bi = np.array([positions[int(b)] for b in k[mask, 0]], int)
                np.add.at(counts[:, i], bi, nn[mask])
                totals[i] = ss[mask][:, keys_selected].sum(0)
                if abs_sums is not None:
                    np.add.at(abs_sums[:, i], bi, ss[mask][:, relkeys, 0])
            n = counts.sum(0); present = n > 0
            covered = np.asarray(sites)[present]
            coverage.append(dict(h=h, season=season, wind_condition=condition, n_sites=len(covered),
                                 n_requested=len(sites), n_rows=int(n.sum()), sites=';'.join(covered)))
            if not present.any(): continue
            means = totals[present] / n[present, None, None]
            for i, site in enumerate(covered):
                t = keydict.iloc[keys_selected].copy()
                for j, metric in enumerate(METRICS[:-1]): t[metric] = means[i, :, j]
                has = means[i, :, 4]
                t['I_net_when_available'] = np.divide(means[i, :, 5], has, out=np.full(len(has), np.nan), where=has > 0)
                t['I_net_when_no_pm'] = np.divide(means[i, :, 0] - means[i, :, 5], 1. - has,
                                                  out=np.full(len(has), np.nan), where=(1. - has) > 1e-12)
                t['h'] = h; t['season'] = season; t['wind_condition'] = condition
                t['station_key'] = site; t['n_rows'] = int(n[present][i])
                site_tables.append(t)
            t = keydict.iloc[keys_selected].copy()
            for j, metric in enumerate(METRICS[:-1]): t[metric] = means[:, :, j].mean(0)
            t['h'] = h; t['season'] = season; t['wind_condition'] = condition
            t['n_sites'] = len(covered); t['n_rows'] = int(n.sum())
            t['ci_low'] = np.nan; t['ci_high'] = np.nan; t['valid_bootstrap'] = 0
            t['ci_status'] = 'not_requested_absolute_view'
            if condition == 'noncalm':
                reps = bootstrap_sites(abs_sums[:, present], counts[:, present], weights, min_blocks)
                # np.mean intentionally propagates missing fixed sites.
                aggregate_reps = reps.mean(1)
                ci = interval(aggregate_reps, min_valid)
                which = t['view'].eq('relative')
                t.loc[which, ['ci_low', 'ci_high', 'valid_bootstrap']] = ci
                t.loc[which, 'ci_status'] = np.where(ci[:, 2] >= min_valid, 'pointwise_95', 'insufficient_blocks_or_replicates')
                point = means[:, relkeys, 0]
                season_reps[season] = (covered, point, reps)
                for lag in range(3):
                    for band in range(4):
                        up, down = lag * 16 + band, lag * 16 + 8 + band
                        difference = aggregate_reps[:, up] - aggregate_reps[:, down]
                        c = interval(difference[:, None], min_valid)[0]
                        contrasts.append(dict(h=h, comparison='upwind_minus_downwind', season=season,
                            pm_group=('current', 'history', 'all_pm')[lag], distance_km=BANDS[band],
                            estimate=float(point[:, up].mean() - point[:, down].mean()),
                            ci_low=c[0], ci_high=c[1], valid_bootstrap=int(c[2]), n_common_sites=len(covered)))
            profiles.append(t)
    season_contrasts = []
    for left, right in [('cold', 'warm'), *combinations(SEASONS[3:], 2)]:
        if left not in season_reps or right not in season_reps: continue
        ls, lp, lb = season_reps[left]; rs, rp, rb = season_reps[right]
        common = sorted(set(ls) & set(rs))
        if not common: continue
        li = [list(ls).index(x) for x in common]; ri = [list(rs).index(x) for x in common]
        point = lp[li].mean(0) - rp[ri].mean(0)
        diff = lb[:, li].mean(1) - rb[:, ri].mean(1)
        ci = interval(diff, min_valid)
        t = keydict.iloc[relkeys].copy()
        t['h'] = h; t['left_season'] = left; t['right_season'] = right
        t['estimate'] = point; t['ci_low'] = ci[:, 0]; t['ci_high'] = ci[:, 1]
        t['valid_bootstrap'] = ci[:, 2].astype(int); t['n_common_sites'] = len(common)
        t['common_sites'] = ';'.join(common)
        season_contrasts.append(t)
    return (pd.concat(profiles, ignore_index=True), pd.concat(site_tables, ignore_index=True),
            pd.DataFrame(contrasts), pd.concat(season_contrasts, ignore_index=True) if season_contrasts else pd.DataFrame(),
            pd.DataFrame(coverage))


def plots(profiles, out, horizons):
    # Plain SVG keeps the runner compatible with the existing Python environment.
    # It does not install a plotting package or change the user's environment.
    from html import escape
    selected = profiles[(profiles['view'] == 'relative') & (profiles.pm_group == 'all_pm') &
                        (profiles.wind_condition == 'noncalm')]
    for h in horizons:
        data = selected[(selected.h == h) & selected.season.isin(SEASONS[3:])]
        if data.empty:
            continue
        vmax = max(float(data.I_net.max()), .01)
        elements = ['<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="370" viewBox="0 0 1360 370">',
                    '<rect width="1360" height="370" fill="white"/>',
                    '<g font-family="Arial" fill="#20364f">']
        for panel, season in enumerate(SEASONS[3:]):
            p = data[data.season == season].pivot(index='direction', columns='distance_km', values='I_net').reindex(index=RELATIVE, columns=BANDS)
            values = p.to_numpy(float)
            x0 = 155 + panel * 290
            elements.append(f'<text x="{x0+120}" y="26" text-anchor="middle" font-size="20">{season.capitalize()}</text>')
            for i in range(4):
                if panel == 0:
                    label = ('Upwind', 'Crosswind R', 'Downwind', 'Crosswind L')[i]
                    elements.append(f'<text x="143" y="{80+i*56}" text-anchor="end" font-size="18">{label}</text>')
                for j in range(4):
                    value = values[i, j]
                    fraction = float(np.clip(value / vmax, 0, 1)) if np.isfinite(value) else 0.
                    rgb = tuple(round(255 + fraction * (c - 255)) for c in (68, 114, 194))
                    fill = '#%02x%02x%02x' % rgb if np.isfinite(value) else '#dddddd'
                    x, y = x0 + j*60, 45 + i*56
                    elements.append(f'<rect x="{x}" y="{y}" width="60" height="56" fill="{fill}" stroke="white" stroke-width="2"/>')
                    text = f'{value:.2f}' if np.isfinite(value) else 'NA'
                    color = 'white' if fraction > .6 else '#20364f'
                    elements.append(f'<text x="{x+30}" y="{y+35}" text-anchor="middle" font-size="20" fill="{color}">{text}</text>')
            for j, band in enumerate(BANDS):
                elements.append(f'<text x="{x0+j*60+30}" y="290" text-anchor="middle" font-size="16">{escape(band)}</text>')
            elements.append(f'<text x="{x0+120}" y="315" text-anchor="middle" font-size="17">Distance (km)</text>')
        for step in range(101):
            rgb = tuple(round(255 + step/100*(c-255)) for c in (68,114,194))
            elements.append(f'<rect x="{455+step*4}" y="340" width="4.1" height="12" fill="#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"/>')
        elements.extend([f'<text x="445" y="352" text-anchor="end" font-size="15">0</text>',
                         f'<text x="868" y="352" font-size="15">{vmax:.2f} µg/m³</text>', '</g></svg>'])
        target = out / f'wind_relative_four_seasons_h{h}.svg'
        temp = target.with_suffix('.tmp.svg'); temp.write_text('\n'.join(elements), encoding='utf-8')
        os.replace(temp, target)


def run(args):
    started = time.perf_counter()
    project, out = args.project.resolve(), args.out.resolve()
    require(not out.is_relative_to(project), 'Output must be outside the read-only source repository')
    require(args.n_boot >= 20, 'Use at least 20 bootstrap replicates (1000 for reporting)')
    source = project / 'analysis/targets64_shap_20261213/local_R1'
    model = project / 'models/b_wind_k64_common64'
    meta = read_json(model / 'final/meta.json'); analysis = read_json(source / 'analysis_manifest.json')
    manifest = read_json(source / 'raw_artifact_manifest.json')
    require(analysis['id'] == manifest['analysis_id'] == ANALYSIS_ID, 'Not the verified canonical local-R1 SHAP analysis')
    require(meta['selector']['calm_ms'] == 1.5 and meta['seed'] == 11 and meta['predict_year'] == 2024,
            'Unexpected canonical R1 selector/year/seed')
    source_paths = [source / 'analysis_manifest.json', source / 'raw_artifact_manifest.json', model / 'final/meta.json',
                    model / 'final/inputs.parquet', model / 'evidence/selected_targets64.csv']
    fingerprints = {str(p.relative_to(project)): sha(p) for p in source_paths}
    for name, path in [('inputs.parquet', model / 'final/inputs.parquet'), ('meta.json', model / 'final/meta.json'),
                       ('selected_targets64.csv', model / 'evidence/selected_targets64.csv')]:
        require(sha(path) == analysis['hashes'][name], f'Original R1 {name} differs from frozen SHAP source')
    sites = sorted(meta['targets'])
    require(len(sites) == len(set(sites)) == 64 and 'KR:632132' in sites and 'KR:632461' not in sites,
            'Wrong final 64-site roster')
    if args.limit_sites: sites = sites[:args.limit_sites]
    horizons = sorted(set(args.horizons))
    require(set(horizons) <= {0, 3, 6, 12}, 'Unsupported horizon')
    require(all(meta['horizons'][str(h)]['columns'] == meta['horizons']['0']['columns'] for h in horizons),
            'Horizon feature dictionaries differ')
    columns = meta['horizons']['0']['columns']
    require(len(columns) == 287 and set(PM_COLS) <= set(columns), 'Unexpected 32-cell PM feature schema')
    contract = dict(version=VERSION, analysis_id=ANALYSIS_ID, fingerprints=fingerprints,
                    sites=sites, horizons=horizons, n_boot=args.n_boot, seed=args.seed,
                    min_blocks=args.min_blocks, code_sha256=sha(Path(__file__)))
    contract['id'] = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'contract.json').exists():
        require(read_json(out / 'contract.json') == contract, 'Output contract differs; choose a new output directory')
    else:
        atomic_json(out / 'contract.json', contract)
    if (out / 'COMPLETE.json').exists():
        report = read_json(out / 'COMPLETE.json')
        require(report['contract_id'] == contract['id'], 'Completed contract mismatch')
        for name, expected in report['outputs'].items():
            require(sha(out / name) == expected, f'Completed output changed: {name}')
        print('REUSED complete analysis; no model/SHAP computation', flush=True)
        return report
    keep = ['station_key', 'time_kst', 'ws', 'wd', 'calm', *[f'y_h{h}' for h in horizons], *PM_COLS]
    inputs = pd.read_parquet(model / 'final/inputs.parquet', columns=keep).set_index(['station_key', 'time_kst'])
    require(inputs.index.is_unique, 'Duplicate original model input keys')
    entries = {item['path']: item for item in manifest['files']}
    all_outputs = [[] for _ in range(5)]; audit = []; built = reused = 0
    for h in horizons:
        parts = []
        for site in sites:
            stem = f'{h}_{site.split(":")[1]}'
            relative = f'shap_parts/{ANALYSIS_ID}/{stem}.parquet'
            require(relative in entries, f'Missing expected raw SHAP: {relative}')
            path = source / relative; marker = read_json(path.with_suffix('.json'))
            require(marker['site'] == site and marker['h'] == h, 'Raw completion marker identity mismatch')
            identity = dict(contract_id=contract['id'], source_sha256=entries[relative]['sha256'], h=h, site=site)
            cache = out / 'parts' / (stem + '.npz'); done = cache.with_suffix('.json')
            if cache.exists() and done.exists():
                record = read_json(done)
                require(record['identity'] == identity and record['cache_sha256'] == sha(cache), 'Invalid resume checkpoint')
                with np.load(cache, allow_pickle=False) as saved:
                    part = {name: saved[name].copy() for name in ('keys', 'counts', 'sums')}
                audit.append(record['audit']); reused += 1
            else:
                keys, counts, sums, checks = checked_chunk(path, marker, entries[relative]['sha256'], h, site,
                                                          columns, inputs, meta['selector']['calm_ms'])
                part = dict(keys=keys, counts=counts, sums=sums)
                cache.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache.with_name(cache.stem + '.tmp.npz')
                np.savez_compressed(tmp, **part); os.replace(tmp, cache)
                record = dict(identity=identity, cache_sha256=sha(cache), audit=dict(h=h, station_key=site, **checks))
                atomic_json(done, record); audit.append(record['audit']); built += 1
            parts.append(part)
        print(f'h={h}: checked/reused {len(parts)} site chunks; aggregating calendar-block CI', flush=True)
        for destination, value in zip(all_outputs, reduce_horizon(h, parts, sites, args.n_boot, args.seed, args.min_blocks)):
            destination.append(value)
    frames = [pd.concat(t, ignore_index=True) for t in all_outputs]
    names = ['profiles.csv', 'site_profiles.parquet', 'upwind_downwind_contrasts.csv',
             'season_contrasts_common_sites.csv', 'coverage.csv']
    for name, table in zip(names, frames): atomic_frame(out / name, table)
    atomic_frame(out / 'cell_group_dictionary.csv', dictionary())
    atomic_frame(out / 'source_row_audit.csv', pd.DataFrame(audit))
    if not args.no_plots:
        plots(frames[0], out, horizons)
    report = dict(status='complete' if len(sites) == 64 and args.n_boot >= 1000 else 'pilot_complete',
        contract_id=contract['id'], analysis_id=ANALYSIS_ID, horizons=horizons, n_sites=len(sites),
        rows=sum(x['rows'] for x in audit), source_shap_recomputed=False, training_performed=False,
        checkpoints_built=built, checkpoints_reused=reused, n_boot=args.n_boot,
        elapsed_seconds=time.perf_counter() - started, completed_utc=datetime.now(timezone.utc).isoformat(),
        outputs={p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name not in ('COMPLETE.json', 'contract.json', '.run.lock')})
    atomic_json(out / 'COMPLETE.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=DEFAULT_PROJECT)
    parser.add_argument('--out', type=Path, default=Path(__file__).parent / 'results')
    parser.add_argument('--horizons', type=int, nargs='+', default=[0, 3, 6, 12])
    parser.add_argument('--n-boot', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--min-blocks', type=int, default=5)
    parser.add_argument('--limit-sites', type=int, default=0, help='Pilot only; never a reporting run')
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    require(0 <= args.limit_sites <= 64, 'Invalid pilot site limit')
    require(not args.out.resolve().is_relative_to(args.project.resolve()), 'Output must be outside source repository')
    with output_lock(args.out.resolve()):
        run(args)


if __name__ == '__main__':
    main()
