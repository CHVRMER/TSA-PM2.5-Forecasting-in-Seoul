"""Nested Wind-64 source reduction and same-source cluster pooling.

Only this standalone overlay changes.  The original project's feature generator
is called without source edits, and its selector is restored after every call.
Diagnostic arrays never become model input columns.
"""
from __future__ import annotations

from contextlib import contextmanager
import heapq
import re
import threading

import numpy as np
import pandas as pd


SOURCE_VERSION = 'targets64-nested32-pool20-v1'
LAGS = (0, 1, 3, 6)
_FEATURE_LOCK = threading.RLock()
_DIAGNOSTIC_COLUMNS = ['diag_computed', 'diag_sampling', 'diag_scope', 'diag_years', 'diag_sample_hours',
                       'diag_total_member_pairs', 'diag_valid_member_pairs', 'diag_corr_pairs',
                       'diag_valid_pair_hours', 'diag_mean_corr', 'diag_mean_abs_diff', 'diag_high_mismatch_rate']
_GROUP_COLUMNS = ['group_id', 'neighbor', 'cell', 'network', 'diameter_km', 'n_static_members'] + _DIAGNOSTIC_COLUMNS


def mutable_columns(policy, columns):
    """Possible changed model columns, in the original schema order."""
    policy = canonical_policy(policy)
    expression = r'^cell\d\d_l(?:0|1|3|6)$' if policy == 'P' else r'^cell\d\d_(?:l(?:0|1|3|6)|n|dz|barrier)$'
    return [] if policy == 'R' else [c for c in columns if re.fullmatch(expression, c)]


def canonical_policy(policy):
    lookup = {'R': 'R', 'R64': 'R', 'S': 'S', 'S32': 'S', 'P': 'P', 'P20': 'P'}
    try:
        return lookup[str(policy).upper()]
    except KeyError:
        raise ValueError('Policy must be R/R64, S/S32, or P/P20') from None


def training_hour_sample(hours, n_panel_rows, max_hours=512):
    """Fixed evenly spaced HOURS positions from 2021-22; never test weather/PM."""
    if max_hours < 1:
        raise ValueError('Diagnostic sample limit must be positive')
    years = pd.DatetimeIndex(hours).year
    positions = np.flatnonzero(np.isin(years, (2021,2022)))
    positions = positions[positions < int(n_panel_rows)]
    if len(positions) > max_hours:
        take = np.linspace(0,len(positions)-1,num=max_hours,dtype=np.int64)
        positions = positions[take]
    return positions


def group_training_diagnostics(values):
    """Descriptive pair statistics on a bounded training-hour sample only.

    Absolute differences and high-threshold disagreements pool valid pair-hours;
    correlation is averaged over member pairs having >=2 nonconstant samples.
    Neither values nor these statistics affect groups, selection, or model X.
    """
    values = np.asarray(values,float)
    if values.ndim != 2 or len(values) > 512:
        raise ValueError('Group diagnostic values must be at most 512 hourly rows')
    result = dict(diag_computed=True,diag_sampling='fixed_even_hourly_max512_v1',
                  diag_scope='static_allowed_group',diag_years='2021-2022',
                  diag_sample_hours=len(values),diag_total_member_pairs=values.shape[1]*(values.shape[1]-1)//2,
                  diag_valid_member_pairs=0,diag_corr_pairs=0,diag_valid_pair_hours=0,
                  diag_mean_corr=np.nan,diag_mean_abs_diff=np.nan,diag_high_mismatch_rate=np.nan)
    correlations, difference, disagree = [], 0., 0
    for a in range(values.shape[1]):
        for b in range(a+1,values.shape[1]):
            ok = np.isfinite(values[:,a]) & np.isfinite(values[:,b])
            count = int(ok.sum())
            if not count:
                continue
            x,y=values[ok,a],values[ok,b]
            result['diag_valid_member_pairs'] += 1
            result['diag_valid_pair_hours'] += count
            difference += float(np.abs(x-y).sum())
            disagree += int(((x>=36.)!=(y>=36.)).sum())
            if count>=2 and np.ptp(x)>0 and np.ptp(y)>0:
                xc,yc=x-x.mean(),y-y.mean()
                corr=float(np.dot(xc,yc)/np.sqrt(np.dot(xc,xc)*np.dot(yc,yc)))
                correlations.append(float(np.clip(corr,-1.,1.)))
    result['diag_corr_pairs']=len(correlations)
    if correlations:
        result['diag_mean_corr']=float(np.mean(correlations))
    if result['diag_valid_pair_hours']:
        denominator=result['diag_valid_pair_hours']
        result['diag_mean_abs_diff']=difference/denominator
        result['diag_high_mismatch_rate']=disagree/denominator
    return result


def _network(value):
    if pd.isna(value) or not str(value).strip():
        return None
    text = str(value).strip()
    if text.casefold() in {'unknown', 'missing', 'none', 'nan', 'null', '<na>', '미상', '정보없음', '알수없음'}:
        return None
    return text


def constrained_clusters(keys, cells, networks, distances, diameter_km=20., max_members=8):
    """Capacity-constrained complete linkage, deterministic by station-key ties.

    Unknown measurement-network types remain singleton groups.  ``distances``
    is the same haversine-km matrix used for medoid placement later.
    """
    keys = [str(k) for k in keys]
    cells, distances = np.asarray(cells, int), np.asarray(distances, float)
    n = len(keys)
    if len(set(keys)) != n or len(cells) != n or len(networks) != n or distances.shape != (n, n):
        raise ValueError('Invalid cluster candidate keys, strata, or distance matrix')
    if diameter_km <= 0 or max_members < 1:
        raise ValueError('Positive cluster diameter and member limit required')
    if (not np.isfinite(distances).all() or (distances < -1e-10).any()
            or not np.allclose(distances, distances.T, rtol=0, atol=1e-9)
            or not np.allclose(np.diag(distances), 0., rtol=0, atol=1e-9)):
        raise ValueError('Cluster distances must be finite nonnegative symmetric km')
    result, strata = [], {}
    for i, raw_type in enumerate(networks):
        net = _network(raw_type)
        if net is None:
            result.append((i,))
        else:
            strata.setdefault((int(cells[i]), net), []).append(i)
    def code(members):
        return tuple(sorted(keys[i] for i in members))
    for indices in strata.values():
        indices = sorted(indices, key=lambda i: keys[i])
        clusters = {i: (j,) for i, j in enumerate(indices)}
        next_id, heap = len(clusters), []
        def offer(a, b):
            ma, mb = clusters[a], clusters[b]
            if len(ma) + len(mb) > max_members:
                return
            d = float(distances[np.ix_(ma, mb)].max())
            if d > diameter_km:
                return
            ca, cb = code(ma), code(mb)
            if cb < ca:
                a, b, ca, cb = b, a, cb, ca
            heapq.heappush(heap, (d, ca, cb, a, b))
        ids = list(clusters)
        for ia, a in enumerate(ids):
            for b in ids[ia+1:]:
                offer(a, b)
        while heap:
            _, _, _, a, b = heapq.heappop(heap)
            if a not in clusters or b not in clusters:
                continue
            members = tuple(sorted(clusters.pop(a) + clusters.pop(b), key=lambda i: keys[i]))
            if len(members) > max_members or float(distances[np.ix_(members, members)].max()) > diameter_km:
                raise AssertionError('Constrained merge exceeded its contract')
            fresh = next_id
            next_id += 1
            clusters[fresh] = members
            for other in tuple(clusters):
                if other != fresh:
                    offer(fresh, other)
        result.extend(clusters.values())
    result = sorted(result, key=code)
    if sorted(i for g in result for i in g) != list(range(n)):
        raise AssertionError('Cluster partition lost or duplicated a physical source')
    return result


def _selected_mask(slots, n_candidates):
    slots = np.asarray(slots)
    if slots.ndim != 2 or slots.dtype.kind not in 'iu' or ((slots < -1) | (slots >= n_candidates)).any():
        raise ValueError('Selection contains invalid local candidate indices')
    selected = np.zeros((len(slots), n_candidates), dtype=bool)
    row, slot = np.where(slots >= 0)
    selected[row, slots[row, slot]] = True
    if not np.array_equal(selected.sum(1), (slots >= 0).sum(1)):
        raise ValueError('Selection contains duplicate physical candidates')
    return selected


def pooled_cells(raw, slots, groups, keys, cells, distances_to_target, pair_distances, n_cells=32):
    """Compute P20 cells while retaining the R64 source union at every lag.

    Equal active selections are evaluated together.  An origin's active members
    and medoid are fixed across lags; only finite concentrations are averaged.
    """
    keys = [str(k) for k in keys]
    cells = np.asarray(cells, int)
    dist = np.asarray(distances_to_target, float)
    n = len(slots)
    nc = len(keys)
    if len(cells) != nc or len(dist) != nc or ((cells < 0) | (cells >= n_cells)).any():
        raise ValueError('Invalid pooling cells/distances')
    if not np.isfinite(dist).all() or (dist < 0).any():
        raise ValueError('Target distances must be finite nonnegative km')
    if sorted(i for g in groups for i in g) != list(range(nc)):
        raise ValueError('Pooling groups must partition every physical candidate')
    for group in groups:
        if len({int(cells[i]) for i in group}) != 1:
            raise ValueError('A pooling group crosses an original model cell')
    for lag, value in raw.items():
        if np.asarray(value).shape != (n, nc):
            raise ValueError(f'Pooling raw shape differs at lag {lag}')
    selected = _selected_mask(slots, nc)
    result = {lag: np.full((n, n_cells), np.nan, dtype=np.float64) for lag in raw}
    medoids = np.full((n, 64), -1, dtype=np.int32)
    n_groups, n_singletons = np.zeros(n, int), np.zeros(n, int)
    if nc == 0 or n == 0:
        return result, medoids, n_groups, n_singletons
    packed = np.packbits(selected, axis=1)
    _, first, inverse = np.unique(packed, axis=0, return_index=True, return_inverse=True)
    pair_distances = np.asarray(pair_distances, float)
    if pair_distances.shape != (nc, nc):
        raise ValueError('Pooling pair-distance shape differs')
    for pattern_number, example in enumerate(first):
        rows = np.flatnonzero(inverse == pattern_number)
        active = selected[example]
        active_groups = [tuple(i for i in g if active[i]) for g in groups]
        active_groups = [g for g in active_groups if g]
        if not active_groups:
            continue
        if len(active_groups) > 64:
            raise AssertionError('More active virtual groups than R64 physical sources')
        reps = []
        for members in active_groups:
            sums = pair_distances[np.ix_(members, members)].sum(1)
            rep = min(zip(sums.tolist(), (keys[i] for i in members), members))[2]
            reps.append(rep)
        n_groups[rows] = len(active_groups)
        n_singletons[rows] = sum(len(g) == 1 for g in active_groups)
        medoids[np.ix_(rows, np.arange(len(reps)))] = np.asarray(reps, np.int32)[None, :]
        membership = np.zeros((nc, len(active_groups)), dtype=np.float64)
        for j, members in enumerate(active_groups):
            membership[list(members), j] = 1.
        if not np.array_equal(membership.sum(1), active.astype(float)):
            raise AssertionError('Pooling changed the selected physical-source union')
        weighted_cells = np.zeros((len(reps), n_cells), dtype=np.float64)
        weighted_cells[np.arange(len(reps)), cells[reps]] = 1. / np.maximum(dist[reps], .1)**2
        for lag, values in raw.items():
            values = np.asarray(values, float)[rows]
            finite = np.isfinite(values)
            numerator = np.where(finite, values, 0.) @ membership
            denominator = finite.astype(float) @ membership
            means = np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)
            good = np.isfinite(means)
            total = np.where(good, means, 0.) @ weighted_cells
            weight = good.astype(float) @ weighted_cells
            result[lag][rows] = np.divide(total, weight, out=np.full_like(total, np.nan), where=weight > 0)
    return result, medoids, n_groups, n_singletons


@contextmanager
def _capture_generation(policy, years):
    """Temporary process-local hooks, serialized and always restored."""
    from final import features as F
    original_select, original_origins = F.select, F.C.origins
    capture = {}
    def select(*args, **kwargs):
        method = args[3] if len(args) > 3 else kwargs.get('method')
        k = args[4] if len(args) > 4 else kwargs.get('k')
        if method != 'wind' or k != 64 or capture:
            raise ValueError('Expected exactly one unmodified Wind-K64 selection')
        full = original_select(*args, **kwargs)
        capture['R'] = np.asarray(full, np.int32).copy()
        capture['valid0'] = np.asarray(args[0] if args else kwargs['valid0'], bool).copy()
        direction = args[5] if len(args) > 5 else kwargs.get('wind_from')
        calm = args[6] if len(args) > 6 else kwargs.get('calm')
        capture['wind_from'] = np.full(len(full),np.nan) if direction is None else np.asarray(direction,float).copy()
        capture['calm'] = np.ones(len(full),bool) if calm is None else np.asarray(calm,bool).copy()
        chosen = capture['R'].copy()
        if policy == 'S':
            chosen[:, 32:] = -1
        capture['selected'] = chosen
        return chosen
    F.select = select
    if years is not None:
        allowed = tuple(int(y) for y in years)
        def origins():
            result = original_origins()
            return result[np.isin(result.year, allowed)]
        F.C.origins = origins
    try:
        yield capture
    finally:
        F.select, F.C.origins = original_select, original_origins


class PolicyStore:
    """One-target feature generator with separate diagnostics and source records."""
    def __init__(self, policy, years=None):
        self.policy = canonical_policy(policy)
        self.years = tuple(years) if years is not None else None
        self.last_diagnostics = pd.DataFrame()
        self.last_groups = pd.DataFrame(columns=_GROUP_COLUMNS)
        self.last_selection = {}

    def get(self, key, exclude=()):
        from final import features as F
        C = F.C
        if (tuple(C.LAGS) != LAGS or C.N_CELLS != 32 or float(C.RADIUS_KM) != 50.
                or C.POOL_FACTOR != 3 or float(C.WIND_LAMBDA) != 1.
                or float(C.CALM_MS) != 1.5 or float(C.IDW_POWER) != 2.):
            raise ValueError('Source generation differs from the frozen Wind-K64 contract')
        self.last_diagnostics = pd.DataFrame()
        self.last_groups = pd.DataFrame(columns=_GROUP_COLUMNS)
        self.last_selection = {}
        excluded = frozenset(exclude) | {key}
        with _FEATURE_LOCK:
            with _capture_generation(self.policy, self.years) as captured:
                frame, panel_selection = F.target_table(key, excluded, 'wind', 64)
            if set(captured) != {'R', 'valid0', 'selected', 'wind_from', 'calm'}:
                raise ValueError('Original feature generator did not expose its Wind-K64 selection')
            pairs = F.pairs()
            pairs = pairs[pairs.target.eq(key) & ~pairs.neighbor.isin(excluded)].reset_index(drop=True)
            keys, pm = F.panel()
            lookup = {str(k): i for i, k in enumerate(keys)}
            candidates = pairs.neighbor.astype(str).tolist()
            if len(set(candidates)) != len(candidates) or any(k in excluded for k in candidates):
                raise ValueError('Duplicate or excluded source in original candidate list')
            indices = np.asarray([lookup[k] for k in candidates], dtype=int)
            full, chosen = captured['R'], captured['selected']
            rmask = _selected_mask(full, len(candidates))
            smask = _selected_mask(chosen, len(candidates))
            if not np.array_equal(np.isfinite(F._slot_values(np.broadcast_to(indices, (len(frame), len(indices))), chosen)), panel_selection >= 0):
                raise ValueError('Original returned selection differs from captured source selection')
            expected_panel = F._slot_values(np.broadcast_to(indices, (len(frame), len(indices))), chosen)
            expected_panel = np.where(np.isfinite(expected_panel), expected_panel, -1).astype(np.int32)
            if not np.array_equal(expected_panel, panel_selection):
                raise ValueError('Original global panel selection indices differ')
            origins = pd.DatetimeIndex(frame.time_kst)
            origin_indices = C.HOURS.get_indexer(origins)
            if (origin_indices < 0).any():
                raise ValueError('Feature origin missing from hourly PM panel')
            raw = {}
            for lag in LAGS:
                positions = origin_indices-lag
                values = np.full((len(frame), len(indices)), np.nan)
                valid = (positions >= 0) & (positions < len(pm))
                if valid.any() and len(indices):
                    values[valid] = pm[np.ix_(positions[valid], indices)].astype(float)
                raw[lag] = values
            if not np.array_equal(np.isfinite(raw[0]), captured['valid0']):
                raise ValueError('Captured current-PM validity differs from hourly source panel')
            diag = pd.DataFrame({'station_key': str(key), 'time_kst': origins,
                                 'n_R': rmask.sum(1), 'n_policy': smask.sum(1),
                                 'n_removed': rmask.sum(1)-smask.sum(1)})
            diag['sel_wd'] = captured['wind_from']
            diag['sel_calm'] = captured['calm']
            diag['sel_ws'] = np.nan
            met = F.optional('met_at_station.parquet')
            if met is not None and not met.empty:
                now = met.loc[met.station_key.eq(key)].set_index('time_kst').reindex(origins)
                if {'sel_u','sel_v'} <= set(now):
                    diag['sel_ws'] = np.hypot(now.sel_u.to_numpy(float),now.sel_v.to_numpy(float))
                elif {'u10','v10'} <= set(now):
                    diag['sel_ws'] = np.hypot(now.u10.to_numpy(float),now.v10.to_numpy(float))
            n_groups, n_singletons = np.zeros(len(frame), int), np.zeros(len(frame), int)
            selection = {'candidate_keys': candidates, 'R': full.copy(), 'S': chosen.copy()}
            if self.policy == 'P':
                master = F.master().set_index('station_key')
                coords = master.loc[candidates, ['lon', 'lat']].to_numpy(float)
                if not np.isfinite(coords).all() or (np.abs(coords[:, 0]) > 180).any() or (np.abs(coords[:, 1]) > 90).any():
                    raise ValueError('Missing or invalid eligible source coordinates')
                network_column = next((c for c in ('network', 'network_type', 'station_type') if c in master), None)
                networks = master.loc[candidates, network_column].tolist() if network_column else [None]*len(candidates)
                cells, target_dist = pairs.cell.to_numpy(int), pairs.dist_km.to_numpy(float)
                distance_matrix = C.haversine(coords[:, 0, None], coords[:, 1, None], coords[None, :, 0], coords[None, :, 1])
                groups = constrained_clusters(candidates, cells, networks, distance_matrix)
                values, reps, n_groups, n_singletons = pooled_cells(raw, full, groups, candidates, cells,
                                                                 target_dist, distance_matrix)
                for lag, matrix in values.items():
                    for cell in range(C.N_CELLS):
                        frame[f'cell{cell:02d}_l{lag}'] = matrix[:, cell]
                rows = []
                diagnostic_enabled = self.years is None or bool(set(self.years)&{2021,2022})
                sampled = training_hour_sample(C.HOURS,len(pm)) if diagnostic_enabled else np.empty(0,dtype=np.int64)
                sample_values = pm[np.ix_(sampled,indices)].astype(float) if diagnostic_enabled else None
                for group_number, group in enumerate(groups):
                    diameter = float(distance_matrix[np.ix_(group, group)].max())
                    if diagnostic_enabled:
                        diagnostic = group_training_diagnostics(sample_values[:,list(group)])
                    else:
                        diagnostic = {name: np.nan for name in _DIAGNOSTIC_COLUMNS}
                        diagnostic.update(diag_computed=False,diag_sampling='not_computed_for_this_role',
                                          diag_scope='static_allowed_group',diag_years='')
                    for member in group:
                        rows.append(dict(group_id=group_number, neighbor=candidates[member], cell=int(cells[member]),
                                         network=_network(networks[member]), diameter_km=diameter,
                                         n_static_members=len(group),**diagnostic))
                self.last_groups = pd.DataFrame(rows, columns=_GROUP_COLUMNS)
                selection['P_medoids'] = reps
                # No physical sources are removed by pooling.
                diag['n_removed'] = 0
            for lag, values in raw.items():
                diag[f'valid_R_l{lag}'] = (np.isfinite(values) & rmask).sum(1)
                diag[f'valid_policy_l{lag}'] = (np.isfinite(values) & smask).sum(1)
            diag['n_active_groups'], diag['n_singleton_groups'] = n_groups, n_singletons
            if self.policy == 'P':
                diag['n_P_groups'] = n_groups
            diag['n_tokens'] = n_groups if self.policy == 'P' else smask.sum(1)
            diag['policy'] = self.policy
            diag['source_version'] = SOURCE_VERSION
            self.last_diagnostics, self.last_selection = diag, selection
            return frame
