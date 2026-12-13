"""Read-only independent checks of completed six-condition prediction outputs."""
import argparse
import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "2"
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = Path(__file__).resolve().parents[3]
RESULTS = HERE
OUT = None
CONDITIONS = ('R0', 'R1', 'S0', 'S1', 'P0', 'P1')
CONTRASTS = {
    'cn_R': ('R0', 'R1'), 'cn_S': ('S0', 'S1'), 'cn_P': ('P0', 'P1'),
    'I_source': ('R0', 'R1', 'S0', 'S1'), 'I_pool': ('R0', 'R1', 'P0', 'P1'),
    'cost_source_with_CN': ('R1', 'S1'), 'cost_source_without_CN': ('R0', 'S0'),
    'cost_pool_with_CN': ('R1', 'P1'), 'cost_pool_without_CN': ('R0', 'P0')}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def value(name, mae):
    methods = CONTRASTS[name]
    if name.startswith('cn_'):
        return mae[methods[0]] - mae[methods[1]]
    if name.startswith('cost_'):
        return mae[methods[1]] - mae[methods[0]]
    r0, r1, t0, t1 = methods
    return (mae[t0] - mae[t1]) - (mae[r0] - mae[r1])


def main():
    global PROJECT, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=PROJECT)
    parser.add_argument('--out', type=Path, default=Path('work/recheck_network_imbalance'))
    args = parser.parse_args()
    PROJECT, OUT = args.repository.resolve(), args.out.resolve()
    protected = [PROJECT / 'analysis/local_r1_common64', PROJECT / 'models', PROJECT / 'datasets']
    if any(OUT.is_relative_to(p) or p.is_relative_to(OUT) for p in protected):
        raise ValueError('Choose a separate output directory; published results/models/data are read-only')
    references = json.loads((HERE / 'prediction_references.json').read_text(encoding='utf-8'))
    lookup = {(r['condition'], r['h']): r for r in references['references']}
    contract = json.loads((RESULTS / 'provenance/experiment_contract.json').read_text(encoding='utf-8'))
    if references['contract_id'] != contract['contract_id'] or len(lookup) != 24:
        raise ValueError('Published condition-reference contract differs')
    OUT.mkdir(parents=True, exist_ok=True)
    targets = contract['targets']
    published = pd.read_csv(RESULTS / 'tables/annual_key_findings.csv')
    own, checks, contrasts, errors = [], [], [], []
    for h in (0, 3, 6, 12):
        frames = {}
        for condition in CONDITIONS:
            ref_spec = lookup[(condition, h)]
            path = (PROJECT / ref_spec['published_path']).resolve()
            if not path.is_relative_to(PROJECT):
                raise ValueError('Published prediction path escaped the repository')
            # R0 deliberately references value-equivalent G5, whose file SHA differs.
            marker = {'sha256': ref_spec['published_sha256'], 'rows': ref_spec['rows']}
            if marker['sha256'] != sha(path):
                raise ValueError(f'Published prediction checksum mismatch {condition}/{h}')
            f = pd.read_parquet(path, columns=['station_key', 'time_kst', 'h', 'seed', 'phase', 'y', 'y_hat'])
            if len(f) != marker['rows'] or set(f.station_key) != set(targets):
                raise ValueError('Prediction scope mismatch')
            times = pd.DatetimeIndex(f.time_kst).tz_convert('Asia/Seoul')
            target_times = times + pd.Timedelta(hours=h)
            if not ((times.year == 2024).all() and (target_times.year == 2024).all()
                    and f.seed.eq(11).all() and f.h.eq(h).all() and f.phase.eq('final').all()):
                raise ValueError('Prediction identity or time boundary mismatch')
            if f.duplicated(['station_key', 'time_kst', 'h']).any():
                raise ValueError('Duplicate prediction keys')
            f = f.sort_values(['station_key', 'time_kst']).reset_index(drop=True)
            checks.append({'condition': condition, 'h': h, 'rows': len(f), 'sha256': marker['sha256'],
                           'nonfinite_prediction_rows': int((~np.isfinite(f.y_hat)).sum()),
                           'negative_prediction_rows': int(f.y_hat.lt(0).sum())})
            frames[condition] = f
        ref = frames['R0']
        y = ref.y.to_numpy(float)
        si = pd.Categorical(ref.station_key, categories=targets).codes
        for condition, frame in frames.items():
            if not frame[['station_key', 'time_kst', 'h']].equals(ref[['station_key', 'time_kst', 'h']]):
                raise ValueError('Method keys differ')
            if not np.isclose(y, frame.y.to_numpy(float), atol=1e-8, rtol=0, equal_nan=True).all():
                raise ValueError('Truth differs across methods')
            ok = np.isfinite(y) & np.isfinite(frame.y_hat.to_numpy(float))
            err = frame.y_hat.to_numpy(float)[ok] - y[ok]
            n = np.bincount(si[ok], minlength=len(targets))
            if (n == 0).any():
                raise ValueError('Missing station in annual score')
            mae = np.bincount(si[ok], weights=np.abs(err), minlength=len(targets)) / n
            rmse = np.sqrt(np.bincount(si[ok], weights=err**2, minlength=len(targets)) / n)
            mbe = np.bincount(si[ok], weights=err, minlength=len(targets)) / n
            own.append({'condition': condition, 'h': h, 'n': int(ok.sum()), 'mae': float(mae.mean()),
                        'rmse': float(rmse.mean()), 'mbe': float(mbe.mean())})
        for name, methods in CONTRASTS.items():
            ok = np.isfinite(y)
            for method in methods:
                ok &= np.isfinite(frames[method].y_hat.to_numpy(float))
            n = np.bincount(si[ok], minlength=len(targets))
            maes = {m: float((np.bincount(si[ok], weights=np.abs(frames[m].y_hat.to_numpy(float)[ok]-y[ok]),
                                        minlength=len(targets)) / n).mean()) for m in methods}
            estimate = float(value(name, maes))
            times = pd.DatetimeIndex(ref.loc[ok, 'time_kst']).tz_convert('Asia/Seoul') + pd.Timedelta(hours=h)
            block = times.normalize().tz_localize(None).to_numpy(dtype='datetime64[D]').astype(np.int64) // 7
            calendar = pd.date_range('2024-01-01', '2024-12-31 23:00', freq='3h', tz='Asia/Seoul')
            t = calendar + pd.Timedelta(hours=h)
            t = t[t.year == 2024]
            blocks = np.unique(t.normalize().tz_localize(None).to_numpy(dtype='datetime64[D]').astype(np.int64) // 7)
            bi = np.searchsorted(blocks, block)
            count = np.zeros((len(targets), len(blocks)))
            np.add.at(count, (si[ok], bi), 1)
            tag = f'11|2024|{h}|annual|all|all'.encode()
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(tag).digest()[:8], 'little'))
            weights = rng.multinomial(len(blocks), np.full(len(blocks), 1/len(blocks)), size=1000)
            den = weights @ count.T
            draws = {}
            for m in methods:
                sums = np.zeros_like(count)
                np.add.at(sums, (si[ok], bi), np.abs(frames[m].y_hat.to_numpy(float)[ok] - y[ok]))
                draws[m] = ((weights @ sums.T) / den).mean(axis=1)
            ci = np.quantile(value(name, draws), [.025, .975])
            row = published.loc[(published.contrast == name) & (published.h == h)].iloc[0]
            diff = max(abs(estimate-row.estimate), abs(ci[0]-row.ci_lo), abs(ci[1]-row.ci_hi))
            if diff > 1e-8 or len(ref.loc[ok]) != row.n_common:
                errors.append({'contrast': name, 'h': h, 'max_difference': float(diff)})
            contrasts.append({'contrast': name, 'h': h, 'estimate': estimate, 'ci_lo': float(ci[0]),
                              'ci_hi': float(ci[1]), 'n_common': int(ok.sum()), 'published_max_difference': float(diff),
                              **{f'mae_{m}': v for m, v in maes.items()}})
    pd.DataFrame(own).to_csv(OUT / 'annual_own_scores_verified.csv', index=False)
    pd.DataFrame(contrasts).to_csv(OUT / 'annual_contrasts_verified.csv', index=False)
    audit = {'status': 'failed' if errors else 'verified', 'model_source': 'local_R1', 'scope': 'independent read-only annual raw prediction and paired CI reconstruction; no training',
             'contract_id': contract['contract_id'], 'prediction_units_checked': len(checks),
             'contrasts_and_intervals_checked': len(contrasts), 'errors': errors,
             'prediction_checks': checks, 'own_scores': own, 'contrasts': contrasts}
    (OUT / 'annual_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
    if errors:
        raise RuntimeError(f'Published annual comparisons failed: {errors}')
    print(pd.DataFrame(own).pivot(index='condition', columns='h', values='mae').round(6).to_string())
    print(json.dumps({'checked_predictions': len(checks), 'checked_contrasts': len(contrasts), 'errors': errors}))


if __name__ == '__main__':
    main()
