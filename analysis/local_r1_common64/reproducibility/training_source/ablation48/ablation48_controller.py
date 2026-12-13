"""Tuning + final only, with the unchanged original data/model fit contracts.

This overlay intentionally does not modify final/ablation.py or disguise its
hash. A different schedule is recorded separately from the scientific fit
identity. Source files, checkpoints, prepared data and val outputs stay in place.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
PLAN_VERSION = 'targets64-tune-final48-overlay-v1'
GROUPS = ('G1', 'G2', 'G3', 'G4', 'G5', 'G6')
HORIZONS = (0, 3, 6, 12)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def verify_base(project, manifest_path=None):
    """Reject a different original implementation; no compatibility hash edits."""
    project = Path(project).resolve()
    manifest = read_json(manifest_path or HERE / 'base_code_manifest.json')
    if manifest.get('version') != PLAN_VERSION or not manifest.get('files'):
        raise ValueError('Missing/invalid verified base-code manifest')
    changed = []
    for name, expected in manifest['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe base-code manifest path')
        path = project / relative
        if not path.is_file() or sha(path) != expected:
            changed.append(name)
    if changed:
        raise ValueError(f'Original project code differs; reuse refused: {changed}. '
                         'Do not overwrite the active source or relax its identity.')
    return manifest


def _read_contract(A, args):
    """Read-only contract check. The run additionally performs original preflight."""
    from final import runtime as R
    path = Path(args.results) / 'experiment_contract.json'
    if not path.is_file():
        raise ValueError('Existing experiment_contract.json is required. Use the SAME --work and --results as the 72-fit run.')
    contract = read_json(path)
    hashed = json.loads(json.dumps(contract))
    expected = hashed.pop('contract_id', None)
    hashed['split'].pop('source', None)
    hashed['split'].pop('comparison_requires_reference_split_confirmation', None)
    if expected != R.digest(hashed):
        raise ValueError('Existing scientific contract checksum differs')
    if sorted(contract['targets']) != A.target_keys(args.roster):
        raise ValueError('Approved target roster differs')
    if contract['params'].get('num_threads') != args.threads:
        raise ValueError('--threads must match the existing fit contract')
    for name, expected_sha in contract['code'].items():
        if sha(Path(A.__file__).parent / name) != expected_sha:
            raise ValueError(f'Existing scientific code differs: {name}')
    from final import features as F
    for name, expected_signature in contract['input_signatures'].items():
        path = F.C.COHORT/'cohort_manifest.json' if name == 'cohort_manifest' else Path(args.work)/name
        if F.file_signature(path) != expected_signature:
            raise ValueError(f'Prepared input path/content signature differs: {name}. Use the original --work.')
    return contract


def _selection(contract, group, h, columns, path):
    """Reuse only a committed, correctly linked internal tuning decision."""
    from final import runtime as R
    import lightgbm as lgb
    saved = read_json(path)
    checksum = saved.pop('sha256', None)
    if checksum != R.digest(saved):
        raise ValueError(f'Tuning selection checksum mismatch: {path}')
    if (saved.get('contract_id') != contract['contract_id'] or saved.get('columns') != columns
            or saved.get('group') != group or type(saved.get('h')) is not int or saved['h'] != h):
        raise ValueError(f'Tuning selection identity differs: {path}')
    best = saved.get('best_iteration')
    if type(best) is not int or not 1 <= best <= contract['max_rounds']:
        raise ValueError(f'Invalid validated iteration count: {path}')
    fit_dir = path.parent
    complete, model, fit_contract = (fit_dir/'complete.json', fit_dir/'model.txt', fit_dir/'contract.json')
    if not all(p.is_file() for p in (complete, model, fit_contract)):
        raise ValueError(f'Tuning selection lacks its committed model/metadata: {path}')
    if sha(complete) != saved.get('fit_complete_sha256'):
        raise ValueError(f'Tuning complete metadata differs: {path}')
    info, identity = read_json(complete), read_json(fit_contract)
    fit_id = identity.get('identity', {})
    if (info.get('identity_digest') != R.digest(identity)
            or info.get('model_sha256') != sha(model)
            or info.get('best_iteration') != best
            or identity.get('params') != contract['params']
            or identity.get('lightgbm') != lgb.__version__
            or identity.get('total_rounds') != contract['max_rounds']
            or identity.get('patience') != contract['patience']
            or fit_id.get('contract_id') != contract['contract_id']
            or fit_id.get('group') != group or fit_id.get('h') != h or fit_id.get('role') != 'tuning'
            or [f['name'] for f in identity.get('features', [])] != columns):
        raise ValueError(f'Tuning model/fit contract differs: {path}')
    return best


def inspect(A, args, contract):
    root = Path(args.results)
    inventory = {'version': PLAN_VERSION, 'contract_id': contract['contract_id'],
                 'status': 'base_code_contract_and_input_signatures_verified',
                 'full_input_sha_and_fit_validation': 'performed again by run before reuse',
                 'planned_tuning_fits': len(args.groups)*len(args.horizons),
                 'planned_final_fits': len(args.groups)*len(args.horizons),
                 'planned_external_val_fits': 0, 'completed_tuning': 0,
                 'completed_final_fits': 0, 'completed_final_predictions': 0,
                 'partial_tuning': 0, 'partial_final': 0,
                 'legacy_val_policy': 'preserved; never completed by this runner',
                 'work': str(Path(args.work).resolve()), 'results': str(root.resolve())}
    for group in args.groups:
        for h in args.horizons:
            for role in ('tuning', 'final'):
                directory = root/'fits'/group/f'h{h}'/role
                complete = (directory/'complete.json').is_file()
                if complete:
                    inventory['completed_tuning' if role == 'tuning' else 'completed_final_fits'] += 1
                elif (directory/'checkpoints/latest.json').is_file():
                    inventory[f'partial_{role}'] += 1
            if (root/'predictions'/f'{group}__final__h{h}.complete.json').is_file():
                inventory['completed_final_predictions'] += 1
    inventory['planned_fits_total'] = inventory['planned_tuning_fits']+inventory['planned_final_fits']
    # These are availability counts, not a claim of complete artifact validation.
    inventory['inventory_only'] = True
    print(json.dumps(inventory, ensure_ascii=False, indent=2), flush=True)
    return inventory


def _plan(args, contract, manifest):
    from final import runtime as R
    root = Path(args.results)
    plan = {'version': PLAN_VERSION, 'scientific_contract_id': contract['contract_id'],
            'scientific_contract_changed': False, 'source_files_modified': False,
            'groups': list(args.groups), 'horizons': list(args.horizons),
            'required_roles': ['tuning', 'final'], 'skipped_role': 'external_2023_val_refit',
            'planned_fits': 2*len(args.groups)*len(args.horizons),
            'existing_val_files': 'preserve without further training',
            'base_code_manifest_sha256': sha(HERE/'base_code_manifest.json'),
            'controller_sha256': sha(Path(__file__)), 'entrypoint_sha256': sha(HERE/'run_targets64_ablation48.py'),
            'work': str(Path(args.work).resolve()), 'results': str(root.resolve()),
            'last_started_unix': time.time(), 'resume_policy': args.resume_policy}
    path = root/'execution_plan48.json'
    if path.exists():
        old = read_json(path)
        for key in ('version', 'scientific_contract_id', 'base_code_manifest_sha256',
                    'controller_sha256', 'entrypoint_sha256', 'work', 'results'):
            if old.get(key) != plan[key]:
                raise ValueError(f'Existing 48-fit execution plan differs: {key}')
    R.atomic_json(path, plan)


def run_locked(A, args, contract, manifest):
    """Caller holds the ORIGINAL runner.lock for the entire run and report."""
    from final import config as C, runtime as R
    from final.ablation_groups import project_columns
    from final.ablation_checkpoint import fit_checked
    import pandas as pd

    _plan(args, contract, manifest)
    tables = {}
    store = A.UncachedWindStore()
    def get(role):
        if role not in tables:
            tables[role] = A._table(contract, store, role, args)
        return tables[role]

    for group in args.groups:
        columns = contract['columns'] if group == 'BASE' else project_columns(contract['columns'], group)
        categories = [c for c in columns if c in contract['categories']]
        for h in args.horizons:
            identity = R.digest({'contract': contract['contract_id'], 'group': group, 'h': h, 'phase': 'final'})
            prediction_path = C.RESULTS/'predictions'/f'{group}__final__h{h}.parquet'
            if A._complete_prediction(prediction_path, identity):
                if read_json(prediction_path.with_suffix('.complete.json')).get('contract_id') != contract['contract_id']:
                    raise ValueError(f'Prediction scientific contract differs: {prediction_path}')
                print(f'Reused {group} h={h} final prediction', flush=True)
                continue
            tuning_dir = C.RESULTS/'fits'/group/f'h{h}'/'tuning'
            selection_path = tuning_dir/'selection.json'
            if selection_path.exists():
                best = _selection(contract, group, h, columns, selection_path)
                print(f'Reused validated rounds {group} h={h}: {best}', flush=True)
            else:
                train, valid = get('internal_train'), get('internal_valid')
                ir, vr = train.rows(h, years=(2021, 2022)), valid.rows(h, years=(2023,))
                print(f'Tuning/reusing {group} h={h}; external val refit is skipped', flush=True)
                # Keep every identity field and argument identical to original run().
                model, info = fit_checked(train.sequence(ir, columns), train.labels(h, ir), contract['params'],
                    tuning_dir, {'contract_id': contract['contract_id'], 'group': group, 'h': h, 'role': 'tuning',
                                 'data': [train.metadata, valid.metadata]}, 2000,
                    valid_X=valid.sequence(vr, columns), valid_y=valid.labels(h, vr), valid_stations=valid.stations(vr),
                    patience=100, checkpoint_every=args.checkpoint_every, progress_every=args.progress_every,
                    feature_names=columns, categorical_feature=categories, resume=args.resume_policy == 'warm')
                best = int(info['best_iteration'])
                selected = {'contract_id': contract['contract_id'], 'group': group, 'h': h, 'columns': columns,
                            'best_iteration': best, 'fit_complete_sha256': sha(tuning_dir/'complete.json'),
                            'resume_events': info.get('resume_events', [])}
                selected['sha256'] = R.digest(selected)
                R.atomic_json(selection_path, selected)
                del model
                gc.collect()
                best = _selection(contract, group, h, columns, selection_path)
            train = get('outer')
            years = (2021, 2022, 2023)
            rows = train.rows(h, years=years)
            rounds = max(1, int(best*1.1))
            print(f'Fitting/reusing {group} h={h} final: rows={len(rows)} features={len(columns)} rounds={rounds}', flush=True)
            model, info = fit_checked(train.sequence(rows, columns), train.labels(h, rows), contract['params'],
                C.RESULTS/'fits'/group/f'h{h}'/'final',
                {'contract_id': contract['contract_id'], 'group': group, 'h': h, 'phase': 'final',
                 'table': train.metadata, 'years': years, 'validated_rounds': best}, rounds,
                checkpoint_every=args.checkpoint_every, progress_every=args.progress_every,
                feature_names=columns, categorical_feature=categories, resume=args.resume_policy == 'warm')
            if info.get('reused'):
                print(f'Reused completed model {group} h={h} final; generating missing predictions', flush=True)
            evaluation = get('evaluation')
            erows = evaluation.rows(h, years=(2024,), valid_label=False)
            times = evaluation.metadata_frame(erows).time_kst
            erows = erows[(times+pd.Timedelta(hours=h)).dt.year.eq(times.dt.year).to_numpy()]
            predictions = A._prediction(model, evaluation, erows, columns, h, 'final', group)
            R.atomic_parquet(prediction_path, predictions)
            R.atomic_json(prediction_path.with_suffix('.complete.json'), {'identity': identity,
                'sha256': sha(prediction_path), 'rows': len(predictions), 'contract_id': contract['contract_id'],
                'model_file': info.get('model_file'), 'rounds': rounds, 'resumed': info.get('resumed', False)})
            print(f'Completed {group} h={h} final; predictions={len(predictions)}; no external val fit', flush=True)
            del model, predictions
            gc.collect()
    with A.process_lock(C.RESULTS/'analysis.lock'):
        return compare_locked(A, args, contract)


def completion_status(units):
    expected = {(g, 'final', h) for g in GROUPS for h in HORIZONS}
    units = set(units)
    return {'all_six_groups_training_complete': expected <= units,
            'expected_ablation_prediction_units': len(expected),
            'missing_units': [list(u) for u in sorted(expected-units)]}


def compare_locked(A, args, contract):
    """Final-only reports under analysis48; legacy analysis/val files untouched."""
    import pandas as pd
    import pyarrow.parquet as pq
    from final import config as C, runtime as R
    from final.ablation_evaluate import compare
    root = Path(args.results)
    parts, local_reference = [], {}
    for path in sorted((root/'predictions').glob('*__final__h*.parquet')):
        if not path.with_suffix('.complete.json').is_file():
            continue
        schema = pq.ParquetFile(path).schema_arrow.names
        if not {'group', 'h', 'phase'} <= set(schema):
            raise ValueError(f'Invalid prediction schema: {path}')
        ident_frame = pd.read_parquet(path, columns=['group', 'h', 'phase'])
        if ident_frame.empty:
            raise ValueError(f'Empty completed predictions: {path}')
        unique = ident_frame.drop_duplicates()
        if len(unique) != 1:
            raise ValueError(f'Mixed prediction identity: {path}')
        group, h, phase = str(unique.group.iloc[0]), int(unique.h.iloc[0]), str(unique.phase.iloc[0])
        if phase != 'final' or h not in HORIZONS:
            raise ValueError(f'Invalid final prediction identity: {path}')
        identity = R.digest({'contract': contract['contract_id'], 'group': group, 'h': h, 'phase': phase})
        if not A._complete_prediction(path, identity):
            continue
        marker = read_json(path.with_suffix('.complete.json'))
        if marker.get('contract_id') != contract['contract_id']:
            raise ValueError(f'Prediction contract differs: {path}')
        if group == 'BASE':
            local_reference[(phase, h)] = path
        elif group in GROUPS:
            parts.append((path, group, phase, h))
        else:
            raise ValueError(f'Unknown prediction group: {path}')
    units = {(g, p, h) for _, g, p, h in parts}
    status = dict(version=PLAN_VERSION, contract_id=contract['contract_id'],
                  phase='final', external_val_required=False, prediction_units=len(parts),
                  bootstrap_replicates=args.n_boot, local_reference_units=len(local_reference),
                  reference_files=[str(Path(p).resolve()) for p in args.reference or []],
                  **completion_status(units))
    if args.reference:
        if not args.reference_manifest:
            raise ValueError('--reference requires --reference-manifest')
        A.reference_check(contract, args.reference_manifest)
    def read_unit(path, h):
        names = set(pq.ParquetFile(path).schema_arrow.names)
        filters = []
        if 'h' in names:
            filters.append(('h', '==', h))
        if 'phase' in names:
            filters.append(('phase', 'in', ['final', 'test']))
        return pd.read_parquet(path, filters=filters or None)
    roster_csv = Path(args.roster).parent/'selected_targets64.csv'
    metadata = pd.read_csv(roster_csv, dtype={'station_key': str}) if roster_csv.is_file() else None
    summaries = {}
    for path, group, phase, h in parts:
        frame = pd.read_parquet(path)
        if args.reference:
            reference = pd.concat([read_unit(p, h) for p in args.reference], ignore_index=True)
            if ('model' in reference and not reference.model.eq('B_lgbm').all()) or (
                    'setting' in reference and not reference.setting.eq('wind_k64').all()):
                raise ValueError('Reference must be the all-feature B_lgbm Wind-K64 model')
        elif (phase, h) in local_reference:
            reference = pd.read_parquet(local_reference[(phase, h)])
        else:
            reference = None
        baseline = read_unit(args.baseline, h) if args.baseline else None
        result = compare(frame, reference, n_boot=args.n_boot, seed=11,
                         targets=contract['targets'], baseline=baseline, metadata=metadata)
        for name, table in result.items():
            summaries.setdefault(name, []).append(table)
        del frame, reference, baseline, result
        gc.collect()
    if parts:
        output = {name: pd.concat(values, ignore_index=True) for name, values in summaries.items()}
        paired_status = output['comparison_status']
        status['status'] = ('complete_comparison' if not paired_status.empty
                            and not paired_status.status.eq('pending_reference').any() else 'pending_reference')
    else:
        output = {}
        status['status'] = 'no_predictions'
    status['requested_groups_complete'] = {(g, 'final', h) for g in args.groups if g != 'BASE'
                                           for h in args.horizons} <= units
    outdir = root/'analysis48'
    outdir.mkdir(parents=True, exist_ok=True)
    for name, table in output.items():
        R.atomic_csv(outdir/f'{name}.csv', table, index=False, encoding='utf-8-sig')
    R.atomic_json(outdir/'comparison_manifest.json', status)
    text = ('# 64곳 Wind-K64 피처 그룹 제거 — 내부 튜닝 + 2024 최종 평가\n\n'
            f"비교 상태: `{status['status']}`. 필수 final 예측: {len(parts)}/24.\n\n"
            f"여섯 그룹 × 네 지평 완료: {status['all_six_groups_training_complete']}.\n\n"
            '외부 2023년 validation 재학습은 생략합니다. 내부 2023년 검증과 기존 지평별 '
            '최적 학습 횟수 선택·1.1배 최종 재학습 규칙은 유지합니다.\n\n'
            '기존 val 파일과 analysis 폴더는 보존합니다. 이 보고서의 누락 목록은 final만 대상으로 합니다.\n\n'
            'ΔMAE = 제거 모델 − 전체 피처 Wind-K64 기준 모델. 양수는 제거 후 악화입니다. '
            '기준 모델이 없으면 pending_reference이며 자동으로 추가 학습하지 않습니다.\n\n'
            '신뢰구간은 고정 지점·모델의 7일 날짜 블록 변동에 대한 점별 구간입니다. '
            '학습 불확실성·다중비교 보정을 포함하지 않습니다.\n')
    R.atomic_bytes(outdir/'ABLATION_RESULTS.md', text.encode('utf-8'))
    if output:
        from final.ablation_report import render
        render(output, outdir, status)
    brief = {k: v for k, v in status.items() if k != 'missing_units'}
    brief['missing_unit_count'] = len(status['missing_units'])
    print(json.dumps(brief, ensure_ascii=False, indent=2), flush=True)
    return status


def execute(A, args):
    A.configure(args)
    # The original OS lock is held before any preflight, table, model, plan or
    # result write. The existing process is neither queried nor interrupted.
    with A.process_lock(Path(args.results)/'runner.lock'):
        manifest = verify_base(args.project)
        contract = _read_contract(A, args)
        if args.command == 'check':
            return inspect(A, args, contract)
        if args.command == 'status':
            return A.status(args)
        if args.command == 'compare':
            with A.process_lock(Path(args.results)/'analysis.lock'):
                return compare_locked(A, args, contract)
        contract = A.preflight(args)  # Full input SHA/schema/split/params verification.
        return run_locked(A, args, contract, manifest)


def main(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--project', required=True)
    known, _ = pre.parse_known_args(argv)
    project = Path(known.project).resolve()
    sys.dont_write_bytecode = True
    try:
        verify_base(project)
        sys.path.insert(0, str(project))
        A = importlib.import_module('final.ablation')
        if Path(A.__file__).resolve() != project/'final/ablation.py':
            raise ValueError('A different final package is already imported; start a fresh Python process')
        parser = A.parser()
        parser.description = '48-fit overlay: internal tuning + final only. Existing source/checkpoints stay in place.'
        parser.add_argument('--project', required=True)
        for action in parser._actions:
            if action.dest == 'command':
                action.choices = ('check', 'run', 'compare', 'status')
            if action.dest == 'phase':
                action.choices, action.default = ('final',), 'final'
        args = parser.parse_args(argv)
        from final.ablation_groups import canonical_group
        args.groups = ['BASE' if g.upper() == 'BASE' else canonical_group(g) for g in args.groups]
        if (len(set(args.groups)) != len(args.groups) or len(set(args.horizons)) != len(args.horizons)
                or args.threads < 1 or args.checkpoint_every < 1 or args.progress_every < 0 or args.n_boot < 0):
            raise ValueError('Invalid/duplicate runtime arguments')
        execute(A, args)
        return 0
    except KeyboardInterrupt:
        print('STOPPED: interrupted. Committed tables/models/checkpoints are preserved. Rerun this same 48-fit command.', flush=True)
        return 130
    except Exception as error:
        print(f'STOPPED: {type(error).__name__}: {error}', flush=True)
        runtime = sys.modules.get('final.runtime')
        return 3 if runtime is not None and isinstance(error, runtime.LowDiskSpace) else 1


if __name__ == '__main__':
    raise SystemExit(main())
