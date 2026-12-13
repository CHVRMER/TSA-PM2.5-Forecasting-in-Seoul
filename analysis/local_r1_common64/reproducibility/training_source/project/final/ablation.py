"""Local targets64 Wind-K64 ablations; separate from legacy A/B/C/D runners."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd

TARGET_ID = '6900234b88a3168eaf6d59049dfae16a45f258534d4a3b182b41f23f5ce9f6c5'
REQUIRED = {'KR:831481', 'KR:336481', 'KR:632132'}
REMOVED = {'KR:831494', 'KR:336523', 'KR:632461'}
HORIZONS = (0, 3, 6, 12)
PREPARED = ('panel.npz', 'stations_master.parquet', 'terrain_station.parquet',
            'met_at_station.parquet', 'pairs_kr.parquet')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def target_keys(path):
    value = read_json(path)
    keys = value['targets'] if isinstance(value, dict) else value
    if not isinstance(keys, list) or len(keys) != 64 or len(set(keys)) != 64:
        raise ValueError('The final roster must contain exactly 64 unique station keys')
    keys = sorted(keys)
    identity = hashlib.sha256(json.dumps(keys, separators=(',', ':')).encode()).hexdigest()
    if identity != TARGET_ID or not REQUIRED <= set(keys) or REMOVED & set(keys):
        raise ValueError('Roster differs from the approved final64; check Geumho -> Okcheon')
    return keys


@contextmanager
def process_lock(path):
    """OS-released lock, including on a killed process; no stale-PID guesses."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open('a+b')
    stream.seek(0, 2)
    if not stream.tell():
        stream.write(b'0')
        stream.flush()
    stream.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError('Another ablation command is running in this results directory') from None
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise RuntimeError('Another ablation command is running in this results directory') from None
        yield
    finally:
        stream.close()


def configure(args):
    from final import config as C, features as F
    C.WORK = Path(args.work).resolve()
    C.RESULTS = Path(args.results).resolve()
    C.HORIZONS = HORIZONS
    C.RADIUS_KM, C.K, C.WIND_LAMBDA, C.CALM_MS = 50., 64, 1., 1.5
    C.POOL_FACTOR, C.IDW_POWER, C.PRIMARY_REPRESENTATION = 3, 2., 'cells'
    F._CACHE.clear()
    return C


def prepare(args):
    """Prepare only derived files in the explicitly selected new workspace."""
    C = configure(args)
    from final import runtime as R
    C.WORK.mkdir(parents=True, exist_ok=True)
    with process_lock(C.WORK/'ablation_prepare.lock'):
        source=Path(args.prepared_source).resolve() if args.prepared_source else None
        if source is not None:
            if source==C.WORK or not source.is_dir():
                raise ValueError('--prepared-source must be a different existing input directory')
            names=['panel.npz','stations_master.parquet','met_at_station.parquet',
                   'met_asos_provenance.json','met_asos_loso.csv','cohort_protocol.json']
            if (source/'terrain_station.parquet').is_file():
                names+=['terrain_station.parquet','pairs_kr.parquet']
            for name in names:
                src,dst=source/name,C.WORK/name
                if src.is_file() and not dst.exists():
                    R.ensure_disk_space(dst)
                    try:
                        os.link(src,dst)
                    except OSError:
                        R.ensure_disk_space(dst,src.stat().st_size)
                        shutil.copy2(src,dst)
                    print(f'Reused prepared input {name}; source preserved',flush=True)
        if not all((C.WORK/p).is_file() for p in ('panel.npz', 'stations_master.parquet')):
            from final.s01_data import build
            print('Preparing PM panel and frozen master', flush=True)
            build()
        if not (C.WORK/'terrain_station.parquet').is_file():
            from final.s04_terrain import build
            print('Preparing bundled terrain', flush=True)
            build()
        if not (C.WORK/'met_at_station.parquet').is_file():
            from final.s03_met import build
            print('Preparing ASOS meteorology', flush=True)
            build()
        if not (C.WORK/'pairs_kr.parquet').is_file():
            from final.features import build_pairs
            print('Preparing local donor pairs', flush=True)
            build_pairs()
        missing = [p for p in PREPARED if not (C.WORK/p).is_file()]
        if missing:
            raise ValueError(f'Preparation is incomplete: {missing}')
        R.atomic_json(C.WORK/'ablation_prepared.json', {'prepared':list(PREPARED),
                       'time_unix':time.time(), 'mode':'ASOS', 'raw_sources_modified':False})
    return preflight(args)


class UncachedWindStore:
    """Reuse valid existing station caches, otherwise generate without huge duplicates.

    Canonical role memmaps below are the resumable data cache. No separate four-
    horizon or six-group parquet cache copies are written by this runner.
    """
    def __init__(self, years=None):
        from final import features as F
        self.base = F.FeatureStore('wind', 64)
        self.years = years

    def get(self, key, exclude=()):
        from final import features as F
        ex = self.base.exclusions(key, exclude)
        path = self.base.path_for(key, ex)
        if path.is_file() and path.with_suffix('.sel.npy').is_file():
            frame = pd.read_parquet(path)
            if len(frame) == len(F.C.origins()):
                return frame
        # Direct generation need not build the other years. Keep the full-hour
        # panel for causal lags; restore the global origin function immediately.
        original = F.C.origins
        if self.years is not None:
            F.C.origins = lambda: original()[np.isin(original().year,self.years)]
        try:
            frame, _ = F.target_table(key, frozenset(ex), 'wind', 64)
        finally:
            F.C.origins = original
        return frame


def _internal_record(value):
    """Accept our contract or a standard B validation checkpoint without guessing keys."""
    if all(k in value for k in ('train_keys', 'validation_keys', 'excluded')):
        return value
    found = []
    def visit(item):
        if isinstance(item, dict):
            if all(k in item for k in ('train_keys', 'validation_keys', 'excluded')):
                found.append(item)
            else:
                for v in item.values():
                    visit(v)
    visit(value)
    unique = {json.dumps(v, sort_keys=True):v for v in found}
    if len(unique) != 1:
        raise ValueError('Split manifest must contain one unambiguous internal-validation record')
    return next(iter(unique.values()))


def split_manifest(targets, path=None):
    from final import data as D, features as F
    outer = sorted(F.train_targets(targets))
    document=read_json(path) if path else None
    record = _internal_record(document) if path else D.internal_validation_manifest(targets)
    if document and 'split' in document and 'outer_train_keys' in document['split']:
        outer=sorted(document['split']['outer_train_keys'])
    if set(outer)&set(targets) or not set(outer)<=set(F.train_targets(targets)):
        raise ValueError('Baseline outer training sites include targets or ineligible sites')
    result = {name: sorted(record[name]) for name in ('train_keys', 'validation_keys', 'excluded')}
    for name, vals in result.items():
        if len(vals) != len(set(vals)):
            raise ValueError(f'Duplicate {name} in split manifest')
    train, valid, ex = map(set, (result['train_keys'], result['validation_keys'], result['excluded']))
    t = set(targets)
    if not train or not valid or train & valid or t & (train|valid):
        raise ValueError('Invalid internal split or evaluation-target label leakage')
    if not (t|valid) <= ex or train & ex or not (train|valid) <= set(outer):
        raise ValueError('Internal exclusion/donor contract is incompatible with the approved targets')
    result.update(outer_train_keys=outer, train_years=[2021,2022], validation_year=2023,
                  source=str(Path(path).resolve()) if path else 'existing_B_internal_validation_manifest',
                  comparison_requires_reference_split_confirmation=not bool(path))
    return result


def _categories(master):
    # This is the existing B's sorted native-category code universe. Values,
    # including booleans as strings, are never ordinal physical quantities.
    result = {'season':['cold','warm'], 'wind_sector':['E','N','S','W','calm','missing']}
    for name in ('density_tier','region_group','coastal'):
        v = master.loc[master.country.eq('KR'),name].dropna().astype(str)
        result[name] = sorted(v.unique().tolist())
    return result


def preflight(args):
    C = configure(args)
    from final import data as D, features as F, runtime as R
    from final.ablation_groups import group_manifest, validate_schema
    targets = target_keys(args.roster)
    missing = [p for p in PREPARED if not (C.WORK/p).is_file()]
    if missing:
        raise FileNotFoundError(f'Prepared inputs missing {missing}. Run the prepare command first.')
    master = F.master()
    inp = set(master.loc[master.country.eq('KR') & master.is_input,'station_key'])
    if not set(targets) <= inp:
        raise ValueError(f'Targets not in eligible input registry: {sorted(set(targets)-inp)}')
    terrain = F.optional('terrain_station.parquet')
    expected = {'elev','relief_1km','relief_5km','slope_deg','urban_1km','green_1km','urban_3km','green_3km','coast_km'}
    if not expected <= set(terrain):
        raise ValueError(f'Terrain-enabled baseline required; missing {sorted(expected-set(terrain))}')
    provenance=C.WORK/'met_asos_provenance.json'
    if provenance.exists() and read_json(provenance).get('mode')!='asos':
        raise ValueError('Prepared meteorology is not the agreed ASOS-only input')
    split = split_manifest(targets, args.split_manifest)
    store = UncachedWindStore()
    probe = store.get(split['outer_train_keys'][0], exclude=targets)
    columns = D.model_columns(probe, representation='cells')
    if args.schema:
        saved = read_json(args.schema)
        specified = saved.get('columns', saved.get('feature_names'))
        if not isinstance(specified,list) or set(specified) != set(columns):
            raise ValueError('Supplied schema differs from actual feature generator')
        columns = specified
    validate_schema(columns)
    cats = _categories(master)
    if args.schema:
        cats = saved.get('categories', cats)
    groups = group_manifest(columns)
    signatures = {p:F.file_signature(C.WORK/p) for p in PREPARED}
    signatures['cohort_manifest'] = F.file_signature(C.COHORT/'cohort_manifest.json')
    files = ['ablation.py','ablation_groups.py','ablation_checkpoint.py','ablation_tables.py',
             'ablation_evaluate.py','features.py','data.py','model_b.py','config.py']
    code = {p:sha(Path(__file__).parent/p) for p in files}
    from final.model_b import _params
    params = _params(11)
    params['num_threads'] = args.threads
    input_sha256={p:sha(C.WORK/p) for p in PREPARED}
    contract = {'version':'targets64-wind64-ablation-v1', 'target_set_id':TARGET_ID,
        'targets':targets, 'split':split, 'input_signatures':signatures,
        'input_sha256':input_sha256,
        'columns':columns,'categories':cats, 'code':code,'params':params,
        'horizons':list(HORIZONS),'selector':{'method':'wind','k':64,'radius_km':50.,'lambda':1.,
                 'calm_ms':1.5,'pool_factor':3,'idw_power':2.},
        'max_rounds':2000,'patience':100,'final_multiplier':1.1,'seed':11,
        'representation':'cells','internal_donors':'all_internal_excluded',
        'training_donors':'exclude_all64','evaluation_donors':'current_target_only',
        'groups':groups}
    hashed=json.loads(json.dumps(contract))
    hashed['split'].pop('source',None)
    hashed['split'].pop('comparison_requires_reference_split_confirmation',None)
    contract['contract_id'] = R.digest(hashed)
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    path = C.RESULTS/'experiment_contract.json'
    if path.exists() and read_json(path)['contract_id'] != contract['contract_id']:
        raise ValueError('Results directory belongs to another contract. Use a new --results directory.')
    R.atomic_json(path, contract)
    R.atomic_json(C.RESULTS/'feature_schema.json', {'columns':columns,'categories':cats})
    R.atomic_json(C.RESULTS/'ablation_group_manifest.json', groups)
    print(f"Preflight OK: targets=64, Wind-K64, features={len(columns)}, contract={contract['contract_id'][:12]}", flush=True)
    if split['comparison_requires_reference_split_confirmation']:
        print('Internal split prepared from existing B code; compare it with the teammate baseline split before formal comparison.', flush=True)
    return contract


def _table(contract, store, role, args):
    from final import config as C, runtime as R
    from final.ablation_tables import build_table
    split, targets = contract['split'], contract['targets']
    if role == 'internal_train':
        keys, years, exclusion = split['train_keys'], (2021,2022), lambda _:split['excluded']
    elif role == 'internal_valid':
        keys, years, exclusion = split['validation_keys'], (2023,), lambda _:split['excluded']
    elif role == 'outer':
        keys, years, exclusion = split['outer_train_keys'], (2021,2022,2023), lambda _:targets
    elif role == 'evaluation':
        keys, years, exclusion = targets, (2023,2024), lambda key:(key,)
    else:
        raise ValueError(role)
    identity = {'contract_id':contract['contract_id'],'role':role,'keys':keys,'years':years,
                'exclusions':{key:sorted(exclusion(key)) for key in keys}}
    print(f'Preparing/reusing disk table {role}: {len(keys)} sites', flush=True)
    role_store=UncachedWindStore(years)
    path=C.WORK/'ablation_tables'/contract['contract_id'][:16]/role
    with process_lock(path/'builder.lock'):
        return build_table(path,keys=keys, years=years, exclude_for_key=exclusion, store=role_store,
            columns=contract['columns'], categories=contract['categories'], horizons=HORIZONS, identity=identity)


def _prediction(booster, table, rows, columns, h, phase, group, batch=8192):
    seq = table.sequence(rows, columns)
    raw = np.empty(len(rows), dtype=np.float64)
    for start in range(0,len(rows),batch):
        raw[start:start+batch] = booster.predict(seq[start:start+batch], num_iteration=-1)
    out = table.metadata_frame(rows)
    out['y'] = table.labels(h,rows)
    out['raw_prediction'],out['y_hat'] = raw, np.maximum(raw,0)
    out['clip_adjustment'] = out.y_hat-out.raw_prediction
    out['group'],out['h'],out['phase'],out['seed'] = group,int(h),phase,11
    out['model'],out['setting'] = 'B_lgbm','wind_k64'
    return out


def _complete_prediction(path, identity):
    marker=path.with_suffix('.complete.json')
    if not path.exists() or not marker.exists():
        return False
    record=read_json(marker)
    if record.get('identity') != identity or sha(path) != record.get('sha256'):
        raise ValueError(f'Prediction completion/checksum mismatch: {path}')
    frame=pd.read_parquet(path,columns=['station_key','time_kst','h','group','phase','seed'])
    if len(frame) != record.get('rows') or frame.duplicated().any():
        raise ValueError(f'Invalid completed prediction keys: {path}')
    return True


def run(args):
    C=configure(args)
    from final import runtime as R
    from final.ablation_groups import canonical_group, project_columns
    from final.ablation_checkpoint import fit_checked
    groups=['BASE' if g.upper()=='BASE' else canonical_group(g) for g in args.groups]
    if len(groups)!=len(set(groups)):
        raise ValueError('Duplicate groups')
    with process_lock(C.RESULTS/'runner.lock'):
        contract=preflight(args)
        store=UncachedWindStore()
        tables={}
        def get(role):
            if role not in tables:
                tables[role]=_table(contract,store,role,args)
            return tables[role]
        for group in groups:
            cols=contract['columns'] if group=='BASE' else project_columns(contract['columns'],group)
            cat=[c for c in cols if c in contract['categories']]
            for phase in ('val','final'):
                if args.phase!='all' and args.phase!=phase:
                    continue
                for h in args.horizons:
                    identity=R.digest({'contract':contract['contract_id'],'group':group,'h':h,'phase':phase})
                    predpath=C.RESULTS/'predictions'/f'{group}__{phase}__h{h}.parquet'
                    if _complete_prediction(predpath,identity):
                        print(f'Reused {group} h={h} {phase} prediction',flush=True)
                        continue
                    tune_path=C.RESULTS/'fits'/group/f'h{h}'/'tuning'
                    record_path=tune_path/'selection.json'
                    if record_path.exists():
                        selected=read_json(record_path)
                        checksum=selected.pop('sha256',None)
                        if checksum!=R.digest(selected):
                            raise ValueError(f'Tuning selection checksum mismatch: {record_path}')
                        if selected['contract_id']!=contract['contract_id'] or selected['columns']!=cols:
                            raise ValueError('Tuning selection identity differs')
                        best=int(selected['best_iteration'])
                        if best<1 or best>2000 or isinstance(selected['best_iteration'],bool):
                            raise ValueError('Invalid validated iteration count')
                        if (tune_path/'complete.json').exists() and sha(tune_path/'complete.json')!=selected['fit_complete_sha256']:
                            raise ValueError('Tuning fit metadata differs from its selection')
                    elif phase=='final':
                        raise ValueError(f'No validated rounds for {group}/h{h}; run val/all first')
                    else:
                        tr,va=get('internal_train'),get('internal_valid')
                        ir,vr=tr.rows(h,years=(2021,2022)),va.rows(h,years=(2023,))
                        model,info=fit_checked(tr.sequence(ir,cols),tr.labels(h,ir),contract['params'],
                            tune_path, {'contract_id':contract['contract_id'],'group':group,'h':h,'role':'tuning',
                                        'data': [tr.metadata,va.metadata]},2000,
                            valid_X=va.sequence(vr,cols),valid_y=va.labels(h,vr),valid_stations=va.stations(vr),
                            patience=100,checkpoint_every=args.checkpoint_every,progress_every=args.progress_every,
                            feature_names=cols,categorical_feature=cat,resume=args.resume_policy=='warm')
                        best=int(info['best_iteration'])
                        selected={'contract_id':contract['contract_id'],'group':group,'h':h,'columns':cols,
                                  'best_iteration':best,'fit_complete_sha256':sha(tune_path/'complete.json'),
                                  'resume_events':info.get('resume_events',[])}
                        selected['sha256']=R.digest(selected)
                        R.atomic_json(record_path,selected)
                        del model
                        gc.collect()
                    tr=get('outer')
                    years=(2021,2022) if phase=='val' else (2021,2022,2023)
                    rows=tr.rows(h,years=years)
                    rounds=max(1,int(best*(1.1 if phase=='final' else 1.0)))
                    print(f'Fitting {group} h={h} {phase}: rows={len(rows)} features={len(cols)} rounds={rounds}',flush=True)
                    model,info=fit_checked(tr.sequence(rows,cols),tr.labels(h,rows),contract['params'],
                        C.RESULTS/'fits'/group/f'h{h}'/phase,
                        {'contract_id':contract['contract_id'],'group':group,'h':h,'phase':phase,
                         'table':tr.metadata,'years':years,'validated_rounds':best},rounds,
                        checkpoint_every=args.checkpoint_every,progress_every=args.progress_every,
                        feature_names=cols,categorical_feature=cat,resume=args.resume_policy=='warm')
                    ev=get('evaluation')
                    erows=ev.rows(h,years=(2023 if phase=='val' else 2024,),valid_label=False)
                    etimes=ev.metadata_frame(erows).time_kst
                    erows=erows[(etimes+pd.Timedelta(hours=h)).dt.year.eq(etimes.dt.year).to_numpy()]
                    predictions=_prediction(model,ev,erows,cols,h,phase,group)
                    R.atomic_parquet(predpath,predictions)
                    R.atomic_json(predpath.with_suffix('.complete.json'),{'identity':identity,
                        'sha256':sha(predpath),'rows':len(predictions),'contract_id':contract['contract_id'],
                        'model_file':info.get('model_file'),'rounds':rounds,'resumed':info.get('resumed',False)})
                    print(f'Completed {group} h={h} {phase}; predictions={len(predictions)}',flush=True)
                    del model,predictions
                    gc.collect()
        return compare_outputs(args,contract=contract)


def reference_check(contract, manifest):
    """Formal comparisons require actual targets, predictor, selector and split."""
    other=read_json(manifest)
    if 'contract_id' in other and 'split' in other:
        for name in ('targets','columns','categories','selector','input_sha256'):
            if other.get(name)!=contract[name]:
                raise ValueError(f'Reference contract differs in {name}')
        for name in ('train_keys','validation_keys','excluded','outer_train_keys'):
            if sorted(other['split'].get(name,[]))!=contract['split'][name]:
                raise ValueError(f'Reference contract differs in split.{name}')
        p={k:v for k,v in contract['params'].items() if k!='num_threads'}
        q={k:v for k,v in other.get('params',{}).items() if k!='num_threads'}
        if p!=q:
            raise ValueError('Reference LightGBM parameters differ')
        for key in ('max_rounds','patience','final_multiplier','internal_donors','training_donors','evaluation_donors'):
            if other.get(key)!=contract.get(key):
                raise ValueError(f'Reference contract differs in {key}')
    else:
        raise ValueError('Reference manifest must be an explicit compatible experiment contract. '
                         'Export actual targets/schema/categories/selector/split/params/training rules; do not infer from filename.')
    return other


def compare_outputs(args,contract=None):
    with process_lock(Path(args.results)/'analysis.lock'):
        return _compare_outputs(args,contract)


def _compare_outputs(args,contract=None):
    C=configure(args)
    from final import runtime as R
    from final.ablation_evaluate import compare
    contract=contract or read_json(C.RESULTS/'experiment_contract.json')
    parts=[]
    local_reference={}
    for path in sorted((C.RESULTS/'predictions').glob('*__*__h*.parquet')):
        if path.with_suffix('.complete.json').exists():
            frame=pd.read_parquet(path)
            ident=R.digest({'contract':contract['contract_id'],'group':str(frame.group.iloc[0]),
                            'h':int(frame.h.iloc[0]),'phase':str(frame.phase.iloc[0])})
            if _complete_prediction(path,ident):
                unit=(str(frame.group.iloc[0]),str(frame.phase.iloc[0]),int(frame.h.iloc[0]))
                if unit[0]=='BASE':
                    local_reference[(unit[1],unit[2])]=path
                else:
                    parts.append((path,*unit))
    if not parts:
        print('No completed prediction units yet.',flush=True)
        return {'status':'no_predictions'}
    if args.reference:
        if not args.reference_manifest:
            raise ValueError('--reference requires --reference-manifest for a formal comparison')
        reference_check(contract,args.reference_manifest)
    roster_csv=Path(args.roster).parent/'selected_targets64.csv'
    metadata=pd.read_csv(roster_csv,dtype={'station_key':str}) if roster_csv.is_file() else None
    def read_unit(path,phase,h):
        import pyarrow.parquet as pq
        names=set(pq.ParquetFile(path).schema_arrow.names)
        filters=[]
        if 'h' in names: filters.append(('h','==',h))
        if 'phase' in names: filters.append(('phase','in',[phase,'test'] if phase=='final' else [phase]))
        return pd.read_parquet(path,filters=filters or None)
    # Evaluate one group/phase/horizon at a time. National raw predictions must
    # not become a 9-million-row, object-heavy pandas concat on a 16GB laptop.
    summaries={}
    for path,group,phase,h in parts:
        frame=pd.read_parquet(path)
        if args.reference:
            refs=[read_unit(p,phase,h) for p in args.reference]
            ref=pd.concat(refs,ignore_index=True)
            if 'model' in ref and not ref.model.eq('B_lgbm').all():
                raise ValueError('Reference must contain only B_lgbm')
            if 'setting' in ref and not ref.setting.eq('wind_k64').all():
                raise ValueError('Reference must be the all-feature Wind-K64 model')
        elif (phase,h) in local_reference:
            ref=pd.read_parquet(local_reference[(phase,h)])
        else:
            ref=None
        baseline=read_unit(args.baseline,phase,h) if args.baseline else None
        result=compare(frame,ref,n_boot=args.n_boot,seed=11,
                       targets=contract['targets'],baseline=baseline,metadata=metadata)
        for name,small in result.items():
            summaries.setdefault(name,[]).append(small)
        del frame,ref,baseline,result
        gc.collect()
    output={name:pd.concat(frames,ignore_index=True) for name,frames in summaries.items()}
    outdir=C.RESULTS/'analysis'
    outdir.mkdir(parents=True,exist_ok=True)
    for name,frame in output.items():
        R.atomic_csv(outdir/f'{name}.csv',frame,index=False,encoding='utf-8-sig')
    report_status=output['comparison_status']
    all_reference=not report_status.empty and not report_status.status.eq('pending_reference').any()
    units={(g,p,h) for _,g,p,h in parts}
    expected_units={(g,p,h) for g in ('G1','G2','G3','G4','G5','G6') for p in ('val','final') for h in HORIZONS}
    status={'status':'complete_comparison' if all_reference else 'pending_reference',
            'prediction_units':len(parts),'contract_id':contract['contract_id'],
            'reference_files':[str(Path(p).resolve()) for p in args.reference or []],
            'reference_booster_required':False,'bootstrap_replicates':args.n_boot,
            'local_reference_units':len(local_reference),
            'all_six_groups_training_complete':expected_units<=units,
            'expected_ablation_prediction_units':len(expected_units),
            'missing_units':[list(u) for u in sorted(expected_units-units)]}
    R.atomic_json(outdir/'comparison_manifest.json',status)
    note=('# 64곳 Wind-K64 피처 그룹 제거 결과\n\n'
          f"비교 상태: `{status['status']}`. 제거 예측 단위: {len(parts)}/{len(expected_units)}.\n\n"
          f"여섯 그룹 전체 학습 완료: {status['all_six_groups_training_complete']}. 일부 지평/그룹만 완료된 비교를 전체 완료로 해석하지 마세요.\n\n"
          'ΔMAE = 제거 모델 MAE − 기준 Wind-K64 MAE입니다. 양수는 제거 후 악화입니다.\n\n'
          '기준 예측이 없으면 자체 성능만 산출하며 기준 모델을 자동 재학습하지 않습니다.\n\n'
          '각 CSV의 표본 수·누락·CI 상태를 함께 확인해주세요. 날짜 블록 CI는 고정 모델/지점의 '
          '날짜 구성 불확실성이며 학습 변동이나 다중비교 보정을 포함하지 않습니다.\n\n'
          'SHAP은 예측값 기여, 이번 재학습은 다른 입력이 남은 조건의 추가 예측 유용성입니다.\n')
    R.atomic_bytes(outdir/'ABLATION_RESULTS.md',note.encode('utf-8'))
    from final.ablation_report import render
    render(output,outdir,status)
    display={k:v for k,v in status.items() if k!='missing_units'}
    display['missing_unit_count']=len(status['missing_units'])
    print(json.dumps(display,ensure_ascii=False,indent=2),flush=True)
    return status


def status(args):
    root=Path(args.results)
    fits=[]
    for path in sorted((root/'fits').glob('*/*/*/complete.json')):
        m=read_json(path)
        fits.append({'fit':str(path.parent.relative_to(root)), 'iteration':m['rounds_completed'],
                     'best_iteration':m.get('best_iteration'), 'resumed':m.get('resumed',False)})
    partial=[]
    for path in sorted((root/'fits').glob('*/*/*/checkpoints/latest.json')):
        fit=path.parent.parent
        if not (fit/'complete.json').exists():
            pointer=read_json(path)
            generation=str(pointer.get('generation',''))
            if Path(generation).name!=generation:
                raise ValueError('Unsafe checkpoint pointer')
            record=read_json(path.parent/(generation+'.state.json'))
            partial.append({'fit':str(fit.relative_to(root)),'iteration':record['rounds_completed'],
                            'best_iteration':record.get('best_iteration'),'resumed':record.get('resumed',False)})
    value={'complete_fits':fits,'incomplete_fits':partial,
           'completed_prediction_units':len(list((root/'predictions').glob('*.complete.json')))}
    print(json.dumps(value,ensure_ascii=False,indent=2))
    return value


def parser():
    from final import config as C
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('prepare','preflight','run','compare','status'))
    p.add_argument('--work',default=str(C.REPO/'work'/'targets64_ablation_v1'))
    p.add_argument('--results',default=str(C.REPO/'results'/'asos_lightgbm_targets64_ablation_v1'))
    p.add_argument('--roster',default=str(C.REPO/'cohorts/evaluation-subsets/targets64-final-20261213/target_keys64.json'))
    p.add_argument('--split-manifest',help='Actual baseline internal-validation checkpoint/contract JSON')
    p.add_argument('--schema',help='Actual baseline feature_schema.json, if available')
    p.add_argument('--prepared-source',help='Optional existing prepared inputs; reused read-only via hardlinks/copies')
    p.add_argument('--groups',nargs='+',default=['G1','G2','G3','G4','G5','G6'],
                   help='G1..G6. BASE explicitly trains a same-split full-feature control; not automatic.')
    p.add_argument('--horizons',nargs='+',type=int,choices=HORIZONS,default=list(HORIZONS))
    p.add_argument('--phase',choices=('all','val','final'),default='all')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--checkpoint-every',type=int,default=25)
    p.add_argument('--progress-every',type=int,default=25)
    p.add_argument('--resume-policy',choices=('warm','replay'),default='warm',
                   help='warm continues committed trees; replay restarts only interrupted fits for strict RNG replay')
    p.add_argument('--reference',nargs='+',help='All-feature B prediction Parquet files, no retraining')
    p.add_argument('--reference-manifest',help='Compatible explicit baseline contract JSON')
    p.add_argument('--baseline',help='Optional Local-Full A_idw/A_persist prediction Parquet')
    p.add_argument('--n-boot',type=int,default=1000)
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.threads<1 or args.checkpoint_every<1 or args.progress_every<0 or args.n_boot<0:
        raise ValueError('Invalid positive runtime settings')
    if len(set(args.horizons))!=len(args.horizons):
        raise ValueError('Duplicate horizons')
    action={'prepare':prepare,'preflight':preflight,'run':run,'compare':compare_outputs,'status':status}
    try:
        action[args.command](args)
        return 0
    except KeyboardInterrupt:
        print('STOPPED: interrupted. Committed data/tree/stage checkpoints are preserved; rerun the same command.',flush=True)
        return 130
    except Exception as exc:
        from final.runtime import LowDiskSpace
        print(f'STOPPED: {type(exc).__name__}: {exc}',flush=True)
        if isinstance(exc,LowDiskSpace):
            return 3
        raise


if __name__=='__main__':
    raise SystemExit(main())
