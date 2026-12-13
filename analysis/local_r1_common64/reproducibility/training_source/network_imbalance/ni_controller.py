"""Six local network conditions, sharing frozen G5 rows and checkpoint code.

No existing source, table or model is rewritten. New policies are station-level
float64 compressed patches over the read-only original R64 mmap tables.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
VERSION = 'targets64-six-network-patch-v1'
HORIZONS = (0, 3, 6, 12)
CONDITIONS = ('R0', 'R1', 'S0', 'S1', 'P0', 'P1')
NEW_ORDER = ('S0', 'S1', 'P0', 'P1')
ROLES = ('internal_train', 'internal_valid', 'outer', 'evaluation')
MODULES = ('run_network_imbalance.py', 'ni_controller.py', 'ni_sources.py', 'ni_tables.py', 'ni_evaluate.py')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(8*1024*1024), b''):
            value.update(part)
    return value.hexdigest()


def verify_source(project):
    manifest = read_json(HERE/'base_code_manifest.json')
    if manifest.get('version') != VERSION:
        raise ValueError('Unsupported base-code manifest')
    differences = []
    for name, expected in manifest['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe source manifest')
        path = Path(project)/relative
        if not path.is_file() or sha(path) != expected:
            differences.append(name)
    if differences:
        raise ValueError(f'Frozen original implementation differs: {differences}. Do not overwrite its source or checkpoints.')
    return manifest


def base_table_path(args, parent, role):
    return Path(args.base_work)/'ablation_tables'/parent['contract_id'][:16]/role


def load_parent(A, args, *, full=False):
    """Check the scientific parent without re-running its mutating preflight."""
    from final import runtime as R, features as F
    from final.ablation_groups import validate_schema
    parent = read_json(Path(args.base_results)/'experiment_contract.json')
    value = json.loads(json.dumps(parent))
    expected = value.pop('contract_id')
    value['split'].pop('source', None)
    value['split'].pop('comparison_requires_reference_split_confirmation', None)
    if R.digest(value) != expected:
        raise ValueError('Parent G5 experiment contract checksum differs')
    if A.target_keys(args.roster) != sorted(parent['targets']):
        raise ValueError('Approved final64 roster differs from G5')
    if parent['params'].get('num_threads') != args.threads:
        raise ValueError('--threads must match the completed G5 contract')
    if (parent.get('horizons') != list(HORIZONS) or parent.get('representation') != 'cells'
            or parent.get('max_rounds') != 2000 or parent.get('patience') != 100
            or parent.get('final_multiplier') != 1.1 or parent.get('seed') != 11):
        raise ValueError('Parent differs from the approved B training protocol')
    selector = {'method':'wind', 'k':64, 'radius_km':50., 'lambda':1.,
                'calm_ms':1.5, 'pool_factor':3, 'idw_power':2.}
    if parent.get('selector') != selector:
        raise ValueError('Parent selection policy differs')
    validate_schema(parent['columns'])
    for name, expected in parent['code'].items():
        if sha(Path(A.__file__).parent/name) != expected:
            raise ValueError(f'Parent scientific code changed: {name}')
    for name, expected in parent['input_signatures'].items():
        path = F.C.COHORT/'cohort_manifest.json' if name == 'cohort_manifest' else Path(args.base_work)/name
        if F.file_signature(path) != expected:
            raise ValueError(f'Parent prepared input signature differs: {name}. Preserve original base-work path.')
    if full:
        for name, expected in parent['input_sha256'].items():
            if sha(Path(args.base_work)/name) != expected:
                raise ValueError(f'Prepared input SHA256 differs: {name}')
    for role in ROLES:
        metadata = read_json(base_table_path(args, parent, role)/'metadata.json')
        if metadata.get('status') != 'complete' or metadata.get('identity', {}).get('contract_id') != parent['contract_id']:
            raise ValueError(f'Required frozen parent table is not complete: {role}')
    target_set = set(parent['targets'])
    split = parent['split']
    if target_set & (set(split['train_keys']) | set(split['validation_keys']) | set(split['outer_train_keys'])):
        raise ValueError('Target-label leakage in parent split')
    if not (target_set | set(split['validation_keys'])) <= set(split['excluded']):
        raise ValueError('Parent internal donor exclusions incomplete')
    return parent


def make_contract(parent, args):
    from final import runtime as R
    scientific = {'version':VERSION, 'parent_contract_id':parent['contract_id'],
        'targets':parent['targets'], 'target_set_id':parent['target_set_id'],
        'split':parent['split'], 'columns':parent['columns'], 'categories':parent['categories'],
        'params':parent['params'], 'input_sha256':parent['input_sha256'],
        'selector':parent['selector'], 'max_rounds':2000, 'patience':100, 'final_multiplier':1.1,
        'seed':11, 'horizons':list(HORIZONS), 'representation':'cells',
        'policies':{'R':'frozen physical wind64', 'S':'nested_top32_of_wind64',
            'P':{'kind':'same_source_cluster_mean', 'diameter_km':20., 'max_members':8,
                 'group_by':['absolute_cell','network_type'], 'unknown_type':'singleton',
                 'linkage':'capacity_constrained_complete', 'representative':'active_medoid',
                 'concentration':'valid_member_mean', 'non_pm':'frozen_R64'}},
        'code':{name:sha(HERE/name) for name in MODULES},
        'base_code_manifest_sha256':sha(HERE/'base_code_manifest.json'),
        'paths':{name:str(Path(getattr(args,name)).resolve()) for name in ('project','base_work','base_results','work','results')}}
    scientific['contract_id'] = R.digest(scientific)
    return scientific


def configure(A, args):
    from types import SimpleNamespace
    # features read the frozen prepared directory; all new writes use explicit paths.
    A.configure(SimpleNamespace(work=args.base_work, results=args.base_results))
    old = [Path(args.base_work).resolve(), Path(args.base_results).resolve()]
    work, results = Path(args.work).resolve(), Path(args.results).resolve()
    if work == results:
        raise ValueError('New work and results directories must differ')
    for path in (work, results):
        if any(path == p or path.is_relative_to(p) for p in old):
            raise ValueError('New network paths must not overwrite or nest inside G5 data/results')


def save_contract(contract, parent, args):
    from final import runtime as R
    path = Path(args.results)/'experiment_contract.json'
    if path.exists() and read_json(path).get('contract_id') != contract['contract_id']:
        raise ValueError('Results belong to another network contract; use a new results directory')
    R.atomic_json(path, contract)
    # Explicit scientific input/training compatibility export for existing ablation comparison.
    R.atomic_json(Path(args.results)/'R1_reference_contract.json', parent)


class Tables:
    def __init__(self, A, args, parent, contract):
        self.A, self.args, self.parent, self.contract = A, args, parent, contract
        self.base, self.patches = {}, {}

    def get_base(self, role):
        from final.ablation_tables import DiskTable
        if role not in self.base:
            print(f'Verifying/reusing frozen R table {role}', flush=True)
            self.base[role] = DiskTable(base_table_path(self.args, self.parent, role))
        return self.base[role]

    def get(self, policy, role):
        if policy == 'R':
            return self.get_base(role)
        key = policy, role
        if key not in self.patches:
            from ni_sources import PolicyStore
            from ni_tables import build_patch_table
            base = self.get_base(role)
            path = Path(self.args.work)/'policy_patches'/self.contract['contract_id'][:16]/policy/role
            identity = {'contract_id':self.contract['contract_id'], 'policy':policy, 'role':role,
                        'parent_metadata_sha256':base.metadata['metadata_sha256']}
            print(f'Preparing/reusing {policy}/{role} compressed station patches ({len(base.keys)} sites)', flush=True)
            with self.A.process_lock(path/'builder.lock'):
                self.patches[key] = build_patch_table(path, base,
                    PolicyStore(policy, years=base.metadata['selected_years']), policy, identity)
        return self.patches[key]

    def close(self):
        for table in self.patches.values():
            table.close()
        for table in self.base.values():
            table.close()
        self.base.clear()
        self.patches.clear()


def prediction_identity(contract, condition, h):
    from final.runtime import digest
    return digest({'contract_id':contract['contract_id'], 'condition':condition, 'h':int(h), 'phase':'final'})


def prediction_path(args, condition, h):
    return Path(args.results)/'predictions'/f'{condition}__final__h{h}.parquet'


def valid_prediction(path, contract, condition, h):
    import pandas as pd
    marker = path.with_suffix('.complete.json')
    if not path.is_file() or not marker.is_file():
        return False
    info = read_json(marker)
    if info.get('identity') != prediction_identity(contract, condition, h) or info.get('sha256') != sha(path):
        raise ValueError(f'Prediction identity/checksum differs: {path}')
    frame = pd.read_parquet(path, columns=['station_key','time_kst','h','condition','phase','seed'])
    if (len(frame) != info.get('rows') or frame.duplicated().any() or set(frame.station_key) != set(contract['targets'])
            or not frame.h.eq(h).all() or not frame.condition.eq(condition).all()
            or not frame.phase.eq('final').all() or not frame.seed.eq(11).all()):
        raise ValueError(f'Completed prediction keys differ: {path}')
    return True


def save_prediction(frame, path, contract, condition, h, extra=None):
    from final import runtime as R
    frame = frame.copy(deep=False)
    frame['condition'], frame['group'], frame['h'], frame['phase'], frame['seed'] = condition, condition, h, 'final', 11
    frame['model'], frame['setting'], frame['domestic_policy'] = 'B_lgbm', 'wind_k64', condition[0]
    R.atomic_parquet(path, frame)
    R.atomic_json(path.with_suffix('.complete.json'), {'identity':prediction_identity(contract,condition,h),
        'contract_id':contract['contract_id'], 'sha256':sha(path), 'rows':len(frame), **(extra or {})})


def import_legacy(A, args, parent, contract, group, condition, horizons):
    import pandas as pd
    from final import runtime as R
    imported = set()
    for h in horizons:
        destination = prediction_path(args,condition,h)
        if valid_prediction(destination, contract, condition, h):
            imported.add(h)
            continue
        source = Path(args.base_results)/'predictions'/f'{group}__final__h{h}.parquet'
        identity = R.digest({'contract':parent['contract_id'], 'group':group, 'h':h, 'phase':'final'})
        if not A._complete_prediction(source,identity):
            continue
        marker = read_json(source.with_suffix('.complete.json'))
        if marker.get('contract_id') != parent['contract_id']:
            raise ValueError('Legacy prediction parent contract differs')
        frame = pd.read_parquet(source)
        if set(frame.station_key) != set(parent['targets']):
            raise ValueError('Legacy prediction target set differs')
        save_prediction(frame,destination,contract,condition,h,
            {'source':{'kind':'legacy_'+group,'path':str(source.resolve()),'sha256':sha(source)}, 'new_fit':False})
        print(f'Imported completed {group} as {condition} h={h}; no training',flush=True)
        imported.add(h)
    return imported


def import_external_r1(A, args, parent, contract, horizons):
    import pandas as pd
    import pyarrow.parquet as pq
    if not args.reference:
        return set()
    if not args.reference_manifest:
        raise ValueError('--reference requires --reference-manifest')
    A.reference_check(parent,args.reference_manifest)
    imported = set()
    for h in horizons:
        path = prediction_path(args,'R1',h)
        if valid_prediction(path,contract,'R1',h):
            imported.add(h)
            continue
        parts=[]
        for source in args.reference:
            names=set(pq.ParquetFile(source).schema_arrow.names)
            required={'station_key','time_kst','h','phase','seed','y','y_hat'}
            if not required<=names:
                raise ValueError(f'External R1 lacks explicit prediction identity/truth columns: {sorted(required-names)}')
            filters=[]
            filters.extend([('h','==',h),('phase','in',['final','test']),('seed','==',11)])
            frame=pd.read_parquet(source,filters=filters or None)
            if not frame.empty: parts.append(frame)
        if not parts:
            raise ValueError(f'External R1 has no final predictions for h={h}')
        frame=pd.concat(parts,ignore_index=True)
        if (set(frame.station_key)!=set(parent['targets']) or frame.duplicated(['station_key','time_kst']).any()
                or ('model' in frame and not frame.model.eq('B_lgbm').all())
                or ('setting' in frame and not frame.setting.eq('wind_k64').all())):
            raise ValueError('External R1 differs in targets/model/setting/keys')
        if 'y' not in frame:
            raise ValueError('External R1 must include actual y for truth-alignment verification')
        from final.ablation_evaluate import _normalise
        frame,excluded=_normalise(frame.assign(group='R1'),True)
        if not excluded.empty or not frame.h.eq(h).all() or not frame.seed.eq(11).all() or not frame.phase.eq('final').all():
            raise ValueError('External R1 contains invalid horizon/seed/year/time identities')
        g5=Path(args.base_results)/'predictions'/f'G5__final__h{h}.parquet'
        if g5.is_file():
            from ni_evaluate import _assert_truth
            original=pd.read_parquet(g5)
            _assert_truth(frame,original)
        save_prediction(frame,path,contract,'R1',h,{'source':{'kind':'external_reference',
            'manifest_sha256':sha(args.reference_manifest), 'files':{str(Path(p).resolve()):sha(p) for p in args.reference}},'new_fit':False})
        imported.add(h)
    return imported


def selected_rounds(path, contract, condition, h, columns):
    from final import runtime as R
    import lightgbm as lgb
    saved=read_json(path)
    checksum=saved.pop('sha256',None)
    if checksum!=R.digest(saved) or saved.get('contract_id')!=contract['contract_id'] or saved.get('condition')!=condition or saved.get('h')!=h or saved.get('columns')!=columns:
        raise ValueError(f'Selection identity/checksum differs: {path}')
    best=saved.get('best_iteration')
    if type(best) is not int or not 1<=best<=contract['max_rounds']:
        raise ValueError('Invalid selected boosting rounds')
    complete=path.parent/'complete.json'
    info=read_json(complete)
    fit_contract=read_json(path.parent/'contract.json')
    fit_id=fit_contract.get('identity',{})
    if (sha(complete)!=saved['fit_complete_sha256'] or info.get('model_sha256')!=sha(path.parent/'model.txt')
            or info.get('identity_digest')!=R.digest(fit_contract) or fit_contract.get('params')!=contract['params']
            or fit_contract.get('lightgbm')!=lgb.__version__ or info.get('best_iteration')!=best
            or fit_contract.get('total_rounds')!=contract['max_rounds'] or fit_contract.get('patience')!=contract['patience']
            or fit_id.get('contract_id')!=contract['contract_id'] or fit_id.get('condition')!=condition
            or fit_id.get('h')!=h or fit_id.get('role')!='tuning'
            or [f['name'] for f in fit_contract.get('features',[])]!=columns):
        raise ValueError('Selected tuning fit/model metadata differs')
    return best


def fit_condition(A, args, parent, contract, tables, condition, h):
    from final import runtime as R
    from final.ablation_groups import project_columns
    from final.ablation_checkpoint import fit_checked
    import pandas as pd
    path=prediction_path(args,condition,h)
    if valid_prediction(path,contract,condition,h):
        print(f'Reused completed {condition} h={h} final prediction',flush=True)
        return
    columns=contract['columns'] if condition.endswith('1') else project_columns(contract['columns'],'G5')
    categories=[c for c in columns if c in contract['categories']]
    policy=condition[0]
    fitdir=Path(args.results)/'fits'/condition/f'h{h}'
    selection=fitdir/'tuning'/'selection.json'
    if selection.is_file():
        best=selected_rounds(selection,contract,condition,h,columns)
        print(f'Reused validated rounds {condition} h={h}: {best}',flush=True)
    else:
        train,valid=tables.get(policy,'internal_train'),tables.get(policy,'internal_valid')
        ir,vr=train.rows(h,years=(2021,2022)),valid.rows(h,years=(2023,))
        print(f'Tuning {condition} h={h}: train={len(ir)} validation={len(vr)} features={len(columns)}',flush=True)
        model,info=fit_checked(train.sequence(ir,columns),train.labels(h,ir),contract['params'],fitdir/'tuning',
            {'contract_id':contract['contract_id'],'condition':condition,'h':h,'role':'tuning',
             'data':[train.metadata,valid.metadata]},contract['max_rounds'],valid_X=valid.sequence(vr,columns),
            valid_y=valid.labels(h,vr),valid_stations=valid.stations(vr),patience=contract['patience'],
            checkpoint_every=args.checkpoint_every,progress_every=args.progress_every,
            feature_names=columns,categorical_feature=categories,resume=args.resume_policy=='warm')
        best=int(info['best_iteration'])
        saved={'contract_id':contract['contract_id'],'condition':condition,'h':h,'columns':columns,
               'best_iteration':best,'fit_complete_sha256':sha(fitdir/'tuning'/'complete.json'),
               'resume_events':info.get('resume_events',[])}
        saved['sha256']=R.digest(saved)
        R.atomic_json(selection,saved)
        del model
        gc.collect()
    train=tables.get(policy,'outer')
    rows=train.rows(h,years=(2021,2022,2023))
    rounds=max(1,int(best*1.1))
    print(f'Fitting/reusing {condition} h={h} final: train={len(rows)} features={len(columns)} rounds={rounds}',flush=True)
    model,info=fit_checked(train.sequence(rows,columns),train.labels(h,rows),contract['params'],fitdir/'final',
        {'contract_id':contract['contract_id'],'condition':condition,'h':h,'role':'final',
         'table':train.metadata,'years':[2021,2022,2023],'validated_rounds':best},rounds,
        checkpoint_every=args.checkpoint_every,progress_every=args.progress_every,
        feature_names=columns,categorical_feature=categories,resume=args.resume_policy=='warm')
    evaluation=tables.get(policy,'evaluation')
    erows=evaluation.rows(h,years=(2024,),valid_label=False)
    times=evaluation.metadata_frame(erows).time_kst
    erows=erows[(times+pd.Timedelta(hours=h)).dt.year.eq(2024).to_numpy()]
    pred=A._prediction(model,evaluation,erows,columns,h,'final',condition)
    save_prediction(pred,path,contract,condition,h,{'rounds':rounds,'best_iteration':best,
        'model_file':str((fitdir/'final'/'model.txt').resolve()),'reused_model':info.get('reused',False),
        'resumed':info.get('resumed',False)})
    print(f'Completed {condition} h={h} final: predictions={len(pred)}; no external val fit',flush=True)
    del model,pred
    gc.collect()


def status(args, contract):
    completed=[]
    for condition in CONDITIONS:
        for h in HORIZONS:
            if valid_prediction(prediction_path(args,condition,h),contract,condition,h):
                completed.append([condition,h])
    partial=[]
    for path in sorted((Path(args.results)/'fits').glob('*/*/*/checkpoints/latest.json')):
        fit=path.parent.parent
        if not (fit/'complete.json').is_file():
            pointer=read_json(path)
            generation=pointer.get('generation','')
            if Path(generation).name!=generation:
                raise ValueError('Unsafe checkpoint generation')
            state=read_json(path.parent/(generation+'.state.json'))
            partial.append({'fit':str(fit.relative_to(args.results)),'iteration':state['rounds_completed']})
    value={'contract_id':contract['contract_id'],'completed_prediction_units':len(completed),
           'required_final_units':24,'all_six_conditions_complete':len(completed)==24,
           'completed':completed,'partial_fits':partial}
    print(json.dumps(value,ensure_ascii=False,indent=2),flush=True)
    return value


def check(args, parent, contract):
    from final import runtime as R
    import shutil
    available=shutil.disk_usage(Path(args.work).anchor).free
    result={'status':'contract_verified','parent_contract_id':parent['contract_id'],
            'new_contract_id':contract['contract_id'],'targets':64,'features':len(contract['columns']),
            'internal_train_sites':len(parent['split']['train_keys']),
            'internal_validation_sites':len(parent['split']['validation_keys']),
            'outer_train_sites':len(parent['split']['outer_train_keys']),
            'base_tables':'read-only; verified at use','policy_storage':'compressed changed-column patches',
            'source_data_copied':False,'external_val_fits':0,'new_fits_without_R1':32,
            'new_fits_if_own_R1':40,'free_disk_gb':round(available/1e9,2),
            'minimum_reserved_bytes':R.MIN_FREE_BYTES+R.DISK_MARGIN_BYTES}
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return result


def parser(A, project):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('check','pilot','run','analyze','status'))
    p.add_argument('--project',default=str(project))
    p.add_argument('--base-work',default=str(project/'work/targets64_ablation_v1'))
    p.add_argument('--base-results',default=str(project/'results/asos_lightgbm_targets64_ablation_v1'))
    p.add_argument('--work',default=str(project/'work/targets64_network_imbalance_v1'))
    p.add_argument('--results',default=str(project/'results/targets64_network_imbalance_v1'))
    p.add_argument('--roster',default=str(project/'cohorts/evaluation-subsets/targets64-final-20261213/target_keys64.json'))
    p.add_argument('--conditions',nargs='+',choices=CONDITIONS,default=list(CONDITIONS))
    p.add_argument('--horizons',nargs='+',type=int,choices=HORIZONS,default=list(HORIZONS))
    p.add_argument('--r1-mode',choices=('auto','own','wait'),default='auto')
    p.add_argument('--reference',nargs='+')
    p.add_argument('--reference-manifest')
    p.add_argument('--baseline',help='Optional fixed Local-Full A_idw/A_persist predictions')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--checkpoint-every',type=int,default=25)
    p.add_argument('--progress-every',type=int,default=25)
    p.add_argument('--resume-policy',choices=('warm','replay'),default='warm')
    p.add_argument('--n-boot',type=int,default=1000)
    p.add_argument('--pilot-target',default='KR:111274')
    p.add_argument('--pilot-origins',type=int,default=16)
    return p


def main(argv=None):
    sys.dont_write_bytecode=True
    early=argparse.ArgumentParser(add_help=False)
    early.add_argument('--project',default=str(Path.home()/'.codex/worktrees/targets64-ablation/TSA'))
    known,_=early.parse_known_args(argv)
    project=Path(known.project).resolve()
    try:
        verify_source(project)
        sys.path.insert(0,str(project))
        A=importlib.import_module('final.ablation')
        if Path(A.__file__).resolve()!=project/'final/ablation.py':
            raise ValueError('Another final package is already imported; start a fresh Python process')
        args=parser(A,project).parse_args(argv)
        if (args.threads<1 or args.checkpoint_every<1 or args.progress_every<0 or args.n_boot<0
                or args.pilot_origins<1 or len(set(args.conditions))!=len(args.conditions)
                or len(set(args.horizons))!=len(args.horizons)):
            raise ValueError('Invalid/duplicate runtime settings')
        configure(A,args)
        with ExitStack() as stack:
            # Never coexist with a mutating G5 run. Acquiring the original lock
            # does not modify prepared tables or experiment metadata.
            stack.enter_context(A.process_lock(Path(args.base_results)/'runner.lock'))
            if args.command not in ('check','status'):
                stack.enter_context(A.process_lock(Path(args.results)/'runner.lock'))
            parent=load_parent(A,args,full=args.command in ('run','pilot'))
            contract=make_contract(parent,args)
            if args.command=='check':
                check(args,parent,contract)
            elif args.command=='status':
                status(args,contract)
            elif args.command=='pilot':
                save_contract(contract,parent,args)
                pilot(A,args,parent,contract)
            elif args.command=='analyze':
                existing=read_json(Path(args.results)/'experiment_contract.json')
                if existing['contract_id']!=contract['contract_id']:
                    raise ValueError('Analysis contract differs')
                analyze(A,args,parent,contract)
            else:
                save_contract(contract,parent,args)
                run(A,args,parent,contract)
        return 0
    except KeyboardInterrupt:
        print('STOPPED: interrupted. Completed station patches/models/predictions and committed boost checkpoints are preserved. Rerun the same command.',flush=True)
        return 130
    except Exception as error:
        print(f'STOPPED: {type(error).__name__}: {error}',flush=True)
        runtime=sys.modules.get('final.runtime')
        return 3 if runtime is not None and isinstance(error,runtime.LowDiskSpace) else 1


# run/pilot/analyze/report are below to keep entrypoint setup independent of
# heavyweight data and optional prediction imports.


def run(A, args, parent, contract):
    required=set(args.conditions)
    if 'R0' in required:
        imported=import_legacy(A,args,parent,contract,'G5','R0',args.horizons)
        if len(imported)!=len(args.horizons):
            print('R0 reference not fully available yet. S/P training can proceed; comparison will record missing R0.',flush=True)
    if 'R1' in required and args.r1_mode!='own':
        if args.reference:
            try:
                import_external_r1(A,args,parent,contract,args.horizons)
            except (ValueError,FileNotFoundError) as error:
                from final import runtime as R
                R.atomic_json(Path(args.results)/'reference_audit.json',{'status':'external_reference_not_accepted',
                    'reason':str(error),'fallback':'same-split own R1 after S/P' if args.r1_mode=='auto' else 'pending_reference',
                    'scientific_contract_id':contract['contract_id']})
                print(f'External R1 not accepted: {error}. S/P continue; R1 policy={args.r1_mode}.',flush=True)
        else:
            import_legacy(A,args,parent,contract,'BASE','R1',args.horizons)
    tables=Tables(A,args,parent,contract)
    try:
        for condition in NEW_ORDER:
            if condition not in required:
                continue
            for h in args.horizons:
                fit_condition(A,args,parent,contract,tables,condition,h)
        if 'R1' in required:
            for h in args.horizons:
                if valid_prediction(prediction_path(args,'R1',h),contract,'R1',h):
                    continue
                if args.r1_mode=='wait':
                    print(f'R1 h={h} pending external reference (--r1-mode wait); other fits preserved',flush=True)
                else:
                    print(f'No compatible R1 h={h}; fitting same-split full-feature BASE. This also supports the completed ablation comparison.',flush=True)
                    fit_condition(A,args,parent,contract,tables,'R1',h)
    finally:
        tables.close()
        gc.collect()
    return analyze(A,args,parent,contract)


def pilot(A,args,parent,contract):
    """Bounded real-input feature audit, no model training or policy cache build."""
    from final import config as C, runtime as R
    from final.ablation_tables import _encode_station
    from ni_sources import PolicyStore, mutable_columns
    from final.ablation_tables import DiskTable
    import numpy as np
    import pandas as pd
    key=args.pilot_target
    if key not in parent['targets']:
        raise ValueError('Pilot target must belong to the approved final64')
    base=DiskTable(base_table_path(args,parent,'evaluation'))
    try:
        station=base.keys.index(key)
        per=int(base.metadata['rows_per_station'])
        local=np.flatnonzero(np.asarray(base.years[station*per:(station+1)*per])==2024)[:args.pilot_origins]
        rows=station*per+local
        origins=pd.DatetimeIndex(base.metadata_frame(rows).time_kst)
        original_origins=C.origins
        result={'status':'pilot_verified','target':key,'origins':len(origins),'training_started':False,
                'parent_contract_id':parent['contract_id'],'policy_checks':{}}
        for policy in ('S','P'):
            store=PolicyStore(policy,years=(2024,))
            C.origins=lambda:origins
            try:
                frame=store.get(key,exclude=(key,))
            finally:
                C.origins=original_origins
            X,Y,unknown,_=_encode_station(frame,origins,key,parent['columns'],parent['categories'],HORIZONS)
            if unknown:
                raise ValueError('Pilot encountered unknown category values')
            mutable=set(mutable_columns(policy,parent['columns']))
            protected=[i for i,c in enumerate(parent['columns']) if c not in mutable]
            expected=np.asarray(base.X[np.ix_(rows,protected)])
            if not np.array_equal(X[:,protected],expected,equal_nan=True) or not np.array_equal(Y,np.asarray(base.Y[rows]),equal_nan=True):
                raise ValueError(f'Pilot {policy} changed protected features or labels')
            diagnostics=store.last_diagnostics
            R.atomic_parquet(Path(args.results)/'pilot'/f'{policy}_diagnostics.parquet',diagnostics)
            info={'mutable_columns':len(mutable),'protected_columns':len(protected),
                  'protected_and_labels_identical':True,'r_sources_min':int(diagnostics.n_R.min()),
                  'r_sources_max':int(diagnostics.n_R.max())}
            if policy=='P':
                info['virtual_tokens_min']=int(diagnostics.n_P_groups.min())
                info['virtual_tokens_max']=int(diagnostics.n_P_groups.max())
            result['policy_checks'][policy]=info
        R.atomic_json(Path(args.results)/'pilot'/'pilot_report.json',result)
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
        return result
    finally:
        base.close()


def evaluation_diagnostics(args,contract):
    """Read a small final-year diagnostic row set; no model feature generation."""
    import pandas as pd
    from final import runtime as R
    from final.ablation_tables import DiskTable
    from ni_tables import _read_metadata as read_patch_metadata
    answer={}
    for policy in ('S','P'):
        root=Path(args.work)/'policy_patches'/contract['contract_id'][:16]/policy/'evaluation'
        if not (root/'metadata.json').is_file():
            continue
        record=read_patch_metadata(root/'metadata.json')
        if record['identity'].get('contract_id')!=contract['contract_id']:
            raise ValueError('Evaluation diagnostic patch contract differs')
        parts=[]
        for key in record['completed_keys']:
            entry=record['stations'][key]
            name=entry.get('diagnostics_file')
            if name:
                file=root/name
                if file.resolve().parent!=root.resolve() or sha(file)!=entry['diagnostics_sha256']:
                    raise ValueError('Evaluation diagnostic checksum differs')
                frame=pd.read_parquet(file)
                frame=frame.loc[pd.DatetimeIndex(frame.time_kst).year==2024]
                parts.append(frame)
        if parts:
            frame=pd.concat(parts,ignore_index=True)
            if frame.duplicated(['station_key','time_kst']).any():
                raise ValueError('Duplicate policy diagnostics')
            answer[policy]=frame
    # R wind is unchanged and n_R is captured by every policy generator.
    if 'S' in answer:
        answer['R']=answer['S']
    elif 'P' in answer:
        answer['R']=answer['P']
    return answer


def daily_pollution(args,parent):
    """Daily label-only strata from HOURLY observations, never 3-hour predictions."""
    from final import config as C, features as F, runtime as R
    import numpy as np
    import pandas as pd
    path=Path(args.results)/'diagnostics'/'target_daily_pm2024.parquet'
    marker=path.with_suffix('.complete.json')
    identity=R.digest({'panel':parent['input_sha256']['panel.npz'],'targets':parent['targets'],
                       'year':2024,'definition':'hourly_KST_mean_and_count'})
    if path.is_file() and marker.is_file():
        info=read_json(marker)
        if info.get('identity')!=identity or info.get('sha256')!=sha(path):
            raise ValueError('Daily pollution strata checksum/identity differs')
        return pd.read_parquet(path)
    keys,pm=F.panel()
    lookup={str(k):i for i,k in enumerate(keys)}
    hours=C.HOURS
    mask=np.asarray(hours.year==2024)
    dates=hours[mask].normalize()
    parts=[]
    for key in parent['targets']:
        if key not in lookup:
            raise ValueError(f'Target missing from original hourly panel: {key}')
        value=np.asarray(pm[mask,lookup[key]],float)
        value[~np.isfinite(value)]=np.nan
        daily=pd.Series(value,index=dates).groupby(level=0).agg(['mean','count']).reset_index()
        daily.columns=['date_kst','mean','valid_hours']
        daily['station_key']=key
        parts.append(daily)
    result=pd.concat(parts,ignore_index=True)
    R.atomic_parquet(path,result)
    R.atomic_json(marker,{'identity':identity,'sha256':sha(path)})
    return result


def analyze(A,args,parent,contract):
    from final import runtime as R
    import pandas as pd
    import pyarrow.parquet as pq
    from ni_evaluate import evaluate
    metadata_path=Path(args.roster).parent/'selected_targets64.csv'
    if not metadata_path.is_file():
        raise ValueError('selected_targets64.csv is needed for region/site diagnostics')
    metadata=pd.read_csv(metadata_path,dtype={'station_key':str})
    diagnostics=evaluation_diagnostics(args,contract)
    daily=daily_pollution(args,parent)
    diagnostic_summaries=[]
    for policy in ('S','P'):
        if policy not in diagnostics:
            continue
        frame=diagnostics[policy]
        R.atomic_parquet(Path(args.results)/'diagnostics'/f'evaluation_source_{policy}.parquet',frame)
        numeric=[c for c in ('n_R','n_policy','n_removed','n_tokens','n_active_groups','n_singleton_groups',
                             'n_P_groups','valid_R_l0','valid_policy_l0','valid_R_l1','valid_policy_l1',
                             'valid_R_l3','valid_policy_l3','valid_R_l6','valid_policy_l6') if c in frame]
        if numeric:
            summary=frame.groupby('station_key',sort=True)[numeric].mean().reset_index()
            summary['policy']=policy
            summary['n_origins']=frame.groupby('station_key').size().reindex(summary.station_key).to_numpy()
            diagnostic_summaries.append(summary)
    if diagnostic_summaries:
        R.atomic_csv(Path(args.results)/'diagnostics'/'source_counts_station_mean.csv',
                     pd.concat(diagnostic_summaries,ignore_index=True),index=False,encoding='utf-8-sig')
    summaries={}
    units=[]
    for h in HORIZONS:
        frames={}
        for condition in CONDITIONS:
            path=prediction_path(args,condition,h)
            if valid_prediction(path,contract,condition,h):
                frames[condition]=pd.read_parquet(path)
                units.append([condition,h])
        if not frames:
            continue
        baseline=None
        if args.baseline:
            names=set(pq.ParquetFile(args.baseline).schema_arrow.names)
            filters=[]
            if 'h' in names:filters.append(('h','==',h))
            if 'phase' in names:filters.append(('phase','in',['final','test']))
            baseline=pd.read_parquet(args.baseline,filters=filters or None)
        result=evaluate(frames,targets=parent['targets'],metadata=metadata,n_boot=args.n_boot,
                        seed=11,diagnostics=diagnostics,daily_pollution=daily,baseline=baseline)
        for name,frame in result.items():
            summaries.setdefault(name,[]).append(frame)
        del frames,baseline,result
        gc.collect()
    output={name:pd.concat(values,ignore_index=True) for name,values in summaries.items()}
    outdir=Path(args.results)/'analysis'
    outdir.mkdir(parents=True,exist_ok=True)
    for name,table in output.items():
        R.atomic_csv(outdir/f'{name}.csv',table,index=False,encoding='utf-8-sig')
    expected={(c,h) for c in CONDITIONS for h in HORIZONS}
    done={tuple(p) for p in units}
    status={'version':VERSION,'contract_id':contract['contract_id'],
            'all_six_conditions_complete':expected<=done,'final_prediction_units':len(done),
            'required_final_prediction_units':24,'new_policy_prediction_units':sum(c[0] in ('S','P') for c,h in done),
            'missing_units':[list(p) for p in sorted(expected-done)],
            'bootstrap_replicates':args.n_boot,'external_val_required':False,
            'status':'complete' if expected<=done else 'partial_or_pending_reference',
            'reference_parent_contract_id':parent['contract_id']}
    R.atomic_json(outdir/'analysis_manifest.json',status)
    render_report(output,outdir,status)
    display={k:v for k,v in status.items() if k!='missing_units'}
    display['missing_unit_count']=len(status['missing_units'])
    print(json.dumps(display,ensure_ascii=False,indent=2),flush=True)
    return status


def render_report(output,outdir,status):
    from final import runtime as R
    from html import escape
    sections=['<!doctype html><html lang="ko"><meta charset="utf-8"><title>국내외 입력 관측망</title>',
        '<style>body{font-family:system-ui;max-width:1200px;margin:30px auto;padding:0 20px}table{border-collapse:collapse}th,td{padding:5px;border:1px solid #ddd}img{max-width:100%}</style>',
        '<h1>64곳 국내외 입력 관측망 여섯 조건</h1>',
        f'<p>완료 최종 예측: {status["final_prediction_units"]}/24. 상태: {escape(status["status"])}.</p>',
        '<p>ΔCN은 중국 없음 MAE − 중국 포함 MAE이며 양수는 이득입니다. I_source/I_pool의 양수는 R보다 해당 정책에서 중국의 추가 이득이 큼을 뜻합니다.</p>',
        '<p>중국의 추가 이득과 최종 정확도 개선은 다릅니다. S는 입력 예산, P는 같은 물리 source의 집계 방식 민감도이며 인과적 오염원 기여가 아닙니다.</p>']
    for name,frame in output.items():
        sections.append(f'<h2>{escape(name)}</h2><p><a href="{name}.csv">전체 CSV</a> ({len(frame)}행)</p>')
        if not frame.empty:
            part=frame
            if 'aggregation_level' in part:
                part=part.loc[part.aggregation_level.eq('all_targets')]
            if 'season_scheme' in part:
                part=part.loc[part.season_scheme.eq('annual')]
            if 'stratum' in part:
                part=part.loc[part.stratum.eq('all')]
            if 'filter_name' in part:
                part=part.loc[part.filter_name.eq('all')]
            if not part.empty:
                sections.append(part.head(80).to_html(index=False,escape=True,float_format=lambda x:f'{x:.4f}'))
            # Compact scientific SVGs for each explicit scalar contrast table.
            value_col=next((c for c in ('estimate','mae','delta_cn','cn_gain','interaction','cost_mae','mae_skill_pct') if c in part),None)
            index_col=next((c for c in ('condition','contrast','policy') if c in part),None)
            if value_col and index_col and 'h' in part and not part.empty and not part.duplicated([index_col,'h']).any():
                matrix=part.pivot(index=index_col,columns='h',values=value_col).reindex(columns=list(HORIZONS))
                import numpy as np
                finite=np.abs(matrix.to_numpy(float));finite=finite[np.isfinite(finite)]
                bound=float(finite.max()) if len(finite) and finite.max()>0 else 1.
                svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 {100+45*len(matrix)}"><rect width="100%" height="100%" fill="white"/>',f'<text x="12" y="25" font-family="sans-serif">{escape(name)}: {escape(value_col)}</text>']
                for j,h in enumerate(HORIZONS):svg.append(f'<text x="{245+j*110}" y="58" font-family="sans-serif">h={h}</text>')
                for i,(label,row) in enumerate(matrix.iterrows()):
                    y=75+i*45
                    svg.append(f'<text x="10" y="{y+26}" font-family="sans-serif">{escape(str(label))}</text>')
                    for j,v in enumerate(row):
                        ratio=min(1.,abs(float(v))/bound) if np.isfinite(v) else 0.
                        a=int(248-135*ratio)
                        color=f'rgb(250,{a},{a})' if v>=0 else f'rgb({a},{a},250)'
                        label_value=f'{v:+.3f}' if np.isfinite(v) else 'NA'
                        svg.append(f'<rect x="{210+j*110}" y="{y}" width="106" height="41" fill="{color}"/><text x="{230+j*110}" y="{y+26}" font-family="sans-serif">{label_value}</text>')
                svg.append('</svg>')
                file=f'{name}_annual.svg'
                R.atomic_bytes(outdir/file,'\n'.join(svg).encode())
                sections.append(f'<img src="{file}" alt="{escape(name)}">')
    sections.append('<p>CI는 고정 지점·학습된 모델의 실제 날짜 7일 블록 재표집에 따른 점별 구간입니다. 학습 변동과 다중비교 보정을 포함하지 않습니다.</p></html>')
    R.atomic_bytes(outdir/'index.html','\n'.join(sections).encode('utf-8'))
    md=('# 국내외 입력 관측망 여섯 조건 결과\n\n'
        f"완료: {status['final_prediction_units']}/24; `{status['status']}`.\n\n"
        'R0는 완료 G5 재사용, R1은 호환 참조 또는 동일 분할의 자체 전체 피처 모델입니다. '
        'S는 원래 Wind-K64 순위의 앞32, P는 같은 source의 군집 평균입니다.\n\n'
        'ΔCN = 중국 없음 MAE − 중국 포함 MAE. 양수는 중국의 추가 이득입니다. '
        'I_source/I_pool은 관련 네 방법 공통 사례의 이득 차이입니다. '
        '중국 이득 증가가 전체 정확도 개선을 뜻하지 않으므로 정책 비용도 보세요.\n\n'
        '상세 결과는 index.html과 전체 CSV를 확인해주세요. 연간·계절·바람·고농도와 '
        '실제 source 축소·가상 집계 진단을 함께 해석해야 합니다.\n\n'
        '점별 날짜 CI는 고정 모델·지점의 날짜 변동만 반영합니다. '
        '관측망 개수의 순수 인과효과나 물리적 오염원 기여로 해석하지 않습니다.\n')
    findings=[]
    for name in ('cn_gains','interactions','policy_costs'):
        frame=output.get(name)
        if frame is None or frame.empty:
            continue
        part=frame.loc[frame.aggregation_level.eq('all_targets') & frame.season_scheme.eq('annual') & frame.filter_name.eq('all')]
        value_name={'cn_gains':'delta_cn','interactions':'interaction','policy_costs':'cost_mae'}[name]
        for _,row in part.iterrows():
            value=row.get(value_name)
            lo,hi=row.get(value_name+'_ci_lo'),row.get(value_name+'_ci_hi')
            findings.append({'table':name,'contrast':row['contrast'],'h':int(row['h']),
                             'estimate':value,'ci_lo':lo,'ci_hi':hi,
                             'n_stations_valid':row.get('n_stations_valid'),'n_common':row.get('n_common'),
                             'ci_status':row.get('ci_status')})
    if findings:
        import pandas as pd
        facts=pd.DataFrame(findings)
        R.atomic_csv(outdir/'annual_key_findings.csv',facts,index=False,encoding='utf-8-sig')
        md+='\n## 연간 전체 평가 지점의 대응 비교\n\n'
        md+='| 비교 | 지평 | 추정값 (µg/m³) | 95% CI | 유효 지점 | 공통 사례 |\n|---|---:|---:|---|---:|---:|\n'
        import numpy as np
        for row in findings:
            value=row['estimate']
            label=f'{value:+.4f}' if np.isfinite(value) else 'NA'
            lo,hi=row['ci_lo'],row['ci_hi']
            interval=f'[{lo:+.4f}, {hi:+.4f}]' if lo is not None and hi is not None and np.isfinite(lo) and np.isfinite(hi) else str(row['ci_status'])
            md+=f"| {row['contrast']} | {row['h']} | {label} | {interval} | {row['n_stations_valid']} | {row['n_common']} |\n"
        md+='\ncn_*의 양수는 중국 추가 이득, I_*의 양수는 R64보다 큰 중국 추가 이득, cost_*의 양수는 R64보다 오차 증가입니다. 각 비교의 공통 표본을 구분해 해석해주세요.\n'
        md+='\n## 후속 검토 후보\n\n'
        md+='- 입력 예산 감소 효과가 있다면 별도의 공간 층화 부분망 반복으로 선택 정책 민감도를 확인합니다. 추가 재학습이 필요하며 자동 실행하지 않습니다.\n'
        md+='- 집계 비용이 크다면 군집 내부 농도 차이와 고농도 조건을 대조해 평균화의 영향을 진단합니다. 현재 진단·예측으로 먼저 확인할 수 있습니다.\n'
        md+='- 계절별 이득 방향이 다르면 같은 모델의 지역·계절별 SHAP과 피처 제거 결과를 연결합니다. SHAP은 원시 예측의 기여이며 물리적 인과효과와 구분합니다.\n'
    R.atomic_bytes(outdir/'NETWORK_IMBALANCE_RESULTS.md',md.encode('utf-8'))
