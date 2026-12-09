"""Restore only verified, completed A/B/s08 units across deployment paths.

Core source and prepared-input bytes must match. No feature/cache signature guard
is disabled. Graph weights and unfinished tree training are not imported.
"""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import os
import zipfile

HEX = re.compile(r'[0-9a-f]{64}')
RULE_FILES = {'optimal_groups.parquet','optimization_manifest.json','shap_groups.parquet'}

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def safe_name(name):
    p=PurePosixPath(name)
    if not name or p.is_absolute() or '\\' in name or any(part in ('..','.') for part in name.split('/')):
        raise ValueError('Unsafe archive member')
    return p

def validate_archive(path, expected):
    if path.stat().st_size!=expected['bytes'] or sha256(path)!=expected['sha256']:
        raise ValueError('Archive size/SHA-256 mismatch: '+path.name)
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):raise ValueError('Duplicate archive member')
        for info in z.infolist():
            safe_name(info.filename)
            if info.is_dir() or stat.S_ISLNK(info.external_attr>>16):raise ValueError('Archive contains directory/link')
        if z.testzip() is not None:raise ValueError('Corrupt ZIP archive')
    return names

def verify_prepared(directory, expected):
    for name, info in expected.items():
        safe_name(name)
        if len(PurePosixPath(name).parts)!=1:raise ValueError('Invalid prepared filename')
        p=directory/name
        if not p.is_file() or p.is_symlink() or p.stat().st_size!=info['bytes'] or sha256(p)!=info['sha256']:
            raise ValueError('Prepared input differs: '+name)

def require_empty(directory):
    if directory.is_symlink() or (directory.exists() and (not directory.is_dir() or any(directory.iterdir()))):
        raise ValueError('Destination must be new or empty: '+str(directory))

def restore(args):
    repo=Path(__file__).resolve().parents[1]
    bundle=args.bundle.resolve()
    snap=json.loads((bundle/'snapshot.json').read_text())
    if snap.get('schema')!='tsa-lightgbm-portable-handoff-v1':raise ValueError('Unsupported snapshot')
    state=bundle/snap['archives']['state']['filename']
    state_names=validate_archive(state,snap['archives']['state'])
    input_names=validate_archive(args.prepared_inputs,snap['archives']['prepared_inputs'])
    if set(input_names)!=set(snap['work_inputs']):raise ValueError('Prepared archive member set mismatch')
    for package,version in snap['environment'].items():
        if metadata.version(package)!=version:raise ValueError('Install requirements-handoff.txt; package differs: '+package)
    for name,digest in snap['source_files'].items():
        safe_name(name)
        if sha256(repo/name)!=digest:raise ValueError('Source differs: '+name)
    args.work=args.work.resolve();args.results=args.results.resolve()
    if args.work==args.results:raise ValueError('Work and results directories must differ')
    # All safety checks before any destination writes.
    if not args.verify_only:
        require_empty(args.work);require_empty(args.results)
    os.environ.update(TSA_WORK=str(args.work),TSA_RESULTS=str(args.results),TSA_HORIZONS='0,3,6,12')
    for key in ['TSA_DATA','TSA_ASOS','TSA_ASOS_META','TSA_COHORT','TSA_DEM','TSA_LC','TSA_COAST']:os.environ.pop(key,None)
    sys.path.insert(0,str(repo))
    from final import runtime as R,features as F,config as C
    if R.code_fingerprint()!=snap['source_runtime_code_fingerprint']:raise ValueError('Runtime source fingerprint mismatch')
    if args.verify_only:
        print('Archives, source hashes and package versions verified; no files restored.')
        return
    R.ensure_disk_space(args.work,sum(v['bytes'] for v in snap['work_inputs'].values())+state.stat().st_size)
    args.work.mkdir(parents=True,exist_ok=True);args.results.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.prepared_inputs) as z:
        for name in input_names:
            with z.open(name) as src,R.atomic_output(args.work/name,expected_bytes=z.getinfo(name).file_size) as dst:
                shutil.copyfileobj(src,dst,1024*1024)
    verify_prepared(args.work,snap['work_inputs'])
    # Preserve rule and aggregate bytes. Rebind only completed-unit manifests below.
    with zipfile.ZipFile(state) as z:
        manifests={}
        for name in state_names:
            p=safe_name(name)
            if name in RULE_FILES or (len(p.parts)==2 and p.parts[0]=='predictions' and p.suffix=='.parquet'):
                R.atomic_bytes(args.results/name,z.read(name))
            elif len(p.parts)==3 and p.parts[0]=='checkpoints' and p.name=='manifest.json':
                manifests[p.parts[1]]=json.loads(z.read(name))
            elif not (len(p.parts)==3 and p.parts[0]=='checkpoints' and p.suffix in ('.json','.parquet')):
                raise ValueError('Unexpected state archive member: '+name)
        from final.resume_compat import _valid_predictions
        import pandas as pd
        import io
        imported=[];validation_count=0
        for root,old in manifests.items():
            old_signature=R.digest(old)
            if root!=old_signature[:20] or old.get('code')!=R.code_fingerprint() or old.get('pipeline')!=C.PIPELINE_VERSION:
                raise ValueError('Source checkpoint context mismatch')
            if old.get('task')!='s08' and old.get('model') not in ('A','B'):raise ValueError('Only A/B/s08 supported')
            if old.get('horizons')!=list(C.HORIZONS):raise ValueError('Horizon mismatch')
            context={k:v for k,v in old.items() if k not in ('code','features','pipeline')}
            cache=R.RunCache(context,resume=True)
            expected={**old,'features':F.inputs_fingerprint(old.get('method')=='optimized')}
            if cache.context!=expected:raise ValueError('Context change beyond verified input path relocation')
            for name in state_names:
                p=safe_name(name)
                if len(p.parts)!=3 or p.parts[:2]!=('checkpoints',root) or p.suffix!='.json' or p.name=='manifest.json':continue
                raw=z.read(name);info=json.loads(raw)
                if p.name.startswith('validation_'):
                    if not HEX.fullmatch(p.stem.removeprefix('validation_')):raise ValueError('Invalid validation filename')
                    if old.get('model')=='B' and (not info.get('rounds') or not all(int(v)>0 for v in info['rounds'].values())):
                        raise ValueError('Invalid validated rounds')
                    R.atomic_bytes(cache.root/p.name,raw);validation_count+=1;continue
                unit=info.get('unit')
                if not isinstance(unit,dict) or p.stem!=R.digest(unit) or info.get('signature')!=old_signature:raise ValueError('Invalid source unit identity')
                pred_name=str(p.with_suffix('.parquet'));data=z.read(pred_name)
                if hashlib.sha256(data).hexdigest()!=info.get('sha256'):raise ValueError('Prediction SHA mismatch')
                frame=pd.read_parquet(io.BytesIO(data))
                if len(frame)!=info.get('rows'):raise ValueError('Prediction row count mismatch')
                if old.get('task')=='s08':
                    if unit.get('h') not in C.HORIZONS:raise ValueError('Invalid screening horizon')
                elif not _valid_predictions(frame,old,unit):raise ValueError('Prediction semantics mismatch')
                R.atomic_bytes(cache.root/p.with_suffix('.parquet').name,data)
                rewritten={**info,'signature':cache.signature,'handoff_import':{'source_signature':old_signature,'snapshot':snap['snapshot_started_at'],'prepared_input_bytes_verified':True}}
                R.atomic_json(cache.root/p.name,rewritten)
                if cache.load(unit) is None:raise ValueError('Restored unit failed ordinary RunCache validation')
                imported.append({'old_root':root,'new_root':cache.root.name,'unit':unit})
        R.atomic_json(args.results/'handoff_restore_receipt.json',{'snapshot':snap['snapshot_started_at'],'source_code':R.code_fingerprint(),'imported_units':imported,'validation_records':validation_count,'inputs_verified':snap['work_inputs']})
    print(f'Restored {len(imported)} completed units and {validation_count} validated-round records.')
    print('Original signature guards remain enabled. Feature caches regenerate at the new location.')


def main():
    repo=Path(__file__).resolve().parents[1]
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle',type=Path,default=repo/'handoff/lightgbm_20261210')
    ap.add_argument('--prepared-inputs',type=Path,required=True)
    ap.add_argument('--work',type=Path,default=repo/'work/asos_lightgbm_handoff_20261210')
    ap.add_argument('--results',type=Path,default=repo/'results/asos_lightgbm_handoff_20261210')
    ap.add_argument('--verify-only',action='store_true')
    args=ap.parse_args()
    try:restore(args)
    except (OSError,ValueError,KeyError,zipfile.BadZipFile) as error:
        print('RESTORE STOPPED: '+str(error),file=sys.stderr)
        return 2
    return 0

if __name__=='__main__':raise SystemExit(main())
