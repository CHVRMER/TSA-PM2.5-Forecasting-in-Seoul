"""Release only completed internal-screening feature pairs in an owned Optimized work tree."""
import json
from pathlib import Path
import stat

from final import config as C, features as F
from final.runtime import digest, file_hash


def release_internal_features(store, manifest, held, validation_path, drive):
    """Keep every outer-train/evaluation cache, even when it is also an inner cache.

    The stopping choice must already be persisted and a verified Drive backup
    must succeed before the first unlink. Derived cache removal changes neither
    training mathematics/RNG nor prepared inputs, saved weights or predictions.
    """
    work = Path(C.WORK)
    marker = work / '.optimized_work_owner.json'
    if work.is_symlink() or not marker.is_file() or marker.is_symlink():
        raise ValueError('Internal cache release requires an owned separate Optimized work tree')
    owner = json.loads(marker.read_text(encoding='utf-8'))
    if owner.get('schema') != 'dcrnn-optimized-work-v1' or owner.get('purpose') != 'optimized-common12':
        raise ValueError('Unexpected Optimized cache owner')
    source = Path(owner['source_work']).resolve()
    resolved = work.resolve()
    if source == resolved or source in resolved.parents or resolved in source.parents:
        raise ValueError('Original and Optimized work trees must be separate')
    base = work / 'features'
    path = Path(store.dir)
    if (store.method != 'optimized' or type(store.horizon) is not int
            or store.horizon not in C.HORIZONS or type(store.k) is not int or store.k < 1
            or base.is_symlink() or path.is_symlink()
            or path.resolve().parent != base.resolve()
            or path.name != f'optimized_k{store.k}_h{store.horizon}_{store.fingerprint}'):
        raise ValueError('Refusing cache release outside the exact Optimized policy/horizon')
    validation_path = Path(validation_path)
    if (validation_path.is_symlink() or not validation_path.is_file()
            or not validation_path.name.startswith('validation_')
            or (Path(C.RESULTS)/'checkpoints').resolve() not in validation_path.resolve().parents):
        raise ValueError('A persisted internal epoch selection is required')
    selected = json.loads(validation_path.read_text(encoding='utf-8'))
    if (type(selected.get('epochs')) is not int or selected['epochs'] < 1
            or digest(selected.get('internal_validation')) != digest(manifest)):
        raise ValueError('Persisted internal selection does not match the cache split')
    train, valid, excluded = (set(manifest[key]) for key in ('train_keys','validation_keys','excluded'))
    if (not train or not valid or train & valid or train & excluded or not valid <= excluded
            or not set(held) <= excluded or manifest.get('train_years') != [2021,2022]
            or manifest.get('validation_year') != 2023):
        raise ValueError('Invalid internal development split')
    protected = {store.path_for(key, held) for key in F.train_targets(held)}
    protected.update(store.path_for(key, {key}) for key in held)
    internal = {store.path_for(key, manifest['excluded']) for key in train | valid}
    files = set()
    for candidate in internal - protected:
        for file in (candidate, candidate.with_suffix('.sel.npy')):
            if file.is_symlink() or file.resolve().parent != path.resolve():
                raise ValueError('Unsafe internal cache member; nothing deleted')
            if file.exists():
                if not stat.S_ISREG(file.stat().st_mode):
                    raise ValueError('Internal cache member is not a normal file')
                files.add(file)
    if drive is None:
        raise ValueError('Verified Drive backup is required before internal cache release')
    receipt = drive.backup('internal selection before cache release')
    if not isinstance(receipt, dict) or receipt.get('status') != 'verified':
        raise RuntimeError('Internal cache release requires a verified Drive backup')
    size = sum(file.stat().st_size for file in files)
    for file in sorted(files):
        file.unlink()
    print(f'Optimized internal-only cache released: h={store.horizon}; files={len(files)}; GiB={size/1024**3:.3f}', flush=True)
    return dict(files=len(files),bytes=size,validation_sha256=file_hash(validation_path),drive=receipt)
