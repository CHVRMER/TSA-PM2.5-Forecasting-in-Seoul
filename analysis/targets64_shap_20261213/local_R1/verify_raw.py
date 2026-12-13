"""Verify the published R1 SHAP files with Python 3.9+ (standard library only)."""
from hashlib import sha256
from pathlib import Path
import json

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'raw_artifact_manifest.json').read_text(encoding='utf-8'))
items = manifest['files']
if len(items) != manifest['total_files'] or len({i['path'] for i in items}) != 516:
    raise SystemExit('Missing or duplicate entries in manifest')
if sum(i['bytes'] for i in items) != manifest['total_bytes']:
    raise SystemExit('Total size mismatch in manifest')
bad = []
for item in items:
    path = (root / item['path']).resolve()
    if root not in path.parents or not path.is_file() or path.stat().st_size != item['bytes']:
        bad.append(item['path'])
        continue
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    if digest.hexdigest() != item['sha256']:
        bad.append(item['path'])
if bad:
    raise SystemExit('Missing or damaged files:\n' + '\n'.join(bad))
print('Verified', len(items), 'files,', manifest['total_bytes'], 'bytes')
