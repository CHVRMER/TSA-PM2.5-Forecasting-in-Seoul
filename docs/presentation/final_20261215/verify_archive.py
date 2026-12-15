"""Read-only SHA-256 and structure checks for this presentation publication."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile
import xml.etree.ElementTree as ET


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b''):
            result.update(chunk)
    return result.hexdigest()


def verify(root):
    repo = root.parents[2]
    manifest = json.loads((root/'archive_manifest.json').read_text(encoding='utf-8'))
    checked = []
    for row in manifest['published_files']:
        relative = Path(row['path'])
        assert not relative.is_absolute() and '..' not in relative.parts, row['path']
        assert relative.parts[0] in {'docs','analysis'}, row['path']
        assert 'service' not in relative.parts, row['path']
        path = repo/relative
        assert path.is_file(), row['path']
        assert path.stat().st_size == row['bytes'], row['path']
        assert sha(path) == row['sha256'], row['path']
        if path.suffix == '.svg':
            ET.parse(path)
        checked.append(row['path'])
    analysis = repo/'analysis/targets64_wind_distance_shap_20261215'
    complete = json.loads((analysis/'results/COMPLETE.json').read_text(encoding='utf-8'))
    contract = json.loads((analysis/'results/contract.json').read_text(encoding='utf-8'))
    assert complete['status']=='complete' and complete['n_sites']==64
    assert complete['rows']==700568 and complete['n_boot']==1000
    assert complete['horizons']==[0,3,6,12]
    for name, expected in complete['outputs'].items():
        assert sha(analysis/'results'/name)==expected, name
    assert sha(analysis/'source/wind_distance_shap.py')==contract['code_sha256']
    decks = [p for p in checked if p.endswith('.pptx')]
    assert decks == ['docs/presentation/final_20261215/TEAM06 Final sample.pptx']
    deck = repo/decks[0]
    with zipfile.ZipFile(deck) as z:
        assert z.testzip() is None
        presentation=ET.fromstring(z.read('ppt/presentation.xml'))
        ns={'p':'http://schemas.openxmlformats.org/presentationml/2006/main'}
        assert len(presentation.find('p:sldIdLst',ns))==44
    return {'status':'verified','published_files':len(checked),
            'wind_output_hashes':len(complete['outputs']),
            'original_wind_code_hash_preserved':True,
            'final_deck':deck.name,'final_deck_sha256':sha(deck),
            'local_service_files_in_publication':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--report',type=Path)
    args=parser.parse_args()
    report=verify(Path(__file__).resolve().parent)
    if args.report:
        args.report.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
