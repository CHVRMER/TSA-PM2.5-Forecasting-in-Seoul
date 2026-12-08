"""Offline common-model result bundles stay separate from LOSO."""
import json
from pathlib import Path
import unittest
import zipfile

import pandas as pd

from final.common_protocol import DEFAULT_TARGETS, DESIGN
from final.test_dcrnn_result_export import ResultExportTests
from scripts import export_dcrnn_results as X


class CommonExportTests(unittest.TestCase):
    def setUp(self):ResultExportTests.setUp(self)
    def test_common_export_has_training_scope_target_only_evaluation_and_distinct_paths(self):
        targets=list(DEFAULT_TARGETS)
        for phase in ('val','final'):
            for setting in ('full','nearest_k64','wind_k64'):
                path=X.E.out_path('D',setting,'common',phase,'loso',targets=targets)
                rows=[dict(station_key=k,time_kst=pd.Timestamp('2023-01-01' if phase=='val' else '2024-01-01',tz='Asia/Seoul'),
                           h=h,y_hat=11.,setting=setting,phase=phase,seed=11,model='D_dcrnn',scheme='common',scenario='loso')
                      for k in targets for h in X.C.HORIZONS]
                pd.DataFrame(rows).to_parquet(path,index=False)
        receipt=X.export_results(64,targets=targets,scheme='common')
        self.assertTrue(Path(receipt['path']).name.startswith('DCRNN_Common12_K64_'))
        self.assertIn('/exports/common/k64/',receipt['remote'])
        with zipfile.ZipFile(receipt['path']) as archive:
            manifest=json.loads(archive.read('manifest.json'))
            self.assertEqual(manifest['scheme'],'common')
            self.assertEqual(manifest['experiment_design'],DESIGN)
            self.assertEqual(set(manifest['training_excluded_targets']),set(targets))
            self.assertEqual(manifest['evaluation_exclusion'],'current_target_only')
        with self.assertRaises(FileNotFoundError):X.export_results(64,targets=targets,scheme='loso')
    def test_common_export_rejects_wrong_target_count(self):
        with self.assertRaises(ValueError):X.export_results(64,targets=['KR:111274'],scheme='common')


if __name__=='__main__':unittest.main()
