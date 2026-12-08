"""Keep the published twelve-site selection consistent with code and frozen sources."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from final import config as C
from final.common_protocol import DEFAULT_TARGETS


class EvaluationSubsetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo=Path(__file__).resolve().parents[1]
        cls.folder=cls.repo/'cohorts/evaluation-subsets/common12-gangdong-20261208'
        cls.csv=cls.folder/'evaluation_targets_12.csv'
        cls.selected=pd.read_csv(cls.csv)
        cls.manifest=json.loads((cls.folder/'selection_manifest.json').read_text(encoding='utf-8'))
        cls.parent=pd.read_csv(cls.repo/'cohorts/pre2024-station-cohort-v1/evaluation_targets_kr.csv')

    def test_unique_code_list_matches_defaults_without_redrawing_parent(self):
        keys=self.selected.station_key.tolist()
        self.assertEqual(len(keys),12)
        self.assertEqual(len(set(keys)),12)
        self.assertEqual(set(keys),set(DEFAULT_TARGETS))
        self.assertEqual(keys,self.manifest['station_keys'])
        self.assertTrue(set(keys)<=set(self.parent.station_key))
        self.assertEqual(len(self.parent),120)
        self.assertEqual(C.N_TARGETS,120)
        self.assertIn('KR:111274',keys)
        self.assertNotIn('KR:111151',keys)

    def test_region_density_and_coast_coverage(self):
        self.assertEqual(self.selected.region_ko.value_counts().to_dict(),
                         {'수도권':3,'충청':2,'강원':2,'호남':2,'영남':2,'제주':1})
        self.assertEqual(self.selected.density_ko.value_counts().to_dict(),{'희소':5,'밀집':4,'보통':3})
        self.assertEqual(self.selected.shore_ko.value_counts().to_dict(),{'내륙':6,'해안':6})
        self.assertTrue((self.selected.shore_ko.eq('해안')==self.selected.coast_km.le(10)).all())

    def test_metadata_matches_pre2024_parent_and_static_terrain(self):
        parent=self.parent.set_index('station_key').loc[self.selected.station_key]
        for field in ('station_name','sido','city','cohort_id'):
            self.assertEqual(self.selected[field].tolist(),parent[field].tolist())
        for field in ('lon','lat','n20'):
            np.testing.assert_allclose(self.selected[field],parent[field],rtol=0,atol=1e-10)
        tiers=parent.density_tier.map({'dense':'밀집','normal':'보통','sparse':'희소'}).tolist()
        self.assertEqual(self.selected.density_ko.tolist(),tiers)
        terrain=pd.read_parquet(self.repo/'datasets/station_static/terrain_station_kr.parquet').set_index('station_key')
        np.testing.assert_allclose(self.selected.coast_km,terrain.loc[self.selected.station_key,'coast_km'],rtol=0,atol=1e-10)

    def test_manifest_hashes_and_provenance(self):
        self.assertEqual(hashlib.sha256(self.csv.read_bytes()).hexdigest(),self.manifest['csv']['sha256'])
        for name,expected in self.manifest['sources'].items():
            self.assertEqual(hashlib.sha256((self.repo/name).read_bytes()).hexdigest(),expected,name)
        self.assertEqual(set(self.selected.cohort_id),{self.manifest['parent_cohort_id']})
        self.assertIs(self.manifest['prediction_performance_used'],False)
        self.assertIs(self.manifest['year_2024_used_for_selection'],False)
        self.assertIs(self.manifest['parent_artifacts_modified'],False)


if __name__=='__main__':unittest.main()
