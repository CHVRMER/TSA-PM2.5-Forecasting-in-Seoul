"""K64 policy dispatch and underfilled-neighbour behaviour, without national training."""
import unittest
from unittest.mock import patch
import numpy as np
from final import experiments as E, features as F
from scripts.run_dcrnn_pipeline import setting_name as pipeline_setting
from scripts.run_dcrnn_vast import setting_name as vast_setting


class K64Tests(unittest.TestCase):
    def test_both_launchers_accept_explicit_k64_and_reject_nonpositive_k(self):
        import argparse
        for parser in (pipeline_setting, vast_setting):
            for value in ("full", "nearest_k8", "nearest_k64", "wind_k64", "optimized_k64"):
                self.assertEqual(parser(value), value)
            for value in ("nearest_k0", "wind_k-1", "nearest_k64_extra", "nearest_k6.4"):
                with self.assertRaises(argparse.ArgumentTypeError): parser(value)

    def test_k64_cache_and_prediction_names_do_not_alias_k8(self):
        self.assertEqual(E.parse("nearest_k64")["k"], 64)
        self.assertEqual(E.parse("wind_k64")["k"], 64)
        with patch.object(F, "inputs_fingerprint", return_value="fixture"), \
             patch("final.resume_compat.compatible_feature_dir", return_value=None), \
             patch.object(F.Path, "mkdir"):
            a=F.FeatureStore("nearest",8)
            b=F.FeatureStore("nearest",64)
            self.assertNotEqual(a.dir,b.dir)
            self.assertIn("k64",b.dir.name)

    def test_missing_or_fewer_than_64_candidates_are_padded_not_duplicated(self):
        valid=np.array([[True,False,True],[False,False,False]])
        dist=np.array([1.,2.,3.]);bear=np.array([0.,90.,180.])
        for method in ("nearest","wind"):
            result=F.select(valid,dist,bear,method,64,wind_from=np.array([90.,90.]),calm=np.array([False,False]))
            self.assertEqual(result.shape,(2,64))
            self.assertEqual(set(result[0][result[0]>=0]),{0,2})
            self.assertTrue((result[1]==-1).all())
            self.assertEqual((result[0]>=0).sum(),2)

    def test_k64_selects_at_most_64_available_candidates(self):
        valid=np.ones((1,100),bool);dist=np.arange(1,101,dtype=float);bear=np.zeros(100)
        chosen=F.select(valid,dist,bear,"nearest",64)
        np.testing.assert_array_equal(chosen,np.arange(64)[None,:])


if __name__ == "__main__": unittest.main()
