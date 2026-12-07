"""Station feature-schema regressions; no cache rewrite or national training."""
from contextlib import ExitStack
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from final import test_graph_disk_safety as fixtures


@unittest.skipUnless(fixtures.TORCH_AVAILABLE, "PyTorch required")
class GraphFeatureSchemaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.GraphDiskSafetyTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        fixtures.GraphDiskSafetyTests.tearDownClass.__func__(cls)

    def setUp(self):
        fixtures.GraphDiskSafetyTests.setUp(self)
        hours = self.hours[3:7]
        self.frames = {}
        for i in range(3):
            key = "KR:" + str(i)
            self.frames[key] = pd.DataFrame({"station_key": key, "time_kst": hours,
                "split": "train" if i < 2 else "validation", "y_h0": 12. + i,
                "y_h3": 13. + i, "t2m": np.arange(4, dtype=float) + i,
                "cell00_l0": 9999., "idw_all_l0": 9999., "slot0_l0": 9999.,
                "nb_std": 9999., "group_valid_mean": 9999.})
        self.frames["KR:0"]["d3_t2m"] = [1., 2., 3., 4.]
        self.frames["KR:0"]["d3_psfc"] = [2., 3., 4., 5.]
        self.frames["KR:0"]["d3_mslp"] = [3., 4., 5., 6.]
        self.frames["KR:1"]["later_only"] = [7., 8., 9., 10.]
        self.frames["KR:1"]["weather_flag"] = pd.array([True, pd.NA, False, True], dtype="boolean")
        self.frames["KR:1"]["missing_numeric"] = pd.Series([pd.NA] * 4, dtype=object)
        self.frames["KR:1"]["coastal"] = [None] * 4
        self.frames["KR:2"]["evaluation_only"] = [1000.] * 4
        outer = self
        class Store:
            def get(self, key, exclude=()):
                return outer.frames[key]
            def selection(self, key, exclude=()):
                return np.array([[1, 2]] * 4)
        self.store = Store()

    def build(self, keys=("KR:0", "KR:1"), splits=("train",), **kwargs):
        return self.M.build_samples(self.store, keys, lambda key: (), splits, **kwargs)

    def test_missing_weather_deltas_are_nan_and_training_union_is_order_independent(self):
        result = self.build()
        reverse = self.build(("KR:1", "KR:0"))
        self.assertEqual(result["gcols"], sorted(result["gcols"]))
        self.assertEqual(result["gcols"], reverse["gcols"])
        for name in ("d3_t2m", "d3_psfc", "d3_mslp"):
            j = result["gcols"].index(name)
            self.assertTrue(np.isfinite(result["g"][:4, j]).all())
            self.assertTrue(np.isnan(result["g"][4:, j]).all())
        self.assertIn("later_only", result["gcols"])
        j = result["gcols"].index("later_only")
        self.assertTrue(np.isnan(result["g"][:4, j]).all())
        np.testing.assert_array_equal(result["g"][4:, j], [7., 8., 9., 10.])

    def test_nullable_boolean_and_all_missing_object_keep_missingness(self):
        result = self.build()
        j = result["gcols"].index("weather_flag")
        np.testing.assert_array_equal(result["g"][4:, j], [1., np.nan, 0., 1.])
        self.assertTrue(np.isnan(result["g"][:, result["gcols"].index("missing_numeric")]).all())
        self.assertNotIn("coastal", result["gcols"], "All-missing categorical metadata is not a numeric global")

    def test_validation_uses_training_schema_and_ignores_new_columns(self):
        training = self.build()
        validation = self.build(("KR:2",), ("validation",), gcols=training["gcols"])
        self.assertEqual(training["gcols"], validation["gcols"])
        self.assertEqual(training["g"].shape[1], validation["g"].shape[1])
        self.assertNotIn("evaluation_only", validation["gcols"])
        self.assertTrue(np.isnan(validation["g"][:, validation["gcols"].index("d3_t2m")]).all())
        self.assertNotIn("evaluation_only", training["gcols"])

    def test_no_concentration_aggregate_or_label_can_bypass_graph_selection(self):
        result = self.build()
        for name in ("cell00_l0", "idw_all_l0", "slot0_l0", "nb_std", "group_valid_mean", "y_h0"):
            self.assertNotIn(name, result["gcols"])
        for invalid in (["y_h0"], ["cell00_l0"], ["t2m", "t2m"]):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "schema"):
                self.build(gcols=invalid)

    def test_feature_group_ablation_still_applies(self):
        result = self.M.build_samples(self.store, ["KR:0", "KR:1"], lambda key: (), ("train",), ("thermo",))
        self.assertNotIn("t2m", result["gcols"])
        self.assertNotIn("d3_t2m", result["gcols"])

    def test_real_dcrnn_fits_and_predicts_with_station_specific_missing_columns(self):
        training = self.build()
        validation = self.build(("KR:2",), ("validation",), gcols=training["gcols"])
        runner = self.M.Runner("D", device="cpu").fit(training, validation, 11, epochs=2, bs=2)
        prediction = runner.predict(validation)
        self.assertEqual(prediction.shape, (4, 2))
        self.assertTrue(np.isfinite(prediction).all())
        other = dict(validation, gcols=list(reversed(validation["gcols"])))
        with self.assertRaisesRegex(ValueError, "feature order"):
            self.M.Runner("D", device="cpu").fit(training, other, 11, epochs=1, bs=2)
        with self.assertRaisesRegex(ValueError, "feature order"):
            runner.predict(other)

    def test_non_numeric_value_in_fixed_numeric_schema_fails_clearly(self):
        training = self.build()
        self.frames["KR:2"]["d3_t2m"] = ["invalid"] * 4
        with self.assertRaisesRegex(ValueError, "numeric or missing"):
            self.build(("KR:2",), ("validation",), gcols=training["gcols"])


if __name__ == "__main__":
    unittest.main()
