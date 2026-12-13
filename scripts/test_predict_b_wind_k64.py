"""Portable prediction contract tests: fake boosters, never training a model."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

SPEC = importlib.util.spec_from_file_location("portable_wind_predict", Path(__file__).with_name("predict_b_wind_k64.py"))
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)


class FakeBooster:
    pandas_categorical = None
    seen = []

    def __init__(self, model_str):
        self.model_str = model_str

    def feature_name(self):
        return ["concentration", "season"]

    def current_iteration(self):
        return 5

    def predict(self, values, **kwargs):
        self.seen.append((values.copy(), dict(kwargs)))
        if isinstance(values, pd.DataFrame):
            return values.concentration.to_numpy(dtype=float)
        return values[:, 0]


class PredictorTests(unittest.TestCase):
    def setUp(self):
        FakeBooster.seen = []

    def rows(self):
        return pd.DataFrame({
            "station_key": ["KR:1"]*3,
            "time_kst": pd.to_datetime(["2024-01-01 00:00", "2024-12-31 18:00", "2024-12-31 21:00"]).tz_localize("Asia/Seoul"),
            "concentration": [5., -2., 9.], "season": [0., -1., np.nan], "y_h0": [5., 1., 9.], "y_h3": [4., 2., np.nan],
        })

    def bundle(self, root, *, legacy=False):
        root = Path(root)
        rows = self.rows()
        if legacy:
            rows["season"] = ["cold", "warm", None]
        rows.to_parquet(root / "inputs.parquet", index=False)
        horizons = {}
        out = []
        for h in [0, 3]:
            model = root / f"booster_h{h}.txt"
            model.write_text("fake model", encoding="utf8")
            horizons[str(h)] = {"columns": ["concentration", "season"], "categories": {"season": ["cold", "warm"]},
                                "num_iterations": 5, "model_sha256": P.file_sha256(model)}
            current = rows if legacy else P.horizon_rows(rows, h)
            out.append(pd.DataFrame({"station_key": current.station_key, "time_kst": current.time_kst,
                                     "h": h, "y_hat": np.maximum(current.concentration, 0)}))
        pd.concat(out).to_parquet(root / "predictions.parquet", index=False)
        meta = {"input_encoding": "raw_categories" if legacy else "numeric_codes", "train_years": [2021,2022,2023],
                "predict_year": 2024, "targets": ["KR:1"], "horizons": horizons,
                "inputs_sha256": P.file_sha256(root / "inputs.parquet"),
                "predictions_sha256": P.file_sha256(root / "predictions.parquet")}
        (root / "meta.json").write_text(json.dumps(meta), encoding="utf8")
        return root

    def test_numeric_codes_and_missing_are_preserved(self):
        x = P.encode(self.rows(), ["concentration", "season"], {"season": ["cold", "warm"]}, "numeric_codes")
        np.testing.assert_equal(x[:,1], [0., -1., np.nan])

    def test_invalid_numeric_categories_are_rejected(self):
        for value in [2., -2., .5, np.inf]:
            rows = self.rows()
            rows.loc[0,"season"] = value
            with self.assertRaisesRegex(ValueError, "category codes"):
                P.encode(rows, ["concentration", "season"], {"season": ["cold", "warm"]}, "numeric_codes")

    def test_legacy_categories_use_declared_order(self):
        frame = pd.DataFrame({"season": ["warm", "cold", "unknown", None]})
        result = P.encode(frame, ["season"], {"season": ["cold", "warm"]})
        np.testing.assert_equal(result.season.cat.codes.to_numpy(), [1,0,-1,-1])

    def test_duplicate_or_missing_features_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            P.encode(self.rows(), ["season", "season"], {})
        with self.assertRaisesRegex(ValueError, "Missing"):
            P.encode(self.rows(), ["absent"], {})

    def test_horizon_boundary_uses_local_year(self):
        frame = self.rows()
        self.assertEqual(len(P.horizon_rows(frame, 0)),3)
        self.assertEqual(len(P.horizon_rows(frame, 3)),2)
        self.assertEqual(len(P.horizon_rows(frame, 6)),1)

    def test_timezone_aware_keys_required(self):
        frame = self.rows()
        frame["time_kst"] = frame.time_kst.dt.tz_localize(None)
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            P.normalize_keys(frame)

    def test_duplicate_origin_keys_rejected(self):
        frame = pd.concat([self.rows(),self.rows().iloc[:1]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            P.normalize_keys(frame)

    def test_prediction_key_coverage_is_strict(self):
        rows = self.rows()[["station_key","time_kst"]].assign(h=0, y_hat=[1.,2.,3.])
        with self.assertRaisesRegex(ValueError, "coverage"):
            P.compare_predictions(rows,rows.iloc[:2])
        other = rows.copy()
        other.loc[0,"h"] = 3
        with self.assertRaisesRegex(ValueError, "coverage"):
            P.compare_predictions(rows,other)

    def test_prediction_values_must_match(self):
        rows = self.rows()[["station_key","time_kst"]].assign(h=0, y_hat=[1.,2.,3.])
        other = rows.copy()
        other.loc[0,"y_hat"] += .001
        with self.assertRaisesRegex(ValueError, "Prediction mismatch"):
            P.compare_predictions(rows,other)
        other.loc[0,"y_hat"] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            P.compare_predictions(rows,other)

    def test_model_checksum_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self.bundle(tmp)
            (bundle / "booster_h0.txt").write_text("changed", encoding="utf8")
            with patch.object(P.lgb,"Booster",FakeBooster), self.assertRaisesRegex(ValueError,"SHA256"):
                P.predict_bundle(bundle)

    def test_numeric_bundle_replay_and_batching(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self.bundle(tmp)
            with patch.object(P.lgb,"Booster",FakeBooster):
                prediction,_,checks = P.predict_bundle(bundle,batch_size=1,threads=2)
            self.assertEqual(len(prediction),5)
            self.assertEqual(checks["prediction_comparison"]["max_abs_diff"],0.)
            self.assertEqual(len(FakeBooster.seen),5)
            self.assertTrue(all(isinstance(x,np.ndarray) for x,_ in FakeBooster.seen))
            self.assertTrue(all(kw["num_threads"] == 2 and kw["num_iteration"] == 5 for _,kw in FakeBooster.seen))

    def test_legacy_bundle_still_uses_pandas_categories(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self.bundle(tmp,legacy=True)
            with patch.object(P.lgb,"Booster",FakeBooster):
                prediction,_,checks = P.predict_bundle(bundle)
            self.assertEqual(len(prediction),6)
            self.assertEqual(checks["prediction_comparison"]["status"],"verified")
            self.assertTrue(all(isinstance(x,pd.DataFrame) for x,_ in FakeBooster.seen))
            self.assertTrue(all(isinstance(x.season.dtype,pd.CategoricalDtype) for x,_ in FakeBooster.seen))

    def test_verify_only_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self.bundle(tmp)
            out = bundle / "should_not_exist.parquet"
            before = {p.name:P.file_sha256(p) for p in bundle.iterdir()}
            with patch.object(P.lgb,"Booster",FakeBooster):
                P.main(["--model-dir",str(bundle),"--verify-only","--out",str(out)])
            after = {p.name:P.file_sha256(p) for p in bundle.iterdir()}
            self.assertEqual(before,after)

    def test_custom_inputs_have_no_false_bundle_replay_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = self.bundle(tmp)
            custom = bundle / "custom.parquet"
            self.rows().iloc[:1].to_parquet(custom,index=False)
            with patch.object(P.lgb,"Booster",FakeBooster):
                prediction,_,checks = P.predict_bundle(bundle,custom)
            self.assertEqual(len(prediction),2)
            self.assertEqual(checks["prediction_comparison"]["status"],"not_requested_custom_inputs")


if __name__ == "__main__":
    unittest.main()
