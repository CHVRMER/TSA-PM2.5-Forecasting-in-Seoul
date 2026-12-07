"""Main-run regression tests: horizon-specific validation, exact final handoff, and resume."""
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from final import config as C
from final import data as D
from final import experiments as E
from final import model_b as B


class ExperimentResumeTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        temp = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.root = Path(temp)
        self.stack.enter_context(patch.object(C, "WORK", self.root / "work"))
        self.stack.enter_context(patch.object(C, "RESULTS", self.root / "results"))
        self.stack.enter_context(patch.object(C, "HORIZONS", (0, 3)))
        self.ev = pd.DataFrame({"station_key": ["KR:T"], "time_kst": pd.date_range("2023-06-01", periods=1, tz=C.TZ),
                                "y_h0": [9999.], "y_h3": [9999.]})
        self.tr = pd.DataFrame({"station_key": ["KR:A"], "year": [2021], "y_h0": [10.], "y_h3": [11.]})
        self.iv = self.tr.assign(station_key="KR:V", year=2023)
        self.seen = []
        self.store_h = []
        def store_for(cfg, horizon=None):
            self.store_h.append(horizon)
            return SimpleNamespace(allowed_fn=None)
        self.stack.enter_context(patch.object(E, "store_for", side_effect=store_for))
        self.stack.enter_context(patch.object(D, "rounds", return_value=[["KR:T"]]))
        self.stack.enter_context(patch.object(D, "eval_table", return_value=self.ev))
        self.stack.enter_context(patch.object(D, "train_table", return_value=self.tr))
        self.stack.enter_context(patch.object(D, "model_columns", return_value=[]))
        self.stack.enter_context(patch.object(D, "training_categories", return_value={}))
        self.stack.enter_context(patch.object(D, "internal_validation_tables", return_value=(self.tr, self.iv, {"validation_keys": ["KR:V"]})))
        def select(tr, iv, cols, seed, **kw):
            self.assertIs(tr, self.tr)
            self.assertIs(iv, self.iv)
            h = kw["horizons"][0]
            kw["diagnostics"][str(h)] = {"mae_station_equal": 1., "role": "internal_2023_setting_selection"}
            return {h: 37 + h}
        self.stack.enter_context(patch.object(B, "select_rounds", side_effect=select))
        def fit(tr, ev, cols, seed, phase, **kw):
            h = kw["horizons"][0]
            self.seen.append((h, seed, phase, kw))
            self.assertEqual(kw["rounds"], {str(h): 37 + h})
            return ev[["station_key", "time_kst"]].assign(h=h, y_hat=10.), {h: 37 + h}
        self.stack.enter_context(patch.object(B, "fit_predict", side_effect=fit))

    def tearDown(self):
        self.stack.close()

    def test_horizon_specific_validation_final_and_resume(self):
        a = E.run("B", "nearest_k8", phase="val", seeds=(11,))
        self.assertEqual(len(self.seen), 2)
        self.assertEqual(self.store_h, [0, 3])
        self.assertEqual(set(a.h), {0, 3})
        E.run("B", "nearest_k8", phase="val", seeds=(11,))
        self.assertEqual(len(self.seen), 2)
        E.run("B", "nearest_k8", phase="final", seeds=(11,))
        self.assertEqual(len(self.seen), 4)
        E.run("B", "nearest_k8", phase="final", seeds=(11,))
        self.assertEqual(len(self.seen), 4)

    def test_final_without_matching_validation_fails(self):
        with self.assertRaisesRegex(ValueError, "matching validation checkpoint"):
            E.run("B", "nearest_k8", phase="final", seeds=(11,))
        self.assertFalse(self.seen)

    def test_changed_wind_parameters_cannot_reuse_validation(self):
        E.run("B", "wind_k8", phase="val", seeds=(11,))
        with patch.object(C, "WIND_LAMBDA", C.WIND_LAMBDA + 1):
            with self.assertRaisesRegex(ValueError, "matching validation checkpoint"):
                E.run("B", "wind_k8", phase="final", seeds=(11,))
        self.assertEqual(len(self.seen), 2)

    def test_corrupt_completed_prediction_rebuilds_only_that_unit(self):
        E.run("B", "nearest_k8", phase="val", seeds=(11,))
        units = list((C.RESULTS / "checkpoints").glob("*/*.parquet"))
        self.assertEqual(len(units), 2)
        units[0].write_bytes(b"interrupted corrupt prediction")
        E.run("B", "nearest_k8", phase="val", seeds=(11,))
        self.assertEqual(len(self.seen), 3)

    def test_all_primary_policies_share_representation(self):
        for setting in ("full", "nearest_k8", "wind_k8", "optimized_k8"):
            self.assertEqual(E.parse(setting)["rep"], "cells")
        self.assertEqual(E.parse("nearest_k8_slots")["rep"], "slots")


if __name__ == "__main__":
    unittest.main()
