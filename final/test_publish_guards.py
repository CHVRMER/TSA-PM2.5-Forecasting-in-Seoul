"""Publication guards, using temporary synthetic files and a deterministic model stub."""
import io
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from final import config as C
from final import data as D
from final import experiments as E
from final import features as F
from final import model_b as B
from final import network as N


class MasterGuardTests(unittest.TestCase):
    def test_legacy_disk_master_requires_regeneration_and_is_not_cached(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(F._CACHE, {}, clear=True):
            work = Path(tmp)
            pd.DataFrame({"station_key": ["KR:legacy"], "is_target": [True]}).to_parquet(
                work / "stations_master.parquet", index=False)
            with patch.object(C, "WORK", work):
                with self.assertRaisesRegex(ValueError, r"missing cohort_id.*python -m final\.s01_data"):
                    F.master()
            self.assertNotIn("master", F._CACHE)


class PartialOutputGuardTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.object(C, "WORK", self.root / "work"))
        self.stack.enter_context(patch.object(C, "RESULTS", self.root / "results"))
        self.stack.enter_context(patch.object(C, "HORIZONS", (0,)))
        # Synthetic fixtures explicitly bypass the production frozen-cohort schema guard.
        master = pd.DataFrame({"station_key": ["KR:T1", "KR:T2", "KR:donor"],
                               "country": "KR", "is_input": True,
                               "is_target": [True, True, False], "target_fold": 0})
        self.stack.enter_context(patch.dict(F._CACHE, {"master": master}, clear=True))
        store = SimpleNamespace(allowed_fn=None, fingerprint="synthetic-test-features")
        self.stack.enter_context(patch.object(E, "store_for", return_value=store))
        self.network_store = self.stack.enter_context(patch.object(N, "store_for_network", return_value=store))
        self.stack.enter_context(patch.object(D, "eval_table", side_effect=self.eval_table))
        tr = pd.DataFrame({"station_key": ["KR:donor"], "y_h0": [10.]})
        self.stack.enter_context(patch.object(D, "train_table", return_value=tr))
        self.stack.enter_context(patch.object(D, "model_columns", return_value=[]))
        self.stack.enter_context(patch.object(D, "training_categories", return_value={}))
        self.stack.enter_context(patch.object(D, "internal_validation_tables",
                                            return_value=(tr, tr, {"validation_keys": ["KR:inner"]})))
        self.stack.enter_context(patch.object(B, "select_rounds", return_value={0: 3}))
        self.fit = self.stack.enter_context(patch.object(B, "fit_predict", side_effect=self.fit_predict))

    @staticmethod
    def eval_table(store, held, phase, scenario):
        year = 2023 if phase == "val" else 2024
        return pd.DataFrame({"station_key": list(held),
                             "time_kst": pd.Timestamp(f"{year}-06-01", tz=C.TZ), "y_h0": 10.})

    @staticmethod
    def fit_predict(tr, ev, cols, seed, phase, **kwargs):
        return ev[["station_key", "time_kst"]].assign(h=0, y=10., y_hat=9.), {0: 3}

    def test_network_rejects_unknown_or_non_evaluation_targets_before_output(self):
        for target in ("KR:donor", "KR:unknown"):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ValueError, "frozen evaluation target list"):
                    N.run("full", "nearest_k8", "loso", "val", False, targets=[target])
                self.assertFalse(C.RESULTS.exists())
        self.network_store.assert_not_called()
        self.fit.assert_not_called()

    def test_experiment_quick_and_subset_preserve_full_aggregate_and_resume(self):
        args = ("B", "nearest_k8", "loso", "val", "loso")
        with redirect_stdout(io.StringIO()):
            full = E.run(*args, seeds=(11,))
            full_path = E.out_path(*args)
            original = full_path.read_bytes()
            quick = E.run(*args, seeds=(11,), quick=True)
            partial = E.run(*args, seeds=(11,), targets=["KR:T2"])
            calls = self.fit.call_count
            resumed = E.run(*args, seeds=(11,), targets=["KR:T2"])
        self.assertEqual(full_path.name, "B__nearest_k8__loso__val__loso_h0.parquet")
        self.assertEqual(full_path.read_bytes(), original)
        self.assertEqual(set(full.station_key), {"KR:T1", "KR:T2"})
        self.assertEqual(set(quick.station_key), {"KR:T1"})
        self.assertEqual(set(partial.station_key), {"KR:T2"})
        pd.testing.assert_frame_equal(partial, resumed)
        self.assertEqual(self.fit.call_count, calls)
        paths = {full_path, E.out_path(*args, quick=True), E.out_path(*args, targets=["KR:T2"])}
        self.assertEqual(len(paths), 3)
        self.assertTrue(all(path.exists() for path in paths))

    def test_network_subset_preserves_full_aggregate_and_resume(self):
        args = ("full", "nearest_k8", "loso", "val", False)
        full = N.run(*args)
        full_path = N.out_path(*args)
        original = full_path.read_bytes()
        partial = N.run(*args, targets=["KR:T2"])
        calls = self.fit.call_count
        resumed = N.run(*args, targets=["KR:T2"])
        self.assertEqual(full_path.name, "full__nearest_k8__kr__loso__val_h0.parquet")
        self.assertEqual(full_path.read_bytes(), original)
        self.assertEqual(set(full.station_key), {"KR:T1", "KR:T2"})
        self.assertEqual(set(partial.station_key), {"KR:T2"})
        pd.testing.assert_frame_equal(partial, resumed)
        self.assertEqual(self.fit.call_count, calls)
        self.assertNotEqual(N.out_path(*args, targets=["KR:T2"]), full_path)
        self.assertTrue(N.out_path(*args, targets=["KR:T2"]).exists())
        # The same scoped names also resolve the saved final-phase handoff.
        N.run("full", "nearest_k8", "loso", "final", False, targets=["KR:T2"])

    def test_target_scope_is_independent_of_order_and_duplicate_keys(self):
        self.assertEqual(E.scope_suffix(targets=["KR:T2", "KR:T1", "KR:T2"]),
                         E.scope_suffix(targets=["KR:T1", "KR:T2"]))
        self.assertNotEqual(E.scope_suffix(targets=["KR:T1"]), E.scope_suffix(targets=["KR:T2"]))
        self.assertNotEqual(E.scope_suffix(quick=True, targets=["KR:T1"]),
                            E.scope_suffix(targets=["KR:T1"]))


if __name__ == "__main__":
    unittest.main()
