"""Synthetic disk-stop/restart tests for A and optional LightGBM diagnostics."""
from contextlib import ExitStack
import importlib.util
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from scipy.optimize import fmin_l_bfgs_b

from final import config as C
from final import features as F
from final import model_a as A
from final import runtime as R
from final import unmonitored as U


class AuxiliaryDiskSafetyTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.object(C, "WORK", self.root / "work"))
        self.stack.enter_context(patch.object(C, "RESULTS", self.root / "results"))
        self.free = 100 * 1024**3
        self.stack.enter_context(patch.object(R.shutil, "disk_usage", side_effect=lambda _: SimpleNamespace(free=self.free)))

    def _sarima_fixture(self, fit_action=None):
        hours = pd.date_range("2022-01-01", periods=4, freq="h", tz=C.TZ)
        self.stack.enter_context(patch.object(C, "HOURS", hours))
        self.stack.enter_context(patch.object(C, "HORIZONS", (0, 3)))
        self.stack.enter_context(patch.object(C, "origins", return_value=hours[[0, 3]]))
        self.stack.enter_context(patch.object(F, "panel", return_value=(["KR:S"], np.arange(1, 5, dtype=float)[:, None])))
        fr = SimpleNamespace(filtered_state=np.array([[0.1, 0.2, 0.3, 0.4]]),
                             transition=np.array([[[0.9]]]), design=np.array([[[1.2]]]),
                             state_intercept=np.array([[0.05]]), obs_intercept=np.array([[0.02]]))
        result = SimpleNamespace(apply=Mock(return_value=SimpleNamespace(filter_results=fr)))

        def fit(**kwargs):
            if fit_action is not None:
                fit_action()
            kwargs["callback"](np.zeros(1))
            return result

        model = SimpleNamespace(fit=Mock(side_effect=fit))
        backend = SimpleNamespace(tsa=SimpleNamespace(SARIMAX=Mock(return_value=model)))
        package = ModuleType("statsmodels")
        package.__path__ = []
        self.stack.enter_context(patch.dict(sys.modules, {"statsmodels": package, "statsmodels.api": backend}))
        return model, backend

    def test_idw_preserves_predictions_and_checks_before_reading_inputs(self):
        ev = pd.DataFrame({"station_key": ["KR:S", "KR:S"],
                           "time_kst": pd.date_range("2023-01-01", periods=2, tz=C.TZ),
                           "idw_k_l0": [1.5, np.nan], "idw_all_l0": [3.0, 4.0]})
        out = A.idw_persist(ev)
        np.testing.assert_array_equal(out.y_hat.to_numpy(), np.tile([1.5, np.nan], len(C.HORIZONS)))
        self.free = 1_000_000_000
        with self.assertRaises(R.LowDiskSpace):
            A.idw_persist(None)

    def test_sarima_reuses_only_valid_shape_and_regenerates_corrupt_npy(self):
        model, backend = self._sarima_fixture()
        path = self.root / "KR_S.npy"
        valid = np.array([[1., 2.], [3., np.nan]])
        np.save(path, valid)
        np.testing.assert_array_equal(A.sarima_forecasts(["KR:S"], cache=self.root)["KR:S"], valid)
        model.fit.assert_not_called()
        for invalid in (b"interrupted NPY", None):
            if invalid is None:
                np.save(path, np.ones((1, 1)))
            else:
                path.write_bytes(invalid)
            with patch.object(A, "atomic_numpy", wraps=R.atomic_numpy) as save:
                actual = A.sarima_forecasts(["KR:S"], cache=self.root)["KR:S"]
            save.assert_called_once()
            expected = np.array([[np.expm1(1.2 * 0.1 + 0.02), np.expm1(1.2 * 0.2084 + 0.02)],
                                 [np.expm1(1.2 * 0.4 + 0.02), np.expm1(1.2 * 0.4271 + 0.02)]])
            np.testing.assert_allclose(actual, expected, rtol=1e-14)
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), actual)
        kwargs = model.fit.call_args.kwargs
        self.assertEqual((kwargs["disp"], kwargs["maxiter"]), (False, 50))
        self.assertIsInstance(kwargs["callback"], R.DiskSpaceCallback)
        self.assertEqual(backend.tsa.SARIMAX.call_args.kwargs,
                         {"order": (1, 0, 1), "seasonal_order": (1, 0, 1, 24), "trend": "c"})

    def test_sarima_optimizer_low_disk_preserves_previous_cache_bytes(self):
        def consume_space():
            self.free = 1_000_000_000
        model, _ = self._sarima_fixture(consume_space)
        path = self.root / "KR_S.npy"
        previous = b"previous interrupted cache, retained until replacement succeeds"
        path.write_bytes(previous)
        with self.assertRaises(R.LowDiskSpace), patch.object(A, "atomic_numpy") as save:
            A.sarima_forecasts(["KR:S"], cache=self.root)
        model.fit.assert_called_once()
        save.assert_not_called()
        self.assertEqual(path.read_bytes(), previous)

    def test_disk_callback_leaves_scipy_optimizer_result_unchanged(self):
        def objective(x):
            return np.sum((x - 3.) ** 2), 2. * (x - 3.)
        baseline = fmin_l_bfgs_b(objective, np.array([8., -2.]), maxiter=10)
        guarded = fmin_l_bfgs_b(objective, np.array([8., -2.]), maxiter=10, callback=R.DiskSpaceCallback())
        np.testing.assert_array_equal(baseline[0], guarded[0])
        self.assertEqual(baseline[1], guarded[1])
        self.assertEqual(baseline[2]["funcalls"], guarded[2]["funcalls"])

    def test_optional_quantile_training_stops_in_tree_callback(self):
        tr = pd.DataFrame({"x": [1., 2.], "y_h0": [2., 3.]})
        callbacks_seen = []

        def train(params, dataset, rounds, callbacks):
            callbacks_seen.extend(callbacks)
            self.free = 1_000_000_000
            callbacks[0](None)

        with patch.object(C, "HORIZONS", (0,)), patch.object(U.lgb, "train", side_effect=train):
            with self.assertRaises(R.LowDiskSpace):
                U.fit_quantiles(tr, ["x"], seed=11, rounds=2)
        self.assertEqual(len(callbacks_seen), 1)
        self.assertIsInstance(callbacks_seen[0], R.DiskSpaceCallback)

    def test_optional_quantile_prediction_stops_between_models(self):
        calls = []

        def predict(x):
            calls.append(len(x))
            self.free = 1_000_000_000
            return np.zeros(len(x))

        models = {(0, q): SimpleNamespace(predict=predict) for q in U.QUANTILES}
        with patch.object(C, "HORIZONS", (0,)):
            with self.assertRaises(R.LowDiskSpace):
                U.predict_quantiles(models, pd.DataFrame({"x": [1.]}), ["x"])
        self.assertEqual(calls, [1])

    def test_grid_models_are_saved_through_atomic_bytes(self):
        tr = pd.DataFrame({"x": [1.], "y_h0": [2.]})
        with patch.object(U, "store_for", return_value=object()), \
                patch.object(U.D, "train_table", return_value=tr), \
                patch.object(U.D, "model_columns", return_value=["x"]), \
                patch.object(U, "fit_quantiles", return_value={(0, .5): "fake model"}), \
                patch.object(U, "atomic_bytes", wraps=R.atomic_bytes) as save:
            path = U.train_full("nearest_k8")
        save.assert_called_once()
        self.assertEqual(U.pickle.loads(path.read_bytes()), ({(0, .5): "fake model"}, ["x"]))

    def _importance_module(self):
        # statsmodels is optional in requirements-local; no backend operation is
        # needed for this early-stop test, so provide only its imported symbol.
        stats_stub = ModuleType("statsmodels.stats.multitest")
        stats_stub.multipletests = Mock()
        spec = importlib.util.spec_from_file_location("final._importance_disk_fixture", Path(__file__).with_name("importance.py"))
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"statsmodels.stats.multitest": stats_stub}):
            spec.loader.exec_module(module)
        return module

    def test_importance_stops_before_feature_reads_when_low(self):
        module = self._importance_module()
        self.free = 1_000_000_000
        with patch.object(module, "store_for") as store:
            with self.assertRaises(R.LowDiskSpace):
                module.run()
        store.assert_not_called()

    def test_importance_training_stops_in_tree_callback(self):
        module = self._importance_module()
        tr = pd.DataFrame({"x": [1., 2.], "y_h0": [2., 3.]})
        callbacks_seen = []

        def train(params, dataset, rounds, callbacks):
            callbacks_seen.extend(callbacks)
            self.free = 1_000_000_000
            callbacks[0](None)

        with patch.object(module, "store_for", return_value=object()), \
                patch.object(F, "panel", return_value=(["KR:S"], np.zeros((1, 1)))), \
                patch.object(F, "pairs", return_value=pd.DataFrame()), \
                patch.object(F, "train_targets", return_value=["KR:S"]), \
                patch.object(module.D, "rounds", return_value=[["KR:T"]]), \
                patch.object(module.D, "train_table", return_value=tr), \
                patch.object(module.D, "model_columns", return_value=["x"]), \
                patch.object(module.lgb, "train", side_effect=train):
            with self.assertRaises(R.LowDiskSpace):
                module.run("nearest_k1_slots")
        self.assertEqual(len(callbacks_seen), 1)
        self.assertIsInstance(callbacks_seen[0], R.DiskSpaceCallback)


if __name__ == "__main__":
    unittest.main()
