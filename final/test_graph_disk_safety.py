"""Synthetic CPU checks for graph disk guards; no datasets or model files needed."""
import importlib.util
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import pandas as pd

from final import runtime as R


TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is optional; install it for graph disk safety tests")
class GraphDiskSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from final import model_cd
        cls.M = model_cd
        cls.torch = model_cd.torch
        cls.previous_threads = cls.torch.get_num_threads()
        cls.torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        M = self.M
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.root = root
        self.hours = pd.date_range("2021-01-01", periods=16, freq="h", tz="Asia/Seoul")
        keys = ["KR:0", "KR:1", "KR:2"]
        hh = np.arange(len(self.hours), dtype=float)
        pm = 10 + hh[:, None] / 4 + np.arange(3)[None, :]
        pm[5, 2] = np.nan
        master = pd.DataFrame({"station_key": keys, "lon": [127.0, 127.02, 127.04],
                               "lat": [37.0, 37.01, 37.02]})
        for name, value in {"HOURS": self.hours, "WINDOW": 3, "HORIZONS": (0, 3),
                            "WORK": root / "work", "RESULTS": root / "results"}.items():
            self.stack.enter_context(patch.object(M.C, name, value))
        self.stack.enter_context(patch.object(M, "HID", 4))
        self.panel = self.stack.enter_context(patch.object(M.F, "panel", return_value=(keys, pm)))
        self.stack.enter_context(patch.object(M.F, "master", return_value=master))
        self.free = 10_000_000_000
        self.stack.enter_context(patch.object(R.shutil, "disk_usage",
                                              side_effect=lambda _: SimpleNamespace(free=self.free)))
        idx = np.arange(3, 11)
        self.samples = dict(nodes=np.array([[i % 2, 2, -1] for i in range(len(idx))]), hour=idx,
                            y=np.c_[12 + idx / 4, 14 + idx / 4],
                            g=np.c_[idx / 10, np.sin(idx)], wind=np.full(len(idx), np.nan),
                            meta=pd.DataFrame({"station_key": [keys[i % 2] for i in range(len(idx))],
                                               "time_kst": self.hours[idx]}))

    def low_disk(self):
        self.free = R.MIN_FREE_BYTES + R.DISK_MARGIN_BYTES

    def test_guard_checks_work_and_results(self):
        with patch.object(R, "ensure_disk_space", wraps=R.ensure_disk_space) as check:
            self.M._check_disk_space()
        self.assertEqual(check.call_args_list, [call(self.M.C.WORK), call(self.M.C.RESULTS)])

    def test_both_models_reject_low_disk_before_loading_panel(self):
        for kind in ("C", "D"):
            with self.subTest(kind=kind):
                self.low_disk()
                self.panel.reset_mock()
                with self.assertRaises(R.LowDiskSpace):
                    self.M.Runner(kind, device="cpu")
                self.panel.assert_not_called()

    def test_both_models_check_fit_entry_before_seed_and_panel(self):
        for kind in ("C", "D"):
            with self.subTest(kind=kind):
                self.free = 10_000_000_000
                runner = self.M.Runner(kind, device="cpu")
                self.panel.reset_mock()
                before = self.torch.get_rng_state().clone()
                self.low_disk()
                with self.assertRaises(R.LowDiskSpace):
                    runner.fit(self.samples, None, 11, epochs=1, bs=2)
                self.panel.assert_not_called()
                self.assertTrue(self.torch.equal(before, self.torch.get_rng_state()))

    def test_training_stops_before_second_batch_when_disk_falls(self):
        for kind in ("C", "D"):
            with self.subTest(kind=kind):
                self.free = 10_000_000_000
                runner = self.M.Runner(kind, device="cpu")
                original_batch = runner.batch
                completed = []

                def batch_then_pressure(samples, idx, train):
                    result = original_batch(samples, idx, train)
                    completed.append((idx.copy(), train))
                    self.low_disk()
                    return result

                with patch.object(runner, "batch", side_effect=batch_then_pressure) as batch, \
                     patch.object(self.M.nn.utils, "clip_grad_norm_",
                                  wraps=self.M.nn.utils.clip_grad_norm_) as clip:
                    with self.assertRaises(R.LowDiskSpace):
                        runner.fit(self.samples, None, 11, epochs=1, bs=2)
                self.assertEqual(batch.call_count, 2)
                self.assertEqual(len(completed), 1)
                self.assertTrue(completed[0][1])
                self.assertEqual(clip.call_count, 1)
                self.assertFalse(hasattr(runner, "net"))
                self.assertEqual(list(self.root.iterdir()), [])

    def test_predict_stops_before_second_batch_when_disk_falls(self):
        for kind in ("C", "D"):
            with self.subTest(kind=kind):
                self.free = 10_000_000_000
                runner = self.M.Runner(kind, device="cpu").fit(self.samples, None, 11, epochs=1, bs=4)
                original_batch = runner.batch

                def batch_then_pressure(samples, idx, train):
                    result = original_batch(samples, idx, train)
                    self.assertFalse(train)
                    self.low_disk()
                    return result

                with patch.object(runner, "batch", side_effect=batch_then_pressure) as batch, \
                     patch.object(runner.net, "forward", wraps=runner.net.forward) as forward:
                    with self.assertRaises(R.LowDiskSpace):
                        runner.predict(self.samples, bs=2)
                self.assertEqual(batch.call_count, 2)
                self.assertEqual(forward.call_count, 1)

    def test_validation_score_checks_disk_before_prediction(self):
        for kind in ("C", "D"):
            with self.subTest(kind=kind):
                self.free = 10_000_000_000
                runner = self.M.Runner(kind, device="cpu").fit(self.samples, None, 11, epochs=1, bs=4)
                self.low_disk()
                with patch.object(runner, "predict", wraps=runner.predict) as predict:
                    with self.assertRaises(R.LowDiskSpace):
                        runner.score(self.samples)
                predict.assert_not_called()

    def test_build_samples_rejects_low_disk_before_panel(self):
        self.low_disk()
        store = Mock()
        with self.assertRaises(R.LowDiskSpace):
            self.M.build_samples(store, ["KR:0"], lambda _: (), ("train",))
        self.panel.assert_not_called()
        store.get.assert_not_called()

    def test_build_samples_checks_between_targets(self):
        frame = pd.DataFrame({"station_key": "KR:0", "time_kst": self.hours[3:5], "split": "train",
                              "y_h0": 10.0, "y_h3": 11.0})

        def read_then_pressure(*args, **kwargs):
            self.low_disk()
            return frame

        store = Mock()
        store.get.side_effect = read_then_pressure
        store.selection.return_value = np.array([[1], [2]])
        with self.assertRaises(R.LowDiskSpace):
            self.M.build_samples(store, ["KR:0", "KR:1"], lambda _: (), ("train",))
        self.assertEqual(store.get.call_count, 1)
        self.assertEqual(store.selection.call_count, 1)

    def test_high_disk_guards_preserve_training_predictions_and_rng(self):
        # The same seeded CPU computation with guards disabled is the reference;
        # all model parameters, selected epochs and final RNG state must match.
        for kind in ("C", "D"):
            for seed in (11, 22):
                with self.subTest(kind=kind, seed=seed):
                    with patch.object(self.M, "_check_disk_space"):
                        before = self.M.Runner(kind, graph="wind", device="cpu").fit(
                            self.samples, self.samples, seed, epochs=3, bs=3, patience=2, max_batches=2)
                        expected = before.predict(self.samples, bs=3)
                        expected_rng = self.torch.get_rng_state().clone()
                    after = self.M.Runner(kind, graph="wind", device="cpu").fit(
                        self.samples, self.samples, seed, epochs=3, bs=3, patience=2, max_batches=2)
                    actual = after.predict(self.samples, bs=3)
                    self.assertEqual(before.epochs, after.epochs)
                    self.assertEqual(before.scaler_years, after.scaler_years)
                    np.testing.assert_array_equal(expected, actual)
                    self.assertTrue(self.torch.equal(expected_rng, self.torch.get_rng_state()))
                    for name, value in before.net.state_dict().items():
                        self.assertTrue(self.torch.equal(value, after.net.state_dict()[name]), name)
                    self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
