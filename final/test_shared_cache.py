"""Non-optimized horizons share exact cached tables; optimized rules remain separate."""
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from final import config as C
from final import features as F
from final import runtime as R


class SharedCacheTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.object(C, "WORK", self.root))
        self.stack.enter_context(patch.object(C, "RESULTS", self.root / "results"))
        self.stack.enter_context(patch.object(C, "origins", return_value=pd.date_range(
            "2023-01-01", periods=3, freq="3h", tz=C.TZ)))
        self.disk = self.stack.enter_context(patch.object(R.shutil, "disk_usage", return_value=SimpleNamespace(free=100 * 1024**3)))
        self.guard = self.stack.enter_context(patch.object(R, "ensure_disk_space", wraps=R.ensure_disk_space))

    def test_each_nonoptimized_method_shares_one_directory_for_every_horizon(self):
        for method in ("full", "nearest", "wind"):
            with self.subTest(method=method):
                stores = [F.FeatureStore(method, 8, horizon=h) for h in (None, 0, 3, 6, 12)]
                self.assertEqual(len({store.dir for store in stores}), 1)
                self.assertIn("_hshared_", stores[0].dir.name)
                self.assertTrue(all(store.horizon is None for store in stores))
        self.assertEqual(len(list((self.root / "features").iterdir())), 3)

    def test_shared_cache_does_not_change_frame_labels_or_selection(self):
        origins = C.origins()
        frame = pd.DataFrame({"station_key": ["KR:T"] * 3, "time_kst": origins,
            "cell00_l0": [1.0000000000003, np.nan, 5.0],
            **{f"y_h{h}": np.array([10., 20., np.nan]) + h for h in C.HORIZONS}})
        selected = np.array([[2, 3], [2, -1], [3, 2]], dtype=np.int32)
        with patch.object(F.FeatureStore, "exclusions", return_value=["KR:T"]), \
                patch.object(F, "target_table", return_value=(frame, selected)) as builder:
            tables = []
            for h in (0, 3, 6, 12, None):
                store = F.FeatureStore("nearest", 2, horizon=h)
                tables.append(store.get("KR:T"))
                np.testing.assert_array_equal(store.selection("KR:T"), selected)
        self.assertEqual(builder.call_count, 1)
        for actual in tables:
            pd.testing.assert_frame_equal(frame, actual)
        self.assertTrue(self.guard.called)

    def test_selector_settings_horizon_labels_and_extras_still_invalidate_cache(self):
        original = F.FeatureStore("wind", 8, horizon=0).dir
        with patch.object(C, "WIND_LAMBDA", C.WIND_LAMBDA + .1):
            self.assertNotEqual(F.FeatureStore("wind", 8, horizon=3).dir, original)
        with patch.object(C, "HORIZONS", (0, 3)):
            self.assertNotEqual(F.FeatureStore("wind", 8, horizon=3).dir, original)
        self.assertNotEqual(F.FeatureStore("wind", 4).dir, original)
        self.assertNotEqual(F.FeatureStore("wind", 8, cache_extra={"variant": "B"}).dir, original)

    def test_optimized_horizons_and_rule_fingerprints_are_not_shared(self):
        def rule(frame, cells):
            return np.ones((len(frame), len(cells)), bool)
        rule.fingerprint = "frozen-rule-A"
        a = F.FeatureStore("optimized", 8, rule, horizon=0)
        b = F.FeatureStore("optimized", 8, rule, horizon=3)
        self.assertNotEqual(a.dir, b.dir)
        self.assertEqual(a.horizon, 0)
        self.assertEqual(b.horizon, 3)
        rule.fingerprint = "frozen-rule-B"
        self.assertNotEqual(F.FeatureStore("optimized", 8, rule, horizon=0).dir, a.dir)

    def test_low_disk_refuses_new_cache_without_touching_existing_pair(self):
        path = self.root / "station.parquet"
        path.write_bytes(b"previous complete parquet")
        selection_path = path.with_suffix(".sel.npy")
        selection_path.write_bytes(b"previous complete selection")
        frame = pd.DataFrame({"value": [1., 2.]})
        with patch.object(R, "ensure_disk_space", side_effect=OSError("disk low"), create=True):
            with self.assertRaisesRegex(OSError, "disk low"):
                F.atomic_cache(path, frame, np.array([[1], [2]]))
        self.assertEqual(path.read_bytes(), b"previous complete parquet")
        self.assertEqual(selection_path.read_bytes(), b"previous complete selection")
        self.assertFalse(path.with_suffix(".parquet.tmp").exists())

    def test_real_parquet_and_numpy_writes_use_guarded_streams(self):
        path = self.root / "guarded_station.parquet"
        frame = pd.DataFrame({"value": [1.0000000000003, np.nan, 5.0],
                              "category": ["west", "east", "west"]})
        selected = np.array([[2, 3], [2, -1], [3, 2]], dtype=np.int32)
        with patch.object(R, "guarded_binary_file", wraps=R.guarded_binary_file) as writer:
            F.atomic_cache(path, frame, selected)
        pd.testing.assert_frame_equal(frame, pd.read_parquet(path))
        np.testing.assert_array_equal(selected, np.load(path.with_suffix(".sel.npy"), allow_pickle=False))
        self.assertEqual(writer.call_count, 2)
        self.assertEqual(writer.call_args_list[0].args[0], path.with_suffix(".parquet.tmp"))
        self.assertEqual(writer.call_args_list[1].args[0], path.with_suffix(".sel.npy.tmp"))
        self.assertGreater(self.guard.call_count, 4)

    def test_space_drop_during_parquet_write_keeps_previous_complete_pair(self):
        path = self.root / "previous.parquet"
        path.write_bytes(b"previous complete parquet")
        selection_path = path.with_suffix(".sel.npy")
        selection_path.write_bytes(b"previous complete selection")
        enough, low = SimpleNamespace(free=100 * 1024**3), SimpleNamespace(free=1_000_000_000)
        self.disk.side_effect = [enough, enough, enough] + [low] * 20
        with self.assertRaises(R.LowDiskSpace):
            F.atomic_cache(path, pd.DataFrame({"value": [1., 2., 3.]}), np.ones((3, 1), dtype=np.int32))
        self.assertEqual(path.read_bytes(), b"previous complete parquet")
        self.assertEqual(selection_path.read_bytes(), b"previous complete selection")
        self.assertFalse(path.with_suffix(".sel.npy.tmp").exists())


if __name__ == "__main__":
    unittest.main()
