"""Disk reserve tests; real writes are tiny and use synthetic free-space readings."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from collections import namedtuple

import pandas as pd

from final import runtime as R
from final import config as C
from final import experiments as E

Usage = namedtuple("Usage", "total used free")


class DiskGuardTests(unittest.TestCase):
    def test_floor_includes_next_write_and_margin(self):
        with tempfile.TemporaryDirectory() as tmp:
            required = R.MIN_FREE_BYTES + R.DISK_MARGIN_BYTES + 100
            with patch.object(R.shutil, "disk_usage", return_value=Usage(10**12, 0, required)):
                with self.assertRaises(R.LowDiskSpace):
                    R.ensure_disk_space(Path(tmp) / "not/yet/file", 100)
            with patch.object(R.shutil, "disk_usage", return_value=Usage(10**12, 0, required + 1)):
                self.assertEqual(R.ensure_disk_space(tmp, 100), required + 1)

    def test_guards_each_write_without_touching_previous_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.bin"
            free = [100 * 1024**3]
            def usage(path):
                return Usage(10**12, 0, free[0])
            with patch.object(R.shutil, "disk_usage", side_effect=usage):
                with self.assertRaises(R.LowDiskSpace):
                    with R.guarded_binary_file(path) as stream:
                        stream.write(b"safe")
                        free[0] = 2_000_000_000
                        stream.write(b"must not be appended")
            self.assertEqual(path.read_bytes(), b"safe")

    def test_json_no_space_does_not_overwrite_completed_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "done.json"
            path.write_bytes(b'{"complete":true}')
            with patch.object(R.shutil, "disk_usage", return_value=Usage(10**12, 0, 400_000_000)):
                with self.assertRaises(R.LowDiskSpace):
                    R.atomic_json(path, {"changed": True})
            self.assertEqual(path.read_bytes(), b'{"complete":true}')
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_parquet_guard_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prediction.parquet"
            df = pd.DataFrame({"x": [1.00000000000001, float("nan"), 3.]})
            with patch.object(R.shutil, "disk_usage", return_value=Usage(10**12, 0, 100 * 1024**3)):
                R.atomic_parquet(path, df)
            pd.testing.assert_frame_equal(pd.read_parquet(path), df)

    def test_callback_stops_training_between_trees(self):
        with patch.object(R.shutil, "disk_usage", return_value=Usage(10**12, 0, 400_000_000)):
            with self.assertRaises(R.LowDiskSpace):
                R.DiskSpaceCallback()(None)

    def test_experiment_stops_before_creating_cache_when_low(self):
        with patch.object(R.shutil, "disk_usage", return_value=Usage(10**12, 0, 400_000_000)), \
             patch.object(E, "RunCache") as cache:
            with self.assertRaises(R.LowDiskSpace):
                E.run("B", "wind_k8", targets=["KR:111151"], seeds=(11,))
            cache.assert_not_called()


if __name__ == "__main__":
    unittest.main()
