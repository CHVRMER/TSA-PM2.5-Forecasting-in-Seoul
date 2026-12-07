"""Small real format writes, with injected disk exhaustion and concurrent writers."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from final import runtime as R


class AtomicFormatTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.guard = patch.object(R, "ensure_disk_space", return_value=100 * 1024**3)
        self.guard.start()
        self.addCleanup(self.guard.stop)
        self.array = np.array([[1., np.nan], [3.00000000000001, -4.]])
        self.frame = pd.DataFrame({"name": ["서울", "line\nvalue"], "value": [1.25, 2.5]})

    def writers(self):
        return {
            "bytes": lambda p: R.atomic_bytes(p, b"complete\x00bytes"),
            "json": lambda p: R.atomic_json(p, {"complete": True}),
            "numpy": lambda p: R.atomic_numpy(p, self.array),
            "npz": lambda p: R.atomic_npz(p, values=self.array, labels=np.array(["A", "B"])),
            "csv": lambda p: R.atomic_csv(p, self.frame, index=False),
            "parquet": lambda p: R.atomic_parquet(p, self.frame),
        }

    def test_real_format_roundtrips_and_exact_destination_names(self):
        for name, writer in self.writers().items():
            writer(self.root / name)
        np.testing.assert_array_equal(np.load(self.root / "numpy"), self.array)
        with np.load(self.root / "npz") as archive:
            np.testing.assert_array_equal(archive["values"], self.array)
            np.testing.assert_array_equal(archive["labels"], ["A", "B"])
        pd.testing.assert_frame_equal(pd.read_csv(self.root / "csv"), self.frame)
        pd.testing.assert_frame_equal(pd.read_parquet(self.root / "parquet"), self.frame)
        self.assertEqual((self.root / "bytes").read_bytes(), b"complete\x00bytes")
        self.assertEqual(json.loads((self.root / "json").read_bytes()), {"complete": True})
        self.assertEqual(set(p.name for p in self.root.iterdir()), set(self.writers()))

    def test_csv_preserves_explicit_encoding_separator_and_index(self):
        destination = self.root / "encoded.csv"
        R.atomic_csv(destination, self.frame, index=False, encoding="utf-8-sig", sep=";")
        self.assertTrue(destination.read_bytes().startswith(b"\xef\xbb\xbf"))
        pd.testing.assert_frame_equal(pd.read_csv(destination, sep=";"), self.frame)

    def test_no_space_before_open_preserves_all_completed_formats(self):
        for name, writer in self.writers().items():
            with self.subTest(format=name):
                destination = self.root / name
                destination.write_bytes(b"previous complete file")
                with patch.object(R, "ensure_disk_space", side_effect=R.LowDiskSpace("test floor")):
                    with self.assertRaises(R.LowDiskSpace):
                        writer(destination)
                self.assertEqual(destination.read_bytes(), b"previous complete file")
                self.assertFalse(list(self.root.glob("*.tmp")))

    def test_interrupted_write_preserves_completed_formats_and_cleans_owned_temp(self):
        for name, writer in self.writers().items():
            with self.subTest(format=name):
                destination = self.root / name
                destination.write_bytes(b"previous complete file")
                count = [0]
                def exhaust_after_first_chunk(*args, **kwargs):
                    count[0] += 1
                    if count[0] >= 4:
                        raise R.LowDiskSpace("test floor after a write")
                    return 100 * 1024**3
                with patch.object(R, "ensure_disk_space", side_effect=exhaust_after_first_chunk):
                    with self.assertRaises(R.LowDiskSpace):
                        writer(destination)
                self.assertEqual(destination.read_bytes(), b"previous complete file")
                self.assertFalse(list(self.root.glob("*.tmp")))

    def test_concurrent_same_destination_writes_have_distinct_temporaries(self):
        destination = self.root / "same.bin"
        barrier = threading.Barrier(2)
        paths = []
        original = R._GuardedWriter.write
        def synchronized_write(stream, content):
            paths.append(stream.path)
            barrier.wait(timeout=10)
            return original(stream, content)
        with patch.object(R._GuardedWriter, "write", synchronized_write), ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(R.atomic_bytes, destination, content) for content in (b"A" * 1000, b"B" * 2000)]
            for job in jobs:
                job.result(timeout=20)
        self.assertEqual(len(set(paths)), 2)
        self.assertIn(destination.read_bytes(), (b"A" * 1000, b"B" * 2000))
        self.assertEqual(list(self.root.iterdir()), [destination])

    def test_cleanup_failure_does_not_hide_disk_floor_error(self):
        destination = self.root / "preserved.bin"
        destination.write_bytes(b"complete")
        with patch.object(R, "ensure_disk_space", side_effect=R.LowDiskSpace("original floor error")), \
             patch.object(Path, "unlink", side_effect=PermissionError("cleanup locked")):
            with self.assertRaisesRegex(R.LowDiskSpace, "original floor error"):
                R.atomic_bytes(destination, b"new")
        self.assertEqual(destination.read_bytes(), b"complete")


if __name__ == "__main__":
    unittest.main()
