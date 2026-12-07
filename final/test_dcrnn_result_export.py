"""Offline result-export tests: tiny parquet files, no accounts or network."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

from final import runtime as R
from final.drive_backup import DriveBackupError
from scripts import export_dcrnn_results as X


class FakeDrive:
    remote = "gdrive:TSA/DCRNN"

    def __init__(self, cloud):
        self.cloud, self.operations, self.fail = cloud, [], False

    def _copy(self, source, destination, operation):
        if self.fail:
            raise DriveBackupError("simulated upload failure")
        self.operations.append(("copy", str(source), destination))
        dest = self.cloud / destination.split(self.remote + "/", 1)[1]
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest / Path(source).name)

    def _run(self, args, operation):
        self.operations.append(args)
        if args[0] == "check":
            assert "--download" in args and "--include" in args
            local = Path(args[1]) / args[args.index("--include") + 1]
            remote = self.cloud / args[2].split(self.remote + "/", 1)[1] / local.name
            if R.file_hash(local) != R.file_hash(remote):
                raise DriveBackupError("simulated remote mismatch")
            return b""
        if args[0] == "hashsum":
            assert args[1] == "sha256" and "--download" in args
            remote = self.cloud / args[2].split(self.remote + "/", 1)[1]
            return (R.file_hash(remote) + "  " + remote.name + "\n").encode()
        raise AssertionError(args)


class ResultExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cloud = FakeDrive(self.root / "cloud")
        self.addCleanup(patch.stopall)
        patch.object(X.C, "RESULTS", self.root / "results").start()
        patch.object(X.C, "HORIZONS", (0, 3, 6, 12)).start()
        patch.object(X.DriveBackup, "from_env", return_value=self.cloud).start()
        patch.object(X.V, "truth", side_effect=lambda p: np.full(len(p), 10.)).start()
        patch.object(R, "ensure_disk_space").start()
        patch.object(X, "ensure_disk_space").start()

    def put(self, k=64, full=True, targets=None):
        settings = (["full"] if full else []) + [f"nearest_k{k}", f"wind_k{k}"]
        files = []
        for phase in ("val", "final"):
            for setting in settings:
                path = X.E.out_path("D", setting, "loso", phase, "loso", targets=targets)
                rows = [{"station_key": target, "time_kst": pd.Timestamp("2023-01-01" if phase == "val" else "2024-01-01", tz="Asia/Seoul"),
                         "h": h, "y_hat": 11., "setting": setting, "phase": phase, "seed": 11,
                         "model": "D_dcrnn", "scheme": "loso", "scenario": "loso"}
                        for target in (targets or ["KR:111151"]) for h in X.C.HORIZONS]
                pd.DataFrame(rows).to_parquet(path, index=False)
                files.append(path)
        return files

    def test_complete_names_metrics_manifest_and_download_verified_receipt(self):
        files = self.put()
        before = {p: R.file_hash(p) for p in files}
        receipt = X.export_results(64)
        path = Path(receipt["path"])
        self.assertEqual(receipt["status"], "verified")
        self.assertEqual(path.name, "DCRNN_K64_" + R.file_hash(path)[:12] + ".zip")
        self.assertTrue(receipt["remote"].endswith("exports/k64/" + path.name))
        with zipfile.ZipFile(path) as archive:
            self.assertEqual(set(archive.namelist()), {p.name for p in files}
                             | {"observations/" + p.name for p in files} | {"metrics.csv", "manifest.json"})
            self.assertTrue(all(i.date_time == X.ZIP_TIME for i in archive.infolist()))
            manifest = json.loads(archive.read("manifest.json"))
            self.assertEqual(manifest["seed"], 11)
            self.assertEqual(len(manifest["source_files"]), 6)
            self.assertEqual(manifest["horizons"], [0, 3, 6, 12])
            for item in manifest["source_files"]:
                self.assertEqual(item["observations_member"], "observations/" + item["path"])
                with archive.open(item["observations_member"]) as source:
                    observations = pd.read_parquet(source)
                self.assertEqual(list(observations), ["station_key", "time_kst", "h", "y_true"])
                self.assertTrue((observations.y_true == 10.).all())
            metrics = pd.read_csv(archive.open("metrics.csv"))
            self.assertEqual(len(metrics), 24)
            self.assertTrue((metrics.mae_station_equal == 1.).all())
        self.assertEqual(before, {p: R.file_hash(p) for p in files})
        self.assertEqual(json.loads(path.with_suffix(".verified.json").read_text())["sha256"], receipt["sha256"])

    def test_deterministic_after_source_mtime_changes(self):
        files = self.put()
        a = X.export_results(64)
        for path in files:
            os.utime(path, (1_500_000_000, 1_500_000_000))
        b = X.export_results(64)
        self.assertEqual(a["sha256"], b["sha256"])

    def test_optional_full_and_target_scope(self):
        targets = ["KR:b", "KR:a"]
        files = self.put(full=False, targets=targets)
        receipt = X.export_results(64, include_full=False, targets=targets)
        with zipfile.ZipFile(receipt["path"]) as archive:
            self.assertEqual(len(archive.namelist()), 10)
            self.assertTrue(all("targets-" in p.name for p in files))
            self.assertEqual(json.loads(archive.read("manifest.json"))["targets"], sorted(targets))

    def test_missing_file_fails_before_upload(self):
        files = self.put()
        files[-1].unlink()
        with self.assertRaises(FileNotFoundError):
            X.export_results(64)
        self.assertFalse(self.cloud.operations)

    def test_k32_and_k64_have_separate_paths(self):
        self.put(64)
        self.put(32)
        a, b = X.export_results(64), X.export_results(32)
        self.assertNotEqual(a["path"], b["path"])
        self.assertIn("/k32/", b["remote"])

    def test_disk_failure_leaves_sources_and_no_published_zip(self):
        files = self.put()
        with patch.object(R, "ensure_disk_space", side_effect=R.LowDiskSpace("simulated full disk")):
            with self.assertRaises(R.LowDiskSpace):
                X.export_results(64)
        self.assertTrue(all(p.is_file() for p in files))
        self.assertFalse(list(X.C.RESULTS.rglob("*.zip")))
        self.assertFalse(self.cloud.operations)

    def test_upload_failure_has_no_verified_receipt(self):
        self.put()
        self.cloud.fail = True
        with self.assertRaises(DriveBackupError):
            X.export_results(64)
        self.assertFalse(list(X.C.RESULTS.rglob("*.verified.json")))
        self.assertEqual(len(list(X.C.RESULTS.rglob("*.zip"))), 1)

    def test_wrong_seed_is_rejected(self):
        file = self.put()[0]
        frame = pd.read_parquet(file).assign(seed=22)
        frame.to_parquet(file, index=False)
        with self.assertRaises(ValueError):
            X.export_results(64)

    def test_drive_is_required(self):
        with patch.object(X.DriveBackup, "from_env", return_value=None):
            with self.assertRaises(ValueError):
                X.export_results(64)


if __name__ == "__main__":
    unittest.main()
