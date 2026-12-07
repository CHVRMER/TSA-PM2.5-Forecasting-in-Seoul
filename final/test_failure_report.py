"""Failure reports and their cloud receipt, with no actual remote calls."""
from contextlib import ExitStack, redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from final import config as C, failure_report as F
from final.drive_backup import DriveBackup, DriveBackupError


class ErrorDrive(DriveBackup):
    def __init__(self, root):
        super().__init__(root, "gdrive:TSA/Errors")
        self.cloud = {}
        self.fail = False
        self.corrupt = False
    def _run(self, args, operation):
        if self.fail:
            raise DriveBackupError("offline")
        if args[0] == "copyto":
            self.cloud[args[2]] = Path(args[1]).read_bytes()
            return b""
        if args[0] == "cat":
            return b"corrupt" if self.corrupt else self.cloud[args[1]]
        raise AssertionError(args)


class FailureReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(C, "RESULTS", self.root))
        self.stack.enter_context(patch.dict(os.environ, {"TSA_RESULTS": str(self.root)}, clear=True))
        self.drive = ErrorDrive(self.root)
        self.stack.enter_context(patch.object(DriveBackup, "from_env", return_value=self.drive))
        self.output = self.stack.enter_context(redirect_stdout(io.StringIO()))

    def reports(self):
        return [p for p in self.root.glob("reports/errors/*.json") if not p.name.endswith(".upload.json")]

    def test_upload_contains_stage_epoch_and_sanitized_traceback(self):
        try:
            with F.failure_scope({"model": "D", "setting": "full", "phase": "val"}):
                F.progress(held=["KR:T"], epoch=8, batch=2, last_completed_epoch=7)
                raise RuntimeError("CUDA OOM token=secret-value url=https://example.com/?authKey=private")
        except RuntimeError:
            pass
        p = self.reports()[0]
        report = json.loads(p.read_text())
        self.assertEqual(report["context"]["epoch"], 8)
        self.assertEqual(report["context"]["last_completed_epoch"], 7)
        self.assertTrue(report["exceptions"][0]["frames"])
        self.assertNotIn("secret-value", p.read_text())
        self.assertNotIn("private", p.read_text())
        self.assertEqual(list(self.drive.cloud.values()), [p.read_bytes()])
        self.assertEqual(json.loads(p.with_suffix(".upload.json").read_text())["status"], "verified")

    def test_upload_failure_preserves_original_exception_and_local_report(self):
        self.drive.fail = True
        error = MemoryError("out of host RAM")
        with self.assertRaises(MemoryError) as caught:
            with F.failure_scope({"stage": "outer_training_fit"}):
                raise error
        self.assertIs(caught.exception, error)
        p = self.reports()[0]
        self.assertEqual(json.loads(p.with_suffix(".upload.json").read_text())["status"], "failed")

    def test_error_upload_survives_training_disk_floor(self):
        with patch.object(F.shutil, "disk_usage", return_value=SimpleNamespace(free=1_000_000)):
            path = F.report_failure(OSError("disk below training floor"))
        self.assertTrue(path.is_file())
        self.assertTrue(self.drive.cloud)

    def test_completely_full_disk_does_not_mask_error(self):
        with patch.object(F.shutil, "disk_usage", return_value=SimpleNamespace(free=0)):
            with self.assertRaisesRegex(ValueError, "original"):
                with F.failure_scope({}):
                    raise ValueError("original")
        self.assertEqual(self.reports(), [])

    def test_no_remote_is_local_only(self):
        with patch.object(DriveBackup, "from_env", return_value=None):
            p = F.report_failure(ValueError("invalid input"))
        self.assertEqual(json.loads(p.with_suffix(".upload.json").read_text())["status"], "not_configured")

    def test_nested_scopes_record_once_and_keep_inner_context(self):
        with self.assertRaises(RuntimeError):
            with F.failure_scope({"entrypoint": "vast"}):
                with F.failure_scope({"stage": "training"}):
                    raise RuntimeError("original")
        self.assertEqual(len(self.reports()), 1)
        self.assertEqual(json.loads(self.reports()[0].read_text())["context"]["stage"], "training")

    def test_subprocess_output_and_arguments_are_never_logged(self):
        error = subprocess.CalledProcessError(1, ["tool", "unlabelled-secret"], output=b"private-output")
        p = F.report_failure(error)
        self.assertNotIn("unlabelled-secret", p.read_text())
        self.assertNotIn("private-output", p.read_text())

    def test_keyboard_interrupt_records_and_reraises(self):
        with self.assertRaises(KeyboardInterrupt):
            with F.failure_scope({"stage": "interrupted"}):
                raise KeyboardInterrupt()
        self.assertEqual(json.loads(self.reports()[0].read_text())["exceptions"][0]["type"], "KeyboardInterrupt")

    def test_corrupt_remote_is_not_reported_as_success(self):
        self.drive.corrupt = True
        p = F.report_failure(ValueError("original"))
        self.assertEqual(json.loads(p.with_suffix(".upload.json").read_text())["status"], "failed")

    def test_pending_retry_uploads_failed_report_and_skips_verified_receipt(self):
        self.drive.fail = True
        path = F.report_failure(RuntimeError("interrupted"))
        self.drive.fail = False
        self.assertEqual(F.retry_pending(), 0)
        self.assertEqual(json.loads(path.with_suffix(".upload.json").read_text())["status"], "verified")
        with patch.object(self.drive, "backup_error_report", side_effect=AssertionError("must not resend")):
            self.assertEqual(F.retry_pending(), 0)

    def test_graph_entrypoint_failures_are_reported_but_baselines_are_unchanged(self):
        from final import experiments as E
        with patch.object(E, "_run", side_effect=RuntimeError("pipeline failed")):
            with self.assertRaises(RuntimeError):
                E.run("D", "nearest_k8", targets=["KR:T"])
        self.assertEqual(json.loads(self.reports()[0].read_text())["context"]["model"], "D")
        before = len(self.reports())
        with patch.object(E, "_run", side_effect=RuntimeError("baseline failed")):
            with self.assertRaises(RuntimeError):
                E.run("A", "full")
        self.assertEqual(len(self.reports()), before)


if __name__ == "__main__":
    unittest.main()
