"""Offline Drive backup protocol tests; no accounts, credentials or network."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from final import drive_backup as B
from final import runtime as R


class FakeDrive(B.DriveBackup):
    """Imitate only the rclone operations used by this module on a local folder."""
    def __init__(self, source, cloud, **kwargs):
        super().__init__(source, "gdrive:TSA/DCRNN", **kwargs)
        self.cloud = Path(cloud)
        self.operations = []
        self.fail_on = set()
        self.change_after_check = None

    def remote_path(self, name):
        prefix = self.remote + "/"
        if not name.startswith(prefix):
            raise AssertionError("unexpected remote")
        return self.cloud / name[len(prefix):]

    def _run(self, args, operation):
        self.operations.append((list(args), operation))
        if operation in self.fail_on:
            raise B.DriveBackupError("simulated safe transport failure")
        if args[0] == "listremotes":
            return b"gdrive:\n"
        if args[0] == "copy":
            source, destination = Path(args[1]), self.remote_path(args[2])
            for p in source.rglob("*"):
                if p.is_file():
                    dest = destination / p.relative_to(source)
                    data = p.read_bytes()
                    if dest.exists() and dest.read_bytes() != data:
                        raise B.DriveBackupError("immutable remote object differs")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(data)
            return b""
        if args[0] == "check":
            source, destination = Path(args[1]), self.remote_path(args[2])
            for p in source.rglob("*"):
                if p.is_file() and (not (destination / p.relative_to(source)).exists()
                                    or p.read_bytes() != (destination / p.relative_to(source)).read_bytes()):
                    raise B.DriveBackupError("remote verification failed")
            if operation == "object verification" and self.change_after_check:
                self.change_after_check.write_bytes(b"changed after copy")
                self.change_after_check = None
            return b""
        if args[0] == "lsf":
            root = self.remote_path(args[1])
            return ("\n".join(p.name + "/" for p in root.iterdir() if p.is_dir()) + "\n").encode() if root.exists() else b""
        if args[0] == "cat":
            p = self.remote_path(args[1])
            if not p.exists():
                raise B.DriveBackupError("unpublished remote snapshot")
            return p.read_bytes()[:int(args[3])]
        if args[0] == "copyto":
            source, dest = self.remote_path(args[1]), Path(args[2])
            if not source.exists():
                raise B.DriveBackupError("remote object missing")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            return b""
        raise AssertionError(args)


class DriveProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.cloud = self.root / "cloud"
        self.backup = FakeDrive(self.source, self.cloud)
        self.addCleanup(patch.stopall)
        patch.object(B, "ensure_disk_space").start()
        patch.object(R, "ensure_disk_space").start()

    def put(self, name, data=b"checkpoint content"):
        p = self.source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return p

    def save(self, reason="epoch"):
        with redirect_stdout(io.StringIO()):
            return self.backup.backup(reason)

    def restore(self, **kwargs):
        destination = self.root / "restored"
        with redirect_stdout(io.StringIO()):
            result = self.backup.restore(destination, **kwargs)
        return destination, result

    def alter_manifest(self, receipt, change):
        folder = self.cloud / "snapshots" / receipt["snapshot"]
        p = folder / "manifest.json"
        manifest = json.loads(p.read_bytes())
        change(manifest)
        p.write_text(json.dumps(manifest), encoding="utf-8")
        marker = json.loads((folder / "VERIFIED.json").read_bytes())
        marker["manifest_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        (folder / "VERIFIED.json").write_text(json.dumps(marker), encoding="utf-8")

    def test_preflight_verifies_a_real_write_even_with_no_results(self):
        with redirect_stdout(io.StringIO()):
            receipt = self.backup.preflight()
        self.assertTrue(self.backup._ready)
        self.assertTrue((self.cloud / "probes" / receipt["probe"] / "probe.json").exists())
        self.assertFalse((self.cloud / "snapshots").exists())
        operations = [o for _, o in self.backup.operations]
        self.assertIn("preflight verification", operations)

    def test_empty_server_preflight_does_not_shadow_previous_backup(self):
        self.put("graph_training/x/epoch.pt")
        receipt = self.save()
        empty = self.root / "empty-server"
        empty.mkdir()
        other = FakeDrive(empty, self.cloud)
        with redirect_stdout(io.StringIO()):
            other.preflight()
        _, restored = self.restore()
        self.assertEqual(restored["snapshot"], receipt["snapshot"])

    def test_empty_results_cannot_publish_a_snapshot(self):
        with self.assertRaisesRegex(B.DriveBackupError, "No committed"):
            self.save()
        self.assertFalse((self.cloud / "snapshots").exists())

    def test_round_trip_committed_files_and_duplicate_content(self):
        self.put("graph_training/x/epoch1.pt")
        self.put("graph_training/x/epoch1.json", b"{}")
        self.put("checkpoints/z/pred.parquet", b"prediction")
        self.put("predictions/output.parquet", b"prediction")
        self.put("optimal_groups.parquet", b"rule")
        receipt = self.save()
        self.assertEqual(receipt["file_count"], 5)
        self.assertEqual(len(list((self.cloud / "objects").iterdir())), 4)
        destination, restored = self.restore()
        self.assertEqual(restored["snapshot"], receipt["snapshot"])
        for item in self.backup._inventory():
            self.assertEqual((destination / item["path"]).read_bytes(), (self.source / item["path"]).read_bytes())

    def test_repeat_uses_content_objects_without_snapshot_overwrite(self):
        p = self.put("graph_training/x/current.pt", b"first")
        first = self.save()
        p.write_bytes(b"second")
        second = self.save()
        self.assertNotEqual(first["snapshot"], second["snapshot"])
        self.assertEqual(len(list((self.cloud / "objects").iterdir())), 2)
        folder = self.cloud / "snapshots" / first["snapshot"]
        self.assertTrue((folder / "VERIFIED.json").exists())
        destination, result = self.restore(snapshot=first["snapshot"])
        self.assertEqual((destination / "graph_training/x/current.pt").read_bytes(), b"first")

    def test_excludes_cache_secrets_logs_receipts_and_temporary_files(self):
        self.put("graph_training/x/epoch.pt")
        for name in ("work/cache.bin", ".env", "credentials.json", "run.log", "drive_receipts/old.json",
                     "graph_training/x/file.tmp", "graph_training/.pending/data.pt", "checkpoints/private.log"):
            self.put(name)
        self.assertEqual(self.save()["file_count"], 1)

    def test_partial_new_backup_preserves_previous_published_snapshot(self):
        p = self.put("graph_training/x/epoch.pt", b"old")
        first = self.save()
        p.write_bytes(b"new")
        self.backup.fail_on.add("publication copy")
        with self.assertRaises(B.DriveBackupError):
            self.save()
        self.backup.fail_on.clear()
        destination, result = self.restore()
        self.assertEqual(result["snapshot"], first["snapshot"])
        self.assertEqual((destination / "graph_training/x/epoch.pt").read_bytes(), b"old")

    def test_failed_checksum_never_publishes(self):
        self.put("graph_training/x/epoch.pt")
        self.backup.fail_on.add("object verification")
        with self.assertRaises(B.DriveBackupError):
            self.save()
        self.assertFalse((self.cloud / "snapshots").exists())
        self.assertTrue((self.source / "graph_training/x/epoch.pt").exists())

    def test_source_changed_during_copy_stops_before_publication(self):
        self.backup.change_after_check = self.put("graph_training/x/current.pt")
        with self.assertRaisesRegex(B.DriveBackupError, "changed"):
            self.save()
        self.assertFalse((self.cloud / "snapshots").exists())

    def test_restore_rejects_existing_files_without_changing_them(self):
        dest = self.root / "existing"
        dest.mkdir()
        p = dest / "keep.txt"
        p.write_text("original")
        with self.assertRaisesRegex(B.DriveBackupError, "new or empty"):
            self.backup.restore(dest)
        self.assertEqual(p.read_text(), "original")

    def test_object_corruption_is_detected_before_installing_results(self):
        p = self.put("graph_training/x/epoch.pt")
        self.save()
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        (self.cloud / "objects" / sha).write_bytes(b"corrupt")
        with self.assertRaisesRegex(B.DriveBackupError, "SHA-256"):
            self.restore()
        self.assertFalse((self.root / "restored").exists())

    def test_malformed_latest_publication_is_ignored(self):
        self.put("graph_training/x/epoch.pt")
        first = self.save()
        second = self.save()
        (self.cloud / "snapshots" / second["snapshot"] / "VERIFIED.json").write_bytes(b"{incomplete")
        _, result = self.restore()
        self.assertEqual(result["snapshot"], first["snapshot"])

    def test_restore_rejects_unsafe_paths_and_duplicate_entries(self):
        self.put("graph_training/a.pt")
        for name in ("../outside", "checkpoints/../../outside", "/absolute", "C:/outside", "predictions\\outside"):
            with self.subTest(path=name):
                receipt = self.save()
                self.alter_manifest(receipt, lambda m: m["files"].append({"path": name, "bytes": 0, "sha256": "0" * 64}))
                with self.assertRaisesRegex(B.DriveBackupError, "valid published"):
                    self.restore(snapshot=receipt["snapshot"])
        self.assertFalse((self.root / "outside").exists())
        self.put("graph_training/a.pt")
        receipt = self.save()
        self.alter_manifest(receipt, lambda m: m["files"].append(dict(m["files"][0])))
        with self.assertRaises(B.DriveBackupError):
            self.restore(snapshot=receipt["snapshot"])

    def test_epoch_schedule_and_restored_complete_backup(self):
        with patch.object(self.backup, "backup") as save:
            for epoch in (1, 2, 4, 5, 6, 10):
                self.backup.on_checkpoint(None, {"epoch": epoch, "finished": False})
            self.backup.on_checkpoint(None, {"epoch": 11, "finished": True})
            self.backup.on_checkpoint(None, {"epoch": 11, "finished": True, "restored": True})
        self.assertEqual(save.call_count, 5)

    def test_selected_symlink_is_rejected(self):
        linked = self.put("graph_training/linked.pt")
        original = Path.is_symlink
        with patch.object(Path, "is_symlink", lambda p: p == linked or original(p)):
            with self.assertRaisesRegex(B.DriveBackupError, "symlink"):
                self.save()

    def test_every_transport_stage_can_stop_without_deleting_local_checkpoint(self):
        p = self.put("graph_training/x/epoch.pt")
        for operation in ("object copy", "object verification", "manifest copy", "manifest verification", "publication copy", "publication verification"):
            with self.subTest(operation=operation):
                self.backup.fail_on = {operation}
                with self.assertRaises(B.DriveBackupError):
                    self.save()
                self.assertEqual(p.read_bytes(), b"checkpoint content")


class ConfigurationAndErrorTests(unittest.TestCase):
    def test_manual_backup_cli_performs_preflight_and_real_backup(self):
        with patch.object(B, "DriveBackup") as factory:
            status = B.main(["backup", "--results", "results", "--remote", "gdrive:TSA"])
        self.assertEqual(status, 0)
        factory.return_value.preflight.assert_called_once_with()
        factory.return_value.backup.assert_called_once_with("manual")

    def test_cli_returns_safe_stop_codes(self):
        for error, expected in ((R.LowDiskSpace("disk stop"), 3), (B.DriveBackupError("backup stop"), 4)):
            with self.subTest(error=type(error).__name__), patch.object(B, "DriveBackup", side_effect=error), redirect_stdout(io.StringIO()):
                self.assertEqual(B.main(["backup", "--results", "results", "--remote", "gdrive:TSA"]), expected)

    def test_disabled_without_remote_and_interval_validation(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(B.DriveBackup.from_env("results"))
        for value in ("0", "-1", "bad"):
            with self.subTest(interval=value), patch.dict(os.environ, {"TSA_DRIVE_REMOTE": "gdrive:TSA", "TSA_DRIVE_EVERY_EPOCHS": value}, clear=True):
                with self.assertRaises(ValueError):
                    B.DriveBackup.from_env("results")

    def test_remote_requires_named_nonroot_folder(self):
        for remote in ("gdrive:", "https://example/token", "gdrive:../x", "gdrive:/x", "gdrive:TSA?token=private", "gdrive:TSA\\x"):
            with self.subTest(remote=remote), self.assertRaises(ValueError):
                B.DriveBackup("results", remote)

    def test_subprocess_errors_are_redacted_and_shell_is_not_used(self):
        backup = B.DriveBackup("results", "gdrive:TSA")
        with patch.object(B.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, b"token=SECRET", b"https://secret")) as run:
            with self.assertRaises(B.DriveBackupError) as error:
                backup._run(["listremotes"], "lookup")
        self.assertNotIn("SECRET", str(error.exception))
        self.assertNotIn("https", str(error.exception))
        self.assertNotIn("shell", run.call_args.kwargs)
        self.assertEqual(run.call_args.args[0], ["rclone", "listremotes"])

    def test_missing_binary_and_timeout_are_safe(self):
        backup = B.DriveBackup("results", "gdrive:TSA")
        for error in (FileNotFoundError("SECRET"), subprocess.TimeoutExpired("token=SECRET", 1)):
            with self.subTest(error=type(error).__name__), patch.object(B.subprocess, "run", side_effect=error):
                with self.assertRaises(B.DriveBackupError) as caught:
                    backup._run(["listremotes"], "lookup")
                self.assertNotIn("SECRET", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
