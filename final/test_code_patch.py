"""Code-only patch safety; no real project mutation or external processes."""
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

SOURCE = Path(__file__).resolve().parents[1] / "scripts/apply_code_patch.py"
spec = importlib.util.spec_from_file_location("tsa_code_patch", SOURCE)
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
REAL_ACTIVE_TRAINING = P.active_training


class CodePatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.project = self.root / "project"
        for name, content in {"final/__init__.py": b"", "final/model.py": b"value = 1\n",
                              "scripts/run.py": b"run = 1\n", "datasets/raw.bin": b"raw",
                              "work/feature.parquet": b"cache", "results/pred.parquet": b"result"}.items():
            path = self.project / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        self.base = P.runtime_hash(self.project)
        self.addCleanup(patch.stopall)
        patch.object(P, "active_training", return_value=[]).start()

    def bundle(self, changes=None, alter=None):
        changes = changes or {"final/model.py": b"value = 2\n", "scripts/new.py": b"new = 3\n"}
        # Build target fingerprint in an independent tree.
        target = self.root / "target"
        import shutil
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(self.project, target)
        files = []
        for name, data in changes.items():
            previous = self.project / name
            old = P.sha(previous.read_bytes()) if previous.exists() else None
            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            files.append({"path": name, "old_sha256": old, "new_sha256": P.sha(data), "bytes": len(data)})
        manifest = {"base_commit": "a" * 40, "target_commit": "b" * 40,
                    "base_runtime_sha256": self.base, "target_runtime_sha256": P.runtime_hash(target), "files": files}
        if alter:
            alter(manifest)
        archive = self.root / "patch.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("patch_manifest.json", json.dumps(manifest))
            for name, data in changes.items():
                z.writestr("payload/" + name, data)
        return archive

    def apply(self, archive):
        with redirect_stdout(io.StringIO()):
            return P.apply_patch(archive, self.project)

    def assert_original(self):
        self.assertEqual((self.project / "final/model.py").read_bytes(), b"value = 1\n")
        self.assertEqual((self.project / "work/feature.parquet").read_bytes(), b"cache")
        self.assertEqual((self.project / "results/pred.parquet").read_bytes(), b"result")
        self.assertEqual((self.project / "datasets/raw.bin").read_bytes(), b"raw")

    def test_valid_update_retains_originals_and_never_touches_runtime_data(self):
        result = self.apply(self.bundle())
        self.assertEqual(result["status"], "verified")
        self.assertEqual((self.project / "final/model.py").read_bytes(), b"value = 2\n")
        backup = next((self.project / ".code_update_backups").iterdir())
        self.assertEqual((backup / "original/final/model.py").read_bytes(), b"value = 1\n")
        self.assertEqual((self.project / "work/feature.parquet").read_bytes(), b"cache")
        self.assertEqual((self.project / "results/pred.parquet").read_bytes(), b"result")

    def test_wrong_base_and_wrong_old_file_refuse_before_mutation(self):
        for change in (lambda m: m.update(base_runtime_sha256="0" * 64),
                       lambda m: m["files"][0].update(old_sha256="0" * 64)):
            with self.assertRaises(P.PatchError):
                self.apply(self.bundle(alter=change))
            self.assert_original()
        self.assertFalse((self.project / ".code_update_backups").exists())

    def test_missing_corrupt_and_invalid_python_payloads_refuse(self):
        for change in (lambda m: m["files"][0].update(new_sha256="0" * 64),
                       lambda m: m["files"][0].update(path="final/missing.py")):
            with self.assertRaises((P.PatchError, KeyError)):
                self.apply(self.bundle(alter=change))
            self.assert_original()
        with self.assertRaises(SyntaxError):
            self.apply(self.bundle({"final/model.py": b"def broken(\n"}))
        self.assert_original()

    def test_path_traversal_data_and_unexpected_zip_entries_refuse(self):
        for name in ("../escape.py", "/tmp/escape.py", "datasets/raw.bin", "work/cache.py", "results/x.py", "final/../escape.py", "final/.hidden.py"):
            archive = self.bundle(alter=lambda m: m["files"][0].update(path=name))
            with self.assertRaises(P.PatchError):
                self.apply(archive)
            self.assert_original()
        archive = self.bundle()
        with zipfile.ZipFile(archive, "a") as z:
            z.writestr("unlisted-secret.txt", "ignored?")
        with self.assertRaises(P.PatchError):
            self.apply(archive)
        self.assert_original()

    def test_zip_symlink_entry_refuses_without_mutation(self):
        archive = self.bundle()
        with zipfile.ZipFile(archive, "a") as z:
            link = zipfile.ZipInfo("payload/final/link.py")
            link.create_system = 3
            link.external_attr = 0o120777 << 16
            z.writestr(link, "/etc/passwd")
        with self.assertRaisesRegex(P.PatchError, "symlink"):
            self.apply(archive)
        self.assert_original()
        self.assertFalse((self.project / ".code_update_backups").exists())

    def test_sequence_and_export_detected_from_fake_proc_cmdlines(self):
        proc = self.root / "proc"
        expected = []
        for index, script in enumerate(("run_dcrnn_sequence.py", "export_dcrnn_results.py"), 1):
            pid = P.os.getpid() + index + 1000
            folder = proc / str(pid)
            folder.mkdir(parents=True)
            (folder / "cmdline").write_bytes(b"/usr/bin/python3\0-u\0scripts/" + script.encode() + b"\0")
            expected.append(pid)
        own = proc / str(P.os.getpid())
        own.mkdir()
        (own / "cmdline").write_bytes(b"python3\0scripts/run_dcrnn_sequence.py\0")
        with patch.object(P, "Path", side_effect=lambda name: proc if str(name) == "/proc" else Path(name)), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(sorted(REAL_ACTIVE_TRAINING()), expected)
        self.assertEqual(output.getvalue(), "")
        self.assert_original()

    def test_active_training_refuses_without_backup_or_mutation(self):
        with patch.object(P, "active_training", return_value=[1234]), self.assertRaises(P.PatchError):
            self.apply(self.bundle())
        self.assert_original()
        self.assertFalse((self.project / ".code_update_backups").exists())

    def test_target_hash_failure_rolls_back_and_removes_new_files(self):
        with self.assertRaisesRegex(P.PatchError, "restored"):
            self.apply(self.bundle(alter=lambda m: m.update(target_runtime_sha256="0" * 64)))
        self.assert_original()
        self.assertFalse((self.project / "scripts/new.py").exists())

    def test_commit_failure_rolls_back_prior_write_and_keeps_backup(self):
        original = P.atomic_bytes
        def fail_second(path, data):
            if path == self.project / "scripts/new.py":
                raise OSError("simulated write failure")
            return original(path, data)
        with patch.object(P, "atomic_bytes", side_effect=fail_second), self.assertRaises(P.PatchError):
            self.apply(self.bundle())
        self.assert_original()
        self.assertTrue(list((self.project / ".code_update_backups").glob("*/original/final/model.py")))

    def test_rollback_failure_never_loses_backup_original(self):
        original = P.atomic_bytes
        writes = []
        def fail_rollback(path, data):
            if path == self.project / "final/model.py":
                writes.append(data)
                if len(writes) > 1:
                    raise OSError("rollback blocked")
            if path == self.project / "scripts/new.py":
                raise OSError("commit blocked")
            return original(path, data)
        with patch.object(P, "atomic_bytes", side_effect=fail_rollback), self.assertRaisesRegex(P.PatchError, "rollback was incomplete"):
            self.apply(self.bundle())
        backup = next((self.project / ".code_update_backups").iterdir())
        self.assertEqual((backup / "original/final/model.py").read_bytes(), b"value = 1\n")
        self.assertEqual((self.project / "results/pred.parquet").read_bytes(), b"result")


if __name__ == "__main__":
    unittest.main()
