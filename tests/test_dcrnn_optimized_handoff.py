"""실제 학습·GPU·Drive 연결 없이 실행 순서와 저장 보호를 확인합니다."""
from contextlib import contextmanager
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_dcrnn_optimized.py"
spec = importlib.util.spec_from_file_location("dcrnn_optimized_handoff", SCRIPT)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


@contextmanager
def temporary_modules(values):
    """대상 mock 모듈만 복원하여 NumPy/Arrow C 확장을 재import하지 않습니다."""
    old = {key: sys.modules.get(key) for key in values}
    sys.modules.update(values)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


class PreparedPaths(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source, self.work, self.results, self.rules = [self.root / n for n in ("inputs", "work", "results", "rules")]
        self.source.mkdir(); self.rules.mkdir()
        for name in runner.INPUTS:
            (self.source / name).write_bytes(("source-" + name).encode())
        for name in runner.RULES:
            (self.rules / name).write_bytes(("rule-" + name).encode())

    def prepare(self):
        return runner.prepare_paths(self.source, self.work, self.results, self.rules)

    def test_links_preserve_source_and_resume_without_rehashing_inputs(self):
        before = {p.name: p.read_bytes() for p in self.source.iterdir()}
        first = self.prepare()
        for name in runner.INPUTS:
            self.assertTrue(os.path.samefile(self.source / name, self.work / name))
        initial = runner.sha256
        calls = []
        def count(path):
            calls.append(Path(path))
            return initial(path)
        with patch.object(runner, "sha256", side_effect=count):
            self.assertEqual(first, self.prepare())
        self.assertFalse(any(p.parent == self.source for p in calls))
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.source.iterdir()})
        marker = json.loads((self.work / runner.OWNER).read_text())
        self.assertEqual(marker["schema"], "dcrnn-optimized-work-v1")
        self.assertEqual(set(marker["inputs"]), set(runner.INPUTS))

    def test_foreign_rule_refused_without_overwriting_any_rules(self):
        self.prepare()
        before = {p.name: p.read_bytes() for p in self.results.iterdir()}
        (self.rules / runner.RULES[-1]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.results.iterdir()})

    def test_changed_source_refused(self):
        self.prepare()
        (self.source / runner.INPUTS[0]).write_bytes(b"changed source")
        with self.assertRaises(ValueError):
            self.prepare()

    def test_initial_error_reports_preserved_and_other_reports_refused(self):
        errors = self.results / "reports/errors"
        errors.mkdir(parents=True)
        report = errors / "first_error.json"
        upload = errors / "first_error.upload.json"
        report.write_bytes(b'{"error":"missing inputs"}')
        upload.write_bytes(b'{"status":"verified"}')
        before = {p.name: p.read_bytes() for p in errors.iterdir()}
        # 오류 기록 외의 결과·폴더·일반 텍스트는 초기화를 허용하지 않습니다.
        for bad in [self.results / "reports/metrics.json", errors / "unexpected.txt",
                    self.results / "checkpoints"]:
            with self.subTest(path=bad):
                if bad.name == "checkpoints":
                    bad.mkdir()
                else:
                    bad.write_bytes(b"keep")
                with self.assertRaises(ValueError):
                    self.prepare()
                self.assertFalse((self.work / runner.OWNER).exists())
                if bad.is_dir():
                    bad.rmdir()
                else:
                    bad.unlink()
        is_symlink = Path.is_symlink
        with patch.object(Path, "is_symlink", autospec=True,
                          side_effect=lambda path: path == report or is_symlink(path)):
            self.assertFalse(runner.initial_results_only(self.results))
        self.prepare()
        self.assertEqual(before, {p.name: p.read_bytes() for p in errors.iterdir()})
        self.assertTrue(all((self.work / n).exists() for n in runner.INPUTS))

    def test_same_nested_and_unowned_paths_refused(self):
        for work, results in [(self.source, self.results), (self.source / "work", self.results),
                              (self.work, self.work / "results")]:
            with self.subTest(work=work, results=results), self.assertRaises(ValueError):
                runner.prepare_paths(self.source, work, results, self.rules)
        self.work.mkdir(); (self.work / "old.bin").write_bytes(b"preserve")
        with self.assertRaises(ValueError):
            self.prepare()
        self.assertTrue((self.work / "old.bin").exists())

    def test_partial_link_initialization_resumes(self):
        original = os.link
        calls = 0
        def interrupted(src, dst):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise KeyboardInterrupt()
            original(src, dst)
        with patch.object(runner.os, "link", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.prepare()
        self.assertTrue((self.work / runner.OWNER).exists())
        self.prepare()
        self.assertTrue(all((self.work / n).exists() for n in runner.INPUTS))

    def test_os_lock_rejects_duplicate_writer_and_releases(self):
        with runner.writer_lock(self.results):
            with self.assertRaises(RuntimeError):
                with runner.writer_lock(self.results):
                    self.fail("duplicate writer entered")
        with runner.writer_lock(self.results):
            pass


class CommandLine(unittest.TestCase):
    def test_defaults_and_single_phase(self):
        args = runner.parse_args(["--inputs", "inputs"])
        self.assertEqual(args.ks, [64, 32])
        self.assertEqual(args.phases, ["val", "final"])
        self.assertEqual(args.device, "auto")
        self.assertEqual(runner.HORIZONS, (0, 3, 6, 12))
        self.assertEqual(runner.TRAINING_MODE, "independent_per_horizon")
        self.assertEqual(runner.parse_args(["--inputs", "inputs", "--phases", "final"]).phases, ["final"])

    def test_invalid_duplicate_and_phase_order_refused(self):
        for tail in [("--ks", "64", "64"), ("--phases", "final", "val"), ("--ks", "8")]:
            with self.subTest(tail=tail), patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                runner.parse_args(["--inputs", "inputs", *tail])

    def test_help_needs_no_final_torch_or_dataset(self):
        result = subprocess.run([sys.executable, "-B", str(SCRIPT), "--help"], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(b"--device", result.stdout)


class Schedule(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.C = types.ModuleType("final.config")
        self.C.WORK = self.root / "work"
        self.C.RESULTS = self.root / "results"
        self.E = types.ModuleType("final.experiments")
        self.R = types.ModuleType("final.runtime")
        self.R.ensure_disk_space = Mock()
        self.R.atomic_json = Mock()
        self.backup = types.ModuleType("final.drive_backup")
        self.factory = Mock()
        self.factory.from_env.return_value = None
        self.backup.DriveBackup = self.factory
        self.failure = types.ModuleType("final.failure_report")
        self.failure.progress = Mock()
        self.final = types.ModuleType("final")
        self.final.__path__ = []
        self.final.config, self.final.experiments, self.final.runtime = self.C, self.E, self.R
        self.modules = {"final": self.final, "final.config": self.C, "final.experiments": self.E,
                        "final.runtime": self.R, "final.drive_backup": self.backup,
                        "final.failure_report": self.failure}
        self.context = temporary_modules(self.modules)
        self.context.__enter__(); self.addCleanup(self.context.__exit__, None, None, None)
        self.complete = set()
        self.calls = []
        def run(model, setting, **kwargs):
            k = int(setting.rsplit("k", 1)[1]); h = kwargs["focus_horizon"]; phase = kwargs["phase"]
            self.calls.append((k, h, phase, kwargs))
            self.complete.add((k, h, phase))
        self.E.run = Mock(side_effect=run)
        def completed(k, h, phase, targets):
            return {"path": "checked", "sha256": "digest"} if (k, h, phase) in self.complete else None
        self.completed = patch.object(runner, "completed_unit", side_effect=completed)
        self.clean = patch.object(runner, "clean_feature_cache", return_value={"files": 1})
        self.publish = patch.object(runner, "publish_aggregates")
        self.completed.start(); self.addCleanup(self.completed.stop)
        self.cleaned = self.clean.start(); self.addCleanup(self.clean.stop)
        self.published = self.publish.start(); self.addCleanup(self.publish.stop)

    def test_default_independent_order_and_auto_resume(self):
        runner.run_sequence([64, 32], ["val", "final"], ["target"])
        expected = [(k, h, phase) for k in [64, 32] for h in runner.HORIZONS for phase in ["val", "final"]]
        self.assertEqual([(k, h, p) for k, h, p, _ in self.calls], expected)
        self.assertEqual(self.cleaned.call_count, 8)
        self.assertEqual(self.published.call_count, 2)
        for k, h, phase, args in self.calls:
            self.assertIs(type(args["focus_horizon"]), int)
            self.assertTrue(args["resume"])
            self.assertEqual(args["seeds"], (11,))
            self.assertEqual(args["scheme"], "common")
            self.assertFalse(args["release_internal_cache"])
        # 같은 완료 단위로 다시 호출해도 force/no-resume를 전달하지 않습니다.
        runner.run_sequence([64], ["final"], ["target"])
        self.assertTrue(all(args["resume"] for *_, args in self.calls))

    def test_val_only_then_final_only_preserves_selection(self):
        runner.run_sequence([64], ["val"], ["target"])
        self.cleaned.assert_not_called()
        self.assertEqual(self.complete, {(64, h, "val") for h in runner.HORIZONS})
        runner.run_sequence([64], ["final"], ["target"])
        self.assertEqual(self.cleaned.call_count, 4)
        self.assertTrue(all((64, h, "val") in self.complete for h in runner.HORIZONS))

    def test_drive_backup_failure_prevents_cleanup(self):
        drive = Mock()
        drive.backup.return_value = {"status": "failed"}
        self.factory.from_env.return_value = drive
        with self.assertRaises(RuntimeError):
            runner.run_sequence([64], ["val", "final"], ["target"])
        self.cleaned.assert_not_called()
        drive.preflight.assert_called_once()
        self.assertEqual(self.calls[0][3]["release_internal_cache"], True)

    def test_drive_preflight_failure_prevents_training(self):
        drive = Mock()
        drive.preflight.side_effect = RuntimeError("write check failed")
        self.factory.from_env.return_value = drive
        with self.assertRaises(RuntimeError):
            runner.run_sequence([64], ["val", "final"], ["target"])
        self.E.run.assert_not_called()
        self.cleaned.assert_not_called()

    def test_bad_completed_metadata_prevents_cleanup(self):
        with patch.object(runner, "completed_unit", side_effect=ValueError("bad metadata")):
            with self.assertRaises(ValueError):
                runner.run_sequence([64], ["val", "final"], ["target"])
        self.cleaned.assert_not_called()

    def test_low_disk_failure_prevents_training(self):
        self.R.ensure_disk_space.side_effect = RuntimeError("low disk")
        with self.assertRaises(RuntimeError):
            runner.run_sequence([64], ["val", "final"], ["target"])
        self.E.run.assert_not_called()
        self.cleaned.assert_not_called()


class CacheGuards(unittest.TestCase):
    def setUp(self):
        Schedule.setUp(self)

    def test_unexpected_cache_member_preserves_all_files(self):
        self.clean.stop()
        work = self.C.WORK; work.mkdir()
        (work / runner.OWNER).write_text(json.dumps(dict(schema="dcrnn-optimized-work-v1",
            purpose="optimized-common12", source_work=str(self.root / "source"))))
        path = work / "features/optimized_k64_h0_test"
        path.mkdir(parents=True)
        (path / "part.parquet").write_bytes(b"keep")
        (path / "checkpoint.pt").write_bytes(b"keep")
        self.E.parse = Mock(return_value={})
        self.E.store_for = Mock(return_value=types.SimpleNamespace(dir=path, fingerprint="test"))
        with self.assertRaises(ValueError):
            runner.clean_feature_cache(64, 0)
        self.assertTrue((path / "part.parquet").exists())
        self.assertTrue((path / "checkpoint.pt").exists())

    def test_exact_cache_only_deleted_preserving_models_and_inputs(self):
        self.clean.stop()
        work = self.C.WORK; work.mkdir()
        (work / runner.OWNER).write_text(json.dumps(dict(schema="dcrnn-optimized-work-v1",
            purpose="optimized-common12", source_work=str(self.root / "source"))))
        (work / "panel.npz").write_bytes(b"keep")
        path = work / "features/optimized_k64_h0_test"
        path.mkdir(parents=True); (path / "part.parquet").write_bytes(b"cache")
        other = work / "features/optimized_k64_h3_test"
        other.mkdir(); (other / "part.parquet").write_bytes(b"keep")
        self.C.RESULTS.mkdir(); (self.C.RESULTS / "model.pt").write_bytes(b"keep")
        self.E.parse = Mock(return_value={})
        self.E.store_for = Mock(return_value=types.SimpleNamespace(dir=path, fingerprint="test"))
        result = runner.clean_feature_cache(64, 0)
        self.assertEqual(result["files"], 1)
        self.assertFalse(path.exists())
        self.assertTrue(other.exists())
        self.assertTrue((work / "panel.npz").exists())
        self.assertTrue((self.C.RESULTS / "model.pt").exists())


class CompletedMetadata(unittest.TestCase):
    def setUp(self):
        Schedule.setUp(self)
        self.completed.stop()
        import hashlib
        self.pd = pd
        self.R.digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        self.R.file_hash = runner.sha256
        self.R.code_fingerprint = lambda: "test-code"
        self.F = types.ModuleType("final.features")
        self.F.inputs_fingerprint = lambda optimized: "test-inputs"
        self.final.features = self.F
        self.features = temporary_modules({"final.features": self.F})
        self.features.__enter__(); self.addCleanup(self.features.__exit__, None, None, None)
        context = dict(model="D", setting="optimized_k64", scheme="common", scenario="loso",
                       code="test-code", features="test-inputs", horizons=list(runner.HORIZONS),
                       common_targets=["KR:test"])
        self.signature = self.R.digest(context)
        directory = self.C.RESULTS / "checkpoints" / self.signature[:20]
        directory.mkdir(parents=True)
        (directory / "manifest.json").write_text(json.dumps(context))
        unit = dict(held=["KR:test"], h=0, seed=11, phase="val")
        stem = directory / self.R.digest(unit)
        self.pred, self.meta = stem.with_suffix(".parquet"), stem.with_suffix(".json")
        frame = pd.DataFrame(dict(model=["D_dcrnn"], station_key=["KR:test"], h=[0],
            time_kst=[pd.Timestamp("2023-01-01", tz="Asia/Seoul")], y_hat=[10.], seed=[11],
            phase=["val"], setting=["optimized_k64"], scheme=["common"], scenario=["loso"]))
        frame.to_parquet(self.pred, index=False)
        self.record = dict(signature=self.signature, unit=unit, rows=1, sha256=runner.sha256(self.pred))
        self.meta.write_text(json.dumps(self.record))

    def test_checks_real_parquet_metadata_and_scope(self):
        value = runner.completed_unit(64, 0, "val", ["KR:test"])
        self.assertEqual(value["rows"], 1)
        self.assertIsNone(runner.completed_unit(64, 0, "final", ["KR:test"]))
        self.assertIsNone(runner.completed_unit(64, 3, "val", ["KR:test"]))

    def test_corrupt_parquet_is_not_completed(self):
        self.pred.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            runner.completed_unit(64, 0, "val", ["KR:test"])

    def test_wrong_model_even_with_matching_checksum_is_refused(self):
        frame = self.pd.read_parquet(self.pred)
        frame["model"] = "A_idw"
        frame.to_parquet(self.pred, index=False)
        self.record["sha256"] = runner.sha256(self.pred)
        self.meta.write_text(json.dumps(self.record))
        with self.assertRaises(ValueError):
            runner.completed_unit(64, 0, "val", ["KR:test"])

    def test_namespace_refuses_changed_training_mode(self):
        self.C.RESULTS = self.root / "namespace_results"
        self.R.atomic_json.side_effect = runner.atomic_json
        initial = runner.claim_namespace(self.C, self.R, ["KR:test"], {"panel": "sha"}, {"rules": "sha"}, "cpu")
        self.assertEqual(initial["training_mode"], "independent_per_horizon")
        marker = self.C.RESULTS / "reports/optimized_namespace.json"
        initial["training_mode"] = "joint_multihorizon"
        marker.write_text(json.dumps(initial))
        with self.assertRaises(ValueError):
            runner.claim_namespace(self.C, self.R, ["KR:test"], {"panel": "sha"}, {"rules": "sha"}, "cpu")


if __name__ == "__main__":
    unittest.main()
