"""Whole-cohort pipeline orchestration with no GPU work or network."""
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from final import config as C


class FullPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        repo = self.root / "clone"
        (repo / "scripts").mkdir(parents=True)
        source = Path(__file__).resolve().parents[1] / "scripts/run_dcrnn_pipeline.py"
        target = repo / "scripts/run_dcrnn_pipeline.py"
        target.write_bytes(source.read_bytes())
        spec = importlib.util.spec_from_file_location("pipeline_test", target)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        cwd = Path.cwd()
        self.addCleanup(os.chdir, cwd)
        self.stack.enter_context(patch.dict(os.environ, {"TSA_DRIVE_REMOTE": "gdrive:TSA/Errors", "TSA_RESULTS": str(self.root / "results")}, clear=True))
        self.stack.enter_context(patch.object(C, "RESULTS", self.root / "results"))
        self.drive = Mock()
        self.stack.enter_context(patch("final.drive_backup.DriveBackup.from_env", return_value=self.drive))
        self.train = self.stack.enter_context(patch("scripts.run_dcrnn_vast.main", return_value=0))
        self.report = self.stack.enter_context(patch("final.failure_report.report_failure"))
        C.RESULTS.mkdir()
        for name in ("optimal_groups.parquet", "optimization_manifest.json", "shap_groups.parquet"):
            (C.RESULTS / name).write_text("fixture")

    def test_default_runs_four_policies_for_all_120_and_no_quick(self):
        self.assertEqual(self.module.main([]), 0)
        self.assertEqual(self.train.call_count, 4)
        for call in self.train.call_args_list:
            self.assertIn("--all-targets", call.args[0])
            self.assertNotIn("--quick", call.args[0])

    def test_explicit_k64_runs_all_targets_without_optimized_or_s08(self):
        for path in C.RESULTS.iterdir():
            path.unlink()
        self.assertEqual(self.module.main(["--settings", "full", "nearest_k64", "wind_k64"]), 0)
        self.assertEqual(self.train.call_count, 3)
        self.assertEqual([call.args[0][1] for call in self.train.call_args_list], ["full", "nearest_k64", "wind_k64"])
        self.assertTrue(all("--all-targets" in call.args[0] for call in self.train.call_args_list))

    def test_preparation_failure_reports_error_and_stops_before_training(self):
        with patch.object(self.module, "prepare_step", side_effect=RuntimeError("failed preprocessing")):
            with self.assertRaises(RuntimeError):
                self.module.main(["--prepare"])
        self.report.assert_called_once()
        self.train.assert_not_called()

    def test_failed_training_stops_later_policies(self):
        self.train.side_effect = [0, 3]
        self.assertEqual(self.module.main([]), 3)
        self.assertEqual(self.train.call_count, 2)

    def test_child_error_records_bounded_sanitized_output(self):
        process = Mock(stdout=io.StringIO("RuntimeError: token=private-value\n"))
        process.wait.return_value = 7
        from final.failure_report import failure_scope
        with patch.object(self.module.subprocess, "Popen", return_value=process), redirect_stdout(io.StringIO()) as output:
            with self.assertRaises(RuntimeError):
                with failure_scope({}):
                    self.module.prepare_step("final.features", ("--pairs",))
        self.assertNotIn("private-value", output.getvalue())
        context = self.report.call_args.args[1]
        self.assertEqual(context["module"], "final.features")
        self.assertEqual(context["returncode"], 7)
        self.assertNotIn("private-value", str(context))


if __name__ == "__main__":
    unittest.main()
