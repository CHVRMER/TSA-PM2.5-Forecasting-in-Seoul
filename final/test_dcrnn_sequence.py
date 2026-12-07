"""Sequence dispatch checks: no GPU, dataset access or external calls."""
from contextlib import redirect_stdout, redirect_stderr
import importlib.util
import io
import os
from pathlib import Path
import unittest
import sys
import types
from unittest.mock import patch, Mock, call

SOURCE = Path(__file__).resolve().parents[1] / "scripts/run_dcrnn_sequence.py"
SPEC = importlib.util.spec_from_file_location("dcrnn_sequence_test", SOURCE)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


class SequenceTests(unittest.TestCase):
    def setUp(self):
        cwd = Path.cwd()
        self.addCleanup(os.chdir, cwd)
        self.output = io.StringIO()
        self.redirect = redirect_stdout(self.output)
        self.redirect.__enter__()
        self.addCleanup(self.redirect.__exit__, None, None, None)
        self.pipeline_patch = patch("scripts.run_dcrnn_pipeline.main", return_value=0)
        self.pipeline = self.pipeline_patch.start()
        self.addCleanup(self.pipeline_patch.stop)
        self.export = Mock(return_value={"status": "verified"})
        self.export_module = types.ModuleType("scripts.export_dcrnn_results")
        self.export_module.export_results = self.export
        self.export_patch = patch.dict(sys.modules, {"scripts.export_dcrnn_results": self.export_module})
        self.export_patch.start()
        self.addCleanup(self.export_patch.stop)
        self.failure_patch = patch("final.failure_report.report_failure")
        self.report = self.failure_patch.start()
        self.addCleanup(self.failure_patch.stop)

    def test_default_all_targets_dispatch_exact_order_and_full_once_per_phase(self):
        self.assertEqual(M.main([]), 0)
        self.assertEqual([c.args[0] for c in self.pipeline.call_args_list], [
            ["--settings", "full", "nearest_k64", "wind_k64", "--phase", "val"],
            ["--settings", "full", "nearest_k64", "wind_k64", "--phase", "final"],
            ["--settings", "nearest_k32", "wind_k32", "--phase", "val"],
            ["--settings", "nearest_k32", "wind_k32", "--phase", "final"],
        ])
        calls = str(self.pipeline.call_args_list)
        for forbidden in ("optimized", "--quick", "--targets", "--no-resume", "--local-only"):
            self.assertNotIn(forbidden, calls)
        self.assertIn("targets=all 120", self.output.getvalue())
        self.assertIn("SEQUENCE COMPLETE", self.output.getvalue())

    def test_prepare_only_first_stage_and_targets_forwarded(self):
        self.assertEqual(M.main(["--prepare", "--targets", "KR:111151", "KR:111121"]), 0)
        calls = [c.args[0] for c in self.pipeline.call_args_list]
        self.assertTrue(all(c[-3:] == ["--targets", "KR:111151", "KR:111121"] for c in calls))
        self.assertEqual(sum("--prepare" in c for c in calls), 1)
        self.assertIn("--prepare", calls[0])

    def test_custom_order_skip_full(self):
        self.assertEqual(M.main(["--ks", "32", "16", "--skip-full"]), 0)
        calls = [c.args[0] for c in self.pipeline.call_args_list]
        self.assertIn("nearest_k32", calls[0])
        self.assertIn("nearest_k16", calls[2])
        self.assertTrue(all("full" not in c for c in calls))

    def test_failure_stops_before_final_or_next_k(self):
        for index in range(4):
            with self.subTest(stage=index + 1):
                self.pipeline.reset_mock()
                self.pipeline.side_effect = [0] * index + [3]
                self.assertEqual(M.main([]), 3)
                self.assertEqual(self.pipeline.call_count, index + 1)
        self.assertNotIn("SEQUENCE COMPLETE", self.output.getvalue())

    def test_exception_reports_and_stops(self):
        self.pipeline.side_effect = RuntimeError("orchestration failed")
        with self.assertRaises(RuntimeError):
            M.main([])
        self.pipeline.assert_called_once()
        self.report.assert_called_once()
        self.assertIn("FAILED", self.output.getvalue())

    def test_rerun_redispatches_and_keeps_existing_resume_semantics(self):
        self.assertEqual(M.main([]), 0)
        self.assertEqual(M.main([]), 0)
        self.assertEqual(self.pipeline.call_count, 8)
        self.assertEqual([c.args[0] for c in self.pipeline.call_args_list[:4]],
                         [c.args[0] for c in self.pipeline.call_args_list[4:]])

    def test_verified_export_follows_each_final_before_the_next_k(self):
        order = []
        self.pipeline.side_effect = lambda command: order.append(("pipeline", tuple(command))) or 0
        self.export.side_effect = lambda k, **kwargs: order.append(("export", k, kwargs)) or {"status": "verified"}
        self.assertEqual(M.main([]), 0)
        self.assertEqual([event[0] for event in order], ["pipeline", "pipeline", "export", "pipeline", "pipeline", "export"])
        self.assertEqual(self.export.call_args_list, [
            call(64, include_full=True, targets=None),
            call(32, include_full=True, targets=None),
        ])

    def test_export_failure_prevents_the_next_k_and_reports(self):
        self.export.side_effect = RuntimeError("upload could not be verified")
        with self.assertRaises(RuntimeError):
            M.main([])
        self.assertEqual(self.pipeline.call_count, 2)
        self.export.assert_called_once_with(64, include_full=True, targets=None)
        self.report.assert_called_once()
        self.assertNotIn("SEQUENCE COMPLETE", self.output.getvalue())

    def test_unverified_receipt_prevents_next_k(self):
        self.export.return_value = {"status": "pending"}
        with self.assertRaisesRegex(RuntimeError, "verified Drive"):
            M.main([])
        self.assertEqual(self.pipeline.call_count, 2)
        self.export.assert_called_once()

    def test_export_respects_skip_full_and_target_subset(self):
        self.assertEqual(M.main(["--ks", "32", "--skip-full", "--targets", "KR:111151"]), 0)
        self.export.assert_called_once_with(32, include_full=False, targets=["KR:111151"])

    def test_invalid_or_duplicate_k_refuses_before_dispatch(self):
        for values in (("0",), ("-1",), ("bad",), ("8", "8")):
            with self.subTest(values=values), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                M.main(["--ks", *values])
        self.pipeline.assert_not_called()


if __name__ == "__main__":
    unittest.main()
