"""The paid-GPU launcher refuses silent CPU/no-backup starts; no training."""
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
class VastLauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name) / "portable-clone"
        (root / "scripts").mkdir(parents=True)
        source = Path(__file__).resolve().parents[1] / "scripts/run_dcrnn_vast.py"
        target = root / "scripts/run_dcrnn_vast.py"
        target.write_bytes(source.read_bytes())
        spec = importlib.util.spec_from_file_location("vast_launcher_test", target)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.repo = root
        before, path = Path.cwd(), list(sys.path)
        self.addCleanup(os.chdir, before)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), path))
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch("final.failure_report.report_failure"))
        self.stack.enter_context(patch.dict(os.environ, {"TSA_DRIVE_REMOTE": "gdrive:TSA/Test"}, clear=True))
        self.cuda = self.stack.enter_context(patch("torch.cuda.is_available", return_value=True))
        self.terrain = self.stack.enter_context(patch("final.s08_optimize.require_terrain_inputs"))
        self.run = self.stack.enter_context(patch("final.experiments.run", return_value=pd.DataFrame()))
        self.stack.enter_context(patch("final.evaluate.score", return_value=pd.DataFrame({"mae": [1.]})))

    def invoke(self, args=()):
        with redirect_stdout(io.StringIO()):
            return self.module.main(list(args))

    def test_default_is_one_target_single_seed_with_drive_and_new_namespace(self):
        self.assertEqual(self.invoke(), 0)
        self.run.assert_called_once_with("D", "nearest_k8", scheme="loso", phase="val", scenario="loso",
                                        seeds=(11,), quick=False, targets=["KR:111151"], resume=True)
        self.assertEqual(Path(os.environ["TSA_WORK"]), self.repo / "work/asos_final_terrain_v1")
        self.assertEqual(Path(os.environ["TSA_RESULTS"]), self.repo / "results/asos_final_terrain_v1")

    def test_explicit_k64_is_forwarded_without_altering_model_or_seed(self):
        for setting in ("nearest_k64", "wind_k64"):
            self.invoke(("--all-targets", "--setting", setting))
            self.assertEqual(self.run.call_args.args, ("D", setting))
            self.assertEqual(self.run.call_args.kwargs["seeds"], (11,))
            self.assertIsNone(self.run.call_args.kwargs["targets"])

    def test_missing_drive_is_rejected_before_gpu_or_training(self):
        os.environ.pop("TSA_DRIVE_REMOTE")
        with redirect_stdout(io.StringIO()), patch("sys.stderr", new=io.StringIO()):
            with self.assertRaises(SystemExit):
                self.invoke()
        self.cuda.assert_not_called()
        self.run.assert_not_called()

    def test_cuda_unavailable_does_not_silently_use_cpu(self):
        self.cuda.return_value = False
        with patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
            self.invoke()
        self.terrain.assert_not_called()
        self.run.assert_not_called()

    def test_explicit_scope_and_phase_are_forwarded_and_all_targets_is_opt_in(self):
        self.invoke(("--all-targets", "--phase", "final", "--setting", "optimized_k8", "--no-resume"))
        self.assertIsNone(self.run.call_args.kwargs["targets"])
        self.assertEqual(self.run.call_args.kwargs["phase"], "final")
        self.assertFalse(self.run.call_args.kwargs["resume"])

    def test_backup_failure_is_a_stop_and_local_only_is_explicit(self):
        from final.drive_backup import DriveBackupError
        self.run.side_effect = DriveBackupError("failed verification")
        self.assertEqual(self.invoke(), 3)
        self.run.side_effect = None
        self.invoke(("--local-only", "--quick"))
        self.assertNotIn("TSA_DRIVE_REMOTE", os.environ)
        self.assertTrue(self.run.call_args.kwargs["quick"])


if __name__ == "__main__":
    unittest.main()
