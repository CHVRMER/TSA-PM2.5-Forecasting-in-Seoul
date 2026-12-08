"""Graph fit/checkpoint/Drive orchestration; no remote network or nationwide data."""
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from final import config as C, data as D, experiments as E, features as F


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
class GraphBackupIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.temp.name)
        for name, value in (("WORK", self.root / "work"), ("RESULTS", self.root / "results"), ("HORIZONS", (0,))):
            self.stack.enter_context(patch.object(C, name, value))
        self.stack.enter_context(patch.object(D, "rounds", return_value=[["KR:T"]]))
        self.stack.enter_context(patch.object(F, "train_targets", return_value=["KR:A", "KR:B"]))
        self.stack.enter_context(patch.object(E, "store_for", return_value=SimpleNamespace()))
        self.manifest = {"train_keys": ["KR:A"], "validation_keys": ["KR:B"],
                         "excluded": ["KR:T", "KR:B"], "train_years": [2021, 2022], "validation_year": 2023}
        self.stack.enter_context(patch.object(D, "internal_validation_manifest", return_value=self.manifest))
        self.ev = pd.DataFrame({"station_key": ["KR:T"], "time_kst": [pd.Timestamp("2023-06-01", tz=C.TZ)], "y_h0": [10.]})
        self.table = self.stack.enter_context(patch.object(D, "eval_table", return_value=self.ev))
        from final import model_cd as M
        self.stack.enter_context(patch.object(M, "build_samples", return_value={"meta": self.ev[["station_key", "time_kst"]]}))
        self.calls = []
        outer = self
        class FakeRunner:
            def __init__(self, *args):
                self.epochs = 2
            def fit(self, tr, va, seed, **kwargs):
                outer.calls.append((va is not None, kwargs))
                self.checkpoint_path = C.RESULTS / "graph_training" / ("tune.pt" if va is not None else "fit.pt")
                self.checkpoint_identity = "test-identity"
                return self
            def predict(self, samples):
                return np.array([[9.]])
        self.stack.enter_context(patch.object(M, "Runner", FakeRunner))
        from final.drive_backup import DriveBackup
        self.drive = Mock()
        self.factory = self.stack.enter_context(patch.object(DriveBackup, "from_env", return_value=self.drive))

    def run_model(self, model="D", **kwargs):
        with redirect_stdout(io.StringIO()):
            return E.run(model, "nearest_k8", targets=["KR:T"], seeds=(11,), **kwargs)

    def test_graph_stages_have_independent_resume_contexts_and_drive_hooks(self):
        result = self.run_model()
        self.assertEqual(len(self.calls), 2)
        self.assertEqual([item[1]["checkpoint_context"]["stage"] for item in self.calls], ["internal_validation", "outer_refit"])
        for _, kwargs in self.calls:
            self.assertEqual(kwargs["checkpoint_dir"], C.RESULTS / "graph_training")
            self.assertTrue(kwargs["resume"])
            kwargs["on_checkpoint"](C.RESULTS / "graph_training/test.pt", {"epoch": 1, "finished": False})
            self.drive.on_checkpoint.assert_called_with(C.RESULTS / "graph_training/test.pt", {"epoch": 1, "finished": False})
            self.assertEqual(kwargs["checkpoint_context"]["held"], ["KR:T"])
        self.drive.preflight.assert_called_once()
        self.assertEqual([item.args[0] for item in self.drive.backup.call_args_list],
                         ["shared-graph-epoch-selection", "completed-experiment-unit", "completed-experiment-run"])
        self.assertEqual(result.y_hat.tolist(), [9.])

    def test_preflight_failure_precedes_expensive_input_assembly(self):
        from final.drive_backup import DriveBackupError
        self.drive.preflight.side_effect = DriveBackupError("unavailable")
        with self.assertRaises(DriveBackupError):
            self.run_model()
        self.table.assert_not_called()
        self.assertEqual(self.calls, [])

    def test_backup_failure_preserves_completed_unit_for_retry(self):
        from final.drive_backup import DriveBackupError
        def fail_unit(reason):
            if reason == "completed-experiment-unit":
                raise DriveBackupError("failed upload")
        self.drive.backup.side_effect = fail_unit
        with self.assertRaises(DriveBackupError):
            self.run_model()
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(list((C.RESULTS / "checkpoints").glob("*/*.parquet")))
        self.drive.backup.side_effect = None
        result = self.run_model()
        self.assertEqual(len(self.calls), 2, "Completed training must not repeat after upload failure")
        self.assertEqual(result.y_hat.tolist(), [9.])

    def test_shared_selection_upload_failure_stops_before_outer_fit_and_keeps_choice(self):
        from final.drive_backup import DriveBackupError
        self.drive.backup.side_effect = DriveBackupError("selection backup failed")
        with self.assertRaisesRegex(DriveBackupError, "selection backup failed"):
            self.run_model()
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(list((C.RESULTS / "checkpoints/shared_graph_epochs").glob("*.json")))
        self.drive.backup.side_effect = None
        self.run_model()
        self.assertEqual(len(self.calls), 2, "Saved stopping choice must avoid a second tuning fit")

    def test_local_only_keeps_epoch_checkpoints_and_no_resume_is_forwarded(self):
        self.factory.return_value = None
        self.run_model(resume=False)
        for _, kwargs in self.calls:
            self.assertFalse(kwargs["resume"])
            kwargs["on_checkpoint"](C.RESULTS / "graph_training/test.pt", {"epoch": 1, "finished": False})
            self.drive.on_checkpoint.assert_not_called()
            self.assertEqual(kwargs["checkpoint_dir"], C.RESULTS / "graph_training")
        self.drive.preflight.assert_not_called()

    def test_lightgbm_does_not_enable_graph_drive_or_epoch_persistence(self):
        pred = self.ev[["station_key", "time_kst"]].assign(h=0, y_hat=9., model="B_lgbm")
        with patch.object(E, "_run_lightgbm", return_value=(pred, {})):
            self.run_model(model="B")
        self.factory.assert_not_called()
        self.drive.preflight.assert_not_called()


if __name__ == "__main__":
    unittest.main()
