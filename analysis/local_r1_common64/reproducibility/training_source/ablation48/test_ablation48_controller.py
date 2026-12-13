"""Small isolated overlay tests; never inspect or change a running experiment."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


PROJECT = Path("C:/Users/kimjy/.codex/worktrees/targets64-ablation/TSA")
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from final import ablation as A
from final import ablation_checkpoint as CP
from final import config as C
from final.model_b import _params
from final.runtime import atomic_json, digest
from final.test_ablation_runner import COLS, TinyTable
import ablation48_controller as O


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tsa_overlay48_test_")
        self.root = Path(self.temp.name)
        self.saved = C.WORK, C.RESULTS
        self.keys = ["KR:111274", "KR:632132"]
        params = _params(11)
        params.update(num_threads=1, min_data_in_leaf=2, num_leaves=5)
        self.contract = {
            "contract_id": "small-overlay-integration", "targets": self.keys,
            "columns": COLS, "categories": {"coastal": ["False", "True"]},
            "params": params, "max_rounds": 6, "patience": 2,
        }
        self.args = argparse.Namespace(
            project=str(PROJECT), work=str(self.root/"work"), results=str(self.root/"results"),
            groups=["BASE", "G1"], horizons=[0], phase="all", threads=1,
            checkpoint_every=2, progress_every=0, reference=None,
            reference_manifest=None, baseline=None, n_boot=0,
            roster=str(self.root/"roster.json"), resume_policy="warm", command="run",
        )
        self.tables = {
            role: TinyTable(self.keys if role == "evaluation" else ["dev1", "dev2"], years, role)
            for role, years in [("internal_train", [2021, 2022]), ("internal_valid", [2023]),
                                ("outer", [2021, 2022, 2023]), ("evaluation", [2023, 2024])]
        }
        self.calls = []
        self.stack = ExitStack()
        self.stack.enter_context(patch.object(O, "_plan"))
        self.stack.enter_context(patch.object(A, "preflight", return_value=self.contract))
        self.stack.enter_context(patch.object(A, "UncachedWindStore"))
        self.stack.enter_context(patch.object(A, "_table", side_effect=lambda c, s, r, a: self.tables[r]))
        real_fit = CP.fit_checked

        def limited(*pos, **kw):
            pos = list(pos)
            pos[5] = min(pos[5], self.contract["max_rounds"])
            kw["patience"] = self.contract["patience"]
            model, info = real_fit(*pos, **kw)
            self.calls.append({"directory": str(pos[3]), "info": info})
            return model, info

        self.stack.enter_context(patch.object(CP, "fit_checked", side_effect=limited))
        A.configure(self.args)

    def tearDown(self):
        self.stack.close()
        C.WORK, C.RESULTS = self.saved
        self.temp.cleanup()

    def run_overlay(self):
        # run_locked requires precisely the same OS lock used by the old runner.
        with A.process_lock(Path(self.args.results)/"runner.lock"):
            return O.run_locked(A, self.args, self.contract, {})

    def tuning_path(self, group="G1"):
        return Path(self.args.results)/"fits"/group/"h0"/"tuning"

    def create_tuning(self, group="G1"):
        from final.ablation_groups import project_columns
        cols = COLS if group == "BASE" else project_columns(COLS, group)
        tr, va = self.tables["internal_train"], self.tables["internal_valid"]
        ir, vr = tr.rows(0, years=(2021, 2022)), va.rows(0, years=(2023,))
        return CP.fit_checked(
            tr.sequence(ir, cols), tr.labels(0, ir), self.contract["params"], self.tuning_path(group),
            {"contract_id": self.contract["contract_id"], "group": group, "h": 0, "role": "tuning",
             "data": [tr.metadata, va.metadata]}, 2000,
            valid_X=va.sequence(vr, cols), valid_y=va.labels(0, vr), valid_stations=va.stations(vr),
            patience=100, checkpoint_every=2, progress_every=0,
            feature_names=cols, categorical_feature=[c for c in cols if c in self.contract["categories"]],
            resume=True,
        )

    def test_tune_final_only_and_completed_reuse(self):
        status = self.run_overlay()
        self.assertEqual(len(self.calls), 4)  # BASE and G1, tuning + final each.
        self.assertEqual([Path(c["directory"]).name for c in self.calls],
                         ["tuning", "final", "tuning", "final"])
        self.assertFalse(list(Path(self.args.results).glob("fits/*/*/val")))
        self.assertFalse(list(Path(self.args.results).glob("predictions/*__val__*.parquet")))
        self.assertEqual(status["expected_ablation_prediction_units"], 24)
        self.assertTrue(status["requested_groups_complete"])
        self.assertFalse(status["all_six_groups_training_complete"])
        self.assertEqual(status["status"], "complete_comparison")
        self.run_overlay()
        self.assertEqual(len(self.calls), 4)

    def test_original_runner_completed_results_are_reused_without_fit(self):
        self.args.groups = ["G1"]
        A.run(self.args)
        self.assertEqual(len(self.calls), 3)
        results = Path(self.args.results)
        preserved = {p: O.sha(p) for pattern in ("predictions/*__val__*", "fits/G1/h0/val/*", "analysis/*")
                     for p in results.glob(pattern) if p.is_file()}
        self.assertTrue(preserved)
        self.calls.clear()
        status = self.run_overlay()
        self.assertEqual(self.calls, [])
        self.assertEqual(status["prediction_units"], 1)
        self.assertEqual({p: O.sha(p) for p in preserved}, preserved)
        self.assertTrue((results/"analysis48/comparison_manifest.json").is_file())

    def test_completed_tuning_without_selection_recovers_without_retraining(self):
        self.args.groups = ["G1"]
        self.create_tuning()
        model_path = self.tuning_path()/"model.txt"
        before = O.sha(model_path)
        self.assertFalse((self.tuning_path()/"selection.json").exists())
        self.calls.clear()
        self.run_overlay()
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(self.calls[0]["info"]["reused"])
        self.assertEqual(O.sha(model_path), before)
        self.assertTrue((self.tuning_path()/"selection.json").is_file())

    def test_original_partial_tuning_checkpoint_is_resumed(self):
        self.args.groups = ["G1"]
        original = CP._CheckpointCallback.__call__

        def interrupt(instance, env):
            original(instance, env)
            if instance.state["rounds_completed"] == 2:
                raise KeyboardInterrupt("synthetic interrupted original tuning")

        with patch.object(CP._CheckpointCallback, "__call__", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.create_tuning()
        pointer = self.tuning_path()/"checkpoints/latest.json"
        self.assertTrue(pointer.is_file())
        self.run_overlay()
        info = self.calls[0]["info"]
        self.assertTrue(info["resumed"])
        self.assertEqual(info["resume_events"][-1]["from_iteration"], 2)

    def test_partial_final_resumes_and_completed_final_predicts_without_retraining(self):
        self.args.groups = ["G1"]
        original = CP._CheckpointCallback.__call__

        def interrupt_final(instance, env):
            if instance.tuning:
                item = env.evaluation_result_list[0]
                if hasattr(item, "metric_value"):
                    item = type(item)(dataset_name=item.dataset_name, metric_name=item.metric_name,
                                      metric_value=float(100-env.iteration), maximize=False)
                else:
                    item = (item[0], item[1], float(100-env.iteration), item[3])
                env.evaluation_result_list[:] = [item]
            original(instance, env)
            if instance.root.name == "final" and instance.state["rounds_completed"] == 2:
                raise KeyboardInterrupt("synthetic interrupted final")

        with patch.object(CP._CheckpointCallback, "__call__", interrupt_final):
            with self.assertRaises(KeyboardInterrupt):
                self.run_overlay()
        self.calls.clear()
        self.run_overlay()
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(self.calls[0]["info"]["resumed"])
        self.assertEqual(self.calls[0]["info"]["resume_events"][-1]["from_iteration"], 2)
        pred = Path(self.args.results)/"predictions/G1__final__h0.parquet"
        pred.unlink()
        pred.with_suffix(".complete.json").unlink()
        self.calls.clear()
        self.run_overlay()
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(self.calls[0]["info"]["reused"])
        self.assertTrue(pred.is_file())

    def test_selection_group_h_and_checksum_are_checked(self):
        self.args.groups = ["G1"]
        self.run_overlay()
        path = self.tuning_path()/"selection.json"
        valid = O.read_json(path)
        from final.ablation_groups import project_columns
        columns = project_columns(COLS, "G1")
        self.assertGreater(O._selection(self.contract, "G1", 0, columns, path), 0)
        for field, value in [("group", "G2"), ("h", 3), ("h", False), ("best_iteration", True)]:
            with self.subTest(field=field, value=value):
                bad = dict(valid)
                bad[field] = value
                bad.pop("sha256")
                bad["sha256"] = digest(bad)
                atomic_json(path, bad)
                with self.assertRaises(ValueError):
                    O._selection(self.contract, "G1", 0, columns, path)
        bad = dict(valid, sha256="bad")
        atomic_json(path, bad)
        with self.assertRaisesRegex(ValueError, "checksum"):
            O._selection(self.contract, "G1", 0, columns, path)
        atomic_json(path, valid)

    def test_original_os_lock_blocks_transition_before_checks_or_plan_writes(self):
        lock = Path(self.args.results)/"runner.lock"
        with A.process_lock(lock), patch.object(O, "verify_base") as verify, \
             patch.object(O, "_read_contract") as read, patch.object(A, "preflight") as preflight:
            with self.assertRaisesRegex(RuntimeError, "Another ablation command"):
                O.execute(A, self.args)
        verify.assert_not_called()
        read.assert_not_called()
        preflight.assert_not_called()
        self.assertFalse((Path(self.args.results)/"execution_plan48.json").exists())
        self.assertEqual(list(Path(self.args.results).iterdir()), [lock])

    def test_separate_process_entrypoint_obeys_the_original_os_lock(self):
        lock = Path(self.args.results)/"runner.lock"
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        command = [sys.executable, "-B", "-X", "utf8",
                   str(Path(__file__).parent/"run_targets64_ablation48.py"), "check",
                   "--project", str(PROJECT), "--work", self.args.work,
                   "--results", self.args.results, "--threads", "1"]
        with A.process_lock(lock):
            child = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                                   env=environment, timeout=60, check=False)
        self.assertEqual(child.returncode, 1, child.stdout+child.stderr)
        self.assertIn("Another ablation command is running", child.stdout+child.stderr)
        self.assertFalse((Path(self.args.results)/"execution_plan48.json").exists())
        self.assertEqual(list(Path(self.args.results).iterdir()), [lock])

    def test_completion_status_requires_final24_never_external_val(self):
        final = {(g, "final", h) for g in O.GROUPS for h in O.HORIZONS}
        complete = O.completion_status(final)
        self.assertTrue(complete["all_six_groups_training_complete"])
        self.assertEqual(complete["expected_ablation_prediction_units"], 24)
        self.assertEqual(complete["missing_units"], [])
        self.assertFalse(O.completion_status({(g, "val", h) for g in O.GROUPS for h in O.HORIZONS})[
            "all_six_groups_training_complete"])
        missing = O.completion_status(final-{("G6", "final", 12)})
        self.assertEqual(missing["missing_units"], [["G6", "final", 12]])

    def test_base_code_manifest_accepts_original_and_rejects_tamper(self):
        project = self.root/"base"
        file = project/"final/example.py"
        file.parent.mkdir(parents=True)
        file.write_text("approved = True\n", encoding="utf-8")
        manifest_path = self.root/"base_manifest.json"
        manifest = {"version": O.PLAN_VERSION, "files": {"final/example.py": O.sha(file)}}
        atomic_json(manifest_path, manifest)
        self.assertEqual(O.verify_base(project, manifest_path), manifest)
        file.write_text("approved = False\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "reuse refused"):
            O.verify_base(project, manifest_path)
        atomic_json(manifest_path, {"version": O.PLAN_VERSION, "files": {"../escape.py": "anything"}})
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            O.verify_base(project, manifest_path)

    def test_saved_contract_checksum_input_signature_threads_and_source_are_verified(self):
        from final import features as F
        work = Path(self.args.work)
        work.mkdir(parents=True)
        panel = work/"panel.npz"
        panel.write_bytes(b"synthetic prepared input only")
        fake_source = self.root/"fake_source/ablation.py"
        fake_source.parent.mkdir()
        fake_source.write_text("original_code = True\n", encoding="utf-8")
        contract = dict(self.contract)
        contract.update(
            split={"source": "metadata excluded from scientific hash",
                   "comparison_requires_reference_split_confirmation": True},
            code={"ablation.py": O.sha(fake_source)},
            input_signatures={"panel.npz": F.file_signature(panel)},
        )
        path = Path(self.args.results)/"experiment_contract.json"

        def save(value):
            value = json.loads(json.dumps(value))
            value.pop("contract_id", None)
            hashed = json.loads(json.dumps(value))
            hashed["split"].pop("source", None)
            hashed["split"].pop("comparison_requires_reference_split_confirmation", None)
            value["contract_id"] = digest(hashed)
            atomic_json(path, value)
            return value

        valid = save(contract)
        with patch.object(A, "target_keys", return_value=self.keys), patch.object(A, "__file__", str(fake_source)):
            self.assertEqual(O._read_contract(A, self.args)["contract_id"], valid["contract_id"])
            changed = dict(valid, contract_id="bad")
            atomic_json(path, changed)
            with self.assertRaisesRegex(ValueError, "checksum"):
                O._read_contract(A, self.args)
            changed = dict(valid, params=dict(valid["params"], num_threads=2))
            save(changed)
            with self.assertRaisesRegex(ValueError, "threads"):
                O._read_contract(A, self.args)
            save(valid)
            fake_source.write_text("original_code = False\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "scientific code"):
                O._read_contract(A, self.args)
            fake_source.write_text("original_code = True\n", encoding="utf-8")
            panel.write_bytes(b"different synthetic prepared input with changed length")
            with self.assertRaisesRegex(ValueError, "path/content signature"):
                O._read_contract(A, self.args)


if __name__ == "__main__":
    unittest.main()
