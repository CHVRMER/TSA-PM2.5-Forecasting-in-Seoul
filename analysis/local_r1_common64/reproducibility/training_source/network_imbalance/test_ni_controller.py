"""Isolated six-condition controller integration checks; never live artifacts."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
PROJECT = Path(r"C:/Users/kimjy/.codex/worktrees/targets64-ablation/TSA")
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from final import ablation as A
from final import ablation_checkpoint as CP
from final import config as C
from final.model_b import _params
from final.runtime import atomic_json, atomic_parquet, digest
from final.test_ablation_runner import COLS, TinyTable
import ni_controller as N


class TinyTables:
    def __init__(self, keys):
        self.values = {role: TinyTable(keys if role == "evaluation" else ["dev1", "dev2"], years, role)
                       for role, years in [("internal_train", [2021, 2022]), ("internal_valid", [2023]),
                                           ("outer", [2021, 2022, 2023]), ("evaluation", [2023, 2024])]}
        self.requests = []
        self.closed = False

    def get(self, policy, role):
        self.requests.append((policy, role))
        return self.values[role]

    def close(self):
        self.closed = True


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tsa_ni_controller_")
        self.root = Path(self.temp.name)
        self.old_config = C.WORK, C.RESULTS
        self.keys = ["KR:111274", "KR:632132"]
        params = _params(11)
        params.update(num_threads=1, min_data_in_leaf=2, num_leaves=5)
        self.contract = {"contract_id": "tiny-network-integration", "targets": self.keys,
                         "columns": COLS, "categories": {"coastal": ["False", "True"]},
                         "params": params, "max_rounds": 6, "patience": 2}
        self.parent = {"contract_id": "tiny-frozen-parent", "targets": self.keys}
        self.args = argparse.Namespace(project=str(PROJECT), base_work=str(self.root/"base_work"),
            base_results=str(self.root/"base_results"), work=str(self.root/"work"),
            results=str(self.root/"results"), conditions=list(N.CONDITIONS), horizons=[0],
            threads=1, checkpoint_every=2, progress_every=0, resume_policy="warm", n_boot=0,
            r1_mode="auto", reference=None, reference_manifest=None, baseline=None,
            roster=str(self.root/"roster.json"))
        A.configure(argparse.Namespace(work=self.args.base_work, results=self.args.base_results))
        self.tables = TinyTables(self.keys)
        self.calls = []
        self.stack = ExitStack()
        real_fit = CP.fit_checked
        def small_fit(*pos, **kw):
            pos = list(pos)
            pos[5] = min(int(pos[5]), 6)
            kw["patience"] = 2
            model, info = real_fit(*pos, **kw)
            self.calls.append({"path": Path(pos[3]), "identity": pos[4], "info": info})
            return model, info
        self.stack.enter_context(patch.object(CP, "fit_checked", side_effect=small_fit))

    def tearDown(self):
        self.stack.close()
        self.tables.close()
        C.WORK, C.RESULTS = self.old_config
        self.temp.cleanup()

    def fit(self, condition, h=0):
        return N.fit_condition(A, self.args, self.parent, self.contract, self.tables, condition, h)

    def test_china_off_on_do_only_tuning_and_final_and_reuse_completed_predictions(self):
        self.fit("S0")
        self.fit("S1")
        self.assertEqual(len(self.calls), 4)
        self.assertEqual([x["path"].name for x in self.calls], ["tuning", "final", "tuning", "final"])
        self.assertFalse(any("val" in x["path"].parts for x in self.calls))
        off = N.read_json(Path(self.args.results)/"fits/S0/h0/final/contract.json")
        on = N.read_json(Path(self.args.results)/"fits/S1/h0/final/contract.json")
        self.assertNotIn("CN_LIAONING_l0", [v["name"] for v in off["features"]])
        self.assertIn("CN_LIAONING_l0", [v["name"] for v in on["features"]])
        for condition in ("S0", "S1"):
            file = N.prediction_path(self.args, condition, 0)
            before = N.sha(file)
            self.assertTrue(N.valid_prediction(file, self.contract, condition, 0))
            self.fit(condition)
            self.assertEqual(N.sha(file), before)
        self.assertEqual(len(self.calls), 4)

    def test_committed_tuning_without_selection_and_final_without_prediction_are_reused(self):
        self.fit("P0")
        tune = Path(self.args.results)/"fits/P0/h0/tuning"
        final = Path(self.args.results)/"fits/P0/h0/final"
        tuning_sha, final_sha = N.sha(tune/"model.txt"), N.sha(final/"model.txt")
        (tune/"selection.json").unlink()
        pred = N.prediction_path(self.args, "P0", 0)
        pred.unlink()
        pred.with_suffix(".complete.json").unlink()
        self.calls.clear()
        self.fit("P0")
        self.assertEqual(len(self.calls), 2)
        self.assertTrue(all(v["info"]["reused"] for v in self.calls))
        self.assertEqual(N.sha(tune/"model.txt"), tuning_sha)
        self.assertEqual(N.sha(final/"model.txt"), final_sha)
        self.assertTrue((tune/"selection.json").is_file())
        self.assertTrue(pred.is_file())

    def test_partial_tuning_resumes_original_committed_iteration(self):
        original = CP._CheckpointCallback.__call__
        def interrupt(instance, env):
            original(instance, env)
            if instance.root.name == "tuning" and instance.state["rounds_completed"] == 2:
                raise KeyboardInterrupt("synthetic tuning interruption")
        with patch.object(CP._CheckpointCallback, "__call__", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.fit("S0")
        self.calls.clear()
        self.fit("S0")
        self.assertTrue(self.calls[0]["info"]["resumed"])
        self.assertEqual(self.calls[0]["info"]["resume_events"][-1]["from_iteration"], 2)
        self.assertTrue(N.valid_prediction(N.prediction_path(self.args, "S0", 0), self.contract, "S0", 0))

    def test_partial_final_resumes_without_repeating_tuning(self):
        original = CP._CheckpointCallback.__call__
        def interrupt(instance, env):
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
                raise KeyboardInterrupt("synthetic final interruption")
        with patch.object(CP._CheckpointCallback, "__call__", interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.fit("P1")
        self.calls.clear()
        self.fit("P1")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0]["path"].name, "final")
        self.assertTrue(self.calls[0]["info"]["resumed"])
        self.assertEqual(self.calls[0]["info"]["resume_events"][-1]["from_iteration"], 2)

    def write_legacy(self):
        table = self.tables.values["evaluation"]
        rows = table.rows(0, years=[2024])
        frame = table.metadata_frame(rows)
        frame["y"], frame["y_hat"] = table.labels(0, rows), table.labels(0, rows)+.5
        frame["h"], frame["group"], frame["phase"], frame["seed"] = 0, "G5", "final", 11
        path = Path(self.args.base_results)/"predictions/G5__final__h0.parquet"
        atomic_parquet(path, frame)
        atomic_json(path.with_suffix(".complete.json"), {
            "identity": digest({"contract": self.parent["contract_id"], "group": "G5", "h": 0, "phase": "final"}),
            "contract_id": self.parent["contract_id"], "sha256": N.sha(path), "rows": len(frame)})
        return path

    def test_import_g5_as_r0_preserves_source_and_never_fits(self):
        path = self.write_legacy()
        before = N.sha(path), N.sha(path.with_suffix(".complete.json"))
        self.assertEqual(N.import_legacy(A, self.args, self.parent, self.contract, "G5", "R0", [0]), {0})
        self.assertEqual(self.calls, [])
        destination = N.prediction_path(self.args, "R0", 0)
        self.assertTrue(N.valid_prediction(destination, self.contract, "R0", 0))
        copied = pd.read_parquet(destination)
        self.assertTrue(copied.condition.eq("R0").all())
        self.assertTrue(copied.group.eq("R0").all())
        self.assertEqual((N.sha(path), N.sha(path.with_suffix(".complete.json"))), before)
        N.import_legacy(A, self.args, self.parent, self.contract, "G5", "R0", [0])
        self.assertEqual(self.calls, [])

    def test_import_wrong_parent_and_changed_prediction_are_rejected(self):
        path = self.write_legacy()
        marker = path.with_suffix(".complete.json")
        record = N.read_json(marker)
        atomic_json(marker, dict(record, contract_id="another"))
        with self.assertRaisesRegex(ValueError, "parent contract"):
            N.import_legacy(A, self.args, self.parent, self.contract, "G5", "R0", [0])
        atomic_json(marker, record)
        path.write_bytes(b"not the original prediction")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            N.import_legacy(A, self.args, self.parent, self.contract, "G5", "R0", [0])

    def test_run_order_32_or_40_fits_and_never_retrains_r0(self):
        self.args.horizons = [0, 3, 6, 12]
        expected_new = [(c, h) for c in ("S0", "S1", "P0", "P1") for h in self.args.horizons]
        for mode, have_r1, expected_fits in [("auto", False, 40), ("auto", True, 32),
                                              ("wait", False, 32), ("own", False, 40)]:
            with self.subTest(mode=mode, have_r1=have_r1):
                self.args.r1_mode = mode
                manager = TinyTables(self.keys)
                seen = []
                def available(path, contract, condition, h):
                    return condition == "R1" and have_r1
                with patch.object(N, "Tables", return_value=manager), \
                     patch.object(N, "import_legacy", return_value=set(self.args.horizons)), \
                     patch.object(N, "valid_prediction", side_effect=available), \
                     patch.object(N, "fit_condition", side_effect=lambda A, a, p, c, t, condition, h: seen.append((condition, h))), \
                     patch.object(N, "analyze", return_value={"test_only": True}):
                    N.run(A, self.args, self.parent, self.contract)
                self.assertEqual(seen[:16], expected_new)
                self.assertFalse(any(c == "R0" for c, _ in seen))
                self.assertEqual(len(seen)*2, expected_fits)
                self.assertTrue(manager.closed)
                if expected_fits == 40:
                    self.assertEqual(seen[16:], [("R1", h) for h in self.args.horizons])

    def test_original_runner_lock_refuses_transition_before_parent_or_outputs(self):
        lock = Path(self.args.base_results)/"runner.lock"
        with A.process_lock(lock), patch.object(N, "verify_source", return_value={}), \
             patch.object(N, "load_parent") as load, patch.object(N, "make_contract") as make, \
             patch.object(N, "check") as check:
            result = N.main(["check", "--project", str(PROJECT), "--base-work", self.args.base_work,
                             "--base-results", self.args.base_results, "--work", self.args.work,
                             "--results", self.args.results, "--threads", "1"])
        self.assertEqual(result, 1)
        load.assert_not_called()
        make.assert_not_called()
        check.assert_not_called()
        self.assertFalse(Path(self.args.results).exists())

    def test_external_reference_requires_explicit_h_and_seed_before_relabel(self):
        source = self.write_legacy()
        original = pd.read_parquet(source)
        manifest = self.root/"external_contract.json"
        atomic_json(manifest, {"fixture": True})
        external = self.root/"external.parquet"
        self.args.reference = [str(external)]
        self.args.reference_manifest = str(manifest)
        variants = [(original.drop(columns="h"), "explicit prediction identity"),
                    (original.drop(columns="seed"), "explicit prediction identity"),
                    (original.assign(seed=12), "no final predictions")]
        with patch.object(A, "reference_check", return_value=self.parent):
            for frame, message in variants:
                with self.subTest(message=message, columns=list(frame)):
                    atomic_parquet(external, frame)
                    with self.assertRaisesRegex(ValueError, message):
                        N.import_external_r1(A, self.args, self.parent, self.contract, [0])
                    self.assertFalse(N.prediction_path(self.args, "R1", 0).exists())
            atomic_parquet(external, original.assign(phase="test", seed=11))
            self.assertEqual(N.import_external_r1(A, self.args, self.parent, self.contract, [0]), {0})
        self.assertTrue(N.valid_prediction(N.prediction_path(self.args, "R1", 0), self.contract, "R1", 0))
        self.assertEqual(self.calls, [])

    def test_bad_external_reference_does_not_block_sp_then_auto_base(self):
        self.args.horizons = [0, 3, 6, 12]
        self.args.reference, self.args.reference_manifest = ["not_read_due_to_mock.parquet"], "mock_contract.json"
        expected_new = [(c, h) for c in ("S0", "S1", "P0", "P1") for h in self.args.horizons]
        for mode in ("auto", "wait"):
            with self.subTest(mode=mode):
                self.args.r1_mode = mode
                manager = TinyTables(self.keys)
                seen = []
                with patch.object(N, "Tables", return_value=manager), \
                     patch.object(N, "import_legacy", return_value=set(self.args.horizons)), \
                     patch.object(N, "import_external_r1", side_effect=ValueError("external split differs")), \
                     patch.object(N, "valid_prediction", return_value=False), \
                     patch.object(N, "fit_condition", side_effect=lambda A, a, p, c, t, condition, h: seen.append((condition, h))), \
                     patch.object(N, "analyze", return_value={"fixture": True}):
                    N.run(A, self.args, self.parent, self.contract)
                self.assertEqual(seen[:16], expected_new)
                self.assertEqual(len(seen), 20 if mode == "auto" else 16)
                self.assertFalse(any(c == "R0" for c, _ in seen))
                audit = N.read_json(Path(self.args.results)/"reference_audit.json")
                self.assertEqual(audit["status"], "external_reference_not_accepted")
                self.assertIn("split differs", audit["reason"])
                self.assertEqual(audit["fallback"], "same-split own R1 after S/P" if mode == "auto" else "pending_reference")
                self.assertTrue(manager.closed)


if __name__ == "__main__":
    unittest.main()
