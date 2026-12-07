"""Synthetic namespaces prove that only an explicitly reviewed exact context migrates."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from final import config as C, data as D, features as F, runtime as R, resume_compat as RC


class RuntimeCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.base = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.stack.enter_context(patch.object(C, "WORK", self.base / "work"))
        self.stack.enter_context(patch.object(C, "RESULTS", self.base / "results"))
        self.stack.enter_context(patch.object(R, "ensure_disk_space", return_value=100 * 1024**3))
        self.stack.enter_context(patch.object(R, "code_fingerprint", return_value="b" * 64))
        self.registry_path = self.base / "registry.json"
        self.stack.enter_context(patch.object(RC, "REGISTRY_PATH", self.registry_path))
        self.registry = {"schema_version": 1, "target_code": "b" * 64, "source_codes": [
            {"code": "a" * 64, "feature_source": {"size": 25402, "sha256": "c" * 64}}]}
        self.write_registry()
        for name in F.CACHE_INPUTS:
            C.work(name).write_bytes(b"unchanged prepared input")
        self.context = {"model": "B", "setting": "wind_k16", "method": "wind", "scheme": "loso",
                        "scenario": "loso", "horizons": (0, 3), "quick": False, "a_extended": False}
        self.unit = {"held": ["KR:T"], "h": 0, "seed": 11, "phase": "val"}
        self.cache = R.RunCache(self.context)
        record = self.registry["source_codes"][0]
        self.old_context = {**self.cache.context, "code": record["code"],
                            "features": F.inputs_fingerprint(source_signature=RC.legacy_feature_signature(record))}
        self.old_signature = R.digest(self.old_context)
        self.old_root = C.RESULTS / "checkpoints" / self.old_signature[:20]
        self.old_root.mkdir(parents=True)
        R.atomic_json(self.old_root / "manifest.json", self.old_context)
        self.frame = pd.DataFrame({"station_key": pd.Series(["KR:T"], dtype="string"),
            "time_kst": pd.date_range("2023-06-01", periods=1, tz=C.TZ), "h": [0], "model": ["B_lgbm"],
            "y_hat": [12.00000000000001], "setting": ["wind_k16"], "scheme": ["loso"],
            "phase": ["val"], "scenario": ["loso"], "seed": [11], "protocol_version": [C.PIPELINE_VERSION]})
        self.save_old()

    def write_registry(self):
        self.registry_path.write_text(json.dumps(self.registry), encoding="utf-8")

    def save_old(self, frame=None, **metadata_changes):
        frame = self.frame if frame is None else frame
        stem = self.old_root / R.digest(self.unit)
        self.old_prediction = stem.with_suffix(".parquet")
        self.old_metadata = stem.with_suffix(".json")
        R.atomic_parquet(self.old_prediction, frame)
        info = {"signature": self.old_signature, "unit": self.unit, "rows": len(frame),
                "sha256": R.file_hash(self.old_prediction), "details": {"rounds": 37}}
        info.update(metadata_changes)
        R.atomic_json(self.old_metadata, info)

    def test_model_scoped_approval_keeps_baselines_but_excludes_old_graph_predictions(self):
        from types import SimpleNamespace
        self.registry["source_codes"][0]["models"] = ["A", "B"]
        self.write_registry()
        self.assertIsNotNone(self.cache.load(self.unit))
        with patch.object(F, "inputs_fingerprint", side_effect=AssertionError("graph import forbidden")):
            self.assertEqual(list(RC._matching_roots(SimpleNamespace(context={"model": "D"}))), [])

    def test_invalid_model_allowlist_is_rejected(self):
        self.registry["source_codes"][0]["models"] = []
        self.write_registry()
        self.assertEqual(RC.approved_sources(), [])

    def test_exact_allowlist_import_is_byte_identical_and_source_is_unchanged(self):
        before = {p.name: p.read_bytes() for p in self.old_root.iterdir()}
        frame, details = self.cache.load(self.unit)
        pd.testing.assert_frame_equal(frame, self.frame)
        self.assertEqual(details, {"rounds": 37})
        self.assertEqual(self.cache.path(self.unit).with_suffix(".parquet").read_bytes(), before[self.old_prediction.name])
        original = json.loads(before[self.old_metadata.name])
        imported = json.loads(self.cache.path(self.unit).with_suffix(".json").read_bytes())
        self.assertEqual(imported, {**original, "signature": self.cache.signature})
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.old_root.iterdir()})

    def test_unknown_code_target_or_schema_never_imports(self):
        original = copy.deepcopy(self.registry)
        for field, value in (("target_code", "d" * 64), ("schema_version", 99), ("source_codes", [])):
            with self.subTest(field=field):
                self.registry = {**original, field: value}
                self.write_registry()
                self.assertIsNone(self.cache.load(self.unit))
        self.registry = copy.deepcopy(original)
        self.registry["source_codes"][0]["code"] = "e" * 64
        self.write_registry()
        self.assertIsNone(self.cache.load(self.unit))

    def test_changed_inputs_settings_or_any_run_context_never_imports(self):
        for name, value in (("quick", True), ("horizons", (0,)), ("setting", "wind_k8"),
                            ("scenario", "sparse"), ("model", "C"), ("a_extended", True)):
            with self.subTest(context=name):
                cache = R.RunCache({**self.context, name: value})
                self.assertIsNone(cache.load(self.unit))
        with patch.object(C, "WIND_LAMBDA", C.WIND_LAMBDA + 1):
            self.assertIsNone(R.RunCache(self.context).load(self.unit))
        C.work("panel.npz").write_bytes(b"changed input bytes")
        self.assertIsNone(R.RunCache(self.context).load(self.unit))

    def test_metadata_signature_unit_rows_and_hash_are_all_checked(self):
        for changed in ({"signature": "wrong"}, {"unit": {**self.unit, "seed": 22}},
                        {"rows": 2}, {"sha256": "0" * 64}):
            with self.subTest(changed=changed):
                self.save_old(**changed)
                self.assertIsNone(self.cache.load(self.unit))

    def test_corrupt_or_duplicate_or_wrong_target_predictions_are_rejected(self):
        for frame in (pd.concat([self.frame, self.frame], ignore_index=True),
                      self.frame.assign(station_key="KR:OTHER"), self.frame.assign(h=3),
                      self.frame.assign(seed=22), self.frame.assign(model="other_model")):
            self.save_old(frame)
            self.assertIsNone(self.cache.load(self.unit))
        self.save_old()
        self.old_prediction.write_bytes(b"broken parquet")
        self.assertIsNone(self.cache.load(self.unit))

    def test_disabled_resume_never_imports(self):
        self.assertIsNone(R.RunCache(self.context, resume=False).load(self.unit))

    def test_source_manifest_is_verified_and_never_inferred_from_directory_alone(self):
        R.atomic_json(self.old_root / "manifest.json", {**self.old_context, "quick": True})
        self.assertIsNone(self.cache.load(self.unit))

    def prepare_validation(self):
        master = pd.DataFrame({"station_key": ["KR:T", "KR:A", "KR:B", "KR:V"],
                               "is_target": [True, False, False, False]})
        self.stack.enter_context(patch.object(F, "master", return_value=master))
        self.stack.enter_context(patch.object(F, "train_targets", return_value=["KR:A", "KR:B", "KR:V"]))
        self.stack.enter_context(patch.object(D, "internal_validation_keys", return_value=["KR:V"]))
        self.validation_unit = {k: v for k, v in self.unit.items() if k != "phase"}
        self.selection = {"rounds": {"0": 37}, "internal_validation": {
            "train_keys": ["KR:A", "KR:B"], "validation_keys": ["KR:V"], "excluded": ["KR:T", "KR:V"],
            "train_years": [2021, 2022], "validation_year": 2023}}
        self.old_validation = self.old_root / ("validation_" + R.digest(self.validation_unit) + ".json")
        R.atomic_json(self.old_validation, self.selection)

    def test_validation_import_copies_exact_bytes_and_preserves_source(self):
        self.prepare_validation()
        before = self.old_validation.read_bytes()
        destination = self.cache.validation_path(self.validation_unit)
        self.assertEqual(destination.read_bytes(), before)
        self.assertEqual(self.old_validation.read_bytes(), before)

    def test_validation_rejects_invalid_rounds_horizons_or_changed_internal_split(self):
        self.prepare_validation()
        for rounds in ({"0": 0}, {"0": True}, {"0": 2001}, {"3": 37}):
            R.atomic_json(self.old_validation, {**self.selection, "rounds": rounds})
            self.assertFalse(self.cache.validation_path(self.validation_unit).exists())
        wrong = copy.deepcopy(self.selection)
        wrong["internal_validation"]["validation_year"] = 2024
        R.atomic_json(self.old_validation, wrong)
        self.assertFalse(self.cache.validation_path(self.validation_unit).exists())

    def test_valid_cd_epochs_require_exact_internal_manifest(self):
        self.prepare_validation()
        context = {**self.cache.context, "model": "D"}
        selection = {"epochs": 11, "internal_validation": self.selection["internal_validation"]}
        self.assertTrue(RC.valid_validation(selection, context, self.validation_unit))
        self.assertFalse(RC.valid_validation({**selection, "epochs": 0}, context, self.validation_unit))
        self.assertFalse(RC.valid_validation({**selection, "epochs": 3}, {**context, "quick": True}, self.validation_unit))

    def test_compatible_feature_namespace_is_alias_only(self):
        extra = {"rule": None, "horizon": None, "extra": None}
        fingerprint = F.inputs_fingerprint(False, extra, source_signature=RC.legacy_feature_signature(self.registry["source_codes"][0]))
        old_dir = C.WORK / "features" / ("wind_k16_hshared_" + fingerprint)
        old_dir.mkdir(parents=True)
        (old_dir / "sentinel").write_bytes(b"preserved")
        before = set(C.WORK.rglob("*"))
        self.assertEqual(RC.compatible_feature_dir("wind", 16, extra), old_dir)
        self.assertEqual(set(C.WORK.rglob("*")), before)
        self.assertEqual((old_dir / "sentinel").read_bytes(), b"preserved")
        self.assertIsNone(RC.compatible_feature_dir("wind", 8, extra))
        self.assertIsNone(RC.compatible_feature_dir("wind", 16, {**extra, "extra": "changed"}))
        with patch.object(C, "WIND_LAMBDA", C.WIND_LAMBDA + 1):
            self.assertIsNone(RC.compatible_feature_dir("wind", 16, extra))

    def test_optimized_alias_requires_identical_frozen_rule_file_and_fingerprint(self):
        C.RESULTS.mkdir(parents=True, exist_ok=True)
        (C.RESULTS / "optimal_groups.parquet").write_bytes(b"same frozen validation rule")
        extra = {"rule": "exact-rule", "horizon": 3, "extra": None}
        fingerprint = F.inputs_fingerprint(True, extra, source_signature=RC.legacy_feature_signature(self.registry["source_codes"][0]))
        old_dir = C.WORK / "features" / ("optimized_k8_h3_" + fingerprint)
        old_dir.mkdir(parents=True)
        self.assertEqual(RC.compatible_feature_dir("optimized", 8, extra, True, horizon=3), old_dir)
        self.assertIsNone(RC.compatible_feature_dir("optimized", 8, {**extra, "rule": "other"}, True, horizon=3))
        (C.RESULTS / "optimal_groups.parquet").write_bytes(b"changed frozen rule")
        self.assertIsNone(RC.compatible_feature_dir("optimized", 8, extra, True, horizon=3))

    def test_import_stops_on_disk_floor_without_touching_legacy(self):
        before = self.old_prediction.read_bytes()
        with patch.object(R, "ensure_disk_space", side_effect=R.LowDiskSpace("test floor")):
            with self.assertRaises(R.LowDiskSpace):
                self.cache.load(self.unit)
        self.assertEqual(self.old_prediction.read_bytes(), before)
        self.assertFalse(self.cache.path(self.unit).with_suffix(".parquet").exists())


if __name__ == "__main__":
    unittest.main()
