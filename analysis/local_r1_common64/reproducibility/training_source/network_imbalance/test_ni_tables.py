"""Tiny compressed policy-patch checks; no national inputs or fits."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
PROJECT = Path(r"C:/Users/kimjy/.codex/worktrees/targets64-ablation/TSA")
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb
import numpy as np
import pandas as pd

from final.ablation_tables import build_table
from final.test_ablation_tables import FakeStore
from ni_tables import PatchTable, build_patch_table


class PolicyStore(FakeStore):
    def __init__(self, origins, fail=None, protected=False, bad_label=False, same=False):
        super().__init__(origins, fail=fail)
        self.protected, self.bad_label, self.same = protected, bad_label, same
        self.last_diagnostics = self.last_groups = self.last_selection = None

    def get(self, key, exclude=()):
        frame = super().get(key, exclude)
        if not self.same:
            frame["cell00_l0"] += 10 if key == "KR:A" else 20
            frame["cell00_l1"] = [np.nan, 50., 60., 70.]
        if self.protected:
            frame["wind_sector"] = "N"
        if self.bad_label:
            frame["y_h0"] += 1
        self.last_diagnostics = pd.DataFrame({"station_key": key, "time_kst": self.origins,
                                               "n_R": [4, 4, 4, 4], "n_policy": [2, 2, 2, 2]})
        self.last_groups = [{"station_key": key, "members": ["sourceA", "sourceB"]}]
        self.last_selection = {"candidate_keys": ["sourceA", "sourceB"],
                               "R": np.tile(np.array([0, 1, -1], dtype=np.int32), (4, 1)),
                               "S": np.tile(np.array([0, -1, -1], dtype=np.int32), (4, 1))}
        return frame


class PolicyPatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tsa_policy_patch_")
        self.root = Path(self.temp.name)
        self.origins = pd.DatetimeIndex(["2023-12-31 18:00", "2023-12-31 21:00",
                                         "2024-01-01 00:00", "2024-01-01 03:00"], tz="Asia/Seoul")
        self.columns = ["cell00_l0", "cell00_l1", "wind_sector", "coastal", "missing_numeric"]
        self.categories = {"wind_sector": ["N", "W"], "coastal": ["False", "True"]}
        self.base = build_table(self.root/"base", keys=["KR:A", "KR:B"], years=[2023, 2024],
            exclude_for_key=lambda key: [key, "KR:HELD"], store=FakeStore(self.origins),
            columns=self.columns, categories=self.categories, horizons=[0, 3],
            identity={"test": "patch-base"}, origins=self.origins)
        self.patch = None

    def tearDown(self):
        if self.patch is not None:
            self.patch.close()
        self.base.close()
        self.temp.cleanup()

    def build(self, store=None, policy="P20", identity=None):
        self.patch = build_patch_table(self.root/"patch", self.base, store or PolicyStore(self.origins),
                                       policy, identity or {"role": "unit"})
        return self.patch

    def test_float64_projection_nan_categories_and_cross_station_order(self):
        original = np.array(self.base.X, copy=True)
        table = self.build()
        seq = table.sequence([5, 0, 3, 4], ["coastal", "cell00_l0", "cell00_l1"])
        self.assertEqual(seq.categorical_features, ["coastal"])
        self.assertEqual(seq[0].dtype, np.float64)
        np.testing.assert_array_equal(seq[0], [0., 22., 50.])
        np.testing.assert_array_equal(seq[1], [1., 11., np.nan])
        np.testing.assert_array_equal(seq[[2, 1]], [[0., 14., 70.], [1., 11., np.nan]])
        self.assertEqual(seq[[]].shape, (0, 3))
        self.assertEqual(seq[:2].shape, (2, 3))
        self.assertEqual(table.rows(0).tolist(), self.base.rows(0).tolist())
        np.testing.assert_array_equal(table.labels(3, [0, 1, 4]), self.base.labels(3, [0, 1, 4]))
        self.assertEqual(table.metadata_frame([5, 0]).station_key.tolist(), ["KR:B", "KR:A"])
        np.testing.assert_array_equal(self.base.X, original)
        self.assertIs(table.Y, self.base.Y)
        self.assertTrue((self.root/"patch/station_0000.diagnostics.parquet").is_file())
        self.assertTrue((self.root/"patch/station_0000.groups.json").is_file())
        selection = np.load(self.root/"patch/station_0000.selection.npz", allow_pickle=False)
        self.assertEqual(selection["candidate_keys"].tolist(), ["sourceA", "sourceB"])
        self.assertEqual(selection["R"].dtype, np.dtype("int32"))
        self.assertEqual(selection["time_ns"].shape, (4,))
        selection.close()
        self.assertEqual(table.metadata["stations"]["KR:A"]["columns"], ["cell00_l0", "cell00_l1"])
        self.assertNotIn("missing_numeric", table.metadata["stations"]["KR:A"]["columns"])

    def test_finished_stations_reused_after_interruption_and_full_table_reuse(self):
        first = PolicyStore(self.origins, fail="KR:B")
        with self.assertRaisesRegex(RuntimeError, "injected"):
            self.build(first)
        meta_path = self.root/"patch/metadata.json"
        record = json.loads(meta_path.read_text(encoding="utf-8"))
        self.assertEqual(record["completed_keys"], ["KR:A"])
        second = PolicyStore(self.origins)
        table = self.build(second)
        self.assertEqual([k for k, _ in second.calls], ["KR:B"])
        metadata = copy.deepcopy(table.metadata)
        table.close()
        third = PolicyStore(self.origins)
        reused = self.build(third)
        self.assertEqual(third.calls, [])
        self.assertEqual(reused.metadata, metadata)

    def test_changed_labels_or_protected_inputs_are_rejected(self):
        for attr, message in [("bad_label", "labels/row order"), ("protected", "protected inputs")]:
            with self.subTest(attr=attr):
                path = self.root/attr
                with self.assertRaisesRegex(ValueError, message):
                    build_patch_table(path, self.base, PolicyStore(self.origins, **{attr: True}), "P20", {"x": attr})
                meta = json.loads((path/"metadata.json").read_text())
                self.assertEqual(meta["completed_keys"], [])

    def test_changed_patch_or_metadata_hash_is_rejected(self):
        table = self.build()
        table.close()
        path = self.root/"patch/station_0000.parquet"
        data = pd.read_parquet(path)
        data.loc[0, "cell00_l0"] = 999
        data.to_parquet(path, index=False)
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.build()
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            PatchTable(self.root/"patch", self.base)

    def test_identity_or_policy_change_refused_and_base_untouched(self):
        table = self.build()
        table.close()
        before = (self.root/"patch/metadata.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "identity/schema"):
            self.build(identity={"role": "changed"})
        with self.assertRaisesRegex(ValueError, "identity/schema"):
            self.build(policy="S32")
        self.assertEqual((self.root/"patch/metadata.json").read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "outside"):
            build_patch_table(self.base.path/"policy", self.base, PolicyStore(self.origins), "P", {})

    def test_unchanged_and_all_nan_columns_need_no_patch_array(self):
        table = self.build(PolicyStore(self.origins, same=True))
        self.assertTrue(all(not record["columns"] and record["data_file"] is None
                            for record in table.metadata["stations"].values()))
        np.testing.assert_array_equal(table.sequence(np.arange(len(table)))[:], self.base.X)
        self.assertEqual(len(list((self.root/"patch").glob("station_[0-9][0-9][0-9][0-9].parquet"))), 0)

    def test_bounded_cache_and_invalid_sequence_rows_or_columns(self):
        table = self.build()
        table._cache_stations = 1
        seq = table.sequence(np.arange(len(table)))
        seq[[0, 4, 1, 5]]
        self.assertEqual(len(table._cache), 1)
        with self.assertRaisesRegex(ValueError, "outside"):
            table.sequence([-1])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            table.sequence([0], ["no_column"])
        with self.assertRaises(TypeError):
            seq["bad"]

    def test_selection_tampering_and_excluded_candidate_are_rejected(self):
        table = self.build()
        table.close()
        file = self.root/"patch/station_0000.selection.npz"
        file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            PatchTable(self.root/"patch", self.base)
        class ExcludedStore(PolicyStore):
            def get(inner, key, exclude=()):
                frame = super().get(key, exclude)
                inner.last_selection["candidate_keys"] = [key, "sourceB"]
                return frame
        with self.assertRaisesRegex(ValueError, "excluded sites"):
            build_patch_table(self.root/"excluded", self.base, ExcludedStore(self.origins), "P", {})

    def test_native_lightgbm_sequence_matches_materialized_matrix(self):
        table = self.build()
        rows = table.rows(0)
        seq = table.sequence(rows)
        matrix = seq[:]
        params = dict(objective="l2", min_data_in_leaf=1, num_leaves=3, max_bin=7,
                      verbosity=-1, num_threads=1, seed=11, feature_pre_filter=False)
        kwargs = dict(label=table.labels(0, rows), feature_name=table.columns,
                      categorical_feature=list(table.categories))
        lazy = lgb.train(params, lgb.Dataset(seq, **kwargs), num_boost_round=3)
        dense = lgb.train(params, lgb.Dataset(matrix, **kwargs), num_boost_round=3)
        np.testing.assert_array_equal(lazy.predict(matrix), dense.predict(matrix))

    def test_empty_selection_is_pickle_free_and_valid(self):
        from ni_tables import _selection_arrays
        result = _selection_arrays({"candidate_keys": [], "R": np.full((4, 64), -1, dtype=np.int32),
                                    "S": np.full((4, 64), -1, dtype=np.int32)}, self.origins, ["KR:A"])
        self.assertEqual(result["candidate_keys"].shape, (0,))
        self.assertNotEqual(result["candidate_keys"].dtype.kind, "O")

    def test_s32_may_update_selection_counts_and_terrain_but_p20_may_not(self):
        columns = self.columns+["cell00_n", "cell00_dz", "cell00_barrier"]
        base = build_table(self.root/"base_selection_fields", keys=["KR:A", "KR:B"],
            years=[2023, 2024], exclude_for_key=lambda key: [key, "KR:HELD"],
            store=FakeStore(self.origins), columns=columns, categories=self.categories,
            horizons=[0, 3], identity={"test": "selection_fields"}, origins=self.origins)
        class CountStore(PolicyStore):
            def get(inner, key, exclude=()):
                frame = super().get(key, exclude)
                frame["cell00_n"], frame["cell00_dz"] = 2., 3.
                return frame
        try:
            table = build_patch_table(self.root/"selection_s", base, CountStore(self.origins), "S32", {})
            self.assertIn("cell00_n", table.metadata["stations"]["KR:A"]["columns"])
            self.assertIn("cell00_dz", table.metadata["stations"]["KR:A"]["columns"])
            self.assertNotIn("cell00_barrier", table.metadata["stations"]["KR:A"]["columns"])
            np.testing.assert_array_equal(table.sequence([0, 4], ["cell00_n", "cell00_dz"])[:], [[2., 3.], [2., 3.]])
            table.close()
            with self.assertRaisesRegex(ValueError, "protected inputs"):
                build_patch_table(self.root/"selection_p", base, CountStore(self.origins), "P20", {})
        finally:
            base.close()


if __name__ == "__main__":
    unittest.main()
