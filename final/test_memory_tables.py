"""Memory regressions: split/project before concat, exact values and no target leakage."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from final import config as C
from final import data as D
from final import features as F


def frame_for(key, offset=0.0):
    times = pd.DatetimeIndex(["2021-02-01", "2022-02-01", "2023-02-01", "2024-02-01"], tz=C.TZ)
    # Values deliberately differ below float32 precision. Assembly must not round them.
    return pd.DataFrame({
        "station_key": key, "time_kst": times, "year": times.year,
        "split": ["train", "train", "validation", "test"],
        "season": ["cold", "cold", "cold", "cold"],
        "wind_sector": ["W", "N", "E", "calm"],
        "coastal": pd.Series([True, pd.NA, False, pd.NA], dtype=object),
        "cell00_l0": np.array([1.0000000000001, np.nan, -1e-100, 1e100]) + offset,
        "unused": [90., 91., 92., 93.],
        "y_h0": [1., 2., 3., 4.], "y_h3": [5., np.nan, 7., 8.],
    })


class Store:
    def __init__(self, frames):
        self.frames = frames
        self.calls = []

    def get(self, key, exclude=()):
        self.calls.append((key, tuple(exclude)))
        return self.frames[key]


class MemoryTableTests(unittest.TestCase):
    def setUp(self):
        self.frames = {"KR:A": frame_for("KR:A"), "KR:B": frame_for("KR:B", 0.1234567890123),
                       "KR:T": frame_for("KR:T", 1.)}
        self.store = Store(self.frames)

    def assert_same_values(self, actual, expected):
        """Category missing sentinels may differ; values and missing positions may not."""
        self.assertEqual(list(actual), list(expected))
        self.assertEqual(len(actual), len(expected))
        for col in actual:
            pd.testing.assert_series_equal(actual[col].isna(), expected[col].isna(), check_dtype=False)
            good = actual[col].notna()
            left = actual.loc[good, col]
            right = expected.loc[good, col]
            pd.testing.assert_series_equal(left, right, check_dtype=False, check_categorical=False)

    def test_train_values_match_previous_assembly_without_float_downcast(self):
        old = pd.concat([self.frames[k] for k in ("KR:A", "KR:B")], ignore_index=True)
        old = old[old.split.eq("train")].reset_index(drop=True)
        with patch.object(F, "train_targets", return_value=["KR:A", "KR:B"]):
            actual = D.train_table(self.store, ["KR:T"], "val")
        self.assert_same_values(actual, old)
        self.assertEqual(actual.cell00_l0.dtype, np.dtype("float64"))
        np.testing.assert_array_equal(actual.cell00_l0.to_numpy(), old.cell00_l0.to_numpy())
        self.assertEqual(self.store.calls, [("KR:A", ("KR:T",)), ("KR:B", ("KR:T",))])
        for key, frame in self.frames.items():
            pd.testing.assert_frame_equal(frame, frame_for(key, 0. if key == "KR:A" else 0.1234567890123 if key == "KR:B" else 1.))

    def test_unwanted_years_and_columns_never_reach_concat(self):
        concat = pd.concat
        seen = []

        def checked(parts, **kwargs):
            seen.extend(parts)
            for part in parts:
                self.assertTrue(set(part.year) <= {2021, 2022})
                self.assertNotIn("unused", part)
                self.assertNotIn("y_h0", part)
                self.assertEqual(part.cell00_l0.dtype, np.dtype("float64"))
            return concat(parts, **kwargs)

        with patch.object(F, "train_targets", return_value=["KR:A", "KR:B"]), patch.object(D.pd, "concat", side_effect=checked):
            actual = D.train_table(self.store, ["KR:T"], "val", columns=["cell00_l0"], horizons=(3,))
        self.assertEqual(len(seen), 2)
        self.assertEqual(len(actual), 4)
        self.assertEqual(list(actual), ["station_key", "time_kst", "year", "split", "cell00_l0", "y_h3"])

    def test_final_uses_2021_to_2023_only_and_eval_uses_2024(self):
        with patch.object(F, "train_targets", return_value=["KR:A", "KR:B"]), patch.object(D, "eval_exclusion", return_value=("KR:T",)):
            train = D.train_table(self.store, ["KR:T"], "final")
            ev = D.eval_table(self.store, ["KR:T"], "final", columns=["cell00_l0"], horizons=(0,))
        self.assertEqual(set(train.year), {2021, 2022, 2023})
        self.assertEqual(set(ev.year), {2024})
        self.assertEqual(ev.station_key.tolist(), ["KR:T"])
        self.assertEqual(ev.scenario.tolist(), ["loso"])
        self.assertIn("y_h0", ev)
        self.assertNotIn("y_h3", ev)

    def test_shared_categories_preserve_station_and_missing_metadata(self):
        with patch.object(F, "train_targets", return_value=["KR:A", "KR:B"]):
            actual = D.train_table(self.store, ["KR:T"], "val")
        self.assertIsInstance(actual.station_key.dtype, pd.CategoricalDtype)
        self.assertIsInstance(actual.wind_sector.dtype, pd.CategoricalDtype)
        self.assertEqual(actual.station_key.tolist(), ["KR:A", "KR:A", "KR:B", "KR:B"])
        self.assertEqual(actual.wind_sector.tolist(), ["W", "N", "W", "N"])
        self.assertEqual(actual.coastal.isna().tolist(), [False, True, False, True])
        self.assertEqual(actual.coastal.dropna().tolist(), [True, True])

    def test_metadata_compaction_reduces_repeated_text_memory(self):
        source = pd.concat([self.frames["KR:A"]] * 1000, ignore_index=True)
        for col in ("station_key", "split", "season", "wind_sector"):
            source[col] = source[col].astype(object)
        store = Store({"KR:A": source})
        expected = source[source.split.eq("train")].reset_index(drop=True)
        result = D.train_table(store, [], "val", ["KR:A"])
        self.assert_same_values(result, expected)
        self.assertLess(result.memory_usage(deep=True).sum(), expected.memory_usage(deep=True).sum() / 2)

    def test_internal_spatial_validation_and_projection_are_unchanged(self):
        keys = ["KR:T", "KR:U", "KR:A", "KR:B", "KR:C", "KR:D", "KR:E"]
        master = pd.DataFrame({"station_key": keys, "is_target": [True, True, False, False, False, False, False]})
        frames = {k: frame_for(k) for k in keys}
        store = Store(frames)
        with patch.object(F, "master", return_value=master), patch.object(F, "train_targets", return_value=keys[1:]), patch.object(C, "INNER_VALID_SHARE", 0.4):
            tr, va, manifest = D.internal_validation_tables(store, ["KR:T"], columns=["cell00_l0"], horizons=(3,))
        train_keys, val_keys = set(manifest["train_keys"]), set(manifest["validation_keys"])
        self.assertFalse(train_keys & val_keys)
        self.assertTrue(set(tr.station_key) == train_keys)
        self.assertTrue(set(va.station_key) == val_keys)
        self.assertEqual(set(tr.year), {2021, 2022})
        self.assertEqual(set(va.year), {2023})
        self.assertNotIn("KR:T", train_keys | val_keys)
        self.assertNotIn("KR:U", train_keys | val_keys)
        self.assertNotIn("unused", tr)
        self.assertNotIn("y_h0", va)
        self.assertTrue(all({"KR:T", "KR:U"} | val_keys <= set(excluded) for _, excluded in store.calls))

    def test_projection_preserves_concat_union_for_weather_missing_at_one_station(self):
        frames = {k: value.copy() for k, value in self.frames.items()}
        frames["KR:A"]["d3_t2m"] = [1e-100, 2e-100, 3e-100, 4e-100]
        store = Store(frames)
        old = pd.concat([frames[k] for k in ("KR:A", "KR:B")], ignore_index=True)
        old = old[old.split.eq("train")].reset_index(drop=True)
        actual = D.train_table(store, [], "val", ["KR:A", "KR:B"],
                               columns=["cell00_l0", "d3_t2m"], horizons=(0,))
        np.testing.assert_array_equal(actual.d3_t2m.to_numpy(), old.d3_t2m.to_numpy())
        self.assertEqual(actual.d3_t2m.dtype, np.dtype("float64"))
        self.assertTrue(actual.d3_t2m.iloc[2:].isna().all())

    def test_training_categories_matches_full_old_table_without_concatenating(self):
        old = pd.concat([self.frames[k] for k in ("KR:A", "KR:B")], ignore_index=True)
        old = old[old.split.eq("train")]
        expected = {c: sorted(set(old[c].dropna().astype(str))) for c in D.CAT_COLS if c in old}
        with patch.object(F, "train_targets", return_value=["KR:A", "KR:B"]), patch.object(D.pd, "concat", side_effect=AssertionError("category scan must not concatenate")):
            actual = D.training_categories(self.store, ["KR:T"], "val")
        self.assertEqual(actual, expected)
        with patch.object(F, "train_targets", return_value=["KR:A", "KR:B"]):
            only = D.training_categories(self.store, ["KR:T"], "val", columns=["season", "cell00_l0"])
        self.assertEqual(only, {"season": ["cold"]})

    def test_to_lgb_shallow_projection_preserves_source_and_float_values(self):
        source = self.frames["KR:A"].assign(weekend=[True, False, False, True])
        before = source.copy(deep=True)
        cols = ["cell00_l0", "wind_sector", "season", "coastal", "weekend"]
        converted = D.to_lgb(source, cols)
        pd.testing.assert_frame_equal(source, before)
        np.testing.assert_array_equal(converted.cell00_l0.to_numpy(), source.cell00_l0.to_numpy())
        self.assertEqual(converted.cell00_l0.dtype, np.dtype("float64"))
        self.assertEqual(converted.weekend.dtype, np.dtype("int8"))
        self.assertIsInstance(converted.wind_sector.dtype, pd.CategoricalDtype)
        self.assertEqual(converted.coastal.isna().tolist(), source.coastal.isna().tolist())
        # Whole-column assignments are independent even when numeric blocks share memory.
        converted["cell00_l0"] = converted.cell00_l0 + 5
        pd.testing.assert_frame_equal(source, before)

    def test_finite_label_filter_happens_per_station_before_concat(self):
        whole = pd.concat([self.frames[k] for k in ("KR:A", "KR:B")], ignore_index=True)
        old = whole[whole.split.eq("train")]
        old = old[np.isfinite(old.y_h3)].reset_index(drop=True)
        concat = pd.concat

        def checked(parts, **kwargs):
            self.assertTrue(all(np.isfinite(part.y_h3).all() for part in parts))
            return concat(parts, **kwargs)

        with patch.object(D.pd, "concat", side_effect=checked):
            actual = D.train_table(self.store, ["KR:T"], "val", ["KR:A", "KR:B"], label_horizon=3)
        self.assert_same_values(actual, old)
        self.assertEqual(len(actual), 2)
        # Category collection still sees N in the rows whose label is missing.
        categories = D.training_categories(self.store, ["KR:T"], "val", ["KR:A", "KR:B"])
        self.assertEqual(categories["wind_sector"], ["N", "W"])

    def test_internal_label_prefilter_changes_training_only(self):
        keys = ["KR:T", "KR:U", "KR:A", "KR:B", "KR:C", "KR:D", "KR:E"]
        master = pd.DataFrame({"station_key": keys, "is_target": [True, True, False, False, False, False, False]})
        frames = {k: frame_for(k) for k in keys}
        # Keep validation rows with no label so their categories are still available
        # before LightGBM's _training filter, exactly as in the previous pipeline.
        for frame in frames.values():
            frame.loc[frame.year.eq(2023), "y_h3"] = np.nan
        store = Store(frames)
        with patch.object(F, "master", return_value=master), patch.object(F, "train_targets", return_value=keys[1:]), patch.object(C, "INNER_VALID_SHARE", 0.4):
            tr, va, manifest = D.internal_validation_tables(store, ["KR:T"], label_horizon=3)
        self.assertTrue(np.isfinite(tr.y_h3).all())
        self.assertEqual(len(tr), len(manifest["train_keys"]))
        self.assertEqual(len(va), len(manifest["validation_keys"]))
        self.assertTrue(va.y_h3.isna().all())

    def test_training_schema_retains_first_appearance_union_even_for_empty_frames(self):
        empty = frame_for("KR:EMPTY").iloc[:0].copy()
        empty["only_empty"] = pd.Series(dtype="float64")
        nonempty = frame_for("KR:B")
        nonempty["d3_t2m"] = [1., 2., 3., 4.]
        store = Store({"KR:EMPTY": empty, "KR:B": nonempty})
        schema = []
        actual = D.training_categories(store, [], "val", ["KR:EMPTY", "KR:B"], schema_out=schema)
        expected = list(pd.concat([empty, nonempty], ignore_index=True))
        self.assertEqual(schema, expected)
        self.assertEqual(schema[-2:], ["only_empty", "d3_t2m"])
        self.assertEqual(actual["wind_sector"], ["N", "W"])
        self.assertEqual(len(schema), len(set(schema)))


if __name__ == "__main__":
    unittest.main()
