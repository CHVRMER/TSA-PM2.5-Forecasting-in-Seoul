"""Small real-model and synthetic regression tests for the sensorless evaluation protocol."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from final import config as C
from final import data as D
from final import features as F
from final import model_b as B
from final import runtime as R
from final import s08_optimize as O


def frame(station, year, n, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    d = pd.DataFrame(x, columns=["x0", "x1", "x2", "x3"])
    d["station_key"], d["year"] = station, year
    d["time_kst"] = pd.date_range(f"{year}-04-01", periods=n, freq="3h", tz=C.TZ)
    d["y_h0"] = np.maximum(20 + 2 * x[:, 0] - x[:, 1] + rng.normal(0, .1, n), 0)
    return d


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tr = pd.concat([frame("trainA", 2021, 150), frame("trainB", 2022, 150, 2)], ignore_index=True)
        self.tt = self.tr.copy()
        self.va = frame("inner", 2023, 100, 3)
        self.ev = frame("outer", 2023, 100, 4)
        self.cols = [f"x{i}" for i in range(4)]

    def test_outer_labels_do_not_choose_rounds_or_predictions(self):
        with patch.dict(B.PARAMS, {"num_threads": 1, "min_data_in_leaf": 5, "num_leaves": 7}):
            p1, r1 = B.fit_predict(self.tr, self.ev, self.cols, 11, "val", validation=self.va,
                                  tuning_train=self.tt, horizons=(0,), max_rounds=25)
            changed = self.ev.assign(y_h0=100000.)
            p2, r2 = B.fit_predict(self.tr, changed, self.cols, 11, "val", validation=self.va,
                                  tuning_train=self.tt, horizons=(0,), max_rounds=25)
        self.assertEqual(r1, r2)
        np.testing.assert_allclose(p1.y_hat, p2.y_hat)

    def test_outer_inference_does_not_require_labels(self):
        with patch.dict(B.PARAMS, {"num_threads": 1, "min_data_in_leaf": 5}):
            p, used = B.fit_predict(self.tr, self.ev.drop(columns="y_h0"), self.cols, 11, "val",
                                   rounds={"0": 3}, horizons=(0,))
        self.assertEqual(used, {0: 3})
        self.assertEqual(len(p), len(self.ev))

    def test_internal_validation_is_required_and_disjoint(self):
        with self.assertRaisesRegex(ValueError, "internal spatial validation"):
            B.fit_predict(self.tr, self.ev, self.cols, 11, "val", horizons=(0,))
        with self.assertRaisesRegex(ValueError, "distinct stations"):
            B.fit_predict(self.tr, self.ev, self.cols, 11, "val", validation=self.ev,
                          tuning_train=self.tt, horizons=(0,))
        with self.assertRaisesRegex(ValueError, "distinct stations"):
            B.fit_predict(self.tr, self.ev, self.cols, 11, "val", validation=self.va,
                          tuning_train=self.tt.assign(station_key="outer"), horizons=(0,))

    def test_early_stopping_metric_weights_stations_equally(self):
        va = self.va.copy()
        va["station_key"] = ["innerMany"] * 90 + ["innerRare"] * 10
        train = B.lgb.train
        with patch.dict(B.PARAMS, {"num_threads": 1, "min_data_in_leaf": 5}), \
                patch.object(B.lgb, "train", wraps=train) as spy:
            B.fit_predict(self.tr, self.ev, self.cols, 11, "val", validation=va,
                          tuning_train=self.tt, horizons=(0,), max_rounds=10)
        tune = next(call for call in spy.call_args_list if "feval" in call.kwargs)
        self.assertEqual(tune.args[0]["metric"], "None")

        class Dataset:
            def get_label(self):
                return np.zeros(100)

        name, value, higher_is_better = tune.kwargs["feval"](np.array([0.] * 90 + [10.] * 10), Dataset())
        self.assertEqual(name, "station_equal_mae")
        self.assertEqual(value, 5.)  # mean of station MAEs (0 and 10), not pooled MAE 1.
        self.assertFalse(higher_is_better)

    def test_json_round_keys_and_final_guard(self):
        self.assertEqual(B.rounds_for({0: 37}, 0, final=True), 40)
        self.assertEqual(B.rounds_for({"0": 37}, 0, final=True), 40)
        with self.assertRaisesRegex(ValueError, "Missing validated"):
            B.fit_predict(self.tr, self.ev, self.cols, 11, "final", horizons=(0,))

    def test_2024_training_and_outer_training_overlap_rejected(self):
        bad = self.tr.copy()
        bad.loc[0, "year"] = 2024
        with self.assertRaisesRegex(ValueError, "Unexpected years"):
            B.fit_predict(bad, self.ev, self.cols, 11, "final", rounds={"0": 3}, horizons=(0,))
        with self.assertRaisesRegex(ValueError, "Outer target labels"):
            B.fit_predict(self.tr, self.ev.assign(station_key="trainA"), self.cols, 11, "val",
                          rounds={"0": 3}, horizons=(0,))

    def test_internal_spatial_tables_exclude_final_and_inner_labels_and_donors(self):
        keys = ["finalA", "finalB", *[f"dev{i}" for i in range(8)]]
        master = pd.DataFrame({"station_key": keys, "country": "KR", "is_input": True,
                               "is_target": [True, True] + [False] * 8})
        calls = []

        class Store:
            def get(self, key, exclude=()):
                calls.append((key, set(exclude)))
                return pd.DataFrame({"station_key": [key] * 4, "year": [2021, 2022, 2023, 2024],
                                     "split": ["train", "train", "validation", "test"], "y_h0": [1.] * 4})

        with patch.object(F, "master", return_value=master):
            tr, va, manifest = D.internal_validation_tables(Store(), held_out=["finalA"])
        inner = set(manifest["validation_keys"])
        self.assertTrue(inner)
        self.assertFalse(set(tr.station_key) & inner)
        self.assertFalse(set(tr.station_key) & {"finalA", "finalB"})
        self.assertEqual(set(tr.year), {2021, 2022})
        self.assertEqual(set(va.year), {2023})
        for key, ex in calls:
            self.assertTrue({"finalA", "finalB"} | inner <= ex)
            self.assertNotIn(key, {"finalA", "finalB"})

    def test_cells_have_no_aggregate_or_group_diagnostic_shortcut(self):
        names = ["station_key", "time_kst", "year", "split", "y_h0", "cell00_l0", "cell00_n", "cell01_l3",
                 "idw_all_l0", "idw_all_24h", "idw_k_l0", "nb_std", "nb_min", "nb_max", "slot0_l0",
                 "group_std_mean", "group_valid_mean", "nearest_valid_km", "n_selected", "n_valid_20km", "t2m"]
        cols = D.model_columns(pd.DataFrame(columns=names), representation="cells")
        self.assertEqual(set(cols), {"cell00_l0", "cell00_n", "cell01_l3", "t2m"})

    def test_nowind_removes_all_wind_and_selector_columns(self):
        wind = ["u10", "v10", "wd", "ws", "westerly", "calm", "wind_sector", "sel_u", "sel_v", "sel_wd",
                "sel_calm", "sel_ws", "sel_wind_sector", "d3_u10", "d3_v10", "d3_ws", "slot0_cos", "slot0_sin"]
        cols = D.model_columns(pd.DataFrame(columns=[*wind, "t2m", "cell00_l0"]), ("wind",), "cells")
        self.assertFalse(set(wind) & set(cols))
        self.assertEqual(set(cols), {"t2m", "cell00_l0"})


class OptimizerTests(unittest.TestCase):
    @staticmethod
    def rules():
        rows = []
        for h, level, season, kept in [(0, "global", "*", {0}), (0, "season", "cold", {1}),
                                       (6, "global", "*", {1}), (6, "season", "cold", set())]:
            for j in (0, 1):
                rows.append({"h": h, "rule_level": level, "season": season, "group": f"cell{j:02d}",
                             "kept": j in kept, "screening_only": True})
        return pd.DataFrame(rows)

    def test_rules_are_horizon_specific_and_have_global_fallback(self):
        d = pd.DataFrame({"season": ["cold", "warm", "unseen"]})
        opt = self.rules()
        f0, f6 = O.allowed_fn_from(opt, 0), O.allowed_fn_from(opt, 6)
        np.testing.assert_array_equal(f0(d, np.array([0, 1])), [[False, True], [True, False], [True, False]])
        np.testing.assert_array_equal(f6(d, np.array([0, 1])), [[False, False], [False, True], [False, True]])
        self.assertNotEqual(f0.fingerprint, f6.fingerprint)
        with self.assertRaisesRegex(ValueError, "Select a horizon"):
            O.allowed_fn_from(opt)
        with self.assertRaisesRegex(ValueError, "No optimisation rules"):
            O.allowed_fn_from(opt, 12)
        with self.assertRaisesRegex(ValueError, "global fallback"):
            O.allowed_fn_from(opt[opt.rule_level != "global"], 0)

    def test_backward_uses_station_equal_objective(self):
        x = pd.DataFrame({"cell00_l0": [1.] * 10, "cell01_l0": [1.] * 10})
        stations = ["many"] * 9 + ["rare"]

        class Model:
            def predict(self, z):
                if z.cell00_l0.isna().all():
                    return np.array([0.] * 9 + [10.])  # pooled=1, station-equal=5
                if z.cell01_l0.isna().all():
                    return np.array([2.] * 9 + [0.])   # pooled=1.8, station-equal=1
                return np.full(len(z), 30.)

        kept, path, n_hide = O.backward(Model(), x, np.zeros(10), O.group_cols(x.columns), np.arange(10), stations)
        self.assertEqual(kept, ["cell00"])
        self.assertEqual(path, [30., 1.])
        self.assertEqual(n_hide, 1)

    def test_selected_mae_can_differ_from_best_mae(self):
        x = pd.DataFrame({f"cell{j:02d}_l0": [1., 1.] for j in range(3)})

        class Model:
            def predict(self, z):
                hidden = {j for j in range(3) if z[f"cell{j:02d}_l0"].isna().all()}
                e = {frozenset(): 100., frozenset({0}): 90., frozenset({1}): 100., frozenset({2}): 100.,
                     frozenset({0, 1}): 94., frozenset({0, 2}): 99.}[frozenset(hidden)]
                return np.full(len(z), e)

        kept, path, chosen = O.backward(Model(), x, np.zeros(2), O.group_cols(x.columns), [0, 1], ["a", "b"])
        self.assertEqual(kept, ["cell02"])
        self.assertEqual(path[chosen], 94.)
        self.assertEqual(min(path), 90.)

    def test_masked_features_cannot_include_pooled_concentration_shortcuts(self):
        z = pd.DataFrame({"cell00_l0": [100.], "cell00_n": [1.], "cell01_l0": [10.],
                          "idw_all_l0": [55.], "nb_max": [100.], "group_std_mean": [40.], "t2m": [20.]})
        cols = D.model_columns(z, representation="cells")
        masked = O.masked(z[cols], O.group_cols(cols), ["cell00"])
        self.assertTrue(masked.cell00_l0.isna().all())
        self.assertTrue(masked.cell00_n.isna().all())
        self.assertFalse({"idw_all_l0", "nb_max", "group_std_mean"} & set(masked))


class ResumeTests(unittest.TestCase):
    def test_valid_units_reused_corruption_and_code_changes_not_reused(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(C, "RESULTS", Path(tmp)), \
                patch.object(F, "inputs_fingerprint", return_value="inputs-v1"), \
                patch.object(R, "code_fingerprint", return_value="code-v1"):
            c = R.RunCache({"method": "nearest", "seed": 11})
            unit, d = {"round": 0, "h": 0}, pd.DataFrame({"y_hat": [1., 2.]})
            c.save(unit, d, {"rounds": 37})
            pd.testing.assert_frame_equal(c.load(unit)[0], d)
            self.assertEqual(c.load(unit)[1]["rounds"], 37)
            with patch.object(R, "code_fingerprint", return_value="code-v2"):
                changed = R.RunCache({"method": "nearest", "seed": 11})
                self.assertNotEqual(c.signature, changed.signature)
                self.assertIsNone(changed.load(unit))
            path = c.path(unit).with_suffix(".parquet")
            path.write_bytes(b"interrupted/corrupt parquet")
            self.assertIsNone(c.load(unit))
            c.save(unit, d, {})
            c.path(unit).with_suffix(".json").write_text("{interrupted", encoding="utf-8")
            self.assertIsNone(c.load(unit))
            self.assertIsNone(R.RunCache({"method": "nearest", "seed": 11}, resume=False).load(unit))


if __name__ == "__main__":
    unittest.main()
