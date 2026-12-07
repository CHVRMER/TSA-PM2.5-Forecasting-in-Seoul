"""Regression tests: selected-only inputs, empty pools, virtual groups, and cache identity."""
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from final import config as C
from final import features as F
from final import network as N


class FeatureNetworkTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.tmp = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.hours = pd.date_range("2022-12-30", "2023-01-06", freq="h", tz=C.TZ)
        self.origins = self.hours[48:100:3]
        for name, value in {"WORK": Path(self.tmp), "RESULTS": Path(self.tmp) / "results",
                            "HOURS": self.hours, "HORIZONS": (0, 3, 6, 12),
                            "CN_REGIONS": ("CN_TEST",), "origins": lambda: self.origins}.items():
            self.stack.enter_context(patch.object(C, name, value))
        self.keys = ["KR:T", "KR:A", "KR:B", "KR:C", "CN:1", "CN:bad"]
        self.pm = np.tile([50., 10., 20., 1000., 30., 9999.], (len(self.hours), 1))
        self.master = pd.DataFrame({"station_key": self.keys,
                                   "country": ["KR"] * 4 + ["CN"] * 2,
                                   "is_input": [True] * 5 + [False], "is_target": [True] + [False] * 5,
                                   "lon": [127., 127.01, 127.02, 127.04, 121., 121.1],
                                   "lat": [37.] * 6, "coastal": [False] * 6,
                                   "density_tier": ["dense"] * 6,
                                   "region_group": ["KR_R"] * 4 + ["CN_TEST"] * 2,
                                   "network": ["urban"] * 6})
        self.pairs = pd.DataFrame({"target": ["KR:T"] * 3, "neighbor": self.keys[1:4],
                                   "dist_km": [1., 2., 4.], "bearing_deg": [270., 90., 0.],
                                   "cell": [24, 8, 0], "dir8": [6, 2, 0], "dist_band": [0] * 3})
        self.previous = F._CACHE.copy()
        F._CACHE.clear()
        F._CACHE.update(panel=(self.keys, self.pm), master=self.master, pairs=self.pairs,
                        **{"met_at_station.parquet": None, "terrain_station.parquet": None})

    def tearDown(self):
        F._CACHE.clear()
        F._CACHE.update(self.previous)
        self.stack.close()

    def assertNumericEqual(self, a, b):
        cols = [c for c in a if a[c].dtype.kind in "iufb" and not c.startswith("y_h")]
        np.testing.assert_allclose(a[cols].to_numpy(float), b[cols].to_numpy(float), equal_nan=True)

    def test_nearest_no_unselected_aggregate_shortcut(self):
        a, sel = F.target_table("KR:T", method="nearest", k=1)
        self.pm[:, 2:4] += 100000
        b, _ = F.target_table("KR:T", method="nearest", k=1)
        self.assertNumericEqual(a, b)
        self.assertTrue((sel == 1).all())
        self.assertTrue((a.idw_all_l0 == 10).all())
        self.assertTrue((a.idw_all_24h == 10).all())
        self.assertTrue(a.cell00_l0.isna().all())
        self.assertTrue((a.n_selected == 1).all())

    def test_full_retains_all_allowed_donors(self):
        a, sel = F.target_table("KR:T", method="full")
        self.assertEqual(sel.shape, (len(self.origins), 3))
        self.assertTrue((a.n_selected == 3).all())
        self.assertTrue((a.nb_max == 1000).all())

    def test_target_and_cn_exclusion(self):
        a, _ = F.target_table("KR:T", exclude=["CN:1"], k=1)
        self.pm[:, 0] += 1000
        self.pm[:, 4:] += 1000
        b, _ = F.target_table("KR:T", exclude=["CN:1"], k=1)
        self.assertNumericEqual(a, b)
        self.assertTrue(a.CN_TEST_l0.isna().all())
        self.assertTrue((a.CN_TEST_n == 0).all())

    def test_empty_nearest_wind_full(self):
        for method in ("nearest", "wind", "full"):
            a, sel = F.target_table("KR:T", exclude=self.keys, method=method, k=8)
            self.assertEqual(len(a), len(self.origins))
            self.assertTrue(a.idw_all_l0.isna().all())
            self.assertTrue((a.n_selected == 0).all())
            self.assertTrue((sel == -1).all())
            self.assertTrue(a.nearest_valid_km.isna().all())

    def test_missing_wind_falls_back_to_nearest(self):
        a, sa = F.target_table("KR:T", method="nearest", k=2)
        b, sb = F.target_table("KR:T", method="wind", k=2)
        np.testing.assert_array_equal(sa, sb)
        self.assertNumericEqual(a, b)

    def test_calm_and_upwind_score_direction(self):
        valid = np.ones((2, 3), bool)
        # Equal distance: westerly wind must prefer the donor west of the target.
        slots = F.select(valid, np.ones(3), np.array([90., 270., 0.]), "wind", 1,
                         wind_from=np.array([270., 270.]), calm=np.array([False, True]))
        self.assertEqual(slots[0, 0], 1)
        self.assertEqual(slots[1, 0], 0)  # stable nearest tie in calm conditions

    def test_calm_threshold_is_recomputed_from_components(self):
        met = pd.DataFrame({"station_key": "KR:T", "time_kst": self.origins,
                            "u10": -1., "v10": 0., "sel_u": -1., "sel_v": 0.,
                            "sel_calm": False, "calm": False, "sel_wd": 90., "wind_sector": "E"})
        F._CACHE["met_at_station.parquet"] = met
        with patch.object(C, "CALM_MS", .5):
            a, sa = F.target_table("KR:T", method="wind", k=1)
        with patch.object(C, "CALM_MS", 1.5):
            b, sb = F.target_table("KR:T", method="wind", k=1)
        self.assertTrue((sa == 2).all())
        self.assertTrue((sb == 1).all())
        self.assertTrue((a.wind_sector == "E").all())
        self.assertTrue((b.wind_sector == "calm").all())

    def test_optimized_condition_fields_exist_before_selection(self):
        def allowed(df, cell):
            self.assertIn("season", df)
            self.assertIn("density_tier", df)
            return np.tile(cell == 8, (len(df), 1))
        a, s = F.target_table("KR:T", method="optimized", k=1, allowed_fn=allowed)
        self.assertTrue((s == 2).all())
        self.assertTrue((a.idw_all_l0 == 20).all())
        self.assertTrue(a.cell24_l0.isna().all())

    def test_cache_varies_with_parameters_and_rules(self):
        a = F.FeatureStore("wind", 2).dir
        with patch.object(C, "WIND_LAMBDA", C.WIND_LAMBDA + 1):
            b = F.FeatureStore("wind", 2).dir
        with patch.object(C, "CALM_MS", C.CALM_MS + 1):
            c = F.FeatureStore("wind", 2).dir
        with patch.object(C, "IDW_POWER", C.IDW_POWER + 1):
            d = F.FeatureStore("wind", 2).dir
        self.assertEqual(len({a, b, c, d}), 4)
        def allowed(df, cell):
            return np.ones((len(df), len(cell)), bool)
        allowed.fingerprint = "one"
        x = F.FeatureStore("optimized", 2, allowed, horizon=0).dir
        allowed.fingerprint = "two"
        y = F.FeatureStore("optimized", 2, allowed, horizon=0).dir
        self.assertNotEqual(x, y)
        self.assertEqual(F.FeatureStore("nearest", horizon=0).dir, F.FeatureStore("nearest", horizon=12).dir)

    def test_cache_recovers_missing_selection_and_reuses_complete(self):
        store = F.FeatureStore("nearest", 1)
        a = store.get("KR:T")
        path = store.path_for("KR:T")
        path.with_suffix(".sel.npy").unlink()
        b = store.get("KR:T")
        self.assertNumericEqual(a, b)
        self.assertTrue(path.with_suffix(".sel.npy").exists())
        with patch.object(F, "target_table", side_effect=AssertionError("should reuse")):
            store.get("KR:T")

    def groups(self):
        return pd.DataFrame({"group_id": ["V:1", "V:1", "V:2", "V:2"],
                             "member": self.keys[:4], "medoid": ["KR:T"] * 2 + ["KR:B"] * 2,
                             "lon": [127.] * 2 + [127.1] * 2, "lat": [37.] * 4,
                             "n_members": [2] * 4, "network": ["urban"] * 4})

    def test_full_virtual_group_and_selected_diagnostics(self):
        g = self.groups()
        g.to_parquet(C.work("groups_d20.parquet"), index=False)
        nearest = N.GroupStore(20, "nearest", 1)
        a = nearest.get("KR:T")
        self.assertTrue((a.idw_all_l0 == 10).all())
        self.assertTrue(a.group_std_mean.isna().all())  # only one retained member in selected V1
        self.assertTrue((a.group_valid_mean == 1).all())
        full = N.GroupStore(20, "full")
        b = full.get("KR:T")
        self.assertEqual(full.selection("KR:T").shape, (len(b), 2))
        self.assertTrue((b.n_selected == 2).all())

    def test_virtual_target_excluded_before_group_mean(self):
        g = self.groups()
        before = N.GroupValues(g).values(["V:1"], ["KR:T"])[0](np.array([50, 51]))
        self.pm[:, 0] += 100000
        after = N.GroupValues(g).values(["V:1"], ["KR:T"])[0](np.array([50, 51]))
        np.testing.assert_allclose(before, after)
        np.testing.assert_allclose(after, 10)

    def test_group_manifest_and_aggregation_threshold_in_cache(self):
        g = self.groups()
        path = C.work("groups_d20.parquet")
        g.to_parquet(path, index=False)
        one = N.GroupStore(20, "nearest", 1).dir
        g.loc[g.group_id.eq("V:2"), "lon"] += .01
        g.to_parquet(path, index=False)
        two = N.GroupStore(20, "nearest", 1).dir
        with patch.object(N, "MIN_VALID_SHARE", .8):
            three = N.GroupStore(20, "nearest", 1).dir
        self.assertEqual(len({one, two, three}), 3)

    def test_foreign_comparison_insufficient_blocks_is_inconclusive(self):
        a = pd.DataFrame({"station_key": "KR:T", "time_kst": self.origins, "h": 0,
                          "y_hat": 53., "season": "cold"})
        b = a.assign(y_hat=52.)
        r = N.compare_foreign(a, b, n_boot=40)
        self.assertTrue((r.mae_kr == 3).all())
        self.assertTrue((r.mae_kr_cn == 2).all())
        self.assertTrue(r.domestic_noninferior.isna().all())
        self.assertTrue((r.status == "insufficient_blocks").all())

    def test_network_passes_rounds_and_resumes_completed_unit(self):
        from final import model_b as B
        from final import data as D
        class FakeStore:
            fingerprint = "test-store"
        ev = pd.DataFrame({"station_key": ["KR:T"], "time_kst": self.origins[:1]})
        tr = pd.DataFrame({"station_key": ["KR:A"], "year": [2021], "y_h0": [10.]})
        iv = ev.assign(station_key="KR:inner", y_h0=10.)
        seen = []
        def fit(tr, ev, cols, seed, phase, **kw):
            seen.append((phase, kw))
            return ev.assign(h=0, y_hat=10.), {0: 37}
        with patch.object(C, "HORIZONS", (0,)), patch.object(N, "store_for_network", return_value=FakeStore()), \
             patch.object(D, "rounds", return_value=[["KR:T"]]), patch.object(D, "train_table", return_value=tr), \
             patch.object(D, "eval_table", return_value=ev), patch.object(D, "model_columns", return_value=[]), \
             patch.object(D, "training_categories", return_value={}), \
             patch.object(D, "internal_validation_tables", return_value=(tr, iv, {"test": True})), \
             patch.object(B, "select_rounds", return_value={0: 37}) as tune, \
             patch.object(B, "fit_predict", side_effect=fit):
            N.run("full", "nearest_k8", "loso", "val", False)
            N.run("full", "nearest_k8", "loso", "val", False)
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0][1]["rounds"], {"0": 37})
            self.assertEqual(tune.call_count, 1)
            complete = next((C.RESULTS / "network" / "units").glob("*.complete.json"))
            for bad in ("{invalid", "null", "[]"):
                complete.write_text(bad)
                N.run("full", "nearest_k8", "loso", "val", False)
            self.assertEqual(len(seen), 4)
            self.assertEqual(tune.call_count, 1)
            N.run("full", "nearest_k8", "loso", "final", False)
            self.assertEqual(len(seen), 5)
            self.assertEqual(seen[-1][1]["rounds"], {"0": 37})


if __name__ == "__main__":
    unittest.main()
