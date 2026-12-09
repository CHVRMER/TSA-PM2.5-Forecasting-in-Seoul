"""Cohort/time split and graph input regressions, synthetic data only."""
import importlib.util
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from final import s01_data as S

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None


def registry(n=12):
    return pd.DataFrame({"station_key": [f"KR:{i}" for i in range(n)], "country": "KR",
                         "lon": np.linspace(126, 130, n), "lat": np.linspace(34, 38, n),
                         "quality_eligible": True, "coord_changed": False,
                         "region_group": [f"r{i % 4}" for i in range(n)], "coastal": pd.NA})


class CohortTests(unittest.TestCase):
    def test_2024_availability_cannot_change_cohort_or_targets(self):
        hours = pd.DatetimeIndex(["2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01"], tz="Asia/Seoul")
        pm = np.full((4, 12), 10.0)
        m = registry()
        with patch.object(S.C, "N_TARGETS", 7):
            a = S.assign_targets(S.apply_cohort_rules(m, pm, hours))
            pm[-1] = np.nan
            b = S.assign_targets(S.apply_cohort_rules(m, pm, hours))
        pd.testing.assert_series_equal(a.is_input, b.is_input)
        pd.testing.assert_series_equal(a.is_target, b.is_target)
        self.assertEqual(int(a.is_target.sum()), 7)
        self.assertTrue(a.coverage_2024.eq(1).all())
        self.assertTrue(b.coverage_2024.eq(0).all())

    def test_sparse_network_is_not_geographic_island_and_not_excluded(self):
        hours = pd.DatetimeIndex(["2021-01-01", "2022-01-01", "2023-01-01"], tz="Asia/Seoul")
        m = S.apply_cohort_rules(registry(4), np.ones((3, 4)), hours)
        self.assertTrue(m.network_isolated.all())
        self.assertTrue(m.is_island.isna().all())
        self.assertTrue(m.is_input.all())

    def test_target_allocation_caps_small_cohort_and_many_strata(self):
        m = registry(6).assign(is_input=True, coverage_2021_2023=1.0, density_tier="normal")
        m["region_group"] = [f"r{i}" for i in range(6)]
        with patch.object(S.C, "N_TARGETS", 2):
            out = S.assign_targets(m.copy())
        self.assertEqual(int(out.is_target.sum()), 2)
        with patch.object(S.C, "N_TARGETS", 120):
            out = S.assign_targets(m.copy())
        self.assertEqual(int(out.is_target.sum()), 6)

    def test_empty_candidate_pool_is_reported(self):
        m = registry(4).assign(is_input=False, coverage_2021_2023=0.0, density_tier="normal")
        out = S.assign_targets(m)
        self.assertEqual(int(out.is_target.sum()), 0)
        self.assertTrue(out.target_fold.isna().all())


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch is optional; set local torch PYTHONPATH for graph smoke tests")
class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from final import model_cd
        cls.M = model_cd
        import torch
        cls.torch = torch
        torch.set_num_threads(1)

    def samples_fixture(self):
        M = self.M
        hours = pd.date_range("2021-01-01", periods=10, freq="h", tz="Asia/Seoul")
        frames, selects = {}, {}
        for i, name in enumerate(("KR:0", "KR:1", "KR:2")):
            frame = pd.DataFrame({"station_key": name, "time_kst": hours[3:5], "split": "train",
                                  "u10": 2.0, "wd": 270.0, "n_selected": [1, 0], "cell00_l0": 999.0,
                                  "nb_max": 999.0, "idw_all_l0": 999.0, "season": "cold"})
            for h in M.C.HORIZONS:
                frame[f"y_h{h}"] = 10.0
            frames[name] = frame
        selects["KR:0"] = np.array([[1, 2], [2, -1]])
        selects["KR:1"] = np.empty((2, 0), dtype=int)
        selects["KR:2"] = np.array([[1], [-1]])
        class Store:
            def get(self, t, exclude=()):
                return frames[t]
            def selection(self, t, exclude=()):
                return selects[t]
        return hours, frames, selects, Store()

    def test_full_variable_graph_width_pads_and_globals_exclude_donor_pm(self):
        M = self.M
        hours, frames, selects, store = self.samples_fixture()
        with patch.object(M.C, "HOURS", hours), patch.object(M.F, "panel", return_value=(["KR:0", "KR:1", "KR:2"], np.ones((10, 3)))):
            s = M.build_samples(store, list(frames), lambda t: (), ("train",))
        self.assertEqual(s["nodes"].shape, (6, 3))
        np.testing.assert_array_equal(s["nodes"][2:4, 1:], -1)
        self.assertTrue(set(s["gcols"]).isdisjoint({"cell00_l0", "idw_all_l0", "nb_max"}))
        self.assertTrue(np.allclose(s["wind"], 1.5 * np.pi))

    def test_wind_and_history_ablation_propagates(self):
        M = self.M
        hours, frames, selects, store = self.samples_fixture()
        with patch.object(M.C, "HOURS", hours), patch.object(M.F, "panel", return_value=(["KR:0", "KR:1", "KR:2"], np.ones((10, 3)))):
            s = M.build_samples(store, list(frames), lambda t: (), ("train",), drop_groups=("wind", "nb_hist"))
        self.assertTrue(np.isnan(s["wind"]).all())
        self.assertNotIn("u10", s["gcols"])
        self.assertTrue(s["current_only"])

    def test_coastal_globals_do_not_depend_on_fresh_or_parquet_bool_dtype(self):
        M = self.M
        hours, frames, selects, store = self.samples_fixture()
        for f in frames.values():
            f["coastal"] = pd.Series([True, False], dtype=object)
        with patch.object(M.C, "HOURS", hours), patch.object(M.F, "panel", return_value=(["KR:0", "KR:1", "KR:2"], np.ones((10, 3)))):
            fresh = M.build_samples(store, list(frames), lambda t: (), ("train",))
            for f in frames.values():
                f["coastal"] = f.coastal.astype(bool)
            cached = M.build_samples(store, list(frames), lambda t: (), ("train",))
        self.assertIn("coastal", fresh["gcols"])
        self.assertEqual(fresh["gcols"], cached["gcols"])
        np.testing.assert_array_equal(fresh["g"], cached["g"])

    def test_global_alignment_uses_training_names_and_missing_values(self):
        s = {"gcols": ["extra", "wind", "elev"], "g": np.array([[99., 2., 10.], [98., 3., 20.]])}
        aligned = self.M._global_values(s, np.array([1, 0]), ("elev", "absent", "wind"))
        np.testing.assert_array_equal(aligned[:, [0, 2]], [[20., 3.], [10., 2.]])
        self.assertTrue(np.isnan(aligned[:, 1]).all())

    def test_no_labelled_graph_samples_has_clear_error(self):
        M = self.M
        hours, frames, selects, store = self.samples_fixture()
        with patch.object(M.C, "HOURS", hours), patch.object(M.F, "panel", return_value=(["KR:0", "KR:1", "KR:2"], np.ones((10, 3)))):
            with self.assertRaisesRegex(ValueError, "no labelled graph samples"):
                M.build_samples(store, list(frames), lambda t: (), ("test",))

    def test_scaler_missing_and_constant_channels_are_finite(self):
        sc = self.M.Scaler().fit(np.array([np.nan, 2.0, 2.0]), np.array([[np.nan, 3.0], [np.nan, 3.0]]))
        self.assertEqual(sc.mu, 2.0)
        self.assertEqual(sc.sd, 1.0)
        np.testing.assert_array_equal(sc.gmu, [0.0, 3.0])
        np.testing.assert_array_equal(sc.gsd, [1.0, 1.0])

    def test_missing_wind_graph_falls_back_to_distance(self):
        torch, M = self.torch, self.M
        xy = torch.tensor([[[0.0, 0.0], [1.0, 0.0]]])
        a = M.adjacency(xy)
        b = M.adjacency(xy, torch.tensor([np.nan]), mode="wind")
        self.assertTrue(torch.allclose(a, b))

    def test_both_models_support_empty_donors_and_final_scaler_years(self):
        M = self.M
        hours = pd.date_range("2021-01-01", "2024-01-02", freq="h", tz="Asia/Seoul")
        keys = ["KR:0", "KR:1", "KR:2"]
        pm = np.ones((len(hours), 3), dtype=float)
        pm[hours.year == 2023] = 9.0
        pm[hours.year == 2024] = 99999.0
        pm[:, 2] = 50000.0  # held-out/unused node must not set normalization
        master = pd.DataFrame({"station_key": keys, "lon": [127.0, 127.1, 127.2], "lat": [37.0, 37.1, 37.2]})
        idx = hours.get_indexer(pd.DatetimeIndex(["2021-02-01", "2022-02-01", "2023-02-01"], tz="Asia/Seoul"))
        meta = pd.DataFrame({"station_key": "KR:0", "time_kst": hours[idx]})
        samples = dict(nodes=np.array([[0, -1]] * 3), hour=idx, y=np.ones((3, len(M.C.HORIZONS))),
                       g=np.full((3, 2), np.nan), wind=np.full(3, np.nan), meta=meta)
        with patch.object(M.C, "HOURS", hours), patch.object(M.C, "WINDOW", 3), patch.object(M.F, "panel", return_value=(keys, pm)), patch.object(M.F, "master", return_value=master):
            for kind in ("C", "D"):
                runner = M.Runner(kind, graph="wind", device="cpu").fit(samples, None, 11, epochs=1, bs=3, max_batches=1)
                self.assertEqual(runner.scaler_years, (2021, 2022, 2023))
                expected = np.log1p(pm[np.isin(hours.year, (2021, 2022, 2023)), 0]).mean()
                self.assertAlmostEqual(runner.sc.mu, expected)
                self.assertTrue(np.isfinite(runner.predict(samples)).all())
                x, A, g, base = runner.batch(samples, np.arange(3), False)
                self.assertEqual(int(x[..., 1].sum()), 0)
                self.assertTrue(self.torch.isfinite(g).all())
                self.assertTrue(self.torch.isfinite(A).all())
                self.assertTrue(self.torch.isfinite(base).all())


if __name__ == "__main__":
    unittest.main()
