"""Regression tests for time-unit-safe, station-equal evaluation (no real data)."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from final import evaluate as E


class EvaluationTests(unittest.TestCase):
    def test_storage_unit_does_not_collapse_year(self):
        days = pd.date_range("2024-01-01", "2024-12-31", tz="Asia/Seoul", freq="D")
        blocks = E.calendar_blocks(days)
        self.assertGreaterEqual(len(np.unique(blocks)), 52)
        for unit in ("s", "ms", "us", "ns"):
            np.testing.assert_array_equal(blocks, E.calendar_blocks(days.as_unit(unit)))
        np.testing.assert_array_equal(blocks, E.calendar_blocks(days.tz_convert("UTC")))

    def test_calendar_blocks_use_local_date(self):
        t = pd.DatetimeIndex(["2024-01-03 00:01", "2024-01-03 23:59"], tz="Asia/Seoul")
        self.assertEqual(E.calendar_blocks(t)[0], E.calendar_blocks(t)[1])
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            E.calendar_blocks(t.tz_localize(None))

    def test_truth_never_indexes_missing_origin_or_cross_year(self):
        hours = pd.date_range("2023-12-31 20:00", "2025-01-01 05:00", freq="h", tz="Asia/Seoul")
        panel = np.arange(len(hours), dtype=float)[:, None]
        p = pd.DataFrame({"station_key": ["s"] * 4,
                          "time_kst": pd.DatetimeIndex(["2023-12-31 23:00", "2024-01-01 00:00", "2024-12-31 23:00", "2022-01-01"], tz="Asia/Seoul"),
                          "h": [3, 3, 3, 0]})
        with patch.object(E.C, "HOURS", hours), patch.object(E.F, "panel", return_value=(["s"], panel)):
            y = E.truth(p)
        self.assertTrue(np.isnan(y[[0, 2, 3]]).all())
        self.assertEqual(y[1], 7)

    def test_truth_rejects_unknown_station_and_bad_horizon(self):
        hours = pd.date_range("2024-01-01", periods=3, freq="h", tz="Asia/Seoul")
        p = pd.DataFrame({"station_key": ["unknown"], "time_kst": hours[:1], "h": [0]})
        with patch.object(E.C, "HOURS", hours), patch.object(E.F, "panel", return_value=(["s"], np.ones((3, 1)))):
            with self.assertRaisesRegex(ValueError, "unknown station"):
                E.truth(p)
            p["station_key"], p["h"] = "s", 0.5
            with self.assertRaisesRegex(ValueError, "integer"):
                E.truth(p)

    def test_station_equal_ratio_can_reverse_pooled_decision(self):
        rows = []
        for block in range(30):
            t = pd.Timestamp("2024-01-01", tz="Asia/Seoul") + pd.Timedelta(days=7 * block)
            rows += [{"station_key": "dense", "time_kst": t, "ea": 0.5, "eb": 2.0}] * 7
            rows += [{"station_key": "sparse", "time_kst": t, "ea": 3.0, "eb": 1.0}]
        frame = pd.DataFrame(rows)
        pooled = frame.ea.mean() / frame.eb.mean()
        self.assertLess(pooled, 1.05)
        r = E.bootstrap_ratio(frame, n_boot=100, seed=11, tolerance=0.05)
        self.assertEqual(r["status"], "ok")
        self.assertAlmostEqual(r["mae_a"], 1.75)
        self.assertAlmostEqual(r["mae_b"], 1.5)
        self.assertAlmostEqual(r["mae_ratio"], 1.75 / 1.5)
        self.assertFalse(r["kept_within_tol"])

    def test_shared_date_draw_preserves_cross_station_dependence(self):
        rows = []
        for block in range(24):
            t = pd.Timestamp("2024-01-01", tz="Asia/Seoul") + pd.Timedelta(days=7 * block)
            vals = (0.1, 1.9) if block % 2 else (1.9, 0.1)
            rows.extend(dict(station_key=s, time_kst=t, ea=a, eb=1.0) for s, a in zip(("s1", "s2"), vals))
        r = E.bootstrap_ratio(pd.DataFrame(rows), n_boot=100, seed=17, stations=False)
        self.assertAlmostEqual(r["ci_lo"], 1.0)
        self.assertAlmostEqual(r["ci_hi"], 1.0)

    def test_variable_error_produces_noncollapsed_interval(self):
        days = pd.date_range("2024-01-01", periods=360, freq="D", tz="Asia/Seoul")
        frame = pd.DataFrame({"station_key": "s", "time_kst": days,
                              "ea": np.r_[np.full(180, 0.5), np.full(180, 1.5)], "eb": 1.0})
        r = E.bootstrap_ratio(frame, n_boot=200, seed=22)
        self.assertGreater(r["ci_hi"] - r["ci_lo"], 0.01)
        self.assertGreaterEqual(r["n_blocks"], 51)

    def test_too_few_blocks_cannot_pass_retention(self):
        t = pd.date_range("2024-01-01", periods=3, freq="D", tz="Asia/Seoul")
        f = pd.DataFrame({"station_key": "s", "time_kst": t, "ea": 0.8, "eb": 1.0})
        r = E.bootstrap_ratio(f, n_boot=100, tolerance=0.05)
        self.assertEqual(r["status"], "insufficient_blocks")
        self.assertIsNone(r["kept_within_tol"])
        self.assertTrue(np.isnan(r["ci_hi"]))

    def test_sparse_site_does_not_silently_disappear_in_bootstrap(self):
        days = pd.date_range("2024-01-01", periods=24, freq="7D", tz="Asia/Seoul")
        f = pd.DataFrame({"station_key": "s1", "time_kst": days, "ea": 1.0, "eb": 1.0})
        f = pd.concat([f, pd.DataFrame({"station_key": ["s2"], "time_kst": days[:1], "ea": [2.0], "eb": [1.0]})], ignore_index=True)
        r = E.bootstrap_ratio(f, n_boot=200, seed=11, tolerance=0.05)
        self.assertEqual(r["status"], "insufficient_resamples")
        self.assertIsNone(r["kept_within_tol"])

    def test_duplicate_seeds_rejected_before_pairing(self):
        a = pd.DataFrame({"station_key": ["s"] * 2,
                          "time_kst": pd.DatetimeIndex(["2024-01-01"] * 2, tz="Asia/Seoul"),
                          "h": [0, 0], "seed": [11, 22], "y_hat": [1.0, 2.0]})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            E.paired_frame(a, a.iloc[:1])

    def test_perfect_reference_cannot_produce_false_retention(self):
        dates = pd.date_range("2024-01-01", periods=30, freq="7D", tz="Asia/Seoul")
        frame = pd.DataFrame({"station_key": "s", "time_kst": dates, "ea": 0.0, "eb": 0.0})
        r = E.bootstrap_ratio(frame, n_boot=100, tolerance=0.05)
        self.assertEqual(r["status"], "undefined_reference_ratio")
        self.assertIsNone(r["kept_within_tol"])

    def test_no_predictions_reports_zero_coverage_and_missing_error(self):
        p = pd.DataFrame({"station_key": ["s"],
                          "time_kst": pd.DatetimeIndex(["2024-01-01"], tz="Asia/Seoul"),
                          "h": [0], "y_hat": [np.nan]})
        with patch.object(E, "truth", return_value=np.array([1.0])):
            r = E.score(p).iloc[0]
        self.assertEqual(r["n"], 0)
        self.assertEqual(r.coverage, 0)
        self.assertEqual(r.n_stations, 0)
        self.assertTrue(np.isnan(r.mae_station_equal))

    def test_comparison_reports_common_coverage(self):
        dates = pd.date_range("2024-01-01", periods=30, freq="7D", tz="Asia/Seoul")
        a = pd.DataFrame({"station_key": "s", "time_kst": dates, "h": 0, "y_hat": 0.8})
        b = a.copy()
        b["y_hat"] = 1.0
        b.loc[0, "y_hat"] = np.nan
        with patch.object(E, "truth", side_effect=lambda d: np.zeros(len(d))):
            r = E.compare(a, b, n_boot=100).iloc[0]
        self.assertEqual(r["n"], 29)
        self.assertAlmostEqual(r.coverage_a, 29 / 30)
        self.assertAlmostEqual(r.mae_ratio, 0.8)
        self.assertTrue(r.kept_within_tol)

    def test_score_keeps_seeds_separate_and_reports_station_equal(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="D", tz="Asia/Seoul")
        p = pd.DataFrame({"station_key": ["a", "a", "b"], "time_kst": dates, "h": 0,
                          "model": "B", "setting": "nearest", "seed": 11, "y_hat": [1.0, 1.0, 9.0]})
        q = pd.concat([p, p.assign(seed=22)], ignore_index=True)
        with patch.object(E, "truth", side_effect=lambda d: np.zeros(len(d))):
            r = E.score(q)
        self.assertEqual(len(r), 2)
        self.assertTrue((r.mae_station_equal == 5.0).all())
        self.assertTrue((r.n_stations == 2).all())
        self.assertTrue((r.coverage == 1).all())


    def test_two_way_bootstrap_widens_interval_for_heterogeneous_sites(self):
        rows = []
        for block in range(24):
            t = pd.Timestamp("2024-01-01", tz="Asia/Seoul") + pd.Timedelta(days=7 * block)
            for i in range(10):                      # site-level gains differ, dates do not matter
                rows.append(dict(station_key=f"s{i}", time_kst=t, ea=0.5 + 0.1 * i, eb=1.0))
        f = pd.DataFrame(rows)
        dates_only = E.bootstrap_ratio(f, n_boot=200, seed=5, stations=False)
        two_way = E.bootstrap_ratio(f, n_boot=200, seed=5)
        self.assertAlmostEqual(dates_only["ci_hi"] - dates_only["ci_lo"], 0.0)
        self.assertGreater(two_way["ci_hi"] - two_way["ci_lo"], 0.1)
        self.assertEqual(two_way["ci_scope"], "stations+dates")
        self.assertLess(two_way["ci_lo"], two_way["mae_ratio"])
        self.assertGreater(two_way["ci_hi"], two_way["mae_ratio"])

    def test_score_reports_grade_agreement_event_skill_and_normalised_mae(self):
        dates = pd.date_range("2024-01-01", periods=4, freq="D", tz="Asia/Seoul")
        p = pd.DataFrame({"station_key": ["a", "a", "b", "b"], "time_kst": dates, "h": 0,
                          "y_hat": [10.0, 40.0, 40.0, 20.0]})
        y = np.array([12.0, 50.0, 30.0, 80.0])      # grades: good/bad/moderate/very bad
        with patch.object(E, "truth", return_value=y):
            r = E.score(p).iloc[0]
        # a: both grades right; b: neither -> station-equal agreement 0.5
        self.assertAlmostEqual(r.grade_acc_station_equal, 0.5)
        # >=36 events: hit (a2), miss (b2), false alarm (b1)
        self.assertAlmostEqual(r.csi_bad, 1 / 3)
        self.assertAlmostEqual(r.far_bad, 0.5)
        self.assertAlmostEqual(r.pod_bad, 0.5)
        self.assertEqual(r.n_bad_obs, 2)
        # a: MAE 6 / mean 31; b: MAE 35 / mean 55
        self.assertAlmostEqual(r.nmae_station_equal, (6 / 31 + 35 / 55) / 2)


if __name__ == "__main__":
    unittest.main()
