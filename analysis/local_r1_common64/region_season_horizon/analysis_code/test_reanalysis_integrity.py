"""Checks of scientific comparison integrity; no training or project-data writes."""
import unittest

import numpy as np
import pandas as pd

import lib as L

TZ = "Asia/Seoul"
CELL_KEYS = ["season_scheme", "season_label", "h"]


def frame(records):
    d = pd.DataFrame(records, columns=["station_key", "y", "yhat_B", "yhat_ref"])
    d["tau_kst"] = pd.date_range("2024-06-01", periods=len(d), freq="h", tz=TZ)
    d["block"] = L.week_block(d.tau_kst)
    d["h"], d["season_scheme"], d["season_label"] = 0, "four", "summer"
    d["n_selected"] = 3
    d["common"] = np.isfinite(d.y) & np.isfinite(d.yhat_B) & np.isfinite(d.yhat_ref)
    return d


class ReanalysisIntegrityTests(unittest.TestCase):
    def test_absent_target_has_no_fixed64_ci_and_keeps_63_site_point(self):
        keys = [f"S{i:02d}" for i in range(64)]
        data = frame([(s, 10., 11., 12.) for s in keys])
        data.loc[data.station_key.eq("S63"), "y"] = np.nan
        data["common"] = np.isfinite(data.y)
        cells = L.cell_table(data, ["station_key", *CELL_KEYS])
        result = L.group_summary(cells, keys, CELL_KEYS).iloc[0]
        self.assertEqual(result.n_sites_expected, 64)
        self.assertEqual(result.n_sites_with_common, 63)
        self.assertEqual(result.missing_sites, "S63")
        self.assertEqual(result.population_status, "partial_target_coverage")
        self.assertEqual(result.mae_B_paired, 1.)
        self.assertEqual(result.mae_ref_paired, 2.)
        # Give all 63 available members plenty of weeks: the omitted member,
        # rather than an unrelated too-few-blocks check, must invalidate the CI.
        bs = pd.DataFrame([(s, b, 1., 2., 1) for s in keys[:-1] for b in range(6)],
                          columns=["station_key", "block", "sB", "sR", "n"])
        lo, hi, _, valid, status = L.boot_ratio(bs, expected_stations=keys)
        self.assertTrue(np.isnan(lo) and np.isnan(hi))
        self.assertEqual((valid, status), (0, "missing_target_data"))
        self.assertEqual(L.boot_ratio(bs, expected_stations=keys[:-1])[-1], "ok")

    def test_missing_station_rows_do_not_shrink_intended_population(self):
        cells = L.cell_table(frame([("A", 10., 11., 12.)]), ["station_key", *CELL_KEYS])
        result = L.group_summary(cells, ["A", "B"], CELL_KEYS).iloc[0]
        self.assertEqual(result.n_sites_expected, 2)
        self.assertEqual(result.n_sites_with_common, 1)
        self.assertEqual(result.missing_sites, "B")

    def test_paired_rmse_uses_same_cases_as_reference(self):
        data = frame([("A", 10., 11., 12.), ("A", 10., 13., 14.),
                      ("A", 10., 110., np.nan)])
        result = L.cell_table(data, ["station_key", *CELL_KEYS]).iloc[0]
        self.assertEqual(result.n_common, 2)
        self.assertAlmostEqual(result.rmse_B_paired, np.sqrt(5.))
        self.assertAlmostEqual(result.rmse_ref_paired, np.sqrt(10.))
        self.assertAlmostEqual(result.B_rmse, np.sqrt(10010./3.))
        self.assertNotAlmostEqual(result.rmse_B_paired, result.B_rmse)

    def test_group_paired_rmse_is_mean_of_station_rmse(self):
        data = frame([("A", 10., 11., 12.), ("A", 10., 13., 14.),
                      ("B", 10., 19., 20.)])
        cells = L.cell_table(data, ["station_key", *CELL_KEYS])
        result = L.group_summary(cells, ["A", "B"], CELL_KEYS).iloc[0]
        self.assertAlmostEqual(result.rmse_B_paired, (np.sqrt(5.) + 9.)/2.)
        self.assertNotAlmostEqual(result.rmse_B_paired, np.sqrt(91./3.))
        self.assertAlmostEqual(result.mbe_B_paired, (2.+9.)/2.)

    def test_calendar_blocks_do_not_depend_on_pandas_timestamp_storage_unit(self):
        t = pd.DatetimeIndex(["2024-02-27 03:00", "2024-12-03 03:00"], tz=TZ)
        np.testing.assert_array_equal(L.week_block(t.as_unit("us")), L.week_block(t.as_unit("ns")))
        self.assertGreater(int(L.week_block(t)[1] - L.week_block(t)[0]), 30)

    def test_fixed_population_rejects_unexpected_station_and_duplicate_members(self):
        bs = pd.DataFrame({"station_key": ["A"]*6, "block": range(6), "sB": 1., "sR": 2., "n": 1})
        with self.assertRaises(ValueError):
            L.boot_ratio(bs, expected_stations=["B"])
        with self.assertRaises(ValueError):
            L.boot_ratio(bs, expected_stations=["A", "A"])

    def test_complete_population_retains_valid_ratio_interval(self):
        bs = pd.DataFrame({"station_key": ["A"]*6, "block": range(6), "sB": 1., "sR": 2., "n": 1})
        lo, hi, nb, valid, status = L.boot_ratio(bs, expected_stations=["A"])
        self.assertEqual((nb, valid, status), (6, 1000, "ok"))
        self.assertAlmostEqual(lo, .5)
        self.assertAlmostEqual(hi, .5)


if __name__ == "__main__":
    unittest.main()
