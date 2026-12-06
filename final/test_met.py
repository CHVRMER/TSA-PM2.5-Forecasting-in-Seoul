"""Regression checks for audited ASOS adaptation, causal rain and sensor-free weather interpolation."""
import unittest

import numpy as np
import pandas as pd

from final import s03_met as M


class MetTests(unittest.TestCase):
    def test_kst_is_not_shifted_twice(self):
        naive = M.kst_index(["2024-10-15 12:00"])
        aware = M.kst_index(["2024-10-15T12:00:00+09:00"])
        utc = M.kst_index(["2024-10-15T03:00:00+00:00"])
        self.assertEqual(naive[0], aware[0])
        self.assertEqual(naive[0], utc[0])
        self.assertEqual(naive[0].hour, 12)

    def test_unknown_wind_is_not_southerly_and_westerly_sign(self):
        d = M.derive(pd.DataFrame({"u10": [3., np.nan, 0.], "v10": [0., np.nan, 0.]}))
        self.assertEqual(d.wind_sector.tolist(), ["W", "missing", "calm"])
        self.assertEqual(d.westerly.iloc[0], 3.)
        self.assertEqual(d.wd.iloc[0], 270.)
        self.assertTrue(pd.isna(d.wd.iloc[1]))

    def test_cleaned_rain_and_quality_are_not_overwritten(self):
        t = pd.date_range("2024-01-01", periods=3, freq="3h", tz="Asia/Seoul")
        d = pd.DataFrame({"station_id": "108", "time_kst": t, "temperature_c": [-9., 2., 3.],
                          "wind_u_mps": [1., 1., 1.], "wind_v_mps": [2., 2., 2.],
                          "rain_3h_mm": [0., np.nan, 4.], "rain_6h_mm": [0., np.nan, 5.],
                          "rain_3h_mm_strict": [np.nan, np.nan, 4.], "rain_3h_complete": [True, False, True],
                          "rain_3h_assumed_zero_interval_count": [1, 0, 0],
                          "rain_3h_coverage_hours": [3, 0, 3], "source_row_present": [True, True, False]})
        z = M.normalize_asos(d)
        self.assertEqual(z.t2m.iloc[0], -9.)  # -9 Celsius is a real reading, not a universal missing code.
        self.assertEqual(z.prcp.iloc[0], 0.)
        self.assertTrue(pd.isna(z.prcp.iloc[1]))
        self.assertTrue(pd.isna(z.prcp.iloc[2]))  # even a numerical placeholder in a missing source row is invalid.
        self.assertTrue(pd.isna(z.prcp_strict.iloc[0]))
        self.assertEqual(z.rain3h_assumedzero_count.iloc[0], 1.)

    def test_legacy_qc_invalid_wind_and_rain_are_not_normalized(self):
        d = pd.DataFrame({"stn": [108, 108], "time_kst": ["2024-07-01 00:00", "2024-07-01 01:00"],
                          "ta": [20., 20.], "ws": [2., 2.], "wd": [270., 270.],
                          "wsQcflag": ["0", "9"], "rn": [np.nan, 3.], "rnQcflag": ["", "1"]})
        z = M.normalize_asos(d)
        self.assertEqual(z.u10.iloc[0], 2.)
        self.assertTrue(pd.isna(z.u10.iloc[1]))
        self.assertTrue(z._native_rain.isna().all())

    def test_no_local_sensor_and_no_donors_returns_nan(self):
        o = pd.date_range("2023-07-01", periods=2, freq="3h", tz="Asia/Seoul")
        a = {"xy": pd.DataFrame({"lon": [127., 127.2], "lat": [37., 37.]}, index=["local", "other"]),
             "vars": {v: pd.DataFrame([[999., 2.], [999., np.nan]], index=o, columns=["local", "other"])
                      for v in ("u10", "v10", "t2m", "prcp")}}
        p = pd.DataFrame({"key": ["target"], "lon": [127.], "lat": [37.]})
        z = M.met_at_points(p, a)
        self.assertEqual(z.t2m.iloc[0], 2.)  # local 999 never enters the interpolation.
        self.assertTrue(pd.isna(z.t2m.iloc[1]))
        self.assertEqual(z.sel_wind_sector.iloc[1], "missing")
        self.assertEqual(z.weather_donor_count.tolist(), [1, 0])

    def test_historical_coordinates_change_donor_exclusion(self):
        o = pd.date_range("2023-07-01", periods=2, freq="3h", tz="Asia/Seoul")
        a = {"xy": pd.DataFrame({"lon": [127.2], "lat": [37.]}, index=["s"]),
             "vars": {v: pd.DataFrame([3., 3.], index=o, columns=["s"]) for v in ("u10", "v10", "t2m")},
             "coords": {"lon": pd.DataFrame([127., 127.2], index=o, columns=["s"]),
                        "lat": pd.DataFrame([37., 37.], index=o, columns=["s"])}}
        z = M.met_at_points(pd.DataFrame({"key": ["target"], "lon": [127.], "lat": [37.]}), a)
        self.assertTrue(pd.isna(z.t2m.iloc[0]))
        self.assertEqual(z.t2m.iloc[1], 3.)

    def test_winter_interval_never_spreads_future_rain(self):
        o = pd.date_range("2023-01-01 00:00", periods=7, freq="h", tz="Asia/Seoul")
        z = pd.DataFrame({"stn": "108", "time_kst": o, "_native_rain": [0., np.nan, np.nan, 6., np.nan, np.nan, 3.]})
        for c in ("prcp", "prcp6h", "prcp_strict", "rain3h_complete", "rain3h_assumedzero_count", "rain3h_coverage_hours"):
            z[c] = np.nan
        z = M._legacy_rain_intervals(z)
        self.assertTrue(z.prcp.iloc[1:3].isna().all())
        self.assertEqual(z.prcp.iloc[3], 6.)
        self.assertEqual(z.prcp6h.iloc[6], 9.)

    def test_gdas_execution_is_explicitly_deferred(self):
        with self.assertRaisesRegex(RuntimeError, "deferred"):
            M.build_gdas()


if __name__ == "__main__":
    unittest.main()
