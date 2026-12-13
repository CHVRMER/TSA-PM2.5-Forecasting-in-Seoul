import unittest

import numpy as np
import pandas as pd

from service.live import map_keys, parse_airkorea, parse_kma


class LiveParsing(unittest.TestCase):
    def test_airkorea_time_and_missing(self):
        d = parse_airkorea([
            {"sidoName": "서울", "stationName": "중구", "dataTime": "2026-12-13 24:00", "pm25Value": "18"},
            {"sidoName": "부산", "stationName": "광복동", "dataTime": "2026-12-13 23:00", "pm25Value": "-"}])
        self.assertEqual(d.time_kst[0], pd.Timestamp("2026-12-14 00:00", tz="Asia/Seoul"))
        self.assertEqual(d.pm25[0], 18)
        self.assertTrue(np.isnan(d.pm25[1]))

    def test_map_keys(self):
        master = pd.DataFrame({"country": ["KR", "KR", "CN"], "sido": ["서울", "부산", None],
                               "station_name": ["중구", "중구", "X"], "station_key": ["KR:1", "KR:2", "CN:1"]})
        obs = pd.DataFrame({"sido": ["부산", "서울", "대구"], "station_name": ["중구", "중구", "없음"], "pm25": [1.0, 2.0, 3.0]})
        out, unmatched = map_keys(obs, master)
        self.assertEqual(sorted(out.station_key), ["KR:1", "KR:2"])
        self.assertEqual(unmatched, 1)

    def test_kma_rain_and_wind(self):
        line = "{tm} 108 27 2.0 -9 -9 -9 1010.0 1020.0 -9 -9 5.0 -9 60 -9 {rn}"
        text = "#START7777\n" + "\n".join(line.format(tm=f"20261213{h:02d}00", rn=rn)
                                          for h, rn in ((0, "1.0"), (1, "-9"), (2, "0.5"))) + "\n#7777END\n"
        d = parse_kma(text)
        self.assertEqual(d.rain_3h_mm.iloc[-1], 1.5)              # blank (-9) hour counted as no rain
        self.assertEqual(d.rain_3h_assumed_zero_interval_count.iloc[-1], 1)
        self.assertAlmostEqual(d.wind_u_mps[0], 2.0, places=6)    # 270 deg (west) wind blows toward +u
        self.assertEqual(d.sea_level_pressure_hpa[0], 1020.0)


if __name__ == "__main__":
    unittest.main()
