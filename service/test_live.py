import json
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
        master = pd.DataFrame({"country": ["KR", "KR", "KR", "CN"], "sido": ["서울", "부산", "울산", None],
                               "station_name": ["중구", "중구", "부곡동", "X"], "station_id": ["1", "2", "3", "9"],
                               "station_key": ["KR:1", "KR:2", "KR:3", "CN:1"]})
        obs = pd.DataFrame({"sido": ["부산", "서울", "대구", "울산"], "station_name": ["중구", "중구", "없음", "새이름"],
                            "station_code": [None, None, None, "3"], "pm25": [1.0, 2.0, 3.0, 4.0]})
        out, unmatched = map_keys(obs, master)
        self.assertEqual(sorted(out.station_key), ["KR:1", "KR:2", "KR:3"])   # code wins over a renamed station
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


class Backfill(unittest.TestCase):
    def test_same_name_keeps_requested_code(self):
        from unittest import mock
        from service import backfill
        items = [{"dataTime": "2026-12-13 24:00", "stationName": "중구", "stationCode": "111121", "pm25Value": "12"},
                 {"dataTime": "2026-12-13 24:00", "stationName": "중구", "stationCode": "221111", "pm25Value": "30"}]
        raw = json.dumps({"response": {"header": {"resultCode": "00"}, "body": {"items": items}}}).encode()
        with mock.patch.object(backfill, "_get", return_value=raw), mock.patch.dict("os.environ", {"AIRKOREA_KEY": "k"}):
            d = backfill.ak_station("중구", "221111")
        self.assertEqual(d.pm25.tolist(), [30.0])
        self.assertEqual(str(d.time_kst.iat[0]), "2026-12-14 00:00:00+09:00")
        quota = json.dumps({"response": {"header": {"resultCode": "22"}}}).encode()
        with mock.patch.object(backfill, "_get", return_value=quota), mock.patch.dict("os.environ", {"AIRKOREA_KEY": "k"}):
            self.assertRaises(backfill.Quota, backfill.ak_station, "중구", "1")


class Verify(unittest.TestCase):
    def test_summary(self):
        import numpy as np
        import pandas as pd
        from service.verify import summary
        d = pd.DataFrame({"h": 0, "station_key": ["A", "A", "B"], "y": [10.0, 20.0, 5.0], "q50": [12.0, 20.0, 5.0],
                          "q10": [8.0, 25.0, 4.0], "q90": [14.0, 30.0, 6.0], "idw": [10.0, 10.0, 9.0]})
        s = summary(pd.concat([d, d.assign(y=np.nan)])).loc[0]
        self.assertAlmostEqual(s.mae_model, 0.5)          # A: mean(2, 0) = 1, B: 0 -> station-equal 0.5
        self.assertAlmostEqual(s.mae_idw, 4.5)            # A: mean(0, 10) = 5, B: 4
        self.assertAlmostEqual(s.coverage80, 0.75)        # A: 1/2, B: 1

