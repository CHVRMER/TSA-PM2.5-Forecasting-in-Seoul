"""API check on a tiny synthetic store: python -m unittest service.test_app"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from service import app as A


class ApiTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        origins = np.array([1735600000, 1735610800])
        q = np.full((2, 4, 3, 2), np.nan, np.float16)
        q[:, :, 0, 0], q[:, :, 1, 0], q[:, :, 2, 0] = 10, 20, 40        # point 0 has an estimate, point 1 has none
        np.savez(d / "fields.npz", q=q, nearest_km=np.array([[3.0, np.nan]] * 2, np.float16), origins=origins)
        np.savez(d / "stations.npz", pm=np.array([[12.0, np.nan]], np.float16), keys=np.array(["KR:1", "KR:2"]),
                 lon=np.array([127.0, 127.1]), lat=np.array([37.5, 37.6]), hours=origins[:1])
        pd.DataFrame({"lon": [127.0, 128.0], "lat": [37.5, 36.0]}).to_parquet(d / "grid.parquet")
        (d / "meta.json").write_text(json.dumps({"horizons": [0, 3, 6, 12], "quantiles": [0.1, 0.5, 0.9], "grid_km": 10}))
        self.old, A.STORE = A.STORE, d
        A._S.clear()
        self.c = TestClient(A.app)

    def tearDown(self):
        A.STORE = self.old
        A._S.clear()
        self.tmp.cleanup()

    def test_live_hour_is_appended(self):
        live = Path(self.tmp.name) / "live"
        live.mkdir()
        q = np.full((4, 3, 2), np.nan, np.float16)
        q[:, 1, 0] = 55
        np.savez(live / "latest.npz", q=q, nearest_km=np.array([2.0, np.nan], np.float16), origin=np.int64(1735614400))
        pd.DataFrame({"station_key": ["KR:2"], "time_kst": [pd.Timestamp(1735614400, unit="s", tz="UTC").tz_convert("Asia/Seoul")],
                      "pm25": [33.0]}).to_parquet(live / "pm.parquet")
        (live / "status.json").write_text(json.dumps({"origin": "x", "lags_complete": False}))
        m = self.c.get("/api/meta").json()
        self.assertEqual(m["now"], 1735614400)
        self.assertFalse(m["live"]["lags_complete"])
        self.assertEqual(self.c.get("/api/field", params={"origin": 2, "h": 3}).json()["q50"], [55.0, None])
        self.assertEqual(self.c.get("/api/stations", params={"time": 1735614400}).json()["pm25"], [None, 33.0])

    def test_r1_points(self):
        d = Path(self.tmp.name)
        self.assertEqual(self.c.get("/api/r1", params={"origin": 0}).json()["y_hat"], [])       # no file yet
        A._S.clear()
        y = np.full((2, 4, 1), np.nan, np.float16)
        y[1, 2, 0] = 42
        np.savez(d / "r1_points.npz", y_hat=y, keys=np.array(["KR:1"]), names=np.array(["중구"]),
                 lon=np.array([127.0]), lat=np.array([37.5]))
        self.assertEqual(self.c.get("/api/r1", params={"origin": 1, "h": 6}).json()["y_hat"], [42.0])

    def test_whatif(self):
        from service import whatif as W
        q = lambda v: np.full((1, 4, 3), v, float)
        fake = {"origin": 1735610800, "off": ["KR:1"], "cells": np.array([0]), "before": q(20.0), "after": q(25.0),
                "site_before": q(11.0), "site_after": q(11.0), "site_obs": np.array([12.0])}
        calls = []
        old, W.compute = W.compute, lambda o, off, model: calls.append((o, off)) or fake
        try:
            r = self.c.get("/api/whatif", params={"origin": 1, "exclude": "KR:1"}).json()
            self.assertEqual(calls, [(1735610800, ["KR:1"])])
            self.assertEqual(r["cells"], [[0, 20.0, 25.0, 5.0]])
            self.assertEqual(r["sites"], [["KR:1", 12.0, 11.0, -1.0]])
            bad = lambda e: self.c.get("/api/whatif", params={"origin": 1, "exclude": e}).status_code
            self.assertEqual(bad("KR:9"), 400)                                  # not a station
            self.assertEqual(bad(""), 400)
            self.assertEqual(bad(",".join(f"KR:{i}" for i in range(6))), 400)   # more than five
            A._whatif_lock.acquire()                                          # another what-if is running
            try:
                self.assertEqual(bad("KR:1"), 429)
            finally:
                A._whatif_lock.release()
        finally:
            W.compute = old

    def test_verify(self):
        d = Path(self.tmp.name)
        self.assertEqual(self.c.get("/api/verify").json(), {"ready": False})
        (d / "live").mkdir(exist_ok=True)
        t = pd.Timestamp("2026-10-01 00:00", tz="Asia/Seoul")
        pd.DataFrame({"station_key": "KR:1", "time_kst": [t, t], "h": [0, 3], "q10": 5.0, "q50": [10.0, 12.0],
                      "q90": 20.0, "idw": [9.0, 15.0], "y": [11.0, 11.0]}).to_parquet(d / "live" / "verify.parquet")
        v = self.c.get("/api/verify", params={"h": 3}).json()
        self.assertTrue(v["ready"])
        self.assertEqual(v["sites"]["KR:1"], [1.0, 4.0])
        s = self.c.get("/api/verify/site", params={"key": "KR:1", "h": 3}).json()
        self.assertEqual(s["q50"], [12.0])
        self.assertEqual(s["t"], [int((t + pd.Timedelta(hours=3)).timestamp())])

    def test_static_export_matches_api(self):
        from service.export_static import export
        out = Path(self.tmp.name) / "site"
        export(out)
        self.assertIn("const STATIC = true;", (out / "index.html").read_text(encoding="utf-8"))
        b = np.frombuffer((out / "data" / "field" / "1735610800.bin").read_bytes(), np.uint16).reshape(13, 2)
        dec = [[None if v == 65535 else v / 10 for v in row] for row in b]
        self.assertEqual(dec[1 * 3 + 2], self.c.get("/api/field", params={"origin": 1, "h": 3, "band": "q90"}).json()["q90"])
        self.assertEqual(dec[12], [3.0, None])                            # last row: nearest-station km
        day = json.loads((out / "data" / "stations" / f"{1735600000 // 86400}.json").read_text(encoding="utf-8"))
        self.assertEqual(day, {"t": [1735600000], "pm": [[12.0, None]]})
        self.assertTrue(json.loads((out / "data" / "meta.json").read_text(encoding="utf-8"))["static"])

    def test_endpoints(self):
        m = self.c.get("/api/meta").json()
        self.assertEqual(m["now"], 1735610800)
        f = self.c.get("/api/field", params={"origin": 1, "h": 6}).json()
        self.assertEqual(f["q50"], [20.0, None])                       # NaN -> null, never a fake value
        self.assertEqual(self.c.get("/api/field", params={"origin": 5}).status_code, 404)
        self.assertEqual(self.c.get("/api/field", params={"origin": 0, "h": 5}).status_code, 400)
        f = self.c.get("/api/field", params={"origin": 0, "h": 3, "band": "q90"}).json()
        self.assertEqual((f["band"], f["q90"]), ("q90", [40.0, None]))
        self.assertEqual(self.c.get("/api/field", params={"origin": 0, "band": "q10"}).json()["q10"], [10.0, None])
        self.assertEqual(self.c.get("/api/field", params={"origin": 0, "band": "q75"}).status_code, 400)
        s = self.c.get("/api/stations", params={"time": 1735600000}).json()
        self.assertEqual(s["pm25"], [12.0, None])
        self.assertEqual(self.c.get("/api/stations", params={"time": 1}).status_code, 404)
        p = self.c.get("/api/point", params={"lon": 127.01, "lat": 37.5, "origin": 0}).json()
        self.assertEqual(p["horizons"]["3"], {"q10": 10.0, "q50": 20.0, "q90": 40.0})
        self.assertEqual(p["nearest_station_km"], 3.0)
        self.assertFalse(p["too_far"])


if __name__ == "__main__":
    unittest.main()
