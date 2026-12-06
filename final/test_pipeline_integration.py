"""Small end-to-end test with real LightGBM; no user datasets or network access.

The synthetic meteorology file stands for already-interpolated ASOS inputs. The
ASOS adapter itself is covered separately by test_met.py. This test verifies
s08 rules -> feature cache -> internal station validation -> refit -> final -> resume.
"""
import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from final import config as C
from final import data as D
from final import evaluate as V
from final import experiments as E
from final import features as F
from final import model_b as B
from final import s08_optimize as S


class ActualPipelineIntegration(unittest.TestCase):
    def test_real_lightgbm_optimization_validation_final_resume(self):
        previous = F._CACHE.copy()
        try:
            with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
                root = Path(tmp)
                work, results = root / "work", root / "results"
                work.mkdir()
                hours = pd.date_range("2020-12-29", "2025-01-03", freq="h", tz=C.TZ)
                origins = pd.DatetimeIndex([])
                slices = [pd.date_range(f"{year}-01-02", periods=24, freq="3h", tz=C.TZ)
                          for year in (2021, 2022, 2023, 2024)]
                origins = slices[0].append(slices[1:])
                cfg = {"WORK": work, "RESULTS": results, "HOURS": hours, "HORIZONS": (0, 3, 6, 12),
                       "CN_REGIONS": (), "N_CELLS": 4, "N_DIR": 4, "DIST_BANDS": (0., 50.),
                       "MIN_COND_ROWS": 100000, "INNER_VALID_SHARE": .3,
                       "origins": lambda: origins}
                for name, value in cfg.items():
                    stack.enter_context(patch.object(C, name, value))
                stack.enter_context(patch.object(S, "GROUP_NAMES", ["cell00", "cell01", "cell02", "cell03"]))
                stack.enter_context(patch.dict(B.PARAMS, {"num_threads": 1, "min_data_in_leaf": 5,
                                                        "num_leaves": 7, "learning_rate": .1,
                                                        "feature_pre_filter": False}))
                # S.PARAMS and B.PARAMS are intentionally the same imported parameter dictionary.
                keys = [f"KR:{i}" for i in range(8)]
                angle = np.arange(8) * 2 * np.pi / 8
                lon, lat = 127 + .04 * np.cos(angle), 37 + .04 * np.sin(angle)
                master = pd.DataFrame({"station_key": keys, "country": "KR", "is_input": True,
                                       "is_target": [True] + [False] * 7, "target_fold": [0] * 8,
                                       "lon": lon, "lat": lat, "density_tier": "dense",
                                       "region_group": "KR_TEST", "coastal": False,
                                       "network": "urban", "block_id": np.arange(8)})
                master.to_parquet(work / "stations_master.parquet", index=False)
                hh = np.arange(len(hours), dtype=float)
                year = hours.year.to_numpy()
                signal = 15 + 7 * np.sin(hh * 2 * np.pi / 36) + 3 * np.cos(hh * 2 * np.pi / 96)
                pm = (signal[:, None] + .4 * np.arange(8)[None, :] +
                      np.sin(hh[:, None] / 11 + angle[None]) + .2 * (year[:, None] - 2021)).astype(np.float32)
                np.savez_compressed(work / "panel.npz", keys=np.array(keys), pm25=pm,
                                    hours_utc=np.array([int(hours[0].timestamp() // 3600)]))
                rr = []
                for ti, target in enumerate(keys):
                    for ni, neighbor in enumerate(keys):
                        if ti == ni:
                            continue
                        dist = float(C.haversine(lon[ti], lat[ti], lon[ni], lat[ni]))
                        bear = float(C.bearing(lon[ti], lat[ti], lon[ni], lat[ni]))
                        direction = int(((bear + 45) % 360) // 90)
                        rr.append(dict(target=target, neighbor=neighbor, dist_km=dist,
                                       bearing_deg=bear, dir8=direction, dist_band=0, cell=direction))
                pd.DataFrame(rr).sort_values(["target", "dist_km"]).to_parquet(work / "pairs_kr.parquet", index=False)
                met = []
                for target in keys:
                    aa = np.arange(len(origins), dtype=float)
                    u, v = 2 * np.sin(aa / 5), 2 * np.cos(aa / 5)
                    met.append(pd.DataFrame({"station_key": target, "time_kst": origins,
                                             "u10": u, "v10": v, "sel_u": u, "sel_v": v,
                                             "t2m": 6 + np.sin(aa / 3), "rh2m": 50 + np.cos(aa / 3),
                                             "mslp": 1010 + np.sin(aa / 7), "prcp": 0.}))
                pd.concat(met, ignore_index=True).to_parquet(work / "met_at_station.parquet", index=False)
                F._CACHE.clear()
                # Synthetic fixtures deliberately bypass the production frozen-cohort schema guard.
                F._CACHE["master"] = master
                captured = io.StringIO()
                with redirect_stdout(captured):
                    opt, shap = S.run(seed=11, n_boot=0, num_rounds=5)
                    with patch.object(S, "train_dropout", wraps=S.train_dropout) as train_spy:
                        resumed_opt, resumed_shap = S.run(seed=11, n_boot=0, num_rounds=5)
                    self.assertEqual(train_spy.call_count, 0)
                    pd.testing.assert_frame_equal(opt, resumed_opt)
                    pd.testing.assert_frame_equal(shap, resumed_shap)
                    self.assertEqual(set(opt.h), set(C.HORIZONS))
                    self.assertFalse(shap.empty)
                    self.assertEqual(set(opt.rule_level), {"global"})
                    manifest = json.loads((results / "optimization_manifest.json").read_text(encoding="utf-8"))
                    self.assertNotIn("KR:0", manifest["train_keys"] + manifest["validation_keys"])
                    self.assertEqual(manifest["train_years"], [2021, 2022])
                    self.assertEqual(manifest["validation_year"], 2023)
                    for h in C.HORIZONS:
                        callback = S.allowed_fn_from(opt, horizon=h)
                        self.assertTrue(callback.fingerprint)
                        store = F.FeatureStore("optimized", 2, callback, horizon=h)
                        frame = store.get("KR:0")
                        self.assertEqual(len(frame), len(origins))
                        self.assertFalse(set(np.unique(store.selection("KR:0"))) & {0})
                    a_val = E.run("A", "full", phase="val", seeds=(11,), quick=True)
                    a_final = E.run("A", "full", phase="final", seeds=(11,), quick=True)
                    self.assertEqual(set(a_final.h), set(C.HORIZONS))
                    self.assertTrue(np.isfinite(a_final.y_hat).all())
                    self.assertTrue(V.score(a_val).mae_station_equal.notna().all())
                    for setting in ("full", "nearest_k2", "wind_k2", "optimized_k2"):
                        val = E.run("B", setting, phase="val", seeds=(11,), quick=True)
                        if setting == "optimized_k2":
                            fingerprint = E.store_for(E.parse(setting), horizon=0).fingerprint
                            with patch.object(S, "train_dropout", wraps=S.train_dropout) as train_spy:
                                checked_opt, checked_shap = S.run(seed=11, n_boot=0, num_rounds=5)
                            self.assertEqual(train_spy.call_count, 0)
                            pd.testing.assert_frame_equal(opt, checked_opt)
                            pd.testing.assert_frame_equal(shap, checked_shap)
                            self.assertEqual(E.store_for(E.parse(setting), horizon=0).fingerprint, fingerprint)
                        final = E.run("B", setting, phase="final", seeds=(11,), quick=True)
                        again = E.run("B", setting, phase="final", seeds=(11,), quick=True)
                        pd.testing.assert_frame_equal(final, again)
                        self.assertEqual(set(final.h), set(C.HORIZONS))
                        self.assertEqual(set(pd.DatetimeIndex(val.time_kst).year), {2023})
                        self.assertEqual(set(pd.DatetimeIndex(final.time_kst).year), {2024})
                        self.assertTrue(np.isfinite(final.y_hat).all())
                        self.assertTrue(V.score(final).mae_station_equal.notna().all())
                        self.assertTrue(final.station_key.eq("KR:0").all())
                    saved = list((results / "checkpoints").glob("*/validation_*.json"))
                    self.assertEqual(len(saved), 16)
                    for path in saved:
                        selection = json.loads(path.read_text(encoding="utf-8"))
                        self.assertEqual(len(selection["rounds"]), 1)
                        self.assertTrue(selection["selection_scores"])
                        self.assertNotIn("KR:0", selection["internal_validation"]["validation_keys"])
        finally:
            F._CACHE.clear()
            F._CACHE.update(previous)


if __name__ == "__main__":
    unittest.main()
