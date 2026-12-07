"""Small pairs fixtures: bundled point terrain is usable without raw DEM tiles."""
from contextlib import ExitStack
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from final import config as C, features as F, runtime as R, s04_terrain as T


class TerrainPairTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.work = self.root / "work"
        self.dem = self.root / "dem"
        self.work.mkdir()
        self.master = pd.DataFrame({
            "station_key": ["KR:A", "KR:B", "KR:C", "CN:X"],
            "country": ["KR", "KR", "KR", "CN"],
            "is_input": [True, True, False, True],
            "lon": [127.0, 127.02, 127.04, 127.01],
            "lat": [37.0, 37.0, 37.01, 37.0],
        })
        self.terrain = pd.DataFrame({"station_key": ["KR:A", "KR:B", "KR:C"], "elev": [20.0, 55.0, 11.0]})
        # This file stands for the read-only committed bundle; build_pairs gets
        # its already-loaded point table and may only write its derived output.
        self.bundle = self.root / "terrain_station_kr.parquet"
        self.terrain.to_parquet(self.bundle, index=False)
        self.bundle_hash = hashlib.sha256(self.bundle.read_bytes()).hexdigest()
        self.stack.enter_context(patch.object(C, "WORK", self.work))
        self.stack.enter_context(patch.dict(C.RAW, {"dem": self.dem}))
        self.stack.enter_context(patch.object(F, "master", return_value=self.master))
        self.stack.enter_context(patch.object(F, "optional", return_value=self.terrain))
        self.stack.enter_context(patch.object(R, "ensure_disk_space", return_value=100 * 1024**3))

    def expected_pairs(self):
        rows = []
        for target in self.master[self.master.country.eq("KR")].itertuples():
            for donor in self.master[self.master.country.eq("KR") & self.master.is_input].itertuples():
                if donor.station_key == target.station_key:
                    continue
                distance = float(C.haversine(target.lon, target.lat, donor.lon, donor.lat))
                if distance > C.RADIUS_KM:
                    continue
                bearing = float(C.bearing(target.lon, target.lat, donor.lon, donor.lat))
                direction = int(((bearing + 22.5) % 360) // 45)
                band = int(np.digitize(distance, C.DIST_BANDS[1:-1]))
                rows.append({"target": target.station_key, "neighbor": donor.station_key,
                             "dist_km": distance, "bearing_deg": bearing, "dir8": direction,
                             "dist_band": band, "cell": direction * (len(C.DIST_BANDS) - 1) + band})
        return pd.DataFrame(rows)

    def assert_geometry_and_source(self, result):
        expected = self.expected_pairs()
        columns = expected.columns.tolist()
        pd.testing.assert_frame_equal(result[columns].reset_index(drop=True), expected,
                                      check_dtype=False, check_exact=True)
        self.assertEqual(hashlib.sha256(self.bundle.read_bytes()).hexdigest(), self.bundle_hash)
        saved = pd.read_parquet(self.work / "pairs_kr.parquet")
        pd.testing.assert_frame_equal(saved.reset_index(drop=True),
                                      result.sort_values(["target", "dist_km"]).reset_index(drop=True))
        self.assertFalse(result.target.eq(result.neighbor).any())
        self.assertFalse(result.neighbor.str.startswith("CN:").any())

    def test_bundled_elevations_without_dem_keep_barriers_unknown(self):
        # A missing folder is the default in a clean clone, not an error.
        with patch.object(T, "Raster", side_effect=AssertionError("must not read raw DEM")) as raster:
            result = F.build_pairs()
        raster.assert_not_called()
        self.assertTrue(result.barrier_m.isna().all())
        z = self.terrain.set_index("station_key").elev
        np.testing.assert_array_equal(result.dz_m, result.neighbor.map(z) - result.target.map(z))
        self.assert_geometry_and_source(result)

    def test_empty_dem_folder_also_uses_bundled_end_point_elevations(self):
        self.dem.mkdir()
        (self.dem / "README.txt").write_text("not a raster", encoding="utf-8")
        with patch.object(T, "Raster") as raster:
            result = F.build_pairs()
        raster.assert_not_called()
        self.assertTrue(result.barrier_m.isna().all())
        self.assert_geometry_and_source(result)

    def test_raw_dem_keeps_existing_barrier_calculation(self):
        self.dem.mkdir()
        (self.dem / "tile.tif").write_bytes(b"fixture; sampling is mocked")
        raster_instance = object()
        with patch.object(T, "Raster", return_value=raster_instance) as raster, \
             patch.object(T, "barrier", return_value=17.25) as barrier:
            result = F.build_pairs()
        raster.assert_called_once_with(self.dem)
        self.assertEqual(barrier.call_count, len(result))
        self.assertTrue(result.barrier_m.eq(17.25).all())
        xy = self.master.set_index("station_key")[["lon", "lat"]]
        for call, row in zip(barrier.call_args_list, result.itertuples()):
            self.assertIs(call.args[0], raster_instance)
            self.assertEqual(call.args[1:], (*xy.loc[row.target], *xy.loc[row.neighbor]))
        self.assert_geometry_and_source(result)

    def test_no_terrain_preserves_plain_distance_pairs(self):
        with patch.object(F, "optional", return_value=None), patch.object(T, "Raster") as raster:
            result = F.build_pairs()
        raster.assert_not_called()
        self.assertNotIn("dz_m", result)
        self.assertNotIn("barrier_m", result)
        self.assert_geometry_and_source(result)


if __name__ == "__main__":
    unittest.main()
