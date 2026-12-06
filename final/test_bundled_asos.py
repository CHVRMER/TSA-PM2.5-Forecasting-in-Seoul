"""Portable dataset defaults and real ASOS-loader checks, without model training."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from final import config as C
from final import s03_met as M


class BundledAsosTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ)
        self.env.start()
        os.environ.pop("TSA_ASOS", None)
        os.environ.pop("TSA_ASOS_META", None)

    def tearDown(self):
        self.env.stop()

    def config_paths(self, cwd, **overrides):
        env = {k: v for k, v in os.environ.items() if not k.startswith("TSA_")}
        env.update({k: str(v) for k, v in overrides.items()})
        code = (
            f"import sys; sys.path.insert(0, {str(C.REPO)!r}); "
            "import json; from final import config as c; "
            "print(json.dumps({k: str(v) for k, v in "
            "{'repo': c.REPO, 'bundle': c.BUNDLED_ASOS, "
            "'data': c.RAW['asos'], 'meta': c.RAW['asos_meta']}.items()}))"
        )
        result = subprocess.run([sys.executable, "-c", code], cwd=cwd, env=env,
                                check=True, capture_output=True, text=True)
        return {k: Path(v) for k, v in json.loads(result.stdout).items()}

    def test_defaults_are_repo_relative_from_arbitrary_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.config_paths(tmp)
            empty_paths = self.config_paths(tmp, TSA_ASOS="", TSA_ASOS_META="")
        expected = C.REPO / "datasets" / "asos_national_2021_2024"
        self.assertEqual(paths["bundle"], expected)
        self.assertEqual(paths["data"], expected)
        self.assertEqual(paths["meta"], expected / "metadata_snapshot" / "stations.csv")
        self.assertEqual(empty_paths, paths)

    def test_external_paths_and_explicit_metadata_override_are_respected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "external"
            localmeta = root / "metadata_snapshot" / "stations.csv"
            localmeta.parent.mkdir(parents=True)
            localmeta.write_text("station_id,latitude,longitude\n108,37,127\n", encoding="utf-8")
            paths = self.config_paths(tmp, TSA_ASOS=root)
            self.assertEqual(paths["data"], root)
            self.assertEqual(paths["meta"], localmeta)
            explicit = Path(tmp) / "other_stations.csv"
            paths = self.config_paths(tmp, TSA_ASOS=root, TSA_ASOS_META=explicit)
            self.assertEqual(paths["data"], root)
            self.assertEqual(paths["meta"], explicit)

    def test_external_legacy_metadata_default_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "legacy"
            root.mkdir()
            paths = self.config_paths(tmp, TSA_ASOS=root)
        self.assertEqual(paths["data"], root)
        self.assertEqual(paths["meta"], root / "asos_stations.csv")

    @staticmethod
    def write_fixture(root):
        root = Path(root)
        (root / "stations").mkdir()
        (root / "metadata_snapshot").mkdir()
        pd.DataFrame({"station_id": [108], "latitude": [37.0], "longitude": [129.0]}).to_csv(
            root / "metadata_snapshot" / "stations.csv", index=False)
        times = pd.date_range("2023-01-01", periods=4, freq="h", tz=C.TZ)
        pd.DataFrame({
            "station_id": [108] * 4, "time_kst": times,
            "longitude": [127.0, 127.1, 127.2, 129.0], "latitude": [37.0] * 4,
            "temperature_c": [-9.0, 3.0, 4.0, 50.0],
            "relative_humidity_pct": [70.0] * 4, "station_pressure_hpa": [1000.0] * 4,
            "sea_level_pressure_hpa": [1010.0] * 4, "wind_u_mps": [1.0] * 4,
            "wind_v_mps": [2.0] * 4, "rain_3h_mm": [0.0, np.nan, 2.0, 900.0],
            "rain_6h_mm": [0.0, np.nan, 3.0, 901.0],
            "rain_3h_mm_strict": [np.nan, np.nan, 2.0, 900.0],
            "rain_3h_complete": [True, False, True, True],
            "rain_3h_assumed_zero_interval_count": [1, 0, 0, 0],
            "rain_3h_coverage_hours": [3, 0, 3, 3],
            "source_row_present": [True] * 4, "station_operating": [True] * 4,
            "station_metadata_unknown": [False] * 4,
            "ta_valid": [True, False, True, True],
        }).to_parquet(root / "stations" / "ASOS_108.parquet", index=False)
        return root

    def test_real_loader_preserves_history_qc_and_requested_time_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.write_fixture(tmp)
            meta, obs = M.load_asos(root, start="2023-01-01", end="2023-01-01 02:00")
        self.assertEqual(meta.stn.tolist(), ["108"])
        self.assertEqual(len(obs), 3)
        self.assertEqual(str(obs.time_kst.dt.tz), C.TZ)
        self.assertEqual(obs.lon.tolist(), [127.0, 127.1, 127.2])
        self.assertEqual(meta.lon.tolist(), [129.0])
        self.assertEqual(obs.t2m.iloc[0], -9.0)
        self.assertTrue(pd.isna(obs.t2m.iloc[1]))
        self.assertTrue(pd.isna(obs.prcp.iloc[1]))
        self.assertEqual(obs.prcp.iloc[2], 2.0)
        self.assertTrue(pd.isna(obs.prcp_strict.iloc[0]))
        self.assertEqual(obs.rain3h_assumedzero_count.iloc[0], 1.0)

    def test_loader_metadata_argument_and_environment_take_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.write_fixture(tmp)
            explicit = root / "explicit.csv"
            envmeta = root / "environment.csv"
            for path, lon in ((explicit, 126.0), (envmeta, 128.0)):
                pd.DataFrame({"station_id": [108], "latitude": [37.0], "longitude": [lon]}).to_csv(path, index=False)
            os.environ["TSA_ASOS_META"] = str(envmeta)
            meta, _ = M.load_asos(root, start="2023-01-01", end="2023-01-01")
            self.assertEqual(meta.lon.tolist(), [128.0])
            meta, _ = M.load_asos(root, metadata_path=explicit, start="2023-01-01", end="2023-01-01")
            self.assertEqual(meta.lon.tolist(), [126.0])

    def test_external_legacy_csv_is_still_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({"stn": [108], "lon": [127.0], "lat": [37.0]}).to_csv(root / "asos_stations.csv", index=False)
            pd.DataFrame({"stn": [108], "time_kst": ["2023-07-01 00:00"],
                          "ta": [20.0], "ws": [2.0], "wd": [270.0], "rn": [0.0]}).to_csv(
                root / "weather.csv", index=False)
            _, obs = M.load_asos(root)
        self.assertEqual(len(obs), 1)
        self.assertEqual(obs.t2m.iloc[0], 20.0)
        self.assertEqual(obs.lon.iloc[0], 127.0)
        self.assertEqual(obs.u10.iloc[0], 2.0)

    def test_missing_data_directory_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "ASOS data directory not found.*TSA_ASOS"):
                M.load_asos(Path(tmp) / "absent")

    def test_missing_metadata_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "ASOS metadata not found.*TSA_ASOS_META"):
                M.load_asos(tmp)

    def test_no_observations_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({"stn": [108], "lon": [127.0], "lat": [37.0]}).to_csv(root / "asos_stations.csv", index=False)
            with self.assertRaisesRegex(FileNotFoundError, "No supported ASOS observations"):
                M.load_asos(root)

    def test_manifest_reports_an_individual_missing_station_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self.write_fixture(tmp)
            (root / "dataset_manifest.json").write_text(json.dumps({"files": [
                {"path": "stations/ASOS_108.parquet"}, {"path": "stations/ASOS_109.parquet"}]}), encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "ASOS station files missing.*ASOS_109.parquet"):
                M.load_asos(root)
            for unsafe in ("stations/../../outside.parquet", "../outside.csv"):
                (root / "dataset_manifest.json").write_text(json.dumps({"files": [{"path": unsafe}]}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Invalid or repeated ASOS manifest path"):
                    M.load_asos(root)
            (root / "dataset_manifest.json").write_text(json.dumps({"files": [
                {"path": "stations/ASOS_108.parquet"}, {"path": "stations/../stations/ASOS_108.parquet"}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid or repeated ASOS manifest path"):
                M.load_asos(root)

    def test_lfs_placeholder_is_reported_before_parquet_or_csv_parsing(self):
        pointer = "version https://git-lfs.github.com/spec/v1\noid sha256:" + "0" * 64 + "\nsize 1000\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = self.write_fixture(tmp)
            parquet = root / "stations" / "ASOS_108.parquet"
            parquet.write_text(pointer, encoding="ascii")
            with self.assertRaisesRegex(ValueError, "Git LFS pointer, not data"):
                M.load_asos(root)
            metadata = root / "metadata_snapshot" / "stations.csv"
            metadata.write_text(pointer, encoding="ascii")
            with self.assertRaisesRegex(ValueError, "Git LFS pointer, not data"):
                M.load_asos(root)

    def test_bundled_ninety_six_site_slice_loads_with_real_schema(self):
        files = sorted((C.BUNDLED_ASOS / "stations").glob("ASOS_*.parquet"))
        self.assertEqual(len(files), 96, "Restore all 96 bundled ASOS station Parquet files")
        meta, obs = M.load_asos(C.BUNDLED_ASOS, start="2023-01-01", end="2023-01-03")
        self.assertEqual(len(meta), 96)
        self.assertEqual(obs.stn.nunique(), 96)
        self.assertEqual(len(obs), 96 * 49)
        self.assertFalse(obs.duplicated(["stn", "time_kst"]).any())
        self.assertEqual(obs.time_kst.min(), pd.Timestamp("2023-01-01", tz=C.TZ))
        self.assertEqual(obs.time_kst.max(), pd.Timestamp("2023-01-03", tz=C.TZ))
        self.assertTrue({"u10", "v10", "t2m", "prcp", "prcp6h", "lon", "lat"}.issubset(obs))
        self.assertTrue(obs.lon.notna().any())
        self.assertTrue(obs.t2m.notna().any())


if __name__ == "__main__":
    unittest.main()
