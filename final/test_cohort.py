"""Pre-2024 cohort selection regressions. All data are small temporary synthetic files."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from final import cohort as K


def metadata(n=3, include_2024=True):
    records = []
    for i in range(n):
        for year in (2021, 2022, 2023, 2024) if include_2024 else (2021, 2022, 2023):
            records.append({"station_id": str(1000 + i), "snapshot_year": year,
                            "station_name": f"site_{i}", "network": "도시대기 측정망",
                            "province": ("서울", "경기", "강원")[i % 3], "city": f"city_{i}",
                            "longitude": 126.0 + i * 0.01, "latitude": 36.0 + i * 0.01,
                            "snapshot": f"{year}-12"})
    return pd.DataFrame(records)


def quality(n=3):
    return pd.DataFrame({"station_id": [str(1000 + i) for i in range(n)],
                         "train_valid_hours_2021_2022": 17520, "validation_valid_hours_2023": 8760,
                         "development_valid_hours_2021_2023": 26280, "train_observed_hours": 17520,
                         "development_observed_hours": 26280, "train_calendar_hours": 17520,
                         "development_calendar_hours": 26280, "coverage_2021_2022": 1.0,
                         "coverage_2021_2023": 1.0, "first_source_time_pre2024": str(K.START),
                         "last_source_time_pre2024": str(K.END - pd.Timedelta(hours=1))})


def observations(n=3, include_2024=True):
    hours = pd.date_range(K.START, K.END, freq="h", inclusive="left")
    if include_2024:
        hours = hours.append(pd.date_range("2024-01-01", periods=24, freq="h", tz="Asia/Seoul"))
    return pd.concat([pd.DataFrame({"station_id": str(1000 + i), "time_kst": hours,
                                   "pm25": float(10 + i), "pm25_flag": np.uint8(0)}) for i in range(n)], ignore_index=True)


class PureCohortTests(unittest.TestCase):
    def setUp(self):
        self.params = patch.multiple(K.C, N_TARGETS=2, MIN_TRAIN_COVERAGE=0.8, MIN_COVERAGE=0.75,
                                     COORD_CHANGE_TOL_M=1.0, SEED=1234)
        self.params.start()
        self.addCleanup(self.params.stop)

    def test_training_and_development_quality_are_distinct_requirements(self):
        m, q = metadata(4, False), quality(4)
        q.loc[0, "coverage_2021_2022"] = 0.79
        q.loc[1, "coverage_2021_2023"] = 0.74
        result = K.cohort_from_pre2024(m, q).set_index("station_id")
        self.assertFalse(result.loc["1000", "quality_eligible"])
        self.assertIn("train_coverage_below", result.loc["1000", "exclusion_reasons"])
        self.assertTrue(result.loc["1001", "quality_eligible"])
        self.assertFalse(result.loc["1001", "is_input"])
        self.assertIn("development_coverage_below", result.loc["1001", "exclusion_reasons"])
        self.assertEqual(int(result.is_input.sum()), 2)
        self.assertEqual(int(result.is_target.sum()), 2)

    def test_coordinate_noise_tolerance_and_record_difference(self):
        m = metadata(3, False)
        m.loc[m.station_id.eq("1000") & m.snapshot_year.eq(2023), "latitude"] += 2.0 / 111320
        m.loc[m.station_id.eq("1001") & m.snapshot_year.eq(2023), "latitude"] += 1e-13
        result = K.cohort_from_pre2024(m, quality(3)).set_index("station_id")
        self.assertTrue(result.loc["1000", "coord_changed"])
        self.assertFalse(result.loc["1000", "is_input"])
        self.assertFalse(result.loc["1001", "coord_changed"])
        self.assertTrue(result.loc["1001", "is_input"])
        self.assertFalse(result.exact_relocation_date_known.any())

    def test_background_label_extension_is_not_network_disqualification(self):
        m = metadata(2, False)
        m.loc[m.station_id.eq("1000"), "network"] = "국가배경농도측정망"
        m.loc[m.station_id.eq("1000") & m.snapshot_year.ge(2022), "network"] = "국가배경농도(도서) 측정망"
        result = K.cohort_from_pre2024(m, quality(2)).set_index("station_id")
        self.assertTrue(result.loc["1000", "network_eligible"])
        self.assertTrue(result.loc["1000", "is_input"])
        self.assertEqual(result.loc["1000", "network_family"], "background")

    def test_roadside_or_unknown_network_is_not_selected(self):
        m = metadata(3, False)
        m.loc[m.station_id.eq("1000"), "network"] = "도로변대기"
        m.loc[m.station_id.eq("1001"), "network"] = "unknown"
        result = K.cohort_from_pre2024(m, quality(3)).set_index("station_id")
        self.assertFalse(result.loc["1000", "is_input"])
        self.assertFalse(result.loc["1001", "is_input"])
        self.assertTrue(result.loc["1002", "is_input"])

    def test_no_reference_coordinate_fallback_from_2024(self):
        all_meta = metadata(1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.csv"
            all_meta[all_meta.snapshot_year.eq(2024)].to_csv(path, index=False)
            pre = K.metadata_pre2024(path)
        result = K.cohort_from_pre2024(pre, quality(1))
        self.assertEqual(len(result), 1)
        self.assertTrue(result.lon.isna().all())
        self.assertFalse(result.is_input.any())
        self.assertIn("no_pre2024_metadata", result.exclusion_reasons.iloc[0])

    def test_metadata_requires_prefiltering(self):
        with self.assertRaisesRegex(ValueError, "prefiltered"):
            K.cohort_from_pre2024(metadata(2), quality(2))

    def test_target_sample_is_120_capped_and_order_independent(self):
        m, q = metadata(135, False), quality(135)
        with patch.object(K.C, "N_TARGETS", 120):
            a = K.cohort_from_pre2024(m, q)
            b = K.cohort_from_pre2024(m.sample(frac=1, random_state=1), q.sample(frac=1, random_state=2))
        self.assertEqual(int(a.is_input.sum()), 135)
        self.assertEqual(int(a.is_target.sum()), 120)
        self.assertEqual(K.cohort_selection_id(a), K.cohort_selection_id(b))
        pd.testing.assert_series_equal(a.is_target, b.is_target)


class FileCohortTests(unittest.TestCase):
    def setUp(self):
        self.params = patch.multiple(K.C, N_TARGETS=2, MIN_TRAIN_COVERAGE=0.8, MIN_COVERAGE=0.75,
                                     COORD_CHANGE_TOL_M=1.0, SEED=1234)
        self.params.start()
        self.addCleanup(self.params.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pm_path = self.root / "pm.parquet"
        self.meta_path = self.root / "metadata.csv"
        self.pm = observations(3)
        self.meta = metadata(3)
        self.pm.to_parquet(self.pm_path, index=False)
        self.meta.to_csv(self.meta_path, index=False)

    def build(self, output="frozen"):
        return K.load_or_build(self.root / output, pm_path=self.pm_path, metadata_path=self.meta_path)

    def test_2024_values_metadata_new_sites_and_legacy_flags_do_not_change_cohort(self):
        a, info_a = self.build()
        future = self.pm.time_kst.dt.year.eq(2024)
        self.pm.loc[future, "pm25"] = -999999.0
        self.pm.loc[future, "pm25_flag"] = 5
        extra = self.pm[future & self.pm.station_id.eq("1000")].copy()
        extra["station_id"] = "future_only"
        self.pm = pd.concat([self.pm, extra], ignore_index=True)
        self.pm.to_parquet(self.pm_path, index=False)
        fm = self.meta.snapshot_year.eq(2024)
        self.meta.loc[fm, "longitude"] = 0.0
        self.meta.loc[fm, "latitude"] = 0.0
        self.meta.loc[fm, "network"] = "도로변대기"
        self.meta.loc[fm, "province"] = "unknown"
        self.meta.loc[fm, "station_name"] = "future_name"
        extra_meta = self.meta[fm & self.meta.station_id.eq("1000")].copy()
        extra_meta["station_id"] = "future_only"
        self.meta = pd.concat([self.meta, extra_meta], ignore_index=True)
        # Old convenience flags can appear in a CSV, but neither is a selection input.
        self.meta["train_quality_eligible"] = False
        self.meta["coordinate_changes_between_annual_snapshots"] = True
        self.meta.to_csv(self.meta_path, index=False)
        b, info_b = self.build()
        c, info_c = self.build("fresh_after_future_mutation")
        pd.testing.assert_frame_equal(a, b)
        pd.testing.assert_frame_equal(a, c)
        self.assertEqual(info_a["cohort_id"], info_b["cohort_id"])
        self.assertEqual(info_a["selection_source_signature"], info_c["selection_source_signature"])
        self.assertNotIn("future_only", set(c.station_id))

    def test_2024_data_can_be_removed_entirely(self):
        a, info_a = self.build()
        self.pm[self.pm.time_kst.lt(K.END)].to_parquet(self.pm_path, index=False)
        self.meta[self.meta.snapshot_year.le(2023)].to_csv(self.meta_path, index=False)
        b, info_b = self.build("without_test_data")
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(info_a["selection_source_signature"], info_b["selection_source_signature"])

    def test_quality_counts_exact_hours_and_excludes_bad_qc_and_future(self):
        frame = self.pm.copy()
        bad = frame.station_id.eq("1000") & frame.time_kst.eq(K.START)
        frame.loc[bad, "pm25_flag"] = 5
        frame.to_parquet(self.pm_path, index=False)
        table, info = K.quality_pre2024(self.pm_path)
        table = table.set_index("station_id")
        self.assertEqual(table.loc["1000", "train_valid_hours_2021_2022"], 17519)
        self.assertEqual(table.loc["1001", "train_valid_hours_2021_2022"], 17520)
        self.assertEqual(table.loc["1000", "development_valid_hours_2021_2023"], 26279)
        self.assertEqual(info["rows_scanned"], 3 * 26280)
        self.assertEqual(info["train_calendar_hours"], 17520)

    def test_pre2024_duplicate_station_hour_is_rejected(self):
        pd.concat([self.pm, self.pm.iloc[[0]]], ignore_index=True).to_parquet(self.pm_path, index=False)
        with self.assertRaisesRegex(ValueError, "duplicate station/hour"):
            K.quality_pre2024(self.pm_path)

    def test_pre2024_metadata_duplicate_is_rejected_but_future_duplicate_ignored(self):
        pd.concat([self.meta, self.meta[self.meta.snapshot_year.eq(2024)].iloc[[0]]], ignore_index=True).to_csv(self.meta_path, index=False)
        self.assertEqual(len(K.metadata_pre2024(self.meta_path)), 9)
        pd.concat([self.meta, self.meta.iloc[[0]]], ignore_index=True).to_csv(self.meta_path, index=False)
        with self.assertRaisesRegex(ValueError, "duplicate pre-2024"):
            K.metadata_pre2024(self.meta_path)

    def test_changed_pre2024_quality_requires_explicit_rebuild(self):
        self.build()
        self.pm.loc[self.pm.station_id.eq("1000") & self.pm.time_kst.eq(pd.Timestamp("2023-01-01", tz=K.C.TZ)), "pm25_flag"] = 1
        self.pm.to_parquet(self.pm_path, index=False)
        with self.assertRaisesRegex(ValueError, "No silent target redraw"):
            self.build()
        _, new = K.load_or_build(self.root / "frozen", rebuild=True, pm_path=self.pm_path, metadata_path=self.meta_path)
        self.assertEqual(new["n_evaluation_targets_kr"], 2)

    def test_changed_selection_recipe_requires_explicit_rebuild(self):
        self.build()
        with patch.object(K.C, "N_TARGETS", 1):
            with self.assertRaisesRegex(ValueError, "No silent target redraw"):
                self.build()

    def test_damaged_master_is_not_silently_reused(self):
        self.build()
        path = self.root / "frozen" / "stations_master_pre2024.parquet"
        path.write_bytes(b"not a valid checkpoint")
        with self.assertRaisesRegex(ValueError, "missing/damaged"):
            self.build()

    def test_damaged_exported_target_csv_is_not_silently_reused(self):
        self.build()
        target_csv = self.root / "frozen" / "evaluation_targets_kr.csv"
        target_csv.write_text("station_key\nKR:not_the_frozen_target\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing/damaged|checksum|hash|artifact"):
            self.build()

    def test_fast_master_guard_ignores_2024_reporting_and_is_called_by_loader(self):
        from final import features as F
        m, info = self.build()
        m["coverage_2024"] = [np.nan, 0.0, 1.0]
        m["coverage_all"] = 987654.0
        self.assertEqual(K.validate_assembled_master(m, self.root / "frozen"), info["cohort_id"])
        work = self.root / "guard_work"
        work.mkdir()
        path = work / "stations_master.parquet"
        m.to_parquet(path, index=False)
        original_cache = F._CACHE.copy()
        try:
            F._CACHE.clear()
            with patch.object(F.C, "WORK", work), patch.object(F.C, "COHORT", self.root / "frozen"):
                loaded = F.master()
                self.assertEqual(set(loaded.cohort_id), {info["cohort_id"]})
                # An altered assembled file must not be accepted when loaded for a new run.
                altered = m.copy()
                altered.loc[altered.index[0], "is_target"] = not bool(altered.is_target.iloc[0])
                altered.to_parquet(path, index=False)
                F._CACHE.clear()
                with self.assertRaisesRegex(ValueError, "membership differs"):
                    F.master()
        finally:
            F._CACHE.clear()
            F._CACHE.update(original_cache)

    def test_fast_master_guard_rejects_membership_coordinates_id_and_recipe_changes(self):
        m, _ = self.build()
        output = self.root / "frozen"
        for flag in ("is_input", "is_target"):
            with self.subTest(flag=flag):
                altered = m.copy()
                altered.loc[altered.index[0], flag] = not bool(altered[flag].iloc[0])
                with self.assertRaisesRegex(ValueError, "membership differs"):
                    K.validate_assembled_master(altered, output)
        changed_coordinates = m.copy()
        selected = changed_coordinates.index[changed_coordinates.is_input][0]
        changed_coordinates.loc[selected, "lon"] += 0.001
        with self.assertRaisesRegex(ValueError, "coordinates differ"):
            K.validate_assembled_master(changed_coordinates, output)
        for column in ("region_group", "density_tier", "stratum", "target_fold", "quality_eligible", "coord_changed"):
            with self.subTest(frozen_field=column):
                altered = m.copy()
                if column in ("quality_eligible", "coord_changed"):
                    altered.loc[selected, column] = not bool(altered.loc[selected, column])
                elif column == "target_fold":
                    value = altered.loc[selected, column]
                    altered.loc[selected, column] = 0 if pd.isna(value) else int(value) + 1
                else:
                    altered.loc[selected, column] = str(altered.loc[selected, column]) + "_changed"
                with self.assertRaisesRegex(ValueError, f"Assembled {column} differs"):
                    K.validate_assembled_master(altered, output)
        changed_id = m.assign(cohort_id="different-cohort")
        with self.assertRaisesRegex(ValueError, "cohort ID mismatch"):
            K.validate_assembled_master(changed_id, output)
        with patch.object(K.C, "N_TARGETS", 1):
            with self.assertRaisesRegex(ValueError, "recipe differs"):
                K.validate_assembled_master(m, output)

    def test_streamed_panel_handles_unselected_and_qc_invalid_cn_chunks(self):
        from final import s01_data as S
        data = self.root / "data"
        kr_dir = data / "Dataset" / "Korea_National_2021_2024"
        cn_dir = data / "Dataset" / "China"
        kr_dir.mkdir(parents=True)
        cn_dir.mkdir(parents=True)
        national_path = kr_dir / "korea_national_pm25_hourly_2021_2024_kst.parquet"
        self.pm.to_parquet(national_path, index=False, row_group_size=10000)
        hours = pd.DatetimeIndex(["2021-01-01 00:00", "2021-01-01 01:00", "2024-01-01 00:00"], tz=K.C.TZ)
        cn_path = cn_dir / "china_48stations_fixture.parquet"
        pd.DataFrame({"station_id": ["unselected", "chosen", "chosen"],
                      "time_kst": hours, "pm25": [44.0, 33.0, 22.0], "pm25_flag": [0, 1, 0]}).to_parquet(cn_path, index=False)
        kr = pd.DataFrame({"station_key": ["KR:1000", "KR:1001"]})
        empty_cn = pd.DataFrame({"station_key": pd.Series(dtype="str")})
        real_read = pd.read_parquet
        with patch.object(S.C, "DATA", data), patch.object(S.C, "HOURS", hours), patch.object(S, "KR_DIR", kr_dir):
            with patch.object(S.pd, "read_parquet", wraps=real_read) as read_spy:
                keys, pm = S.load_panel(kr, empty_cn)
            self.assertEqual(keys, ["KR:1000", "KR:1001"])
            np.testing.assert_array_equal(pm, [[10.0, 11.0], [10.0, 11.0], [10.0, 11.0]])
            self.assertEqual(pm.dtype, np.dtype("float32"))
            # Only China uses this API; the long national input is streamed with ParquetFile batches.
            self.assertTrue(read_spy.called)
            self.assertFalse(any(Path(call.args[0]) == national_path for call in read_spy.call_args_list))
            keys, pm = S.load_panel(kr, pd.DataFrame({"station_key": ["CN:chosen"]}))
        self.assertEqual(keys[-1], "CN:chosen")
        self.assertTrue(np.isnan(pm[0, -1]))
        self.assertTrue(np.isnan(pm[1, -1]))
        self.assertEqual(pm[2, -1], 22.0)

    def test_adding_coast_descriptors_does_not_redraw_frozen_targets(self):
        from final import s04_terrain as T
        m = K.cohort_from_pre2024(K.metadata_pre2024(self.meta_path), quality(3))
        m["cohort_id"] = "fixed-test-cohort"
        work = self.root / "work"
        work.mkdir()
        master_path = work / "stations_master.parquet"
        m.to_parquet(master_path, index=False)
        before = pd.read_parquet(master_path)
        coast = self.root / "coast.csv"
        pd.DataFrame({"lon": [126.0], "lat": [36.0]}).to_csv(coast, index=False)
        raw = {**T.C.RAW, "dem": self.root / "no_dem", "landcover": self.root / "no_landcover", "coast": coast}
        with patch.object(T.C, "WORK", work), patch.object(T.C, "RAW", raw):
            terrain = T.build()
        after = pd.read_parquet(master_path)
        columns = ["station_key", "is_target", "target_fold", "stratum", "cohort_id"]
        pd.testing.assert_frame_equal(before[columns], after[columns])
        self.assertTrue(after.coastal.notna().any())
        self.assertIn("coast_km", terrain)

    def test_empty_pre2024_observations_keep_valid_schema(self):
        self.pm[self.pm.time_kst.ge(K.END)].to_parquet(self.pm_path, index=False)
        table, info = K.quality_pre2024(self.pm_path)
        self.assertEqual(info["rows_scanned"], 0)
        self.assertIn("station_id", table.columns)
        m = K.cohort_from_pre2024(K.metadata_pre2024(self.meta_path), table)
        self.assertFalse(m.is_input.any())
        self.assertFalse(m.is_target.any())


if __name__ == "__main__":
    unittest.main()
