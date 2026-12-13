"""Freeze the domestic input/target cohort using 2021-2023 information only.

Legacy registry fields are NOT selection inputs. Metadata are filtered to 2021-23
before choosing IDs, names, network labels, coordinates, or strata. PM scanning
pushes a pre-2024 time predicate into Arrow. Original files stay untouched.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from final import config as C
from final.runtime import atomic_json, atomic_parquet, file_hash

START = pd.Timestamp("2021-01-01", tz=C.TZ)
TRAIN_END = pd.Timestamp("2023-01-01", tz=C.TZ)
END = pd.Timestamp("2024-01-01", tz=C.TZ)
META_FIELDS = ["station_id", "snapshot_year", "station_name", "network", "province", "city", "longitude", "latitude", "snapshot"]


def data_paths():
    root = C.DATA / "Dataset" / "Korea_National_2021_2024"
    return root / "korea_national_pm25_hourly_2021_2024_kst.parquet", root / "station_metadata_yearly.csv"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def recipe():
    return {"version": C.COHORT_VERSION, "availability_years": [2021, 2022, 2023],
            "training_quality_years": [2021, 2022], "min_train_coverage": C.MIN_TRAIN_COVERAGE,
            "min_development_coverage": C.MIN_COVERAGE, "coordinate_tolerance_m": C.COORD_CHANGE_TOL_M,
            "representative_coordinate": "last finite official snapshot <=2022; <=2023 descriptive fallback only",
            "coordinate_scope": "2021-2023 snapshots only; max pairwise distance > tolerance",
            "target_count": C.N_TARGETS, "seed": C.SEED, "density_radius_km": 20,
            "strata": ["region_group", "density_tier"], "geographic_island_exclusion": False,
            "target_folds_auxiliary": C.N_TARGET_FOLDS, "isolation_threshold_km": C.ISLAND_K8_KM}


def network_family(value):
    label = re.sub(r"\s+", "", str(value))
    for token, family in (("도시대기", "urban"), ("교외대기", "suburban"), ("국가배경", "background")):
        if token in label:
            return family
    return "other"


def region_of(province):
    p = str(province)
    if p in ("서울", "경기", "인천"):
        return "Capital"
    if p.startswith("강원"):
        return "Gangwon"
    if p in ("대전", "세종", "충북", "충남", "충청북도", "충청남도"):
        return "Chungcheong"
    if p in ("광주", "전북", "전남", "전라북도", "전라남도", "전북특별자치도"):
        return "Honam"
    if p in ("대구", "부산", "울산", "경북", "경남", "경상북도", "경상남도"):
        return "Yeongnam"
    if p.startswith("제주"):
        return "Jeju"
    return "Unresolved"


def metadata_pre2024(path):
    all_meta = pd.read_csv(path, dtype={"station_id": str}, encoding="utf-8-sig")
    years = pd.to_numeric(all_meta.snapshot_year, errors="coerce")
    # Filter BEFORE parsing coordinates or forming any station list.
    m = all_meta.loc[years.isin((2021, 2022, 2023)), META_FIELDS].copy()
    m["snapshot_year"] = pd.to_numeric(m.snapshot_year).astype(int)
    for col in ("longitude", "latitude"):
        m[col] = pd.to_numeric(m[col], errors="coerce")
    if m.duplicated(["station_id", "snapshot_year"]).any():
        raise ValueError("duplicate pre-2024 station/year metadata")
    return m.sort_values(["station_id", "snapshot_year"]).reset_index(drop=True)


def quality_pre2024(path):
    """Unique-hour validity bitmaps; no test values or test availability enter any count/hash."""
    train_hours = int((TRAIN_END - START) / pd.Timedelta(hours=1))
    development_hours = int((END - START) / pd.Timedelta(hours=1))
    seen, valid = {}, {}
    rows = 0
    dataset = ds.dataset(path, format="parquet")
    predicate = (ds.field("time_kst") >= START.to_pydatetime()) & (ds.field("time_kst") < END.to_pydatetime())
    for batch in dataset.to_batches(columns=["station_id", "time_kst", "pm25", "pm25_flag"],
                                    filter=predicate, batch_size=262144):
        frame = batch.to_pandas()
        if frame.empty:
            continue
        dates = pd.DatetimeIndex(frame.time_kst)
        if dates.tz is None or ((dates < START) | (dates >= END)).any():
            raise ValueError("cohort scanner returned observations outside 2021-2023 KST")
        hi = ((dates - START) // pd.Timedelta(hours=1)).to_numpy(np.int64)
        if (START + pd.to_timedelta(hi, unit="h") != dates).any():
            raise ValueError("PM observations are not aligned to exact hours")
        frame["hour_index"] = hi
        frame["station_id"] = frame.station_id.astype(str)
        value = pd.to_numeric(frame.pm25, errors="coerce").to_numpy(float)
        frame["valid"] = frame.pm25_flag.eq(0).to_numpy() & np.isfinite(value) & (value >= 0)
        for sid, positions in frame.groupby("station_id", sort=False).indices.items():
            idx = frame.hour_index.to_numpy()[positions]
            seen.setdefault(sid, np.zeros(development_hours, bool))
            valid.setdefault(sid, np.zeros(development_hours, bool))
            if len(np.unique(idx)) != len(idx) or seen[sid][idx].any():
                raise ValueError(f"duplicate station/hour in cohort source: {sid}")
            seen[sid][idx] = True
            valid[sid][idx] = frame.valid.to_numpy()[positions]
        rows += len(frame)
    records, signature = [], hashlib.sha256()
    for sid in sorted(seen):
        signature.update(sid.encode())
        signature.update(np.packbits(seen[sid]).tobytes())
        signature.update(np.packbits(valid[sid]).tobytes())
        observed = np.flatnonzero(seen[sid])
        nt = int(valid[sid][:train_hours].sum())
        nv = int(valid[sid][train_hours:].sum())
        records.append({"station_id": sid, "train_valid_hours_2021_2022": nt,
                        "validation_valid_hours_2023": nv, "development_valid_hours_2021_2023": nt + nv,
                        "train_observed_hours": int(seen[sid][:train_hours].sum()),
                        "development_observed_hours": int(seen[sid].sum()),
                        "train_calendar_hours": train_hours, "development_calendar_hours": development_hours,
                        "coverage_2021_2022": nt / train_hours, "coverage_2021_2023": (nt + nv) / development_hours,
                        "first_source_time_pre2024": str(START + pd.Timedelta(hours=int(observed[0]))),
                        "last_source_time_pre2024": str(START + pd.Timedelta(hours=int(observed[-1])))})
    columns = ["station_id", "train_valid_hours_2021_2022", "validation_valid_hours_2023",
               "development_valid_hours_2021_2023", "train_observed_hours", "development_observed_hours",
               "train_calendar_hours", "development_calendar_hours", "coverage_2021_2022", "coverage_2021_2023",
               "first_source_time_pre2024", "last_source_time_pre2024"]
    return pd.DataFrame(records, columns=columns), {"rows_scanned": rows, "validity_signature": signature.hexdigest(),
                                    "train_calendar_hours": train_hours, "development_calendar_hours": development_hours}


def cohort_from_pre2024(meta, quality):
    """Pure builder used by production and mutation regressions; caller has already limited source dates."""
    from final.s01_data import spatial_context, assign_targets
    if not set(meta.snapshot_year) <= {2021, 2022, 2023}:
        raise ValueError("cohort metadata must be prefiltered to 2021-2023")
    q = quality.set_index("station_id")
    records = []
    for sid in sorted(set(meta.station_id) | set(q.index)):
        snapshots = meta[meta.station_id.eq(sid)].sort_values("snapshot_year")
        finite = snapshots[np.isfinite(snapshots.longitude) & np.isfinite(snapshots.latitude)]
        finite = finite[finite.longitude.between(-180, 180) & finite.latitude.between(-90, 90)]
        early = finite[finite.snapshot_year.le(2022)]
        chosen = early.iloc[-1] if len(early) else finite.iloc[0] if len(finite) else None
        xy = finite[["longitude", "latitude"]].to_numpy(float)
        shift = float(1000 * np.max(C.haversine(xy[:, 0, None], xy[:, 1, None], xy[None, :, 0], xy[None, :, 1]))) if len(xy) else np.nan
        families = snapshots.network.map(network_family)
        approved = bool(len(families) and families.ne("other").all())
        row = q.loc[sid].to_dict() if sid in q.index else {
            "train_valid_hours_2021_2022": 0, "validation_valid_hours_2023": 0,
            "development_valid_hours_2021_2023": 0, "train_observed_hours": 0, "development_observed_hours": 0,
            "train_calendar_hours": 17520, "development_calendar_hours": 26280,
            "coverage_2021_2022": 0.0, "coverage_2021_2023": 0.0,
            "first_source_time_pre2024": None, "last_source_time_pre2024": None}
        quality_eligible = bool(len(early) and row["coverage_2021_2022"] >= C.MIN_TRAIN_COVERAGE)
        changed = bool(np.isfinite(shift) and shift > C.COORD_CHANGE_TOL_M)
        reasons = []
        if snapshots.empty:
            reasons.append("no_pre2024_metadata")
        if chosen is None:
            reasons.append("no_finite_pre2024_coordinate")
        if not len(early):
            reasons.append("no_2021_2022_coordinate_metadata")
        if row["coverage_2021_2022"] < C.MIN_TRAIN_COVERAGE:
            reasons.append("train_coverage_below_80pct")
        if row["coverage_2021_2023"] < C.MIN_COVERAGE:
            reasons.append("development_coverage_below_75pct")
        if not approved:
            reasons.append("unapproved_or_unknown_network")
        if changed:
            reasons.append("coordinate_record_difference_pre2024")
        name = chosen.station_name if chosen is not None else "unknown"
        province = chosen.province if chosen is not None else "unknown"
        records.append({"station_id": sid, "station_key": "KR:" + sid, "country": "KR", "station_name": name,
            "lon": float(chosen.longitude) if chosen is not None else np.nan,
            "lat": float(chosen.latitude) if chosen is not None else np.nan,
            "sido": province, "city": chosen.city if chosen is not None else "unknown",
            "region_group": region_of(province), "network": chosen.network if chosen is not None else "unknown",
            "network_family": network_family(chosen.network) if chosen is not None else "other",
            "network_eligible": approved, "quality_eligible": quality_eligible, "coord_changed": changed,
            "coord_max_difference_m_2021_2023": shift, "coordinate_tolerance_m": C.COORD_CHANGE_TOL_M,
            "coordinate_snapshot": chosen.snapshot if chosen is not None else "unknown",
            "metadata_snapshot_years_pre2024": ";".join(map(str, snapshots.snapshot_year.tolist())),
            "training_metadata_present": bool(len(early)), "exact_relocation_date_known": False,
            "coastal": pd.NA, "is_input": not reasons, "exclusion_reasons": ";".join(reasons), **row})
    m = pd.DataFrame(records)
    if m.empty:
        raise ValueError("No pre-2024 station metadata or observations; a cohort cannot be frozen")
    m["coastal"] = pd.array(m.coastal, dtype="boolean")
    m = assign_targets(spatial_context(m))
    return m


def cohort_selection_id(master):
    # Source intensity and 2024 reporting are deliberately not part of this identity.
    cols = ["station_key", "lon", "lat", "region_group", "network_family", "density_tier", "is_input", "is_target", "target_fold"]
    value = master.sort_values("station_key")[cols].to_json(orient="records", double_precision=15)
    return hashlib.sha256(value.encode()).hexdigest()


def validate_assembled_master(master, output=None):
    """Fast pre-training guard, without rescanning PM or consulting 2024 reporting fields."""
    output = Path(output or C.COHORT)
    saved = json.loads((output / "cohort_manifest.json").read_text(encoding="utf-8"))
    if saved["recipe"] != recipe():
        raise ValueError("Frozen cohort recipe differs from current configuration; review and regenerate s01_data")
    frozen_path = output / "stations_master_pre2024.parquet"
    if file_hash(frozen_path) != saved["files"][frozen_path.name]:
        raise ValueError("Frozen cohort master checksum mismatch")
    expected = pd.read_parquet(frozen_path).set_index("station_key")
    actual = master[master.country.eq("KR")].set_index("station_key")
    if actual.index.has_duplicates:
        raise ValueError("Duplicate station keys in assembled cohort")
    for flag in ("is_input", "is_target"):
        if set(actual.index[actual[flag]]) != set(expected.index[expected[flag]]):
            raise ValueError(f"Assembled {flag} membership differs from frozen cohort; regenerate s01_data")
    selected = expected.index[expected.is_input | expected.is_target]
    if not np.array_equal(actual.loc[selected, ["lon", "lat"]].to_numpy(float),
                          expected.loc[selected, ["lon", "lat"]].to_numpy(float)):
        raise ValueError("Assembled coordinates differ from frozen pre-2024 coordinates")
    for column in ("region_group", "density_tier", "stratum", "target_fold", "quality_eligible", "coord_changed"):
        if column not in actual:
            raise ValueError(f"Assembled cohort lacks frozen field {column}")
        current = actual.loc[selected, column].astype("string").fillna("<missing>")
        fixed = expected.loc[selected, column].astype("string").fillna("<missing>")
        if not current.equals(fixed):
            raise ValueError(f"Assembled {column} differs from frozen pre-2024 cohort")
    ids = set(master.cohort_id.dropna().astype(str))
    if ids != {saved["cohort_id"]}:
        raise ValueError("Assembled cohort ID mismatch; regenerate s01_data")
    return saved["cohort_id"]


def load_or_build(output=None, rebuild=False, pm_path=None, metadata_path=None):
    pm_default, meta_default = data_paths()
    pm_path, metadata_path = Path(pm_path or pm_default), Path(metadata_path or meta_default)
    output = Path(output or C.COHORT)
    metadata = metadata_pre2024(metadata_path)
    quality, stats = quality_pre2024(pm_path)
    canonical_meta = metadata[META_FIELDS].to_json(orient="records", double_precision=15)
    signature = _digest({"recipe": recipe(), "metadata_pre2024": hashlib.sha256(canonical_meta.encode()).hexdigest(),
                         "validity_pre2024": stats["validity_signature"]})
    manifest_path = output / "cohort_manifest.json"
    master_path = output / "stations_master_pre2024.parquet"
    if manifest_path.exists() and not rebuild:
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        if saved.get("selection_source_signature") != signature:
            raise ValueError("Frozen cohort inputs/rules changed before 2024; review them, then explicitly use --rebuild. No silent target redraw.")
        for name, checksum in saved["files"].items():
            member = output / name
            if not member.exists() or file_hash(member) != checksum:
                raise ValueError(f"Frozen cohort file is missing/damaged: {name}; explicitly rebuild from source")
        master = pd.read_parquet(master_path)
        if cohort_selection_id(master) != saved["cohort_id"]:
            raise ValueError("Frozen cohort identity mismatch")
        return master, saved
    master = cohort_from_pre2024(metadata, quality)
    cohort_id = cohort_selection_id(master)
    master["cohort_id"] = cohort_id
    output.mkdir(parents=True, exist_ok=True)
    atomic_parquet(master_path, master)
    frames = {"station_inventory_pre2024.csv": master,
              "input_candidates_kr.csv": master[master.is_input],
              "evaluation_targets_kr.csv": master[master.is_target],
              "exclusions.csv": master[~master.is_input]}
    for name, frame in frames.items():
        from final.runtime import atomic_csv
        atomic_csv(output / name, frame, index=False, encoding="utf-8-sig")
    table = master[master.is_input].groupby("region_group").size()
    target_table = master[master.is_target].groupby("region_group").size()
    manifest = {"cohort_id": cohort_id, "selection_source_signature": signature, "recipe": recipe(),
                "metadata_scope": "2021-2023 December snapshots only", "pm_scan": stats,
                "n_inventory": len(master), "n_train_quality_eligible": int(master.quality_eligible.sum()),
                "n_coordinate_differences_pre2024": int(master.coord_changed.sum()),
                "n_inputs_kr": int(master.is_input.sum()), "n_evaluation_targets_kr": int(master.is_target.sum()),
                "input_regions": {str(k): int(v) for k, v in table.items()},
                "target_regions": {str(k): int(v) for k, v in target_table.items()},
                "pre2024_flags_recomputed": True, "legacy_registry_used_for_selection": False,
                "test_2024_used_for_selection": False, "exact_relocation_dates_available": False,
                "coastal_used_for_target_sampling": False,
                "source_paths": {"pm25": str(pm_path.resolve()), "metadata": str(metadata_path.resolve())},
                "file_hash_scope": "generated pre-2024 artifacts only; full 2021-2024 raw file hash does not drive selection",
                "files": {name: file_hash(output / name) for name in [master_path.name, *frames]}}
    atomic_json(manifest_path, manifest)        # last file is the completion marker
    return master, manifest


if __name__ == "__main__":
    from final.runtime import LowDiskSpace
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument("--output", type=Path)
        parser.add_argument("--rebuild", action="store_true", help="explicitly replace a frozen cohort after reviewing pre-2024 changes")
        args = parser.parse_args()
        _, info = load_or_build(args.output, args.rebuild)
        print(json.dumps({k: info[k] for k in ("cohort_id", "n_inventory", "n_train_quality_eligible", "n_coordinate_differences_pre2024", "n_inputs_kr", "n_evaluation_targets_kr", "input_regions", "target_regions")}, ensure_ascii=False, indent=2))
    except LowDiskSpace as error:
        print(f"STOPPED: {error}")
        raise SystemExit(3)
