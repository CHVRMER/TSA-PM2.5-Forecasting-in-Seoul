"""Step 1-2: hourly PM2.5 panel (KR 573 + CN within 600 km) and the station master table.

Outputs (WORK): panel.npz  {keys, hours_utc, pm25 [hours x stations] float32 NaN = missing}
                stations_master.parquet  one row per station (inputs, targets, folds, blocks, strata)
Raw values only: flag != 0 -> NaN, no imputation. Coastal flag is added later by s04_terrain (it re-runs targets).

Usage: python -m final.s01_data
"""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from final import config as C

KR_DIR = C.DATA / "Dataset" / "Korea_National_2021_2024"
CN_FILES = [("China", "china_48stations"), ("China_Border_Proxy", "china_border_cities"), ("China_East", "china_east_cities")]


def china_stations():
    base = C.DATA / "Model" / "Common" / "Regional_Experiments_20261107"
    reg = pd.read_csv(base / "station_registry.csv", dtype={"station_id": str}, encoding="utf-8-sig")
    regions = json.loads((base / "regions.json").read_text(encoding="utf-8"))["regions"]
    region_of = {k: r for r, v in regions.items() for k in v["station_keys"]}
    cn = reg[reg.country.eq("CN")].copy()
    cn["region"] = cn.station_key.map(region_of)
    cn["km_seoul"] = C.haversine(*C.SEOUL_JUNGGU, cn.longitude, cn.latitude)
    cn = cn[cn.km_seoul <= C.CN_MAX_KM]
    assert set(cn.region) <= set(C.CN_REGIONS), cn.region.unique()
    return cn


def load_panel(kr, cn):
    keys = list(kr.station_key) + list(cn.station_key)
    col = {k: i for i, k in enumerate(keys)}
    pm = np.full((len(C.HOURS), len(keys)), np.nan, np.float32)

    def put(t):
        t = t[t.key.isin(col) & t.pm25_flag.eq(0) & np.isfinite(t.pm25)]
        if t.empty:
            return
        ti = C.HOURS.get_indexer(pd.DatetimeIndex(t.time_kst))
        ok = ti >= 0
        pm[ti[ok], t.key.map(col).to_numpy(dtype=np.intp)[ok]] = t.pm25.to_numpy(np.float32)[ok]

    # Stream the long national table instead of materialising ~19M rows in memory.
    source = pq.ParquetFile(KR_DIR / "korea_national_pm25_hourly_2021_2024_kst.parquet")
    for batch in source.iter_batches(columns=["time_kst", "station_id", "pm25", "pm25_flag"], batch_size=262144):
        t = batch.to_pandas()
        put(t.assign(key="KR:" + t.station_id.astype(str)))
    for folder, stem in CN_FILES:
        for f in (C.DATA / "Dataset" / folder).glob(f"{stem}*.parquet"):
            t = pd.read_parquet(f, columns=["time_kst", "station_id", "pm25", "pm25_flag"])
            put(t.assign(key="CN:" + t.station_id.astype(str)))
    missing = [k for k in keys if not np.isfinite(pm[:, col[k]]).any()]
    assert not [k for k in missing if k.startswith("CN:")], f"China stations without data: {missing}"
    if missing:                                          # e.g. KR:437371 has no valid hour; coverage 0 drops it later
        print("stations without any valid PM2.5:", missing)
    return keys, pm


def coverage(pm, hours, years):
    m = np.isin(hours.year, years)
    return np.isfinite(pm[m]).mean(0) if m.any() else np.full(pm.shape[1], np.nan)


def apply_cohort_rules(m, pm, hours):
    """Apply already-audited pre-2024 flags; 2024 availability is report-only.

    Production flags/coordinates are rebuilt by final.cohort from pre-2024 sources,
    never copied from the legacy full-period station_registry flags.
    """
    m = m.copy()
    m["coverage_2021_2023"] = coverage(pm, hours, (2021, 2022, 2023))
    m["coverage_2024"] = coverage(pm, hours, (2024,))
    m["coverage_all"] = coverage(pm, hours, (2021, 2022, 2023, 2024))  # descriptive only
    is_kr = m.country.eq("KR").to_numpy()
    eligible = m.coverage_2021_2023.ge(C.MIN_COVERAGE).to_numpy()
    m["is_input"] = eligible & (~is_kr | (m.quality_eligible & ~m.coord_changed).to_numpy())
    return spatial_context(m)


def spatial_context(m):
    """Spatial covariates computed from the fixed eligible network, independent of 2024."""
    m = m.copy()
    is_kr = m.country.eq("KR").to_numpy()
    d = C.haversine(m.lon.to_numpy()[:, None], m.lat.to_numpy()[:, None],
                    m.lon.to_numpy()[None], m.lat.to_numpy()[None])
    np.fill_diagonal(d, np.inf)
    kin = is_kr & m.is_input.to_numpy()
    k8 = np.full(len(m), np.nan)
    if kin.sum() >= 8:
        k8[is_kr] = np.sort(d[np.ix_(is_kr, kin)], axis=1)[:, 7]
    else:
        k8[is_kr] = np.inf
    m["k8_km"] = k8
    m["network_isolated"] = pd.array(np.where(is_kr, k8 > C.ISLAND_K8_KM, None), dtype="boolean")
    if "is_island" not in m:
        m["is_island"] = pd.array([pd.NA] * len(m), dtype="boolean")
    else:
        m["is_island"] = m.is_island.astype("boolean")
    # Geographic island status is UNKNOWN without geographic metadata. Neither
    # islands nor sparse networks are silently discarded from the study cohort.
    n20 = np.full(len(m), np.nan)
    n20[is_kr] = (d[np.ix_(is_kr, kin)] <= 20).sum(1)
    m["n20"] = n20
    tier = np.full(len(m), None, dtype=object)
    if kin.any():
        q = np.quantile(n20[kin], [1 / 3, 2 / 3])
        tier[is_kr] = np.where(n20[is_kr] < q[0], "sparse",
                               np.where(n20[is_kr] < q[1], "normal", "dense"))
    m["density_tier"] = tier
    return m


def build():
    from final.cohort import load_or_build
    from final.runtime import atomic_json, atomic_parquet
    frozen, cohort_info = load_or_build()
    # Missing pre-2024 coordinates remain in the exclusion audit, never borrowed from 2024.
    kr = frozen[np.isfinite(frozen.lon) & np.isfinite(frozen.lat)].copy()
    cn = china_stations()
    keys, pm = load_panel(kr, cn)
    from final.runtime import atomic_npz
    atomic_npz(C.work("panel.npz"), keys=np.array(keys), pm25=pm,
                        hours_utc=((C.HOURS - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(hours=1)).to_numpy())

    cm = pd.DataFrame({"station_key": cn.station_key.to_numpy(), "station_id": cn.station_id.to_numpy(),
                       "country": "CN", "lon": cn.longitude.to_numpy(float), "lat": cn.latitude.to_numpy(float),
                       "station_name": cn.station_name.to_numpy(), "sido": None, "region_group": cn.region.to_numpy(),
                       "network": "CN", "quality_eligible": True, "coord_changed": False, "is_target": False,
                       "coastal": pd.NA, "target_fold": pd.NA, "cohort_id": cohort_info["cohort_id"]})
    m = pd.concat([kr, cm], ignore_index=True)
    m = apply_cohort_rules(m, pm, C.HOURS)
    if set(m.loc[m.country.eq("KR") & m.is_input, "station_key"]) != set(frozen.loc[frozen.is_input, "station_key"]):
        raise ValueError("Panel validity and frozen pre-2024 eligibility disagree; review source/QC alignment")

    x = (m.lon - 127.5) * np.cos(np.radians(36)) * 111.32
    y = (m.lat - 36.0) * 110.57
    m["block_id"] = (np.floor(x / C.BLOCK_KM).astype(int) * 1000 + np.floor(y / C.BLOCK_KM).astype(int)).where(m.country.eq("KR"))
    m["coastal"] = pd.array(m.coastal, dtype="boolean")
    m["target_fold"] = pd.array(m.target_fold, dtype="Int64")
    # Target IDs and folds are copied from the frozen pre-2024 cohort; never redrawn after seeing test data.
    target_keys = frozen.loc[frozen.is_target, "station_key"]
    if set(m.loc[m.is_target, "station_key"]) != set(target_keys):
        raise ValueError("Frozen evaluation targets changed while assembling the panel")
    atomic_parquet(C.work("stations_master.parquet"), m)
    provenance = {
        "cohort_availability_years": [2021, 2022, 2023],
        "coverage_2024_role": "report_only; never used for input or target selection",
        "geographic_island_source": "unknown unless separately supplied",
        "exclude_network_isolated": False,
        "registry_quality_flags": "recomputed training quality (2021-22) and coordinate record difference (2021-23)",
        "registry_flags_period_audited": True,
        "legacy_flags_used_for_selection": False,
        "legacy_quality_scope": "2021-2022, verified; legacy coordinate difference flag used 2021-2024 and is replaced",
        "coordinate_tolerance_m": C.COORD_CHANGE_TOL_M,
        "cohort_id": cohort_info["cohort_id"],
        "frozen_targets": True,
        "metadata_scope_kr": "official 2021-2023 snapshots; no post-2023 fallback",
        "china_metadata_scope": "existing static regional registry held fixed; annual coordinate histories unavailable",
        "coordinate_record_change_is_not_proof_of_relocation": True,
        "n_inputs": int(m.is_input.sum()), "n_targets": int(m.is_target.sum()),
    }
    atomic_json(C.work("cohort_protocol.json"), provenance)
    print("COHORT:", cohort_info["cohort_id"], "| frozen using pre-2024 domestic information")
    return m


def assign_targets(m):
    """Stratified sample of N_TARGETS KR input stations (region x density [x coastal]) and balanced target folds."""
    rng = np.random.default_rng(C.SEED)
    if "coverage_2021_2023" not in m:
        raise ValueError("station master lacks 2021-2023 coverage; rebuild s01_data before target selection")
    pool = m[m.is_input & m.country.eq("KR") & m.coverage_2021_2023.ge(C.MIN_COVERAGE)].copy()
    if pool.empty:
        m["is_target"] = False
        m["stratum"] = pd.NA
        m["target_fold"] = pd.array([pd.NA] * len(m), dtype="Int64")
        return m
    strata = ["region_group", "density_tier"] + (["coastal"] if m.coastal.notna().any() else [])
    pool["stratum"] = pool[strata].astype(str).agg("|".join, axis=1)
    size = pool.stratum.value_counts().sort_index()
    n_target = min(max(int(C.N_TARGETS), 0), len(pool))
    alloc = pd.Series(0, index=size.index, dtype=int)
    if n_target >= len(size):
        alloc[:] = 1
    # Capped largest-remainder allocation; never exceeds the requested cohort or
    # the available stratum size, even for tiny synthetic/regional cohorts.
    quota = size / max(int(size.sum()), 1) * n_target
    while int(alloc.sum()) < n_target:
        available = alloc < size
        gap = (quota - alloc)[available]
        alloc.loc[gap.idxmax()] += 1
    picked = []
    for s, n in alloc.items():
        idx = pool.index[pool.stratum.eq(s)].to_numpy()
        picked += list(rng.choice(idx, min(n, len(idx)), replace=False))
    m["is_target"] = m.index.isin(picked)
    m["stratum"] = pool.stratum.reindex(m.index)
    fold = pd.Series(np.nan, index=m.index)
    order = m.loc[picked].sort_values("stratum").index.to_numpy()
    fold.loc[order] = np.arange(len(order)) % C.N_TARGET_FOLDS     # round-robin inside sorted strata -> balanced
    m["target_fold"] = fold.astype("Int64")
    return m


if __name__ == "__main__":
    from final.runtime import LowDiskSpace
    try:
        m = build()
        print(m.groupby(["country", "is_input"]).size().to_string())
        print("targets", int(m.is_target.sum()), "| per fold", m.target_fold.value_counts().sort_index().tolist())
        print(m[m.is_target].groupby(["region_group", "density_tier"]).size().unstack(fill_value=0).to_string())
    except LowDiskSpace as error:
        print(f"STOPPED: {error}")
        raise SystemExit(3)
