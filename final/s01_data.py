"""Step 1-2: hourly PM2.5 panel (KR 573 + CN within 600 km) and the station master table.

Outputs (WORK): panel.npz  {keys, hours_utc, pm25 [hours x stations] float32 NaN = missing}
                stations_master.parquet  one row per station (inputs, targets, folds, blocks, strata)
Raw values only: flag != 0 -> NaN, no imputation. Coastal flag is added later by s04_terrain (it re-runs targets).

Usage: python -m final.s01_data
"""
import json

import numpy as np
import pandas as pd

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
        ti = C.HOURS.get_indexer(pd.DatetimeIndex(t.time_kst))
        ok = ti >= 0
        pm[ti[ok], t.key.map(col).to_numpy()[ok]] = t.pm25.to_numpy(np.float32)[ok]

    t = pd.read_parquet(KR_DIR / "korea_national_pm25_hourly_2021_2024_kst.parquet",
                        columns=["time_kst", "station_id", "pm25", "pm25_flag"])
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
    return np.isfinite(pm[m]).mean(0)


def build():
    kr = pd.read_csv(KR_DIR / "station_registry.csv", dtype={"station_id": str}, encoding="utf-8-sig")
    cn = china_stations()
    keys, pm = load_panel(kr, cn)
    np.savez_compressed(C.work("panel.npz"), keys=np.array(keys), pm25=pm,
                        hours_utc=((C.HOURS - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(hours=1)).to_numpy())

    m = pd.DataFrame({
        "station_key": keys,
        "country": ["KR"] * len(kr) + ["CN"] * len(cn),
        "lon": np.r_[kr.longitude.to_numpy(float), cn.longitude.to_numpy(float)],
        "lat": np.r_[kr.latitude.to_numpy(float), cn.latitude.to_numpy(float)],
        "sido": list(kr.province) + [None] * len(cn),
        "region_group": list(kr.region_group) + list(cn.region),
        "network": list(kr.network) + ["CN"] * len(cn),
        "coord_changed": list(kr.coordinate_changes_between_annual_snapshots.astype(bool)) + [False] * len(cn),
        "quality_eligible": list(kr.train_quality_eligible.astype(bool)) + [True] * len(cn),
    })
    m["coverage_all"] = coverage(pm, C.HOURS, (2021, 2022, 2023, 2024))
    m["coverage_2024"] = coverage(pm, C.HOURS, (2024,))

    is_kr = m.country.eq("KR").to_numpy()
    d = C.haversine(m.lon.to_numpy()[:, None], m.lat.to_numpy()[:, None], m.lon.to_numpy()[None], m.lat.to_numpy()[None])
    np.fill_diagonal(d, np.inf)
    dk = d[np.ix_(is_kr, is_kr)]
    k8 = np.full(len(m), np.nan)
    k8[is_kr] = np.sort(dk, 1)[:, 7]
    m["k8_km"] = k8
    m["is_island"] = m.k8_km > C.ISLAND_K8_KM
    m["is_input"] = np.where(is_kr, m.quality_eligible & ~m.coord_changed & (m.coverage_all >= C.MIN_COVERAGE) & ~m.is_island,
                             m.coverage_all >= C.MIN_COVERAGE)

    kin = (is_kr & m.is_input).to_numpy()
    n20 = np.full(len(m), np.nan)
    n20[kin] = (d[np.ix_(kin, kin)] <= 20).sum(1)
    m["n20"] = n20
    q = np.nanquantile(n20[kin], [1 / 3, 2 / 3])
    m["density_tier"] = np.where(~kin, None, np.where(n20 < q[0], "sparse", np.where(n20 < q[1], "normal", "dense")))

    x = (m.lon - 127.5) * np.cos(np.radians(36)) * 111.32
    y = (m.lat - 36.0) * 110.57
    m["block_id"] = (np.floor(x / C.BLOCK_KM).astype(int) * 1000 + np.floor(y / C.BLOCK_KM).astype(int)).where(m.country.eq("KR"))
    m["coastal"] = pd.NA            # filled by s04_terrain
    m = assign_targets(m)
    m.to_parquet(C.work("stations_master.parquet"), index=False)
    return m


def assign_targets(m):
    """Stratified sample of N_TARGETS KR input stations (region x density [x coastal]) and balanced target folds."""
    rng = np.random.default_rng(C.SEED)
    pool = m[m.is_input & m.country.eq("KR") & (m.coverage_2024 >= C.MIN_COVERAGE)].copy()
    strata = ["region_group", "density_tier"] + (["coastal"] if m.coastal.notna().any() else [])
    pool["stratum"] = pool[strata].astype(str).agg("|".join, axis=1)
    size = pool.stratum.value_counts()
    alloc = np.maximum(1, np.floor(size / size.sum() * C.N_TARGETS)).astype(int)
    while alloc.sum() < C.N_TARGETS:                     # hand out the remainder to the largest unfilled strata
        gap = (size / size.sum() * C.N_TARGETS - alloc).sort_values(ascending=False)
        alloc[gap.index[0]] += 1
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
    m = build()
    print(m.groupby(["country", "is_input"]).size().to_string())
    print("targets", int(m.is_target.sum()), "| per fold", m.target_fold.value_counts().sort_index().tolist())
    print(m[m.is_target].groupby(["region_group", "density_tier"]).size().unstack(fill_value=0).to_string())
