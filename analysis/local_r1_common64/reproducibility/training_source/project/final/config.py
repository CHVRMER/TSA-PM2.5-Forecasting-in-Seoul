"""Shared settings for the final pipeline (PM2.5 estimation at unmonitored sites).

Every numeric default marked (val) is a proposal fixed on the 2023 validation year, never on 2024.
Paths: TSA_DATA = folder holding Dataset/ and Model/ (default: bundled <repo>/datasets/pm25_2021_2024); TSA_WORK = cache folder (default <repo>/work/final).
ASOS defaults to the repository's preprocessed dataset; TSA_ASOS/TSA_ASOS_META override it.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
BUNDLED_ASOS = REPO / "datasets" / "asos_national_2021_2024"
_ASOS_ROOT = Path(os.environ.get("TSA_ASOS") or BUNDLED_ASOS)
_ASOS_META = _ASOS_ROOT / "metadata_snapshot" / "stations.csv"
if _ASOS_ROOT != BUNDLED_ASOS and not _ASOS_META.is_file():
    _ASOS_META = _ASOS_ROOT / "asos_stations.csv"  # legacy tidy/KMA directory convention
DATA = Path(os.environ.get("TSA_DATA") or REPO / "datasets" / "pm25_2021_2024")
STATIC = REPO / "datasets" / "station_static"   # bundled coastline + per-station terrain/land cover
WORK = Path(os.environ.get("TSA_WORK", REPO / "work" / "final"))
RESULTS = Path(os.environ.get("TSA_RESULTS", REPO / "results" / "final"))
PIPELINE_VERSION = "asos_sensorless_v3_pre2024_cohort_20261206"
MET_MODE = "asos"             # GDAS1 / HYSPLIT are deferred, not required by the main pipeline.
RAW = {  # ASOS is bundled; other optional raw inputs may remain external.
    "gdas1": Path(os.environ.get("TSA_GDAS1", REPO.parent / "data" / "gdas1")),          # gdas1.<mon><yy>.w<k> ARL files
    "asos": _ASOS_ROOT,                                                             # audited hourly Parquet, or legacy exports
    "asos_meta": Path(os.environ.get("TSA_ASOS_META") or _ASOS_META),
    "dem": Path(os.environ.get("TSA_DEM", REPO.parent / "data" / "dem")),                # GeoTIFF tiles (Copernicus 30 m)
    "landcover": Path(os.environ.get("TSA_LC", REPO.parent / "data" / "worldcover")),    # ESA WorldCover GeoTIFF tiles
    "coast": Path(os.environ.get("TSA_COAST") or STATIC / "coastline_ne10m_korea.csv"),  # lon,lat points along the coast
}

# ---- time ---------------------------------------------------------------------------------------------
TZ = "Asia/Seoul"
HOURS = pd.date_range("2020-12-29 00:00", "2025-01-03 00:00", freq="h", tz=TZ)   # 48 h history + t+48 margin
ORIGINS_UTC_HOURS = (0, 3, 6, 9, 12, 15, 18, 21)          # 3-hourly sampling for compute; raw PM/ASOS stay hourly
GDAS_ANALYSIS_UTC = (0, 6, 12, 18)                        # the others are 3 h forecast fields
HORIZONS = tuple(int(h) for h in os.environ.get("TSA_HORIZONS", "0,3,6,12").split(","))   # Seoul supplement: "24,48"
LAGS = (0, 1, 3, 6)                                       # neighbour PM2.5 lags (hours) at each origin
CN_LAGS = (0, 6, 12, 24)                                  # transport lags for the China block
WINDOW = 48                                               # history window for C/D
SPLIT_YEARS = {"train": (2021, 2022), "validation": (2023,), "test": (2024,)}

# ---- space --------------------------------------------------------------------------------------------
RADIUS_KM = 50.0
DIST_BANDS = (0.0, 5.0, 15.0, 30.0, 50.0)
N_DIR = 8
N_CELLS = N_DIR * (len(DIST_BANDS) - 1)                   # 32
BLOCK_KM = 25.0
ISLAND_K8_KM = 50.0                                       # 8th neighbour farther than this -> isolated
CN_MAX_KM = 600.0                                         # China stations within this distance of Seoul Jung-gu
SEOUL_JUNGGU = (126.97466, 37.56431)
CN_REGIONS = ("CN_LIAONING", "CN_SHANDONG", "CN_JILIN")    # what the 600 km rule actually selects (14 / 5 / 2)

# ---- selection ----------------------------------------------------------------------------------------
K = 8                                                     # (val) also 4 and 16
POOL_FACTOR = 3                                           # Wind-K chooses K from the nearest POOL_FACTOR*K valid
WIND_LAMBDA = 1.0                                         # (val) score = d * (1 + lambda * (1 - cos dtheta))
CALM_MS = 1.5                                             # (val)
IDW_POWER = 2.0

# ---- targets and folds --------------------------------------------------------------------------------
N_TARGETS = 120
N_TARGET_FOLDS = 6
MIN_COVERAGE = 0.75                                       # cohort is fixed using 2021-23 only
MIN_TRAIN_COVERAGE = 0.80                                 # preserve original 2021-22 training quality rule
COORD_CHANGE_TOL_M = 1.0                                 # fixed before scoring; suppress numerical coordinate noise
COHORT_VERSION = "pre2024-station-cohort-v1"
COHORT = Path(os.environ.get("TSA_COHORT", REPO / "cohorts" / COHORT_VERSION))
SEED = 20261205
INNER_VALID_SHARE = 0.2                                  # internal spatial holdout, never final targets
PRIMARY_REPRESENTATION = "cells"                         # identical encoding for Full / Nearest / Wind / Optimized

# ---- optimisation -------------------------------------------------------------------------------------
DROPOUT = 0.3                                             # (val) group dropout during training
GRADE_BREAKS = (16, 36, 76)                               # AirKorea PM2.5 grades: good < 16 <= moderate < 36 <= bad < 76 <= very bad
BAD_PM25 = 36                                             # "bad or worse" event for CSI / FAR / POD
KEEP_TOL = 0.05                                           # keep the smallest group set within +5 % of the best MAE
MIN_COND_ROWS = 2000                                      # smaller condition cells fall back to season x wind


def utc_hour(t):
    return (pd.DatetimeIndex(t).tz_convert("UTC").hour)


def origins():
    """3-hourly origins inside 2021-2024, KST; independent of a GDAS1 download."""
    o = HOURS[(HOURS.year >= 2021) & (HOURS.year <= 2024)]
    return o[np.isin(utc_hour(o), ORIGINS_UTC_HOURS)]


def split_of(year):
    year = np.asarray(year)
    return np.select([np.isin(year, SPLIT_YEARS[k]) for k in SPLIT_YEARS], list(SPLIT_YEARS), "none")


def season_of(month):
    month = np.asarray(month)
    return np.where(np.isin(month, (11, 12, 1, 2, 3)), "cold", "warm")


def haversine(lon1, lat1, lon2, lat2):
    lo1, la1, lo2, la2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371.0088 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def bearing(lon1, lat1, lon2, lat2):
    """Initial bearing from point 1 to point 2, degrees clockwise from north."""
    lo1, la1, lo2, la2 = map(np.radians, (lon1, lat1, lon2, lat2))
    y = np.sin(lo2 - lo1) * np.cos(la2)
    x = np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(lo2 - lo1)
    return (np.degrees(np.arctan2(y, x)) + 360) % 360


def work(name):
    WORK.mkdir(parents=True, exist_ok=True)
    return WORK / name
