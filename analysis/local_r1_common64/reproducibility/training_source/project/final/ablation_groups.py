"""Explicit column projection for the six Wind-K64 ablation conditions.

This module operates on the *actual model schema*, never on the entire feature
table.  It does not regenerate features, change neighbour selection, impute NaN,
or mutate the supplied column list.  Projecting by name preserves all-NaN model
columns just as it preserves every other retained column.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

GROUP_ORDER = ("G1", "G2", "G3", "G4", "G5", "G6")
GROUP_NAMES = {
    "G1": "국내 PM 이력",
    "G2": "모델 바람 입력",
    "G3": "기압",
    "G4": "기온·습도·강수 관련 정보",
    "G5": "중국 블록 전체",
    "G6": "지형·토지피복·해안",
}
ALIASES = {
    "nb_hist": "G1", "history": "G1", "domestic_history": "G1",
    "wind": "G2", "pressure": "G3", "thermo": "G4",
    "china": "G5", "terrain": "G6",
}

# These are keys, labels or evaluation-only descriptors, not predictors.  Origin
# season and the other categorical predictors used by B remain legitimate inputs.
_FORBIDDEN = {
    "station_key", "station_id", "station_code", "time_kst", "time", "year",
    "timestamp", "origin_time", "origin_time_kst", "target_time", "target_time_kst",
    "verification_time", "valid_time", "split", "phase", "seed", "model",
    "setting", "scenario", "h", "horizon", "y", "y_true", "y_hat", "label",
    "truth", "prediction", "raw_prediction", "final_prediction", "contract_id",
    "model_run_id", "season2_target", "season4_target", "season2_origin",
    "season4_origin", "reference_y_hat", "sample_scope",
}
_LABEL = re.compile(r"^(?:y_h\d+|label_h\d+|target_y(?:_.*)?|y_true(?:_.*)?)$")

# Patterns deliberately reflect current B features and their supported direct
# derivatives.  CN fields are classified first and can only belong to G5.
_RULES = {
    "G1": (
        (r"^(?:cell\d{2,}|slot\d+)_l(?:1|3|6)$", "domestic PM lag 1/3/6 h"),
        (r"^idw_(?:all|k)_l(?:1|3|6)$", "domestic IDW PM lag"),
        (r"^idw_all_24h$", "domestic PM trailing 24 h mean"),
        (r"^(?:cell\d{2,}|slot\d+|idw_(?:all|k))_(?:diff|change|delta|trend|rolling|roll|mean|std)(?:_?\d+[hd]?)?(?:_.*)?$",
         "supported domestic PM history/derived statistic"),
    ),
    "G2": (
        (r"^(?:u10|v10|u|v|ws|wd|westerly|calm|wind_sector|wind_speed|wind_direction)(?:_(?:sin|cos))?$",
         "wind component, direction, speed or wind category"),
        (r"^d\d+_(?:u10|v10|u|v|ws|wd|westerly|wind_speed|wind_direction)$",
         "wind temporal difference"),
        (r"^sel_(?:u10|v10|u|v|ws|wd|westerly|calm|wind_sector)(?:_.*)?$",
         "model-visible duplicate selector wind field"),
        (r"^slot\d+_(?:cos|sin)$", "wind-relative neighbour bearing"),
    ),
    "G3": (
        (r"^(?:psfc|mslp)(?:_.*)?$", "surface or sea-level pressure and direct transform"),
        (r"^d\d+_(?:psfc|mslp)$", "pressure temporal difference"),
    ),
    "G4": (
        (r"^(?:t2m|rh2m)(?:_.*)?$", "temperature or relative humidity"),
        (r"^d\d+_(?:t2m|rh2m)$", "temperature/humidity temporal difference"),
        (r"^(?:prcp|rain)\w*$", "precipitation, accumulation, rain state or rain quality"),
        (r"^d\d+_(?:prcp|rain)\w*$", "precipitation temporal difference"),
    ),
    "G6": (
        (r"^(?:elev|slope_deg|coast_km|coastal)$", "terrain or coastal descriptor"),
        (r"^(?:relief|urban|green)_\w+$", "relief or land-cover summary"),
        (r"^cell\d{2,}_(?:dz|barrier)$", "selected-neighbour elevation or barrier summary"),
    ),
}
_COMPILED = {
    group: tuple((re.compile(pattern), reason) for pattern, reason in rules)
    for group, rules in _RULES.items()
}


def canonical_group(group: str) -> str:
    """Return the canonical G1..G6 ID or reject unsupported conditions."""
    if not isinstance(group, str):
        raise ValueError("Ablation group must be a string")
    value = group.strip()
    canonical = value.upper() if value.upper() in GROUP_ORDER else ALIASES.get(value.lower())
    if canonical is None:
        raise ValueError(f"Unknown ablation group {group!r}; choose {', '.join(GROUP_ORDER)}")
    return canonical


def validate_schema(columns: Iterable[str]) -> list[str]:
    """Validate predictor names and return an independent ordered list.

    Feature values and dtypes are intentionally not examined here: native NaN
    inputs (including all-NaN columns) must not change the projection population.
    """
    if isinstance(columns, str):
        raise ValueError("Predictor schema must be an iterable of column names, not a string")
    cols = list(columns)
    if not cols:
        raise ValueError("Predictor schema is empty")
    if any(not isinstance(c, str) or not c or c.strip() != c for c in cols):
        raise ValueError("Predictor column names must be nonempty strings without edge whitespace")
    if len(cols) != len(set(cols)):
        raise ValueError("Duplicate predictor column names")
    prohibited = [c for c in cols if c.lower() in _FORBIDDEN or _LABEL.fullmatch(c.lower())]
    if prohibited:
        raise ValueError("Labels/metadata must not enter model schema: " + ", ".join(prohibited))
    return cols


def _reason(column: str, group: str) -> str | None:
    if column.startswith("CN_"):
        return "entire China block: concentration, lag, count or geometry" if group == "G5" else None
    if group == "G5":
        return None
    for pattern, reason in _COMPILED[group]:
        if pattern.fullmatch(column):
            return reason
    return None


def removed_columns(columns: Iterable[str], group: str) -> list[str]:
    """Return actually present removed features in their original schema order.

    A zero match is represented as [] for audits.  ``project_columns`` rejects a
    zero-match condition so it cannot silently become a no-op training run.
    """
    cols = validate_schema(columns)
    key = canonical_group(group)
    return [c for c in cols if _reason(c, key) is not None]


def project_columns(columns: Iterable[str], group: str) -> list[str]:
    """Retain the exact ordered predictor complement of one ablation group."""
    cols = validate_schema(columns)
    key = canonical_group(group)
    dropped = set(removed_columns(cols, key))
    if not dropped:
        raise ValueError(f"{key} ({GROUP_NAMES[key]}): no matching predictors; refusing no-op ablation")
    retained = [c for c in cols if c not in dropped]
    if not retained:
        raise ValueError(f"{key}: removal would leave no predictors")
    return retained


def group_manifest(columns: Iterable[str]) -> dict:
    """Describe all six projections, including zero matches and overlaps.

    Unsupported new feature engineering must be mapped explicitly before use.
    The manifest lists matched reasons and all retained names for this audit; it
    does not claim to infer arbitrary symbolic feature dependencies.
    """
    cols = validate_schema(columns)
    groups = {}
    memberships = {c: [] for c in cols}
    for key in GROUP_ORDER:
        reasons = {c: reason for c in cols if (reason := _reason(c, key)) is not None}
        removed = list(reasons)
        retained = [c for c in cols if c not in reasons]
        for c in removed:
            memberships[c].append(key)
        groups[key] = {
            "name": GROUP_NAMES[key], "removed": removed, "retained": retained,
            "n_removed": len(removed), "n_retained": len(retained), "reasons": reasons,
            "status": "ready" if removed and retained else "no_matching_features" if not removed else "no_retained_features",
        }
    return {
        "schema_version": 1, "group_order": list(GROUP_ORDER), "columns": cols,
        "n_features": len(cols), "groups": groups,
        "overlap_columns": {c: ids for c, ids in memberships.items() if len(ids) > 1},
        "retained_in_all_groups": [c for c, ids in memberships.items() if not ids],
        "dependency_scope": "Current B features and explicitly supported direct derivative names; inspect new feature engineering before extending.",
    }
