"""Station-checkpointed float64 mmap tables and lazy LightGBM projection.

The controller must serialize builders of the same table directory.  Files in
this directory are derived inputs only; source FeatureStore caches are read and
never rewritten by this module.  One station is the table construction commit
unit, while every training group/horizon shares the same full-schema X/Y files.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import lightgbm as lgb
import numpy as np
import pandas as pd

from final import config as C
from final import data as D
from final.ablation_groups import validate_schema
from final.runtime import atomic_json, digest, ensure_disk_space

TABLE_VERSION = "targets64-ablation-mmap-v1"
_ARRAY_FILES = {"X": "X.npy", "Y": "Y.npy", "station_codes": "station_codes.npy",
                "time_ns": "time_ns.npy", "years": "years.npy"}


def _seal(record):
    value = dict(record)
    value.pop("metadata_sha256", None)
    value["metadata_sha256"] = digest(value)
    return value


def _save_metadata(path, record):
    sealed = _seal(record)
    atomic_json(path, sealed)
    return sealed


def _read_metadata(path):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Invalid disk-table metadata: {path}") from error
    checksum = record.get("metadata_sha256")
    if not checksum or checksum != _seal(record)["metadata_sha256"]:
        raise ValueError(f"Disk-table metadata checksum mismatch: {path}")
    return record


def _array_hash(array, start, stop, chunk_rows=4096):
    result = hashlib.sha256()
    for begin in range(start, stop, chunk_rows):
        piece = np.asarray(array[begin:min(begin + chunk_rows, stop)])
        result.update(memoryview(piece).cast("B"))
    return result.hexdigest()


def _close_arrays(arrays):
    for array in arrays.values():
        handle = getattr(array, "_mmap", None)
        if handle is not None:
            handle.close()


def _open_arrays(path, specs, mode="r"):
    arrays = {}
    try:
        for name, spec in specs.items():
            file = path / spec["file"]
            try:
                array = np.load(file, mmap_mode=mode, allow_pickle=False)
            except (OSError, ValueError, EOFError) as error:
                raise ValueError(f"Unreadable disk-table array: {file}") from error
            arrays[name] = array
            if list(array.shape) != spec["shape"] or array.dtype.str != np.dtype(spec["dtype"]).str:
                raise ValueError(f"Disk-table array shape/dtype mismatch: {file}")
            if file.stat().st_size != int(array.offset) + array.nbytes:
                raise ValueError(f"Disk-table array size mismatch: {file}")
    except BaseException:
        _close_arrays(arrays)
        raise
    return arrays


def _verify_progress(record, arrays):
    keys = record["keys"]
    complete = record.get("completed_keys", [])
    if complete != keys[:len(complete)] or len(complete) > len(keys):
        raise ValueError("Disk-table completed station keys are not the expected prefix")
    per_station = record["rows_per_station"]
    if record.get("completed_rows") != len(complete) * per_station:
        raise ValueError("Disk-table completed row count is inconsistent")
    checks = record.get("station_checksums", {})
    if set(checks) != set(complete):
        raise ValueError("Disk-table station checksum keys are inconsistent")
    for index, key in enumerate(complete):
        start, stop = index * per_station, (index + 1) * per_station
        for name, array in arrays.items():
            if checks[key].get(name) != _array_hash(array, start, stop):
                raise ValueError(f"Disk-table committed station checksum mismatch: {key}, {name}")


def _origins(values, years):
    index = pd.DatetimeIndex(C.origins() if values is None else values)
    if index.tz is None:
        raise ValueError("Table origins must have an explicit timezone")
    index = index.tz_convert(C.TZ)
    index = index[index.year.isin(years)]
    if index.empty or not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("Table origins must be nonempty, unique and increasing")
    return index


def _to_ns(index):
    # Do not assume DatetimeIndex.asi8 is nanoseconds (pandas also supports us).
    return index.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]").astype(np.int64)


def _normalize_categories(columns, categories):
    result = {}
    for column, levels in (categories or {}).items():
        if column not in columns:
            raise ValueError(f"Category schema contains a non-predictor column: {column}")
        values = list(levels)
        if any(not isinstance(value, str) for value in values) or len(values) != len(set(values)):
            raise ValueError(f"Category levels must be unique strings: {column}")
        result[column] = values
    return result


def _encode_station(frame, origins, key, columns, categories, horizons):
    if not {"station_key", "time_kst"}.issubset(frame.columns):
        raise ValueError(f"Feature table lacks station/time keys: {key}")
    if not frame.station_key.astype("string").eq(key).all():
        raise ValueError(f"Feature table contains another station: {key}")
    index = pd.DatetimeIndex(frame.time_kst)
    if index.tz is None:
        raise ValueError(f"Feature time has no timezone: {key}")
    index = index.tz_convert(C.TZ)
    if index.has_duplicates:
        raise ValueError(f"Duplicate feature timestamps: {key}")
    positions = index.get_indexer(origins)
    if (positions < 0).any():
        raise ValueError(f"Feature table is missing {int((positions < 0).sum())} expected origins: {key}")
    unknown = set(D.model_columns(frame, representation="cells")) - set(columns)
    if unknown:
        raise ValueError(f"Unexpected model columns for {key}: {sorted(unknown)}")
    part = frame.iloc[positions]
    if "year" in part:
        year = pd.to_numeric(part.year, errors="raise").to_numpy()
        if not np.array_equal(year, origins.year.to_numpy()):
            raise ValueError(f"Feature year disagrees with timestamp: {key}")
    X = np.empty((len(origins), len(columns)), dtype=np.float64)
    unknown_category_counts = {}
    for number, column in enumerate(columns):
        if column not in part:
            # Native LightGBM categorical missing is -1; numeric missing is NaN.
            X[:, number] = -1 if column in categories else np.nan
        elif column in categories:
            strings = part[column].astype("string")
            encoded = pd.Categorical(strings, categories=categories[column]).codes
            X[:, number] = encoded
            count = int(((encoded < 0) & strings.notna().to_numpy()).sum())
            if count:
                unknown_category_counts[column] = count
        else:
            X[:, number] = pd.to_numeric(part[column], errors="raise").to_numpy(dtype=np.float64, na_value=np.nan)
    Y = np.empty((len(origins), len(horizons)), dtype=np.float64)
    cross_year_masked = {}
    for number, horizon in enumerate(horizons):
        label = f"y_h{horizon}"
        if label not in part:
            raise ValueError(f"Feature table lacks requested label {label}: {key}")
        values = pd.to_numeric(part[label], errors="raise").to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
        boundary = (origins + pd.Timedelta(hours=horizon)).year != origins.year
        cross_year_masked[str(horizon)] = int((np.isfinite(values) & boundary).sum())
        values[boundary] = np.nan
        Y[:, number] = values
    return X, Y, unknown_category_counts, cross_year_masked


def build_table(path, *, keys, years, exclude_for_key, store, columns, categories,
                horizons, identity, origins=None):
    """Build/reuse one immutable full-schema table with per-station resume.

    ``exclude_for_key(key)`` must express the exact stage-specific source mask.
    Rows are a station-major product of supplied keys and the selected origin
    calendar. Label validity is filtered only by ``DiskTable.rows`` later, so all
    feature groups and horizons share the same persistent X/Y population.
    """
    path = Path(path).resolve()
    keys = list(keys)
    if not keys or len(keys) != len(set(keys)) or any(not isinstance(k, str) for k in keys):
        raise ValueError("Table station keys must be nonempty unique strings")
    selected_years = sorted(set(int(y) for y in years))
    cols = validate_schema(columns)
    cats = _normalize_categories(cols, categories)
    hs = list(horizons)
    if not hs or len(hs) != len(set(hs)) or any(isinstance(h, bool) or not isinstance(h, (int, np.integer)) or h < 0 for h in hs):
        raise ValueError("Table horizons must be unique nonnegative integers")
    hs = [int(h) for h in hs]
    calendar = _origins(origins, selected_years)
    calendar_ns = _to_ns(calendar)
    n, per_station = len(keys) * len(calendar), len(calendar)
    specs = {
        "X": {"file":"X.npy", "shape":[n, len(cols)], "dtype":"float64"},
        "Y": {"file":"Y.npy", "shape":[n, len(hs)], "dtype":"float64"},
        "station_codes": {"file":"station_codes.npy", "shape":[n], "dtype":"int32"},
        "time_ns": {"file":"time_ns.npy", "shape":[n], "dtype":"int64"},
        "years": {"file":"years.npy", "shape":[n], "dtype":"int16"},
    }
    exclusions = {key: sorted(set(exclude_for_key(key))) for key in keys}
    contract = {"version":TABLE_VERSION, "identity":json.loads(json.dumps(identity, default=str)),
                "keys":keys, "selected_years":selected_years, "columns":cols,
                "categories":cats, "horizons":hs, "n_rows":n,
                "rows_per_station":per_station, "arrays":specs,
                "origin_ns_sha256":hashlib.sha256(calendar_ns.tobytes()).hexdigest(),
                "exclusions":exclusions}
    contract_id = digest(contract)
    path.mkdir(parents=True, exist_ok=True)
    meta_path = path / "metadata.json"
    if meta_path.exists():
        record = _read_metadata(meta_path)
        if record.get("contract_id") != contract_id or any(record.get(k) != v for k, v in contract.items()):
            raise ValueError(f"Disk-table identity/schema mismatch; use a new table namespace: {path}")
    else:
        if any((path / filename).exists() for filename in _ARRAY_FILES.values()):
            raise ValueError(f"Table arrays exist without ownership metadata: {path}")
        pending = sum(int(np.prod(spec["shape"])) * np.dtype(spec["dtype"]).itemsize + 4096 for spec in specs.values())
        ensure_disk_space(path, pending + 1024 * 1024)
        record = dict(contract, contract_id=contract_id, status="allocating", completed_keys=[],
                      completed_rows=0, station_checksums={}, unknown_category_counts={}, cross_year_label_masked={})
        record = _save_metadata(meta_path, record)
    if record["status"] == "allocating":
        if record["completed_keys"]:
            raise ValueError("Allocating table unexpectedly has committed stations")
        for spec in specs.values():
            file = path / spec["file"]
            try:
                array = np.load(file, mmap_mode="r+", allow_pickle=False)
                valid = list(array.shape) == spec["shape"] and array.dtype.str == np.dtype(spec["dtype"]).str
                del array
            except (OSError, ValueError, EOFError):
                valid = False
            if not valid:
                pending = int(np.prod(spec["shape"])) * np.dtype(spec["dtype"]).itemsize + 4096
                ensure_disk_space(file, pending)
                array = np.lib.format.open_memmap(file, mode="w+", dtype=spec["dtype"], shape=tuple(spec["shape"]))
                array.flush()
                del array
        record["status"] = "building"
        record = _save_metadata(meta_path, record)
    if record["status"] not in ("building", "complete"):
        raise ValueError(f"Unknown disk-table state: {record['status']}")
    arrays = _open_arrays(path, specs, mode="r+")
    try:
        _verify_progress(record, arrays)
        if record["status"] == "complete":
            if len(record["completed_keys"]) != len(keys):
                raise ValueError("Complete disk table has unfinished stations")
        else:
            for station_index in range(len(record["completed_keys"]), len(keys)):
                key = keys[station_index]
                ensure_disk_space(path)
                frame = store.get(key, exclude=tuple(exclusions[key]))
                X, Y, unknown, masked = _encode_station(frame, calendar, key, cols, cats, hs)
                start, stop = station_index * per_station, (station_index + 1) * per_station
                arrays["X"][start:stop] = X
                arrays["Y"][start:stop] = Y
                arrays["station_codes"][start:stop] = station_index
                arrays["time_ns"][start:stop] = calendar_ns
                arrays["years"][start:stop] = calendar.year.to_numpy(dtype=np.int16)
                for name, array in arrays.items():
                    array.flush()
                    with (path / specs[name]["file"]).open("r+b") as stream:
                        os.fsync(stream.fileno())
                record["station_checksums"][key] = {name:_array_hash(array, start, stop) for name, array in arrays.items()}
                record["completed_keys"].append(key)
                record["completed_rows"] = stop
                record["unknown_category_counts"][key] = unknown
                record["cross_year_label_masked"][key] = masked
                record = _save_metadata(meta_path, record)
                del frame, X, Y
            record["status"] = "complete"
            record = _save_metadata(meta_path, record)
    finally:
        _close_arrays(arrays)
    return DiskTable(path, verify=False)


class DiskSequence(lgb.Sequence):
    """Lazy selected-row/selected-column float64 access for LightGBM Dataset."""
    batch_size = 8192

    def __init__(self, table, rows, columns):
        self.table = table
        self.row_indices = np.asarray(rows, dtype=np.int64)
        if self.row_indices.ndim != 1 or ((self.row_indices < 0) | (self.row_indices >= table.n_rows)).any():
            raise ValueError("Sequence row indices are outside this table")
        self.column_names = list(table.columns if columns is None else columns)
        if not self.column_names or len(self.column_names) != len(set(self.column_names)):
            raise ValueError("Sequence columns must be nonempty and unique")
        lookup = {name:i for i, name in enumerate(table.columns)}
        try:
            self.column_indices = np.array([lookup[name] for name in self.column_names], dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"Unknown sequence column: {error.args[0]}") from error
        self.categorical_features = [c for c in self.column_names if c in table.categories]

    def __len__(self):
        return len(self.row_indices)

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            return np.asarray(self.table.X[int(self.row_indices[index]), self.column_indices], dtype=np.float64)
        if not isinstance(index, (slice, list, np.ndarray)):
            raise TypeError(f"Unsupported Sequence index: {type(index).__name__}")
        rows = np.atleast_1d(self.row_indices[index])
        # np.ix_ projects in a single read; X[rows][:, cols] would first copy all P.
        return np.asarray(self.table.X[np.ix_(rows, self.column_indices)], dtype=np.float64)


class DiskTable:
    """Read-only memory-mapped table with explicit row/horizon projections."""
    def __init__(self, path, *, verify=True):
        self.path = Path(path).resolve()
        self.metadata = _read_metadata(self.path / "metadata.json")
        if self.metadata.get("version") != TABLE_VERSION or self.metadata.get("status") != "complete":
            raise ValueError(f"Disk table is not a completed supported table: {self.path}")
        self.columns = list(self.metadata["columns"])
        self.categories = dict(self.metadata["categories"])
        self.keys = list(self.metadata["keys"])
        self.horizons = list(self.metadata["horizons"])
        self.n_rows = int(self.metadata["n_rows"])
        arrays = _open_arrays(self.path, self.metadata["arrays"])
        try:
            if verify:
                _verify_progress(self.metadata, arrays)
        except BaseException:
            _close_arrays(arrays)
            raise
        for name, value in arrays.items():
            setattr(self, name, value)

    def close(self):
        """Release owned mappings before replacing a table directory on Windows."""
        _close_arrays({name:getattr(self, name) for name in _ARRAY_FILES if hasattr(self, name)})

    def __len__(self):
        return self.n_rows

    def _horizon_index(self, horizon):
        try:
            return self.horizons.index(int(horizon))
        except (ValueError, TypeError) as error:
            raise ValueError(f"Horizon is not in table: {horizon}") from error

    def rows(self, h, years=None, valid_label=True):
        column = self._horizon_index(h)
        mask = np.ones(self.n_rows, dtype=bool)
        if years is not None:
            selected = [int(years)] if isinstance(years, (int, np.integer)) else list(years)
            mask &= np.isin(self.years, selected)
        if valid_label:
            mask &= np.isfinite(self.Y[:, column])
        return np.flatnonzero(mask)

    def sequence(self, rows, columns=None):
        return DiskSequence(self, rows, columns)

    def labels(self, h, rows):
        return np.asarray(self.Y[np.asarray(rows, dtype=np.int64), self._horizon_index(h)], dtype=np.float64)

    def stations(self, rows):
        return np.asarray(self.station_codes[np.asarray(rows, dtype=np.int64)], dtype=np.int32)

    def metadata_frame(self, rows):
        selected = np.asarray(rows, dtype=np.int64)
        codes = self.stations(selected)
        times = pd.to_datetime(np.asarray(self.time_ns[selected]), unit="ns", utc=True).tz_convert(C.TZ)
        return pd.DataFrame({"station_key":np.asarray(self.keys, dtype=object)[codes],
                             "time_kst":times, "year":np.asarray(self.years[selected], dtype=np.int16)})
