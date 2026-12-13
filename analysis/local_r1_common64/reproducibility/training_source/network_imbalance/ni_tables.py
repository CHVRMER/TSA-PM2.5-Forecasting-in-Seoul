"""Compressed station patches over immutable, verified ablation DiskTables.

One policy table is shared by both China projections and all horizons. Only
changed allowed columns are stored; labels, categories, protected inputs and
row metadata stay in the read-only original table. The caller serializes
builders for a patch directory with an OS lock.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import re

import lightgbm as lgb
import numpy as np
import pandas as pd

from final import config as C
from final.ablation_tables import _encode_station
from final.runtime import atomic_json, atomic_npz, atomic_parquet, digest, ensure_disk_space


PATCH_VERSION = "targets64-policy-parquet-patch-v1"
_ALLOWED = {
    "S32": re.compile(r"^cell\d{2}_(?:l(?:0|1|3|6)|n|dz|barrier)$"),
    "P20": re.compile(r"^cell\d{2}_l(?:0|1|3|6)$"),
}


def _policy(value):
    aliases = {"S": "S32", "S32": "S32", "P": "P20", "P20": "P20"}
    try:
        return aliases[str(value).upper()]
    except KeyError as error:
        raise ValueError(f"Unsupported patch policy: {value}") from error


def _sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _normal(value):
    def convert(item):
        if isinstance(item, (np.integer, np.floating, np.bool_)):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, (Path, pd.Timestamp)):
            return str(item)
        raise TypeError(f"Non-serializable table identity: {type(item).__name__}")
    return json.loads(json.dumps(value, ensure_ascii=False, default=convert))


def _seal(record):
    value = dict(record)
    value.pop("metadata_sha256", None)
    value["metadata_sha256"] = digest(value)
    return value


def _read_metadata(path):
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Unreadable patch metadata: {path}") from error
    if not record.get("metadata_sha256") or _seal(record)["metadata_sha256"] != record["metadata_sha256"]:
        raise ValueError(f"Patch metadata checksum mismatch: {path}")
    return record


def _save_metadata(path, record):
    record = _seal(record)
    atomic_json(path, record)
    return record


def _safe_file(root, name):
    item = Path(name)
    if item.is_absolute() or item.name != str(item) or item.name in ("", ".", ".."):
        raise ValueError(f"Unsafe station patch path: {name}")
    result = root / item
    if result.is_symlink() or result.resolve().parent != root.resolve():
        raise ValueError(f"Unsafe station patch file: {name}")
    return result


def _same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def _base_identity(base):
    if base.metadata.get("status") != "complete":
        raise ValueError("Policy patches require a completed, verified parent DiskTable")
    if base.metadata.get("metadata_sha256") != _seal(base.metadata)["metadata_sha256"]:
        raise ValueError("Parent table metadata checksum differs")
    return {"path": str(base.path.resolve()), "metadata_sha256": base.metadata["metadata_sha256"],
            "contract_id": base.metadata["contract_id"]}


def _verify_record(root, record, base, verify_files=True):
    if record.get("base") != _base_identity(base):
        raise ValueError("Patch parent table differs")
    keys, complete = list(base.keys), record.get("completed_keys", [])
    if complete != keys[:len(complete)] or len(complete) > len(keys):
        raise ValueError("Patch completed stations are not the expected prefix")
    entries = record.get("stations", {})
    if set(entries) != set(complete) or record.get("completed_rows") != len(complete) * record["rows_per_station"]:
        raise ValueError("Patch completed station metadata differs")
    allowed = _ALLOWED[_policy(record["policy"])]
    for number, key in enumerate(complete):
        entry = entries[key]
        if (entry.get("station_index") != number or entry.get("rows") != record["rows_per_station"]
                or entry.get("base_station_checksums") != base.metadata["station_checksums"][key]):
            raise ValueError(f"Patch station identity differs: {key}")
        columns = entry.get("columns", [])
        if (len(columns) != len(set(columns)) or any(c not in base.columns or not allowed.fullmatch(c) for c in columns)):
            raise ValueError(f"Patch contains protected/unknown columns: {key}")
        if bool(columns) != bool(entry.get("data_file")):
            raise ValueError(f"Patch file and changed-column state differ: {key}")
        for file_field, hash_field in (("data_file", "data_sha256"), ("diagnostics_file", "diagnostics_sha256"),
                                       ("selection_file", "selection_sha256"),
                                       ("groups_file", "groups_sha256"), ("complete_file", "complete_sha256")):
            name = entry.get(file_field)
            if name:
                file = _safe_file(root, name)
                if not file.is_file() or (verify_files and _sha(file) != entry.get(hash_field)):
                    raise ValueError(f"Patch committed file checksum mismatch: {key}, {name}")
        if not entry.get("complete_file"):
            raise ValueError(f"Patch station completion marker missing: {key}")
        if verify_files:
            completion = json.loads(_safe_file(root, entry["complete_file"]).read_text(encoding="utf-8"))
            expected = {k: v for k, v in entry.items() if k not in ("complete_file", "complete_sha256")}
            if completion != expected:
                raise ValueError(f"Patch station completion marker differs: {key}")


def _station_diagnostics(value, origins, key):
    if value is None:
        return None
    if not isinstance(value, pd.DataFrame):
        raise TypeError("store.last_diagnostics must be a DataFrame or None")
    frame = value.copy(deep=False)
    if not {"station_key", "time_kst"} <= set(frame):
        raise ValueError("Policy diagnostics lack station/time keys")
    if not frame.station_key.astype(str).eq(key).all():
        raise ValueError("Policy diagnostics contain another target")
    times = pd.DatetimeIndex(frame.time_kst)
    if times.tz is None or times.has_duplicates:
        raise ValueError("Policy diagnostic timestamps must be unique and timezone-aware")
    positions = times.tz_convert(C.TZ).get_indexer(origins)
    if (positions < 0).any():
        raise ValueError("Policy diagnostics lack expected origins")
    return frame.iloc[positions].reset_index(drop=True)


def _selection_arrays(value, origins, excluded):
    if value is None:
        return None
    if not isinstance(value, dict) or not {"candidate_keys", "R", "S"} <= set(value):
        raise ValueError("Policy selection must contain candidate_keys, R and S")
    arrays = {str(name): np.asarray(item) for name, item in value.items()}
    candidates = arrays["candidate_keys"]
    if candidates.ndim == 1 and not candidates.size:
        candidates = arrays["candidate_keys"] = candidates.astype(str)
    if candidates.ndim != 1 or candidates.dtype.kind not in ("U", "S"):
        raise ValueError("Selection candidate keys must be a one-dimensional string array")
    keys = candidates.astype(str).tolist()
    if len(keys) != len(set(keys)) or set(keys) & set(excluded):
        raise ValueError("Policy selection candidates duplicate or include excluded sites")
    for name, array in arrays.items():
        if array.dtype.kind == "O":
            raise ValueError(f"Object/pickle selection arrays are not supported: {name}")
        if name in ("R", "S", "P_medoids"):
            if (array.ndim != 2 or array.shape[0] != len(origins) or array.dtype.kind not in ("i", "u")
                    or ((array < -1) | (array >= len(keys))).any()):
                raise ValueError(f"Policy selection indices or row calendar differ: {name}")
    if arrays["R"].shape != arrays["S"].shape:
        raise ValueError("Original and policy selection shapes differ")
    if "time_ns" in arrays:
        raise ValueError("Source selection must not override builder time_ns")
    arrays["time_ns"] = origins.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return arrays


def build_patch_table(path, base, store, policy, identity):
    """Build/reuse policy deltas, committing only after a whole station is saved.

    ``base`` must have been verified by the parent DiskTable loader. No new
    labels or base arrays are allocated. ``store.get`` returns normal feature
    frames; optional ``last_diagnostics`` and ``last_groups`` are saved outside X.
    """
    root, policy = Path(path).resolve(), _policy(policy)
    if root == base.path.resolve() or base.path.resolve() in root.parents:
        raise ValueError("Patch output must be outside the immutable parent table directory")
    root.mkdir(parents=True, exist_ok=True)
    cols, cats, hs, keys = list(base.columns), dict(base.categories), list(base.horizons), list(base.keys)
    per_station = int(base.metadata["rows_per_station"])
    if base.n_rows != per_station * len(keys):
        raise ValueError("Parent table is not station-major with a common calendar")
    calendar_ns = np.asarray(base.time_ns[:per_station], dtype=np.int64)
    origins = pd.to_datetime(calendar_ns, unit="ns", utc=True).tz_convert(C.TZ)
    contract = {"version": PATCH_VERSION, "identity": _normal(identity), "policy": policy,
                "base": _base_identity(base), "keys": keys, "columns": cols, "categories": cats,
                "horizons": hs, "selected_years": list(base.metadata["selected_years"]),
                "rows_per_station": per_station, "n_rows": base.n_rows,
                "exclusions": base.metadata["exclusions"], "table_code_sha256": _sha(__file__),
                "allowed_mutation_rule": _ALLOWED[policy].pattern,
                "storage": "float64_changed_columns_parquet_over_readonly_base"}
    contract_id = digest(contract)
    meta_path = root / "metadata.json"
    if meta_path.is_file():
        record = _read_metadata(meta_path)
        if record.get("contract_id") != contract_id or any(record.get(k) != v for k, v in contract.items()):
            raise ValueError(f"Patch identity/schema mismatch; use a new policy table namespace: {root}")
    else:
        if any(root.glob("station_*.parquet")) or any(root.glob("station_*.complete.json")):
            raise ValueError("Station patch files exist without ownership metadata")
        record = _save_metadata(meta_path, dict(contract, contract_id=contract_id, status="building",
                                               completed_keys=[], completed_rows=0, stations={}))
    _verify_record(root, record, base)
    if record["status"] not in ("building", "complete"):
        raise ValueError("Unknown patch table state")
    if record["status"] == "complete":
        if len(record["completed_keys"]) != len(keys):
            raise ValueError("Complete patch table has unfinished stations")
        print(f"Reused complete {policy} patch table: {len(keys)} sites", flush=True)
        return PatchTable(root, base, verify=False)
    allowed = np.array([bool(_ALLOWED[policy].fullmatch(c)) for c in cols])
    if not allowed.any():
        raise ValueError("Parent schema has no supported mutable policy columns")
    print(f"Building/resuming {policy} station patches: {len(record['completed_keys'])}/{len(keys)} already committed", flush=True)
    for number in range(len(record["completed_keys"]), len(keys)):
        key = keys[number]
        start, stop = number * per_station, (number + 1) * per_station
        if not np.array_equal(np.asarray(base.time_ns[start:stop]), calendar_ns):
            raise ValueError(f"Parent station calendar differs: {key}")
        ensure_disk_space(root)
        frame = store.get(key, exclude=tuple(contract["exclusions"][key]))
        X, Y, unknown, masked = _encode_station(frame, origins, key, cols, cats, hs)
        if not _same(Y, base.Y[start:stop]):
            raise ValueError(f"Policy changed parent labels/row order: {key}")
        reference = np.asarray(base.X[start:stop])
        equal = np.all((X == reference) | (np.isnan(X) & np.isnan(reference)), axis=0)
        bad = [cols[i] for i in np.flatnonzero(~allowed & ~equal)]
        if bad:
            raise ValueError(f"Policy changed protected inputs for {key}: {bad}")
        changed = np.flatnonzero(allowed & ~equal)
        changed_columns = [cols[i] for i in changed]
        prefix = f"station_{number:04d}"
        entry = {"station_index": number, "rows": per_station, "columns": changed_columns,
                 "base_station_checksums": base.metadata["station_checksums"][key],
                 "unknown_category_counts": unknown, "cross_year_label_masked": masked,
                 "labels_equal_parent": True, "protected_inputs_equal_parent": True,
                 "data_file": None, "data_sha256": None,
                 "diagnostics_file": None, "diagnostics_sha256": None,
                 "selection_file": None, "selection_sha256": None,
                 "groups_file": None, "groups_sha256": None}
        if len(changed):
            patch = pd.DataFrame(X[:, changed], columns=changed_columns)
            patch.insert(0, "_row", np.arange(per_station, dtype=np.int32))
            file = root / f"{prefix}.parquet"
            atomic_parquet(file, patch)
            entry.update(data_file=file.name, data_sha256=_sha(file))
        diagnostics = _station_diagnostics(getattr(store, "last_diagnostics", None), origins, key)
        if diagnostics is not None:
            file = root / f"{prefix}.diagnostics.parquet"
            atomic_parquet(file, diagnostics)
            entry.update(diagnostics_file=file.name, diagnostics_sha256=_sha(file))
        selection = _selection_arrays(getattr(store, "last_selection", None), origins,
                                      set(contract["exclusions"][key]) | {key})
        if selection is not None:
            file = root / f"{prefix}.selection.npz"
            atomic_npz(file, **selection)
            entry.update(selection_file=file.name, selection_sha256=_sha(file))
        groups = getattr(store, "last_groups", None)
        if groups is not None:
            if isinstance(groups, pd.DataFrame):
                groups = groups.to_dict(orient="records")
            file = root / f"{prefix}.groups.json"
            atomic_json(file, _normal(groups))
            entry.update(groups_file=file.name, groups_sha256=_sha(file))
        complete = root / f"{prefix}.complete.json"
        atomic_json(complete, entry)
        entry.update(complete_file=complete.name, complete_sha256=_sha(complete))
        record["stations"][key] = entry
        record["completed_keys"].append(key)
        record["completed_rows"] = stop
        record = _save_metadata(meta_path, record)
        print(f"Committed {policy} patch {number+1}/{len(keys)}: {key}; changed columns={len(changed_columns)}", flush=True)
        del frame, X, Y, reference
    record["status"] = "complete"
    _save_metadata(meta_path, record)
    return PatchTable(root, base, verify=False)


class PatchSequence(lgb.Sequence):
    """Projected float64 access that merges only requested station deltas."""
    batch_size = 8192

    def __init__(self, table, rows, columns):
        self.table = table
        self.row_indices = np.asarray(rows, dtype=np.int64)
        if self.row_indices.ndim != 1 or ((self.row_indices < 0) | (self.row_indices >= table.n_rows)).any():
            raise ValueError("Sequence row indices are outside this patch table")
        self.column_names = list(table.columns if columns is None else columns)
        if not self.column_names or len(self.column_names) != len(set(self.column_names)):
            raise ValueError("Sequence columns must be nonempty and unique")
        lookup = {c: i for i, c in enumerate(table.columns)}
        try:
            self.column_indices = np.array([lookup[c] for c in self.column_names], dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"Unknown sequence column: {error.args[0]}") from error
        self.categorical_features = [c for c in self.column_names if c in table.categories]

    def __len__(self):
        return len(self.row_indices)

    def __getitem__(self, index):
        scalar = isinstance(index, (int, np.integer))
        if not scalar and not isinstance(index, (slice, list, np.ndarray)):
            raise TypeError(f"Unsupported Sequence index: {type(index).__name__}")
        rows = np.atleast_1d(self.row_indices[index])
        value = self.table._gather(rows, self.column_indices)
        return value[0] if scalar else value


class PatchTable:
    """Read-only view; owns a small station cache, never owns/closes the base."""
    def __init__(self, path, base, *, verify=True, cache_stations=2):
        self.path, self.base = Path(path).resolve(), base
        self.metadata = _read_metadata(self.path / "metadata.json")
        if self.metadata.get("version") != PATCH_VERSION or self.metadata.get("status") != "complete":
            raise ValueError("Not a completed supported policy patch table")
        _verify_record(self.path, self.metadata, base, verify_files=verify)
        if self.metadata["completed_keys"] != list(base.keys):
            raise ValueError("Completed policy patch lacks parent stations")
        self.columns, self.categories = list(base.columns), dict(base.categories)
        self.keys, self.horizons = list(base.keys), list(base.horizons)
        self.n_rows = base.n_rows
        self.per_station = int(self.metadata["rows_per_station"])
        self._cache = OrderedDict()
        self._cache_stations = max(1, int(cache_stations))
        self._column_lookup = {c: i for i, c in enumerate(self.columns)}
        # Metadata/label arrays are references, not duplicate mappings or files.
        self.Y, self.station_codes, self.time_ns, self.years = base.Y, base.station_codes, base.time_ns, base.years

    def __len__(self):
        return self.n_rows

    def close(self):
        self._cache.clear()

    def rows(self, h, years=None, valid_label=True):
        return self.base.rows(h, years=years, valid_label=valid_label)

    def labels(self, h, rows):
        return self.base.labels(h, rows)

    def stations(self, rows):
        return self.base.stations(rows)

    def metadata_frame(self, rows):
        return self.base.metadata_frame(rows)

    def sequence(self, rows, columns=None):
        return PatchSequence(self, rows, columns)

    def _station_patch(self, station_index):
        if station_index in self._cache:
            self._cache.move_to_end(station_index)
            return self._cache[station_index]
        entry = self.metadata["stations"][self.keys[station_index]]
        if not entry["columns"]:
            value = (np.empty(0, dtype=np.int64), np.empty((self.per_station, 0), dtype=np.float64))
        else:
            file = _safe_file(self.path, entry["data_file"])
            frame = pd.read_parquet(file)
            if (list(frame.columns) != ["_row", *entry["columns"]] or len(frame) != self.per_station
                    or not np.array_equal(frame._row.to_numpy(), np.arange(self.per_station))):
                raise ValueError(f"Station patch row/schema differs: {file}")
            array = frame.loc[:, entry["columns"]].to_numpy(dtype=np.float64)
            positions = np.array([self._column_lookup[c] for c in entry["columns"]], dtype=np.int64)
            value = positions, array
        self._cache[station_index] = value
        self._cache.move_to_end(station_index)
        while len(self._cache) > self._cache_stations:
            self._cache.popitem(last=False)
        return value

    def _gather(self, rows, columns):
        rows, columns = np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)
        if rows.ndim != 1 or ((rows < 0) | (rows >= self.n_rows)).any():
            raise ValueError("Patch rows are outside parent table")
        out = np.array(self.base.X[np.ix_(rows, columns)], dtype=np.float64, copy=True)
        if not len(rows):
            return out
        owners = rows // self.per_station
        requested = {int(c): i for i, c in enumerate(columns)}
        for station_index in np.unique(owners):
            positions = np.flatnonzero(owners == station_index)
            patch_columns, patch = self._station_patch(int(station_index))
            take = [(j, requested[int(c)]) for j, c in enumerate(patch_columns) if int(c) in requested]
            if not take:
                continue
            local_rows = rows[positions] - int(station_index)*self.per_station
            old, new = map(np.array, zip(*take))
            out[np.ix_(positions, new)] = patch[np.ix_(local_rows, old)]
        return out
