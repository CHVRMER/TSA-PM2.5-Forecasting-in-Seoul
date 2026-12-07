"""Verify this versioned ASOS bundle without changing any files or calling an API."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(root, full=False):
    root = Path(root).resolve()
    manifest = json.loads((root / "dataset_manifest.json").read_text(encoding="utf-8"))
    failures = []
    paths = set()
    resolved_paths = set()
    station_records = []
    checked_bytes = 0
    for item in manifest["files"]:
        relative = item["path"]
        path = (root / relative).resolve()
        if path == root or not path.is_relative_to(root) or relative in paths or path in resolved_paths:
            raise ValueError("Invalid or repeated manifest path: " + relative)
        paths.add(relative)
        resolved_paths.add(path)
        if not path.is_file():
            failures.append({"path": relative, "error": "missing_file"})
            continue
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(block)
        size = path.stat().st_size
        checked_bytes += size
        if size != item["size_bytes"] or sha.hexdigest() != item["sha256"]:
            failures.append({"path": relative, "error": "size_or_sha256_mismatch"})
        if relative.startswith("stations/") and relative.endswith(".parquet"):
            station_records.append(item)
    actual = {p.relative_to(root).as_posix() for p in (root / "stations").glob("*.parquet")}
    expected = {item["path"] for item in station_records}
    if actual != expected:
        failures.append({"error": "station_file_set_mismatch"})
    if len(station_records) != manifest["station_count"]:
        failures.append({"error": "station_count_mismatch"})
    if sum(item["rows"] for item in station_records) != manifest["total_rows"]:
        failures.append({"error": "manifest_row_total_mismatch"})
    rows_read = 0
    if full and not failures:
        import pandas as pd
        import pyarrow.parquet as pq

        endpoints = [pd.Timestamp(value).tz_convert(manifest["timezone"])
                     for value in manifest["time_range_kst"]]
        calendar = pd.date_range(*endpoints, freq="h")
        schema = json.loads((root / "schema.json").read_text(encoding="utf-8"))["fields"]
        expected_schema = [(field["name"], field["arrow_type"]) for field in schema]
        for item in station_records:
            path = root / item["path"]
            table = pq.read_table(path)
            frame = table.select(["time_kst", "station_id"]).to_pandas()
            rows_read += len(frame)
            valid = (
                len(frame) == item["rows"]
                and list(zip(table.column_names, map(str, table.schema.types))) == expected_schema
                and pd.DatetimeIndex(frame["time_kst"]).as_unit("ns").equals(calendar.as_unit("ns"))
                and frame["station_id"].eq(item["station_id"]).all()
            )
            if not valid:
                failures.append({"path": item["path"], "error": "schema_calendar_or_station_mismatch"})
    return {
        "status": "verified" if not failures else "failed",
        "dataset_id": manifest["dataset_id"],
        "files_checked": len(paths),
        "station_files_checked": len(station_records),
        "bytes_checked": checked_bytes,
        "checksum_verified": not failures,
        "full_read": full,
        "rows_read": rows_read,
        "failures": failures,
        "network_requests": 0,
        "files_modified": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--full", action="store_true", help="Also read every Parquet and verify schema, hourly calendar and station ID (requires pandas/pyarrow).")
    args = parser.parse_args()
    result = verify(args.root, args.full)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
