"""Export a completed K's validation/test predictions to a directly usable Drive ZIP."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid
import zipfile

sys.dont_write_bytecode = True

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from final import config as C
from final import evaluate as V
from final import experiments as E
from final.drive_backup import DriveBackup, DriveBackupError
from final.runtime import atomic_json, atomic_output, code_fingerprint, ensure_disk_space, file_hash

CHUNK = 1024 * 1024
ZIP_TIME = (1980, 1, 1, 0, 0, 0)


def _json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _info(name):
    info = zipfile.ZipInfo(name, date_time=ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def _prediction_files(k, include_full, targets, scheme="loso"):
    settings = (["full"] if include_full else []) + [f"nearest_k{k}", f"wind_k{k}"]
    files = [(setting, phase, E.out_path("D", setting, scheme, phase, "loso", targets=targets))
             for phase in ("val", "final") for setting in settings]
    missing = [path.name for _, _, path in files if not path.is_file() or path.is_symlink()]
    if missing:
        raise FileNotFoundError("Complete all requested DCRNN validation/final outputs before export: " + ", ".join(missing))
    return files


def _metrics(path, setting, phase, targets, scheme="loso"):
    pred = pd.read_parquet(path)
    required = ["station_key", "time_kst", "h", "y_hat", "setting", "phase", "seed"]
    if any(name not in pred for name in required) or pred.empty:
        raise ValueError("Incomplete prediction table: " + path.name)
    if (set(pred.seed) != {11} or set(pred.setting) != {setting} or set(pred.phase) != {phase}
            or set(pred.h) != set(C.HORIZONS)):
        raise ValueError("Prediction scope/seed/horizons do not match export: " + path.name)
    if targets is not None and set(pred.station_key) != set(targets):
        raise ValueError("Prediction target scope does not match export: " + path.name)
    if scheme == "common" and ("scheme" not in pred or "scenario" not in pred
                               or set(pred.scheme) != {"common"} or set(pred.scenario) != {"loso"}):
        raise ValueError("Common export requires common training and target-only evaluation")
    return V.score(pred)


def _stream_source(archive, path, expected):
    actual = hashlib.sha256()
    size = 0
    with path.open("rb") as source, archive.open(_info(path.name), "w", force_zip64=True) as destination:
        while block := source.read(CHUNK):
            destination.write(block)
            actual.update(block)
            size += len(block)
    if size != expected["bytes"] or actual.hexdigest() != expected["sha256"]:
        raise ValueError("Prediction changed while exporting: " + path.name)


def _stream_observations(archive, path, expected, stage):
    # One file's keys/truth at a time; never retain every prediction table in memory.
    observations = pd.read_parquet(path, columns=["station_key", "time_kst", "h"])
    observations["y_true"] = V.truth(observations)
    ensure_disk_space(stage, int(observations.memory_usage(deep=True).sum()) + CHUNK)
    with archive.open(_info(expected["observations_member"]), "w", force_zip64=True) as destination:
        observations.to_parquet(destination, index=False)
    if path.stat().st_size != expected["bytes"] or file_hash(path) != expected["sha256"]:
        raise ValueError("Prediction changed while attaching observations: " + path.name)


def export_results(k, include_full=True, targets=None, scheme="loso"):
    """Require complete seed-11 LOSO val/final files; return only after verified Drive upload.

    Source predictions and all input/cache/checkpoint files are preserved. ZIP members
    have fixed metadata; a repeated export of identical inputs has identical bytes.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("K must be a positive integer")
    if scheme not in ("loso", "common"):
        raise ValueError("Unsupported export scheme")
    if scheme == "common":
        from final.common_protocol import validate_targets
        targets = validate_targets(targets)
    if targets is not None:
        if isinstance(targets, str) or not targets or any(not isinstance(t, str) or not t for t in targets):
            raise ValueError("targets must be a nonempty sequence of station keys, or None")
        targets = sorted(set(targets))
    drive = DriveBackup.from_env(C.RESULTS)
    if drive is None:
        raise ValueError("Set TSA_DRIVE_REMOTE before exporting completed DCRNN results")
    files = _prediction_files(k, include_full, targets, scheme)
    source_files, scores = [], []
    for setting, phase, path in files:
        source_files.append({"path": path.name, "bytes": path.stat().st_size, "sha256": file_hash(path),
                             "observations_member": "observations/" + path.name})
        scores.append(_metrics(path, setting, phase, targets, scheme))
    metrics = pd.concat(scores, ignore_index=True).to_csv(index=False, lineterminator="\n").encode("utf-8")
    manifest = {
        "schema": "tsa-dcrnn-result-export-v1", "model": "D", "k": k, "seed": 11,
        "include_full": bool(include_full), "full_label": "Local-Full(50km)",
        "horizons": list(C.HORIZONS), "targets": targets, "scheme": scheme, "scenario": "loso",
        "phases": ["val", "final"], "runtime_code_fingerprint": code_fingerprint(),
        "source_files": source_files,
        "metrics": {"path": "metrics.csv", "bytes": len(metrics), "sha256": hashlib.sha256(metrics).hexdigest()},
    }
    if scheme == "common":
        from final.common_protocol import DESIGN
        manifest.update(experiment_design=DESIGN, training_excluded_targets=targets,
                        evaluation_exclusion="current_target_only")
    metadata = _json_bytes(manifest)
    directory = C.RESULTS / "reports" / "result_exports"
    stage = directory / (".export-" + uuid.uuid4().hex + ".zip")
    observation_reserve = sum(int(score.n_requested.sum()) for score in scores) * 128
    reserve = (sum(item["bytes"] for item in source_files) + observation_reserve
               + len(metrics) + len(metadata) + (len(files) + 1) * CHUNK)
    try:
        # atomic_output reserves space and guards every streamed write, including ZIP metadata.
        with atomic_output(stage, expected_bytes=reserve) as stream:
            with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
                for (_, _, path), item in sorted(zip(files, source_files), key=lambda pair: pair[1]["path"]):
                    _stream_source(archive, path, item)
                    _stream_observations(archive, path, item, stage)
                archive.writestr(_info("metrics.csv"), metrics)
                archive.writestr(_info("manifest.json"), metadata)
        with zipfile.ZipFile(stage) as archive:
            if archive.testzip() is not None:
                raise ValueError("Result export ZIP integrity verification failed")
        sha = file_hash(stage)
        prefix = "DCRNN_Common12" if scheme == "common" else "DCRNN"
        path = directory / f"{prefix}_K{k}_{sha[:12]}.zip"
        ensure_disk_space(path)
        if path.exists():
            if path.is_symlink() or file_hash(path) != sha:
                raise ValueError("Existing result export has a conflicting hash")
            stage.unlink()
        else:
            os.replace(stage, path)
        remote_dir = drive.remote + (f"/exports/common/k{k}" if scheme == "common" else f"/exports/k{k}")
        remote = remote_dir + "/" + path.name
        drive._copy(path, remote_dir, "result export copy")
        drive._run(["check", str(directory), remote_dir, "--include", path.name, "--one-way", "--download"],
                   "result export download verification")
        # rclone streams the remote file; only its short digest output is captured in memory.
        remote_hashes = drive._run(["hashsum", "sha256", remote, "--download"],
                                  "result export SHA256 verification").decode("utf-8", errors="strict").splitlines()
        if (len(remote_hashes) != 1 or not remote_hashes[0].split()
                or remote_hashes[0].split()[0].lower() != sha or file_hash(path) != sha):
            raise DriveBackupError("Result export remote SHA256 verification failed")
        receipt = {"status": "verified", "path": str(path), "remote": remote, "sha256": sha,
                   "bytes": path.stat().st_size, "k": k, "seed": 11, "include_full": bool(include_full),
                   "horizons": list(C.HORIZONS), "targets": targets,
                   "verification": "rclone check --download + remote SHA-256 --download"}
        atomic_json(path.with_suffix(".verified.json"), receipt)
        print("DCRNN result ZIP uploaded and verified: " + remote, flush=True)
        return receipt
    finally:
        stage.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--exclude-full", action="store_true")
    parser.add_argument("--targets", nargs="+")
    parser.add_argument("--scheme", choices=("loso", "common"), default="loso")
    args = parser.parse_args(argv)
    print(json.dumps(export_results(args.k, include_full=not args.exclude_full, targets=args.targets, scheme=args.scheme),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
