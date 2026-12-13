"""Verified, opt-in rclone backups of committed experiment outputs.

Credentials stay in externally configured rclone. Immutable content-addressed
objects are published before a snapshot marker; interrupted uploads cannot
replace the preceding verified snapshot. This module never invokes sync/delete.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tempfile
import uuid

from final.runtime import LowDiskSpace, atomic_json, ensure_disk_space, file_hash

ROOT_FILES = frozenset(("optimal_groups.parquet", "optimization_manifest.json", "shap_groups.parquet"))
ROOT_DIRS = frozenset(("checkpoints", "graph_training", "predictions", "metrics", "reports"))
SNAPSHOT_RE = re.compile(r"\d{8}T\d{12}Z_[0-9a-f]{32}\Z")
HASH_RE = re.compile(r"[0-9a-f]{64}\Z")
SCHEMA = "tsa-drive-content-v1"
MAX_JSON = 16 * 1024 * 1024


class DriveBackupError(RuntimeError):
    """A safe error that never includes subprocess output or credentials."""


def _safe_remote(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+:[^:\\\x00\r\n?&]+", value):
        raise ValueError("Use a named rclone remote and folder, for example gdrive:TSA/DCRNN; no URLs or inline credentials.")
    value = value.rstrip("/")
    folder = value.split(":", 1)[1]
    if not folder or any(p in ("", ".", "..") for p in folder.split("/")):
        raise ValueError("The rclone destination must include a safe, non-root folder.")
    return value


def _allowed_name(name):
    if not isinstance(name, str) or "\\" in name or ":" in name or "\x00" in name:
        return False
    p = PurePosixPath(name)
    if p.is_absolute() or any(x in ("", ".", "..") for x in p.parts) or str(p) != name:
        return False
    if any(x.startswith(".") or x.lower().endswith((".tmp", ".partial", ".log")) for x in p.parts):
        return False
    return name in ROOT_FILES or (len(p.parts) > 1 and p.parts[0] in ROOT_DIRS)


def _validate_manifest(manifest, snapshot):
    if manifest.get("schema") != SCHEMA or manifest.get("snapshot") != snapshot:
        raise DriveBackupError("Unsupported or mismatched backup manifest.")
    files = manifest.get("files")
    if not isinstance(files, list):
        raise DriveBackupError("Invalid backup file inventory.")
    seen = set()
    for item in files:
        if not isinstance(item, dict):
            raise DriveBackupError("Invalid backup file entry.")
        name, size, sha = (item.get(k) for k in ("path", "bytes", "sha256"))
        if (not _allowed_name(name) or name in seen or isinstance(size, bool) or not isinstance(size, int)
                or size < 0 or not isinstance(sha, str) or not HASH_RE.fullmatch(sha)):
            raise DriveBackupError("Unsafe or duplicate backup file entry.")
        seen.add(name)
    return files


class DriveBackup:
    """Synchronous verified backup. Absence of TSA_DRIVE_REMOTE disables it."""
    def __init__(self, results_root, remote, every_epochs=5, binary="rclone", timeout=600):
        original_root = Path(results_root)
        if original_root.is_symlink():
            raise ValueError("A symlink results root is not supported for verified backup.")
        self.results_root = original_root.resolve()
        self.remote = _safe_remote(remote)
        if isinstance(every_epochs, bool) or int(every_epochs) != every_epochs or every_epochs < 1:
            raise ValueError("Drive backup epoch interval must be a positive integer.")
        if not isinstance(binary, str) or not binary or "\x00" in binary:
            raise ValueError("Invalid rclone binary.")
        self.every_epochs, self.binary, self.timeout = int(every_epochs), binary, timeout
        self._ready = False

    @classmethod
    def from_env(cls, results_root):
        remote = os.environ.get("TSA_DRIVE_REMOTE", "").strip()
        if not remote:
            return None
        try:
            every = int(os.environ.get("TSA_DRIVE_EVERY_EPOCHS", "5"))
        except ValueError:
            raise ValueError("TSA_DRIVE_EVERY_EPOCHS must be a positive integer.") from None
        return cls(results_root, remote, every, os.environ.get("TSA_RCLONE", "rclone"))

    def _run(self, args, operation):
        try:
            result = subprocess.run([self.binary, *args], capture_output=True, timeout=self.timeout,
                                    check=False, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.TimeoutExpired):
            raise DriveBackupError("rclone " + operation + " could not complete; check the external rclone installation/configuration.") from None
        if result.returncode:
            raise DriveBackupError("rclone " + operation + " failed; no verified cloud save was recorded.")
        return result.stdout

    def _copy(self, source, destination, operation):
        return self._run(["copy", str(source), destination, "--immutable", "--checksum",
                          "--retries", "2", "--low-level-retries", "2"], operation)

    def _check(self, source, destination, operation):
        return self._run(["check", str(source), destination, "--one-way"], operation)

    def _inventory(self):
        files = []
        if self.results_root.is_symlink():
            raise DriveBackupError("A symlink results root is not supported for verified backup.")
        for root in sorted(self.results_root.iterdir()):
            if root.name not in ROOT_DIRS and root.name not in ROOT_FILES:
                continue
            if root.is_symlink():
                raise DriveBackupError("A selected backup path is a symlink.")
            candidates = root.rglob("*") if root.is_dir() else [root]
            for path in sorted(candidates):
                if path.is_symlink():
                    raise DriveBackupError("A selected backup path is a symlink.")
                if not path.is_file():
                    continue
                name = path.relative_to(self.results_root).as_posix()
                if not _allowed_name(name):
                    continue
                before = path.stat()
                sha = file_hash(path)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise DriveBackupError("A committed output changed during hashing; backup stopped.")
                files.append({"path": name, "bytes": after.st_size, "sha256": sha})
        return sorted(files, key=lambda item: item["path"])

    def preflight(self):
        """Verify the named remote and a real write before starting paid training."""
        names = self._run(["listremotes"], "remote lookup").decode("utf-8", errors="replace").splitlines()
        if self.remote.split(":", 1)[0] + ":" not in names:
            raise DriveBackupError("The configured named rclone remote does not exist.")
        ensure_disk_space(self.results_root)
        self.results_root.mkdir(parents=True, exist_ok=True)
        probe_id = uuid.uuid4().hex
        with tempfile.TemporaryDirectory(prefix=".drive-probe-", dir=self.results_root) as temporary:
            stage = Path(temporary)
            atomic_json(stage / "probe.json", {"schema": SCHEMA, "probe": probe_id})
            destination = self.remote + "/probes/" + probe_id
            self._copy(stage, destination, "preflight copy")
            self._check(stage, destination, "preflight verification")
        receipt = {"schema": SCHEMA, "probe": probe_id, "status": "verified"}
        atomic_json(self.results_root / "drive_receipts" / ("preflight_" + probe_id + ".json"), receipt)
        self._ready = True
        return receipt

    def backup(self, reason):
        """Upload/check objects, then publish an immutable verified manifest."""
        ensure_disk_space(self.results_root)
        self.results_root.mkdir(parents=True, exist_ok=True)
        snapshot = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex
        try:
            files = self._inventory()
            if not files:
                raise DriveBackupError("No committed experiment outputs to back up; preflight probes are separate from snapshots.")
            manifest = {"schema": SCHEMA, "snapshot": snapshot, "reason": str(reason)[:100], "files": files}
            with tempfile.TemporaryDirectory(prefix=".drive-stage-", dir=self.results_root) as temporary:
                stage = Path(temporary)
                objects, metadata, publication = (stage / name for name in ("objects", "metadata", "publication"))
                for folder in (objects, metadata, publication):
                    folder.mkdir()
                for item in files:
                    source = self.results_root / item["path"]
                    obj = objects / item["sha256"]
                    if obj.exists():
                        continue
                    try:
                        os.link(source, obj)
                    except OSError:
                        ensure_disk_space(obj, item["bytes"])
                        shutil.copyfile(source, obj)
                if files:
                    self._copy(objects, self.remote + "/objects", "object copy")
                    self._check(objects, self.remote + "/objects", "object verification")
                if self._inventory() != files:
                    raise DriveBackupError("Committed outputs changed during backup; no snapshot was published.")
                atomic_json(metadata / "manifest.json", manifest)
                remote_snapshot = self.remote + "/snapshots/" + snapshot
                self._copy(metadata, remote_snapshot, "manifest copy")
                self._check(metadata, remote_snapshot, "manifest verification")
                marker = {"schema": SCHEMA, "snapshot": snapshot,
                          "manifest_sha256": file_hash(metadata / "manifest.json"), "file_count": len(files)}
                atomic_json(publication / "VERIFIED.json", marker)
                self._copy(publication, remote_snapshot, "publication copy")
                self._check(publication, remote_snapshot, "publication verification")
                receipt = {**marker, "reason": str(reason)[:100], "status": "verified"}
                atomic_json(self.results_root / "drive_receipts" / (snapshot + ".json"), receipt)
            print(f"Drive backup verified: {snapshot}; files={len(files)}", flush=True)
            return receipt
        except DriveBackupError:
            raise
        except (OSError, ValueError, TypeError):
            raise DriveBackupError("Local output or backup metadata could not be verified; backup stopped.") from None

    def on_checkpoint(self, path, metadata):
        epoch = int(metadata.get("epoch", 0))
        if epoch == 1 or epoch % self.every_epochs == 0 or metadata.get("finished", False):
            return self.backup("checkpoint epoch=" + str(epoch) + (" finished" if metadata.get("finished") else ""))
        return None

    def backup_error_report(self, path):
        """Small diagnostic upload independent of the training disk-space floor."""
        path = Path(path)
        relative = path.resolve().relative_to(self.results_root)
        if (relative.parts[:2] != ("reports", "errors") or path.is_symlink()
                or path.suffix != ".json" or path.stat().st_size > 64 * 1024):
            raise DriveBackupError("Invalid bounded error report")
        data = path.read_bytes()
        remote = self.remote + "/error_reports/" + path.name
        previous_timeout = self.timeout
        self.timeout = min(self.timeout, 30)
        try:
            self._run(["copyto", str(path), remote, "--immutable", "--checksum", "--retries", "2"], "error report copy")
            restored = self._run(["cat", remote, "--head", str(len(data) + 1)], "error report verification")
        finally:
            self.timeout = previous_timeout
        if hashlib.sha256(restored).digest() != hashlib.sha256(data).digest() or path.read_bytes() != data:
            raise DriveBackupError("Error report verification failed")

    def _remote_json(self, name):
        data = self._run(["cat", self.remote + "/" + name, "--head", str(MAX_JSON + 1)], "metadata download")
        if len(data) > MAX_JSON:
            raise DriveBackupError("Backup metadata exceeds the supported size.")
        try:
            return json.loads(data), data
        except (ValueError, UnicodeError):
            raise DriveBackupError("Backup metadata is incomplete or invalid.") from None

    def restore(self, destination, snapshot=None):
        """Restore a published snapshot into a NEW/empty results directory only."""
        destination = Path(destination)
        if destination.is_symlink() or (destination.exists() and (not destination.is_dir() or any(destination.iterdir()))):
            raise DriveBackupError("Restore destination must be a new or empty directory; existing files are preserved.")
        destination = destination.resolve()
        if snapshot is not None and not SNAPSHOT_RE.fullmatch(snapshot):
            raise DriveBackupError("Invalid snapshot identifier.")
        if snapshot is None:
            raw = self._run(["lsf", self.remote + "/snapshots", "--dirs-only", "--max-depth", "1"], "snapshot listing")
            snapshots = sorted({name.rstrip("/") for name in raw.decode("utf-8", errors="replace").splitlines()
                                if SNAPSHOT_RE.fullmatch(name.rstrip("/"))}, reverse=True)
        else:
            snapshots = [snapshot]
        selected = None
        for candidate in snapshots:
            try:
                marker, _ = self._remote_json("snapshots/" + candidate + "/VERIFIED.json")
                manifest, content = self._remote_json("snapshots/" + candidate + "/manifest.json")
                if (marker.get("schema") != SCHEMA or marker.get("snapshot") != candidate
                        or marker.get("manifest_sha256") != hashlib.sha256(content).hexdigest()):
                    raise DriveBackupError("Snapshot publication does not match its manifest.")
                files = _validate_manifest(manifest, candidate)
                if marker.get("file_count") != len(files):
                    raise DriveBackupError("Snapshot publication has an invalid file count.")
                selected = candidate, files
                break
            except (DriveBackupError, AttributeError):
                if snapshot is not None:
                    raise DriveBackupError("The requested snapshot is not a valid published backup.") from None
        if selected is None:
            raise DriveBackupError("No valid published backup snapshot was found.")
        candidate, files = selected
        ensure_disk_space(destination, sum(item["bytes"] for item in files))
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(prefix=".drive-restore-", dir=destination.parent) as temporary:
                staged = Path(temporary) / "results"
                staged.mkdir()
                for item in files:
                    target = staged / item["path"]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    ensure_disk_space(target, item["bytes"])
                    self._run(["copyto", self.remote + "/objects/" + item["sha256"], str(target),
                               "--retries", "2", "--low-level-retries", "2"], "object restore")
                    if target.stat().st_size != item["bytes"] or file_hash(target) != item["sha256"]:
                        raise DriveBackupError("Restored object failed size/SHA-256 verification; no results were installed.")
                report = {"schema": SCHEMA, "snapshot": candidate, "files": len(files), "status": "verified"}
                atomic_json(staged / "drive_receipts" / ("restore_" + candidate + ".json"), report)
                # The destination was checked above; recheck immediately before publication.
                if destination.exists():
                    if destination.is_symlink() or not destination.is_dir() or any(destination.iterdir()):
                        raise DriveBackupError("Restore destination changed; existing files were preserved.")
                    destination.rmdir()
                os.replace(staged, destination)
            print(f"Drive restore verified: {candidate}; files={len(files)}", flush=True)
            return report
        except DriveBackupError:
            raise
        except OSError:
            raise DriveBackupError("Restore failed before publication; existing results were preserved.") from None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=("backup", "restore"))
    ap.add_argument("--results", required=True, help="local results directory, new/empty for restore")
    ap.add_argument("--remote", default=os.environ.get("TSA_DRIVE_REMOTE"))
    ap.add_argument("--snapshot", help="optional verified snapshot identifier for restore")
    args = ap.parse_args(argv)
    if not args.remote:
        ap.error("--remote or TSA_DRIVE_REMOTE is required")
    try:
        backup = DriveBackup(args.results, args.remote, binary=os.environ.get("TSA_RCLONE", "rclone"))
        if args.action == "backup":
            backup.preflight()
            backup.backup("manual")
        else:
            backup.restore(args.results, args.snapshot)
    except LowDiskSpace as error:
        print("STOPPED: " + str(error))
        return 3
    except (DriveBackupError, ValueError) as error:
        print("STOPPED: " + str(error))
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
