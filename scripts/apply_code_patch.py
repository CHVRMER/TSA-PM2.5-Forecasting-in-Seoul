"""Apply a verified TSA code-only patch to an idle extracted project; stdlib only."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
import uuid
import zipfile

MAX_PAYLOAD_BYTES = 64 * 1024 * 1024
HASH = re.compile(r"[0-9a-f]{64}\Z")


class PatchError(RuntimeError):
    pass


def sha(data):
    return hashlib.sha256(data).hexdigest()


def runtime_hash(project):
    if (project / "final").is_symlink() or any(p.is_symlink() for p in (project / "final").glob("*.py")):
        raise PatchError("Runtime code symlinks are forbidden")
    rows = [(p.name, sha(p.read_bytes())) for p in sorted((project / "final").glob("*.py"))
            if not p.name.startswith("test_")]
    return sha(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode())


def safe_path(project, name):
    if not isinstance(name, str) or any(c in name for c in ("\\", ":", "\x00")):
        raise PatchError("Invalid patch path")
    relative = PurePosixPath(name)
    if (relative.is_absolute() or str(relative) != name or not relative.parts
            or any(p.startswith(".") for p in relative.parts)
            or not (name == "README.md" or (len(relative.parts) > 1 and relative.parts[0] in ("final", "scripts", "docs")))):
        raise PatchError("Patch path is outside the code/documentation allowlist")
    current = project
    for component in relative.parts:
        current = current / component
        if current.is_symlink():
            raise PatchError("Symlinks are forbidden in patch destinations")
    if not current.resolve().is_relative_to(project):
        raise PatchError("Patch path escapes the project")
    return current


def active_training():
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    blocked = []
    markers = (b"final.experiments", b"final.s08_optimize", b"run_dcrnn_pipeline.py",
               b"run_dcrnn_vast.py", b"run_s08_seed11.py",
               b"run_dcrnn_sequence.py", b"export_dcrnn_results.py")
    for folder in proc.iterdir():
        if not folder.name.isdigit() or int(folder.name) == os.getpid():
            continue
        try:
            args = (folder / "cmdline").read_bytes().split(b"\0")
        except (OSError, PermissionError):
            continue
        if args and b"python" in args[0].lower() and any(token in b"\0".join(args[1:]) for token in markers):
            blocked.append(int(folder.name))
    return blocked


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".code-patch-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def apply_patch(archive_path, project):
    if Path(project).is_symlink():
        raise PatchError("Project root must not be a symlink")
    project = Path(project).resolve()
    if not (project / "final").is_dir():
        raise PatchError("Choose the extracted TSA project root (the folder containing final/)")
    if active_training():
        raise PatchError("A Python TSA training process is active. Stop it before applying code updates.")
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or "patch_manifest.json" not in names:
            raise PatchError("Duplicate ZIP entries or missing patch_manifest.json")
        if any(stat.S_ISLNK(info.external_attr >> 16) for info in archive.infolist()):
            raise PatchError("ZIP symlink entries are forbidden")
        if sum(info.file_size for info in archive.infolist()) > MAX_PAYLOAD_BYTES:
            raise PatchError("Patch ZIP exceeds the code-only size limit")
        manifest = json.loads(archive.read("patch_manifest.json"))
        for key in ("base_commit", "target_commit"):
            if not isinstance(manifest.get(key), str) or not re.fullmatch(r"[0-9a-f]{40}", manifest[key]):
                raise PatchError("Invalid commit identifier in patch manifest")
        for key in ("base_runtime_sha256", "target_runtime_sha256"):
            if not isinstance(manifest.get(key), str) or not HASH.fullmatch(manifest[key]):
                raise PatchError("Invalid runtime hash in patch manifest")
        files = manifest.get("files")
        if not isinstance(files, list) or not files:
            raise PatchError("Missing patch file inventory")
        if runtime_hash(project) != manifest["base_runtime_sha256"]:
            raise PatchError("The installed runtime is not the approved base version; no files changed")
        approved, payloads, originals = set(), {}, {}
        for item in files:
            if not isinstance(item, dict):
                raise PatchError("Invalid patch file record")
            name = item.get("path")
            destination = safe_path(project, name)
            if name in approved:
                raise PatchError("Duplicate patch destination")
            approved.add(name)
            old_hash, new_hash = item.get("old_sha256"), item.get("new_sha256")
            size = item.get("bytes")
            if (not isinstance(new_hash, str) or not HASH.fullmatch(new_hash)
                    or (old_hash is not None and (not isinstance(old_hash, str) or not HASH.fullmatch(old_hash)))
                    or isinstance(size, bool) or not isinstance(size, int) or not 0 <= size <= MAX_PAYLOAD_BYTES):
                raise PatchError("Invalid patch checksum/size")
            if destination.exists() and not destination.is_file():
                raise PatchError("A patch destination is not a regular file")
            previous = destination.read_bytes() if destination.exists() else None
            if (previous is None) != (old_hash is None) or (previous is not None and sha(previous) != old_hash):
                raise PatchError("Installed file differs from the approved base: " + name)
            data = archive.read("payload/" + name)
            if len(data) != size or sha(data) != new_hash:
                raise PatchError("Patch payload checksum/size mismatch: " + name)
            if name.endswith(".py"):
                ast.parse(data.decode("utf-8-sig"), filename=name)
            payloads[name], originals[name] = data, previous
        if set(names) != {"patch_manifest.json", *("payload/" + n for n in approved)}:
            raise PatchError("ZIP contains unexpected entries outside its manifest")
    if active_training():
        raise PatchError("Training started during validation; no files changed")
    backup_root = project / ".code_update_backups"
    if backup_root.is_symlink():
        raise PatchError("Code backup path must not be a symlink")
    backup = backup_root / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex)
    backup.mkdir(parents=True)
    atomic_bytes(backup / "patch_manifest.json", json.dumps(manifest, indent=2).encode())
    # Preserve every original before making the first code change.
    for name, data in originals.items():
        if data is not None:
            target = backup / "original" / name
            atomic_bytes(target, data)
            if sha(target.read_bytes()) != sha(data):
                raise PatchError("Could not verify the original source backup")
    applied = []
    try:
        for name, data in payloads.items():
            destination = safe_path(project, name)
            current = destination.read_bytes() if destination.exists() else None
            if current != originals[name]:
                raise PatchError("A source file changed during update: " + name)
            atomic_bytes(destination, data)
            applied.append(name)
        if runtime_hash(project) != manifest["target_runtime_sha256"]:
            raise PatchError("Updated runtime fingerprint does not match the patch")
        receipt = {"status": "verified", "base_commit": manifest.get("base_commit"),
                   "target_commit": manifest.get("target_commit"), "files": len(payloads),
                   "runtime_sha256": runtime_hash(project)}
        atomic_bytes(backup / "receipt.json", json.dumps(receipt, indent=2).encode())
    except BaseException as original_error:
        failures = []
        for name in reversed(applied):
            try:
                destination = safe_path(project, name)
                if originals[name] is None:
                    destination.unlink(missing_ok=True)
                else:
                    atomic_bytes(destination, originals[name])
            except BaseException:
                failures.append(name)
        if failures:
            raise PatchError("Update failed and rollback was incomplete. Original bytes remain in: " + str(backup)) from original_error
        raise PatchError("Update failed; original source files were restored. Backup: " + str(backup)) from original_error
    print("Code patch verified. Original source backup: " + str(backup))
    print("Existing datasets, work caches, results and rclone configuration were not changed.")
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("patch", type=Path)
    parser.add_argument("--project", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    try:
        apply_patch(args.patch, args.project)
    except (PatchError, OSError, ValueError, KeyError, SyntaxError, zipfile.BadZipFile) as error:
        print("STOPPED: " + str(error))
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
