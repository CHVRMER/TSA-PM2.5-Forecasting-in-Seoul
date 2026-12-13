"""Atomic completed-unit checkpoints; interrupted units restart, completed valid units are reused."""
import hashlib
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import shutil
import time
import uuid

import numpy as np
import pandas as pd

from final import config as C
from final import features as F


MIN_FREE_BYTES = 3_000_000_000
DISK_MARGIN_BYTES = 64 * 1024 * 1024


class LowDiskSpace(RuntimeError):
    """Stop before consuming the reserved disk space; completed files remain valid."""


def ensure_disk_space(path, additional_bytes=0):
    """Check the destination drive, including the next write and a 64 MiB reserve."""
    path = Path(path).resolve()
    probe = path if path.is_dir() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    additional_bytes = max(0, int(additional_bytes))
    free = shutil.disk_usage(probe).free
    required = MIN_FREE_BYTES + DISK_MARGIN_BYTES + additional_bytes
    if free <= required:
        raise LowDiskSpace(f"Insufficient free disk space for {path}: {free / 1e9:.2f} GB available; "
                           f"need more than {required / 1e9:.2f} GB including the 3 GB floor. "
                           "Completed checkpoints and cache files are preserved; free space and rerun.")
    return free


class _GuardedWriter:
    """Unbuffered file adapter: NumPy/PyArrow writes cannot bypass chunk checks."""
    def __init__(self, raw, path):
        self.raw, self.path = raw, path

    @property
    def closed(self):
        return self.raw.closed

    def writable(self):
        return True

    def readable(self):
        return False

    def read(self, *args):
        # NumPy's ZIP adapter identifies binary streams by their read/write API.
        raise io.UnsupportedOperation("write-only guarded stream")

    def seekable(self):
        return True

    def tell(self):
        return self.raw.tell()

    def seek(self, *args):
        return self.raw.seek(*args)

    def flush(self):
        return self.raw.flush()

    def write(self, data):
        ensure_disk_space(self.path, len(data))
        result = self.raw.write(data)
        ensure_disk_space(self.path)
        return result

    def close(self):
        self.raw.close()


@contextmanager
def guarded_binary_file(path, expected_bytes=0):
    path = Path(path)
    ensure_disk_space(path, expected_bytes)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = path.open("wb", buffering=0)
    try:
        yield _GuardedWriter(raw, path)
        raw.flush()
        ensure_disk_space(path)
    finally:
        raw.close()


class DiskSpaceCallback:
    """LightGBM callback: stop between trees if disk/page-file pressure consumes the reserve."""
    order = 0
    before_iteration = True

    def __call__(self, env):
        ensure_disk_space(C.WORK)
        ensure_disk_space(C.RESULTS)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()


@contextmanager
def atomic_output(path, expected_bytes=0):
    """Commit only a complete output; each writer owns a unique sibling temporary file."""
    path = Path(path)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with guarded_binary_file(temp, expected_bytes=expected_bytes) as stream:
            yield stream
            stream.flush()
            os.fsync(stream.raw.fileno())
        ensure_disk_space(path)
        for attempt in range(8):
            try:
                os.replace(temp, path)
                break
            except PermissionError as error:
                # Concurrent Windows renames/virus scanners can hold a short-lived
                # sharing lock. Retry only that platform-specific transient error.
                if os.name != "nt" or getattr(error, "winerror", None) not in (5, 32) or attempt == 7:
                    raise
                time.sleep(0.01 * (attempt + 1))
                ensure_disk_space(path)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass  # Cleanup must not hide the original disk/write/commit failure.


def atomic_bytes(path, content):
    with atomic_output(path, expected_bytes=len(content)) as stream:
        stream.write(content)


def atomic_json(path, obj):
    content = json.dumps(obj, indent=2, default=str, ensure_ascii=False).encode("utf-8")
    atomic_bytes(path, content)


def atomic_parquet(path, df):
    reserve = int(df.memory_usage(deep=True).sum()) + 1024 * 1024
    with atomic_output(path, expected_bytes=reserve) as stream:
        df.to_parquet(stream, index=False)


def atomic_numpy(path, array):
    # Passing a stream prevents NumPy from silently appending another .npy suffix.
    with atomic_output(path, expected_bytes=np.asarray(array).nbytes + 1024) as stream:
        np.save(stream, array)


def atomic_npz(path, **arrays):
    reserve = sum(np.asarray(value).nbytes + 1024 for value in arrays.values())
    with atomic_output(path, expected_bytes=reserve) as stream:
        np.savez_compressed(stream, **arrays)


def atomic_csv(path, frame, **kwargs):
    reserve = int(frame.memory_usage(index=True, deep=True).sum()) + 1024 * 1024
    encoding = kwargs.pop("encoding", "utf-8")
    with atomic_output(path, expected_bytes=reserve) as stream:
        text = io.TextIOWrapper(stream, encoding=encoding, newline="")
        try:
            frame.to_csv(text, **kwargs)
            text.flush()
        finally:
            # The enclosing guarded context owns the binary stream.
            text.detach()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def code_fingerprint():
    return digest([(p.name, file_hash(p)) for p in sorted(Path(__file__).parent.glob("*.py"))
                   if not p.name.startswith("test_")])


class RunCache:
    def __init__(self, context, resume=True):
        self.context = {**context, "pipeline": C.PIPELINE_VERSION, "code": code_fingerprint(),
                        "features": F.inputs_fingerprint(context.get("method") == "optimized")}
        self.signature = digest(self.context)
        self.root = C.RESULTS / "checkpoints" / self.signature[:20]
        self.root.mkdir(parents=True, exist_ok=True)
        self.resume = resume
        atomic_json(self.root / "manifest.json", self.context)

    def path(self, unit):
        return self.root / digest(unit)

    def load(self, unit):
        if not self.resume:
            return None
        path = self.path(unit)
        meta, pred = path.with_suffix(".json"), path.with_suffix(".parquet")
        if meta.exists() and pred.exists():
            try:
                info = json.loads(meta.read_text(encoding="utf-8"))
                if (info["signature"] == self.signature and digest(info["unit"]) == digest(unit)
                        and info["sha256"] == file_hash(pred)):
                    frame = pd.read_parquet(pred)
                    if len(frame) == info["rows"]:
                        return frame, info.get("details", {})
            except (OSError, ValueError, KeyError, TypeError, EOFError):
                pass
        from final.resume_compat import import_completed_unit
        return import_completed_unit(self, unit)

    def validation_path(self, unit):
        path = self.root / ("validation_" + digest(unit) + ".json")
        if self.resume and not path.exists():
            from final.resume_compat import import_validation
            import_validation(self, unit, path)
        return path

    def save(self, unit, frame, details):
        path = self.path(unit)
        pred = path.with_suffix(".parquet")
        atomic_parquet(pred, frame)
        atomic_json(path.with_suffix(".json"), {"signature": self.signature, "unit": unit,
                    "rows": len(frame), "sha256": file_hash(pred), "details": details})
