"""Bounded failure diagnostics; no locals, source text, credentials or raw command output."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import traceback
import uuid

_CONTEXT = ContextVar("tsa_failure_context", default=None)
MAX_BYTES = 64 * 1024


def sanitize(text):
    text = str(text)[:8192]
    text = re.sub(r"https?://[^\s<>]+", "[URL redacted]", text, flags=re.I)
    text = re.sub(r"(?i)\bBearer\s+[^\s,;]+", "Bearer [redacted]", text)
    text = re.sub(r"(?i)\b(token|secret|password|servicekey|authkey|api[_-]?key|authorization|client_secret)\b\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)", r"\1=[redacted]", text)
    text = re.sub(r"GOCSPX-[A-Za-z0-9_-]+|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+", "[credential redacted]", text)
    return text


def safe_context(value):
    if isinstance(value, dict):
        return {str(k): safe_context(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe_context(v) for v in value[:150]]
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return sanitize(value)[:1024]


def progress(**values):
    current = _CONTEXT.get()
    if current is not None:
        current.update(values)


def _exception(exc):
    message = ("External command failed; command arguments and captured output omitted."
               if isinstance(exc, subprocess.SubprocessError) else sanitize(exc)[:2048])
    frames = [{"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
              for frame in traceback.extract_tb(exc.__traceback__)[-20:]]
    return {"type": type(exc).__name__, "message": message, "frames": frames}


def _write_small(path, payload):
    """Emergency diagnostic only: bounded write even below the training 3GB floor."""
    data = (json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n").encode()
    if len(data) > MAX_BYTES:
        raise ValueError("Error report exceeds the bounded diagnostic size")
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free < len(data) + 4096:
        raise OSError("Not enough space for a small diagnostic")
    fd, name = tempfile.mkstemp(prefix=".error-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _report_failure(exc, context=None):
    """Never replace the original exception, even if disk or Drive is unavailable."""
    if getattr(exc, "_tsa_error_recorded", False):
        return None
    try:
        exc._tsa_error_recorded = True
    except Exception:
        pass
    from final import config as C
    root = Path(os.environ.get("TSA_RESULTS") or C.RESULTS)
    identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex
    path = root / "reports" / "errors" / (identifier + ".json")
    chain, seen, current = [], set(), exc
    while current is not None and id(current) not in seen and len(chain) < 4:
        seen.add(id(current))
        chain.append(_exception(current))
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    payload = {"schema": "tsa-error-v1", "id": identifier, "utc": datetime.now(timezone.utc).isoformat(),
               "context": safe_context(context or {}),
               "exceptions": chain, "python": sys.version.split()[0]}
    torch = sys.modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_initialized():
            payload["cuda_memory_bytes"] = {"allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved()}
    except Exception:
        pass
    try:
        _write_small(path, payload)
        print("Error report saved: reports/errors/" + path.name, flush=True)
    except Exception:
        print("Error report could not be saved; the original exception is preserved.", flush=True)
        return None
    status = {"schema": "tsa-error-upload-v1", "report": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    try:
        from final.drive_backup import DriveBackup
        drive = DriveBackup.from_env(root)
        if drive is None:
            status["status"] = "not_configured"
        else:
            drive.backup_error_report(path)
            status["status"] = "verified"
            print("Error report uploaded and verified on Drive: error_reports/" + path.name, flush=True)
    except Exception as upload_error:
        status.update(status="failed", error_type=type(upload_error).__name__)
        print("Error report remains local; Drive upload failed. Retry after restoring the connection.", flush=True)
    try:
        _write_small(path.with_suffix(".upload.json"), status)
    except Exception:
        pass
    return path


def report_failure(exc, context=None):
    try:
        return _report_failure(exc, context)
    except Exception:
        print("Failure diagnostics unavailable; original error preserved.", flush=True)
        return None


@contextmanager
def failure_scope(context):
    current = _CONTEXT.get()
    token = _CONTEXT.set({**(current or {}), **context})
    try:
        yield
    except (Exception, KeyboardInterrupt, SystemExit) as error:
        if not isinstance(error, SystemExit) or error.code not in (None, 0):
            try:
                report_failure(error, _CONTEXT.get())
            except Exception:
                print("Failure diagnostics unavailable; original error preserved.", flush=True)
        raise
    finally:
        _CONTEXT.reset(token)


def retry_pending():
    from final import config as C
    from final.drive_backup import DriveBackup
    root = Path(os.environ.get("TSA_RESULTS") or C.RESULTS)
    drive = DriveBackup.from_env(root)
    if drive is None:
        raise ValueError("Set TSA_DRIVE_REMOTE before retrying error reports")
    failed = uploaded = 0
    for path in sorted((root / "reports/errors").glob("*.json")):
        if path.name.endswith(".upload.json"):
            continue
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        receipt = path.with_suffix(".upload.json")
        try:
            previous = json.loads(receipt.read_text()) if receipt.exists() else {}
        except (ValueError, OSError):
            previous = {}
        if previous.get("status") == "verified" and previous.get("sha256") == sha:
            continue
        status = dict(schema="tsa-error-upload-v1", report=path.name, sha256=sha)
        try:
            drive.backup_error_report(path)
            status["status"] = "verified"
            uploaded += 1
        except Exception as error:
            status.update(status="failed", error_type=type(error).__name__)
            failed += 1
        try:
            _write_small(receipt, status)
        except Exception:
            failed += 1
    print(f"Error reports: uploaded={uploaded}, failed={failed}", flush=True)
    return 3 if failed else 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Retry locally saved error reports; external rclone credentials required")
    ap.add_argument("action", choices=("upload-pending",))
    ap.parse_args()
    try:
        raise SystemExit(retry_pending())
    except Exception:
        print("STOPPED: error report retry failed; local reports are preserved.")
        raise SystemExit(3)
