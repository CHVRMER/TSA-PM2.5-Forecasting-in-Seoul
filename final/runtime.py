"""Atomic completed-unit checkpoints; interrupted units restart, completed valid units are reused."""
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from final import config as C
from final import features as F


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def atomic_parquet(path, df):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    df.to_parquet(temp, index=False)
    os.replace(temp, path)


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
        if not (meta.exists() and pred.exists()):
            return None
        try:
            info = json.loads(meta.read_text(encoding="utf-8"))
            if info["signature"] != self.signature or info["sha256"] != file_hash(pred):
                return None
            frame = pd.read_parquet(pred)
            if len(frame) != info["rows"]:
                return None
            return frame, info.get("details", {})
        except (OSError, ValueError, KeyError, EOFError):
            return None

    def save(self, unit, frame, details):
        path = self.path(unit)
        pred = path.with_suffix(".parquet")
        atomic_parquet(pred, frame)
        atomic_json(path.with_suffix(".json"), {"signature": self.signature, "unit": unit,
                    "rows": len(frame), "sha256": file_hash(pred), "details": details})
