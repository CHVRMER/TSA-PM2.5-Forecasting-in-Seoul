"""Immutable, checksummed epoch-boundary graph checkpoints.

Identity uses content, never deployment paths or mtimes. Only tensor/primitive
payloads are loaded with torch's restricted weights_only loader.
"""
import hashlib
import json
from pathlib import Path
import random
import platform
import sys
import time
import uuid

import numpy as np
import pandas as pd
import torch

from final.runtime import atomic_json, atomic_output, code_fingerprint, digest, ensure_disk_space, file_hash

SCHEMA = "graph-epoch-v1"


def content_hash(value):
    """Streaming canonical array/frame hashing without a second full table copy."""
    h = hashlib.sha256()
    if isinstance(value, pd.DataFrame):
        h.update(json.dumps(list(value.columns)).encode())
        h.update(pd.util.hash_pandas_object(value, index=False).to_numpy().tobytes())
        return h.hexdigest()
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    a = np.asarray(value)
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    if a.dtype.kind in "OUS":
        h.update(json.dumps(a.tolist(), default=str, ensure_ascii=False).encode())
    else:
        a = np.ascontiguousarray(a)
        if not a.size:
            return h.hexdigest()
        raw = memoryview(a).cast('B')
        for start in range(0, len(raw), 1024 * 1024):
            h.update(raw[start:start + 1024 * 1024])
    return h.hexdigest()


def samples_hash(samples):
    if samples is None:
        return None
    return {k: content_hash(v) if isinstance(v, (np.ndarray, pd.DataFrame)) or torch.is_tensor(v)
            else v for k, v in samples.items()}


def environment(device):
    dev = torch.device(device)
    return {"torch": str(torch.__version__), "numpy": np.__version__, "pandas": pd.__version__,
            "platform": sys.platform, "machine": platform.machine(),
            "device_type": dev.type, "cuda": torch.version.cuda if dev.type == "cuda" else None,
            "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
            "cuda_devices": torch.cuda.device_count() if dev.type == "cuda" else 0,
            "threads": torch.get_num_threads(), "deterministic": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark}


def safe(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: safe(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(safe(v) for v in value)
    if isinstance(value, list):
        return [safe(v) for v in value]
    return value


def capture_rng(rng, device):
    legacy = np.random.get_state()
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.device(device).type == "cuda" else [],
            "generator": rng.bit_generator.state, "python": random.getstate(),
            "numpy": (legacy[0], torch.from_numpy(legacy[1].astype(np.int64)), *legacy[2:])}


def restore_rng(state, rng, device):
    torch.set_rng_state(state["torch"].cpu())
    if torch.device(device).type == "cuda":
        active = torch.cuda.get_rng_state_all()
        for i, value in enumerate(state["cuda"][:len(active)]):
            active[i] = value.cpu()
        torch.cuda.set_rng_state_all(active)
    rng.bit_generator.state = state["generator"]
    random.setstate(state["python"])
    legacy = state["numpy"]
    np.random.set_state((legacy[0], legacy[1].cpu().numpy().astype(np.uint32), *legacy[2:]))


def tensor_bytes(value):
    if torch.is_tensor(value):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return sum(map(tensor_bytes, value))
    return 0


def load_checkpoint_file(path, expected_identity=None):
    """Validate the commit record and bytes BEFORE the restricted torch load."""
    path = Path(path)
    record = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    if (record.get('schema') != SCHEMA or record.get('file') != path.name
            or Path(record['file']).name != record['file'] or path.suffix != '.pt'
            or path.stat().st_size != record['bytes'] or file_hash(path) != record['sha256']):
        raise ValueError('Invalid graph checkpoint commit or checksum')
    if expected_identity is not None and record['identity'] != expected_identity:
        raise ValueError('Graph checkpoint identity mismatch')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if (payload.get('schema') != SCHEMA or digest(payload['identity']) != record['identity']
            or payload['epoch'] != record['epoch'] or payload['finished'] != record['finished']
            or payload['attempt'] != record['attempt']):
        raise ValueError('Graph checkpoint payload/commit mismatch')
    return payload


class EpochStore:
    def __init__(self, root, identity):
        self.identity = identity
        self.signature = digest(identity)
        self.root = Path(root) / self.signature
        self.root.mkdir(parents=True, exist_ok=True)
        self.attempt = None

    def start_fresh(self):
        self.attempt = f"{time.time_ns():020d}_" + uuid.uuid4().hex
        atomic_json(self.root / 'active.json', {"schema": SCHEMA, "identity": self.signature,
                                               "attempt": self.attempt})

    def load(self):
        active = self.root / 'active.json'
        if not active.is_file():
            if list(self.root.glob('epoch_*.json')):
                raise ValueError('Missing active graph checkpoint session; restore a verified backup')
            from final.resume_compat import import_graph_fit
            return import_graph_fit(self)
        try:
            marker = json.loads(active.read_text(encoding='utf-8'))
            if marker['schema'] != SCHEMA or marker['identity'] != self.signature:
                raise ValueError('Graph checkpoint session identity mismatch')
            self.attempt = marker['attempt']
            if not isinstance(self.attempt, str) or not self.attempt.replace('_','').isalnum():
                raise ValueError('Invalid graph checkpoint session')
        except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError('Invalid active graph checkpoint session; restore a verified backup') from error
        records = sorted(self.root.glob('epoch_*_' + self.attempt + '_*.json'), reverse=True)
        for record in records:
            try:
                path = record.with_suffix('.pt')
                return load_checkpoint_file(path, self.signature), path
            except (OSError, ValueError, KeyError, TypeError, EOFError, RuntimeError, json.JSONDecodeError):
                continue
        if records:
            raise ValueError('No valid committed graph checkpoint; preserve files and restore a verified backup')
        return None, None

    def save(self, payload):
        if self.attempt is None:
            self.start_fresh()
        payload = safe(dict(payload, schema=SCHEMA, identity=self.identity, attempt=self.attempt))
        name = 'epoch_%06d_%s_%020d.pt' % (payload['epoch'], self.attempt, time.time_ns())
        path = self.root / name
        ensure_disk_space(path, tensor_bytes(payload) + 1024 * 1024)
        with atomic_output(path, expected_bytes=tensor_bytes(payload) + 1024 * 1024) as stream:
            torch.save(payload, stream)
        record = {"schema": SCHEMA, "file": name, "identity": self.signature,
                  "epoch": payload['epoch'], "finished": payload['finished'], "attempt": self.attempt,
                  "bytes": path.stat().st_size, "sha256": file_hash(path)}
        atomic_json(path.with_suffix('.json'), record)  # commit record published last
        atomic_json(self.root / 'latest.json', record)
        # Two complete generations suffice: each contains BOTH current and best states.
        records = sorted(self.root.glob('epoch_*_' + self.attempt + '_*.json'), reverse=True)
        for old in records[2:]:
            old.with_suffix('.pt').unlink(missing_ok=True)
            old.unlink(missing_ok=True)
        return path
