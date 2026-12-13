"""Iteration-level LightGBM checkpoints for the isolated 64-site ablation runner.

Completed fits are reused exactly. Interrupted fits continue from the latest valid
model and restored early-stopping state through LightGBM's ``init_model`` API.
LightGBM does not serialize all internal random-generator state in its text model:
warm continuation must NOT be described as bit-for-bit replay of an uninterrupted
stochastic fit. Every warm continuation is recorded in the returned metadata.

The caller's identity must include prepared-input and ordered-row identities.
This module additionally fixes parameters, labels, feature/category schema,
validation labels/stations, library version and the early-stopping contract.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import time
import uuid

import lightgbm as lgb
import numpy as np
import pandas as pd

from final.runtime import atomic_bytes, atomic_json, digest, ensure_disk_space, file_hash


CHECKPOINT_VERSION = "lgbm-ablation-tree-resume-v1"


class CheckpointMismatch(ValueError):
    """Existing fit artifacts do not match the requested scientific contract."""


class _EarlyStopped(Exception):
    pass


def _normal(value):
    return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str))


def _array_hash(value):
    value = np.ascontiguousarray(np.asarray(value, dtype=np.float64))
    return hashlib.sha256(value.tobytes()).hexdigest()


def _schema(frame, feature_names=None, categorical_feature="auto"):
    if not isinstance(frame, pd.DataFrame):
        if feature_names is None:
            raise TypeError("Numeric/Sequence input requires explicit feature_names")
        names = [str(x) for x in feature_names]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate feature names")
        categories = [] if categorical_feature == "auto" else list(categorical_feature)
        return [{"name": name, "dtype": "numeric_sequence", "categorical": name in categories or i in categories}
                for i, name in enumerate(names)]
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate feature names")
    result = []
    for name, dtype in frame.dtypes.items():
        item = {"name": str(name), "dtype": str(dtype)}
        if isinstance(dtype, pd.CategoricalDtype):
            item.update(categories=_normal(dtype.categories.tolist()), ordered=dtype.ordered)
        result.append(item)
    return result


class _StreamingDataset(lgb.Dataset):
    """Bounded-memory init_model scores for LightGBM Sequence input.

    LightGBM 4.x supports Sequence during bin construction but its generic
    predictor does not accept a Sequence object. The Dataset extension below
    preserves the ordinary init_model/BoosterMerge path while predicting only
    small raw slices to initialize continuation scores. No C API is replaced.
    """

    def _set_init_score_by_predictor(self, predictor, data, used_indices):
        if predictor is None or not isinstance(data, lgb.Sequence):
            return super()._set_init_score_by_predictor(predictor, data, used_indices)
        if predictor.num_class != 1:
            raise ValueError("Streaming checkpoint continuation supports scalar regression only")
        scores = np.empty(len(data), dtype=np.float64)
        step = min(8192, max(1, int(getattr(data, "batch_size", 4096))))
        for start in range(0, len(data), step):
            stop = min(start + step, len(data))
            scores[start:stop] = predictor.predict(data=np.asarray(data[start:stop]), raw_score=True).ravel()
        if used_indices is not None:
            scores = scores[np.asarray(used_indices)]
        self.set_init_score(scores)
        return self


def _alive(pid):
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            # Access denied or an unfamiliar failure must not authorize removing
            # the lock of a potentially live process. ERROR_INVALID_PARAMETER
            # is the usual result for a process id which no longer exists.
            return int(kernel.GetLastError()) != 87
        try:
            status = ctypes.c_ulong()
            return not kernel.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(status)) or status.value == 259
        finally:
            kernel.CloseHandle(ctypes.c_void_p(handle))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextmanager
def _fit_lock(root):
    path = root / "fit.lock.json"
    token = uuid.uuid4().hex
    entry = {"pid": os.getpid(), "host": socket.gethostname(), "token": token, "started_unix": time.time()}
    root.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                raise RuntimeError(f"Unreadable fit lock; inspect before retrying: {path}") from error
            if old.get("host") != socket.gethostname() or _alive(int(old.get("pid", -1))):
                raise RuntimeError(f"A fit may already be running; not starting another: {path}")
            path.unlink()  # A dead process on this host; only this exact small lock is removed.
        else:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(entry, stream)
                stream.flush()
                os.fsync(stream.fileno())
            break
    else:
        raise RuntimeError(f"Could not acquire fit lock: {path}")
    try:
        yield
    finally:
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("token") == token:
                path.unlink()
        except (OSError, ValueError):
            pass


def _load_model(path):
    # model_file can fail on Windows Unicode paths in some LightGBM versions.
    return lgb.Booster(model_str=Path(path).read_text(encoding="utf-8"))


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _validate_model(model, state, identity_digest):
    if state.get("identity_digest") != identity_digest:
        raise CheckpointMismatch("Checkpoint fit identity differs; use a separate results directory")
    if model.feature_name() != state["feature_names"]:
        raise CheckpointMismatch("Checkpoint feature order differs")
    if int(model.current_iteration()) != int(state["tree_count"]):
        raise CheckpointMismatch("Checkpoint tree count differs from its metadata")
    if state["rounds_completed"] < 1 or state["rounds_completed"] < state["tree_count"]:
        raise CheckpointMismatch("Invalid checkpoint iteration metadata")


def _restore(root, identity_digest):
    pointer = root / "checkpoints" / "latest.json"
    if not pointer.exists():
        return None
    entry = _read_json(pointer)
    generation = str(entry.get("generation", ""))
    if not generation or Path(generation).name != generation:
        raise CheckpointMismatch("Unsafe checkpoint generation name")
    parent = pointer.parent
    model_path, state_path = parent / (generation + ".model.txt"), parent / (generation + ".state.json")
    if file_hash(state_path) != entry["state_sha256"] or file_hash(model_path) != entry["model_sha256"]:
        raise CheckpointMismatch("Checkpoint checksum mismatch; no checkpoint was overwritten")
    state = _read_json(state_path)
    if state.get("model_sha256") != entry["model_sha256"]:
        raise CheckpointMismatch("Checkpoint model/state checksum mismatch")
    model = _load_model(model_path)
    _validate_model(model, state, identity_digest)
    return model, state


class _CheckpointCallback:
    order = 20
    before_iteration = False

    def __init__(self, root, state, checkpoint_every, progress_every, patience, tuning):
        self.root, self.state = root, state
        self.checkpoint_every, self.progress_every = checkpoint_every, progress_every
        self.patience, self.tuning = patience, tuning
        self.start_round = int(state["rounds_completed"])
        self.model = None
        self.last_saved_round = self.start_round

    def snapshot(self):
        if self.model is None or self.state["rounds_completed"] < 1:
            return
        if self.model.current_iteration() != self.state["tree_count"]:
            return  # A native update/metric failed before a complete callback boundary.
        checkpoint_dir = self.root / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        generation = f"iter{self.state['rounds_completed']:06d}_{uuid.uuid4().hex[:12]}"
        model_path = checkpoint_dir / (generation + ".model.txt")
        state_path = checkpoint_dir / (generation + ".state.json")
        content = self.model.model_to_string(num_iteration=-1).encode("utf-8")
        ensure_disk_space(model_path, len(content) + 128 * 1024)
        atomic_bytes(model_path, content)
        saved = {**self.state, "model_sha256": hashlib.sha256(content).hexdigest(), "saved_unix": time.time()}
        atomic_json(state_path, saved)
        atomic_json(checkpoint_dir / "latest.json", {"generation": generation,
                    "model_sha256": saved["model_sha256"], "state_sha256": file_hash(state_path)})
        self.last_saved_round = self.state["rounds_completed"]
        # Keep two immutable generations. Each name is checked within this exact folder.
        states = sorted(checkpoint_dir.glob("iter*.state.json"), key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for old_state in states[2:]:
            stem = old_state.name[:-len(".state.json")]
            if stem == generation or old_state.is_symlink() or old_state.resolve().parent != checkpoint_dir.resolve():
                continue
            old_model = checkpoint_dir / (stem + ".model.txt")
            try:
                old_state.unlink()
                if not old_model.is_symlink() and old_model.resolve().parent == checkpoint_dir.resolve():
                    old_model.unlink(missing_ok=True)
            except OSError:
                pass  # Reclamation is optional; never hide a valid checkpoint.

    def __call__(self, env):
        self.model = env.model
        current = self.start_round + (int(env.iteration) - int(env.begin_iteration)) + 1
        self.state.update(rounds_completed=current, tree_count=int(env.model.current_iteration()))
        if self.tuning:
            metrics = [x for x in env.evaluation_result_list if x[1] == "station_equal_mae"]
            if len(metrics) != 1 or not np.isfinite(metrics[0][2]):
                raise ValueError("Need exactly one finite station_equal_mae validation metric")
            score = float(metrics[0][2])
            self.state["last_score"] = score
            if self.state["best_score"] is None or score < self.state["best_score"]:
                self.state.update(best_score=score, best_iteration=current,
                                  best_tree_count=int(env.model.current_iteration()))
        if current % self.checkpoint_every == 0:
            self.snapshot()
        if self.progress_every and (current % self.progress_every == 0 or current == 1):
            suffix = f" best={self.state['best_iteration']} MAE={self.state['best_score']:.6f}" if self.tuning else ""
            print(f"LightGBM {self.root.name}: iteration {current}/{self.state['total_rounds']}{suffix}", flush=True)
        if self.tuning and current - int(self.state["best_iteration"]) >= self.patience:
            self.state["stop_reason"] = "early_stopping"
            self.snapshot()
            raise _EarlyStopped()


def fit_checked(trainX, trainY, params, fit_dir, identity, total_rounds,
                valid_X=None, valid_y=None, valid_stations=None, patience=100,
                checkpoint_every=25, resume=True, progress_every=25,
                feature_names=None, categorical_feature="auto"):
    """Train/reuse/resume one fit, returning ``(Booster, metadata)``.

    Supply input-content and ordered sample-key fingerprints in ``identity``.
    Checkpointing does not change an uninterrupted fit's training parameters.
    ``info['resumed']`` marks stochastic warm continuations, whose exact RNG
    trajectory can differ from a never-interrupted fit.
    """
    total_rounds, checkpoint_every, patience = int(total_rounds), int(checkpoint_every), int(patience)
    if min(total_rounds, checkpoint_every, patience) < 1:
        raise ValueError("total_rounds, checkpoint_every and patience must be positive")
    root = Path(fit_dir).resolve()
    trainY = np.asarray(trainY, dtype=np.float64)
    if len(trainX) != len(trainY) or not len(trainY) or not np.isfinite(trainY).all():
        raise ValueError("Training labels must be finite, nonempty and aligned")
    features = _schema(trainX, feature_names, categorical_feature)
    tuning = valid_X is not None
    if tuning:
        if valid_y is None or valid_stations is None:
            raise ValueError("Validation input requires labels and station identities")
        valid_y = np.asarray(valid_y, dtype=np.float64)
        valid_stations = np.asarray(valid_stations).astype(str)
        if _schema(valid_X, feature_names, categorical_feature) != features or not len(valid_y) or not np.isfinite(valid_y).all():
            raise ValueError("Validation feature/category schema or labels differ")
        if len(valid_X) != len(valid_y) or len(valid_y) != len(valid_stations):
            raise ValueError("Validation labels/stations must align")
    elif valid_y is not None or valid_stations is not None:
        raise ValueError("Validation labels/stations supplied without validation input")
    contract = _normal({"version": CHECKPOINT_VERSION, "identity": identity, "params": params,
                        "lightgbm": lgb.__version__, "features": features,
                        "categorical_feature": categorical_feature,
                        "n_train": len(trainY), "train_y_sha256": _array_hash(trainY),
                        "n_validation": len(valid_y) if tuning else 0,
                        "valid_y_sha256": _array_hash(valid_y) if tuning else None,
                        "valid_station_digest": digest(valid_stations.tolist()) if tuning else None,
                        "total_rounds": total_rounds, "patience": patience if tuning else None,
                        "metric": "station_equal_mae_clipped_at_zero" if tuning else None})
    contract_digest = digest(contract)
    ensure_disk_space(root)
    with _fit_lock(root):
        contract_path = root / "contract.json"
        if contract_path.exists():
            if digest(_read_json(contract_path)) != contract_digest:
                raise CheckpointMismatch(f"Fit identity changed: {root}; use a new fit directory")
        else:
            atomic_json(contract_path, contract)
        complete = root / "complete.json"
        if complete.exists():
            info = _read_json(complete)
            model_path = root / "model.txt"
            if info.get("identity_digest") != contract_digest or info.get("model_sha256") != file_hash(model_path):
                raise CheckpointMismatch("Completed model checksum/identity differs")
            booster = _load_model(model_path)
            _validate_model(booster, info, contract_digest)
            booster.best_iteration = int(info.get("best_tree_count") or info["tree_count"])
            return booster, {**info, "reused": True}
        replay_events = []
        checkpoint_dir = root / "checkpoints"
        if not resume and checkpoint_dir.exists():
            # Replay is for the interrupted fit only. Archive its own partial
            # generations rather than mixing them with the fresh fit or deleting
            # user results. All resolved paths must remain inside this fit.
            if checkpoint_dir.is_symlink() or checkpoint_dir.resolve().parent != root:
                raise CheckpointMismatch("Unsafe checkpoint folder; replay refused")
            history = root / "replay_history"
            if history.exists() and (history.is_symlink() or history.resolve().parent != root):
                raise CheckpointMismatch("Unsafe replay history folder")
            history.mkdir(exist_ok=True)
            destination = history / ("replay_" + uuid.uuid4().hex)
            if destination.resolve().parent != history.resolve() or destination.exists():
                raise CheckpointMismatch("Unsafe replay destination")
            checkpoint_dir.rename(destination)
            replay_events.append({"replayed_unix": time.time(), "archived_checkpoint_dir": str(destination.relative_to(root)),
                                  "reason": "resume=False: restart interrupted fit for native RNG replay"})
            print(f"Replaying interrupted LightGBM fit {root.name} from iteration 0; partial checkpoints archived", flush=True)
        restored = _restore(root, contract_digest) if resume else None
        if restored:
            init_model, state = restored
            state["resume_events"].append({"resumed_unix": time.time(), "from_iteration": state["rounds_completed"],
                                           "from_trees": state["tree_count"], "method": "LightGBM.init_model"})
            state["resumed"] = True
            print(f"Resuming LightGBM {root.name} from iteration {state['rounds_completed']} "
                  f"(trees={state['tree_count']}, best={state['best_iteration']})", flush=True)
        else:
            init_model = None
            state = {"identity_digest": contract_digest, "feature_names": [x["name"] for x in features],
                     "rounds_completed": 0, "tree_count": 0, "total_rounds": total_rounds,
                     "best_iteration": 0, "best_tree_count": 0, "best_score": None,
                     "resumed": False, "resume_events": [], "bitwise_resume_guaranteed": False,
                     "replay_events": replay_events, "replayed": bool(replay_events),
                     "resume_limitation": "Text Booster checkpoints do not serialize every internal RNG state; warm continuation is not guaranteed bitwise identical to uninterrupted stochastic training.",
                     "started_unix": time.time(), "stop_reason": None}
        callback = _CheckpointCallback(root, state, checkpoint_every, int(progress_every), patience, tuning)
        remaining = max(0, total_rounds - int(state["rounds_completed"]))
        already_stopped = tuning and state["best_iteration"] > 0 and state["rounds_completed"] - state["best_iteration"] >= patience
        booster = init_model
        if remaining and not already_stopped:
            names = [x["name"] for x in features]
            data = _StreamingDataset(trainX, label=trainY, free_raw_data=False,
                                     feature_name=names, categorical_feature=categorical_feature)
            valid_data = _StreamingDataset(valid_X, label=valid_y, reference=data, free_raw_data=False,
                                           feature_name=names, categorical_feature=categorical_feature) if tuning else None
            if tuning:
                _, inv = np.unique(valid_stations, return_inverse=True)
                counts = np.bincount(inv)

                def feval(predictions, dataset):
                    errors = np.abs(np.maximum(predictions, 0) - dataset.get_label())
                    score = np.mean(np.bincount(inv, weights=errors) / counts)
                    return "station_equal_mae", float(score), False
            else:
                feval = None

            def disk_guard(env):
                ensure_disk_space(root)

            disk_guard.order, disk_guard.before_iteration = 0, True
            train_params = dict(params)
            if tuning:
                train_params["metric"] = "None"
            try:
                booster = lgb.train(train_params, data, num_boost_round=remaining,
                                    valid_sets=[valid_data] if tuning else None,
                                    feval=feval, init_model=init_model,
                                    callbacks=[disk_guard, callback], keep_training_booster=True)
            except _EarlyStopped:
                booster = callback.model
            except BaseException:
                # Ctrl+C flushes the most recent fully evaluated iteration when safe.
                # A killed process resumes the last atomically committed interval.
                try:
                    callback.snapshot()
                except BaseException as save_error:
                    print(f"Could not flush a newer checkpoint; previous committed checkpoint remains: {save_error}", flush=True)
                raise
        if booster is None:
            raise RuntimeError("No trained Booster available")
        state["tree_count"] = int(booster.current_iteration())
        state["stop_reason"] = state.get("stop_reason") or ("early_stopping" if already_stopped else "max_rounds")
        if not tuning:
            state.update(best_iteration=int(state["rounds_completed"]), best_tree_count=state["tree_count"])
        callback.model = booster
        callback.snapshot()
        content = booster.model_to_string(num_iteration=-1).encode("utf-8")
        atomic_bytes(root / "model.txt", content)
        info = {**state, "completed": True, "status": "complete", "reused": False,
                "model_sha256": hashlib.sha256(content).hexdigest(), "completed_unix": time.time(),
                "model_file": "model.txt", "lightgbm": lgb.__version__}
        atomic_json(complete, info)
        booster.best_iteration = int(info["best_tree_count"] or info["tree_count"])
        booster.free_dataset()
        return booster, info
