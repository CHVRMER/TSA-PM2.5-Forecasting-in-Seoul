"""Explicitly reviewed storage-only migrations, with no modification of source caches.

The registry is deliberately inert until its target code digest is filled after review.
Every context field other than the listed source-code/feature-source digests must match.
"""
import json
from pathlib import Path
import re

import pandas as pd


REGISTRY_PATH = Path(__file__).with_name("resume_compatibility.json")
_HEX = re.compile(r"[0-9a-f]{64}\Z")


def approved_sources():
    from final import runtime as R
    try:
        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        if (type(registry.get("schema_version")) is not int or registry["schema_version"] != 1
                or registry.get("target_code") != R.code_fingerprint()):
            return []
        records = registry["source_codes"]
        if not isinstance(records, list):
            return []
        accepted = []
        for record in records:
            source = record["feature_source"]
            if (not _HEX.fullmatch(record["code"]) or not _HEX.fullmatch(source["sha256"])
                    or type(source["size"]) is not int or source["size"] < 0):
                return []
            if "models" in record:
                models = record["models"]
                if (not isinstance(models, list) or not models
                        or any(model not in ("A", "B", "C", "D") for model in models)):
                    return []
            if "graph_fit_compatible" in record and type(record["graph_fit_compatible"]) is not bool:
                return []
            accepted.append(record)
        return accepted
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def legacy_feature_signature(record):
    from final import features as F
    source = record["feature_source"]
    return [str(Path(F.__file__).resolve()), source["size"], "sha256", source["sha256"]]


def _matching_roots(cache):
    from final import features as F, runtime as R
    sources = approved_sources()
    for record in sources:
        if "models" in record and cache.context.get("model") not in record["models"]:
            continue
        expected = {**cache.context, "code": record["code"],
                    "features": F.inputs_fingerprint(cache.context.get("method") == "optimized",
                                                       source_signature=legacy_feature_signature(record))}
        signature = R.digest(expected)
        root = cache.root.parent / signature[:20]
        if root == cache.root or not root.is_dir():
            continue
        try:
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            if R.digest(manifest) == signature:
                yield root, signature
        except (OSError, ValueError, TypeError):
            continue


def _valid_predictions(frame, context, unit):
    required = {"station_key", "time_kst", "h", "model", "y_hat", "setting", "scheme",
                "phase", "scenario", "seed", "protocol_version"}
    if frame.empty or not required.issubset(frame.columns):
        return False
    keys = ["station_key", "time_kst", "h", "model", "seed"]
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        return False
    if set(frame.station_key.astype(str)) != set(unit["held"]):
        return False
    hs = context["horizons"] if unit["h"] is None else [unit["h"]]
    if set(frame.h) != set(hs):
        return False
    expected = {key: context[key] for key in ("setting", "scheme", "scenario")}
    expected.update(phase=unit["phase"], seed=unit["seed"], protocol_version=context["pipeline"])
    if any(not frame[key].eq(value).all() for key, value in expected.items()):
        return False
    models = {"B": {"B_lgbm"}, "C": {"C_gcngru"}, "D": {"D_dcrnn"}}
    if context["model"] == "A":
        allowed = {"A_idw", "A_persist"}
        if context.get("a_extended"):
            allowed.update(("A_kriging", "A_sarima_idw"))
    else:
        allowed = models.get(context["model"], set())
    return bool(allowed) and set(frame.model).issubset(allowed)


def _copy_exact(source, destination, expected_hash):
    from final import runtime as R
    with R.atomic_output(destination, expected_bytes=source.stat().st_size) as output:
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                output.write(chunk)
        # A source still being written is never accepted, even if its first read was valid.
        if R.file_hash(source) != expected_hash:
            raise ValueError("Legacy checkpoint changed during import")
        output.flush()
        if R.file_hash(output.path) != expected_hash:
            raise ValueError("Checkpoint copy digest mismatch")


def import_completed_unit(cache, unit):
    from final import runtime as R
    if not cache.resume:
        return None
    for root, signature in _matching_roots(cache):
        stem = root / R.digest(unit)
        metadata, prediction = stem.with_suffix(".json"), stem.with_suffix(".parquet")
        try:
            info = json.loads(metadata.read_text(encoding="utf-8"))
            if (info["signature"] != signature or R.digest(info["unit"]) != R.digest(unit)
                    or type(info["rows"]) is not int or info["rows"] <= 0
                    or info["sha256"] != R.file_hash(prediction)):
                continue
            frame = pd.read_parquet(prediction)
            if len(frame) != info["rows"] or not _valid_predictions(frame, cache.context, unit):
                continue
            destination = cache.path(unit)
            _copy_exact(prediction, destination.with_suffix(".parquet"), info["sha256"])
            R.atomic_json(destination.with_suffix(".json"), {**info, "signature": cache.signature})
            return frame, info.get("details", {})
        except (OSError, ValueError, KeyError, TypeError, EOFError, AttributeError):
            continue
    return None


def _positive_int(value, maximum):
    return type(value) is int and 1 <= value <= maximum


def valid_validation(selection, context, unit):
    """Check stopping parameters and recompute the small internal split manifest."""
    from final import data as D, features as F, runtime as R
    try:
        if context["model"] == "B":
            hs = context["horizons"] if unit["h"] is None else [unit["h"]]
            rounds = selection["rounds"]
            if (set(rounds) != {str(h) for h in hs}
                    or any(not _positive_int(v, 200 if context["quick"] else 2000) for v in rounds.values())):
                return False
        elif context["model"] in ("C", "D"):
            if not _positive_int(selection["epochs"], 2 if context["quick"] else 30):
                return False
        else:
            return False
        held = unit["held"]
        master = F.master()
        final_targets = set(master.loc[master.is_target, "station_key"])
        training = F.train_targets(held)
        subset = training[:15] if context["quick"] else training
        candidates = sorted(set(subset) - final_targets - set(held))
        inner = D.internal_validation_keys(held, candidates)
        expected = {"train_keys": sorted(set(candidates) - set(inner)), "validation_keys": inner,
                    "excluded": sorted(final_targets | set(held) | set(inner)),
                    "train_years": [2021, 2022], "validation_year": 2023}
        return (bool(expected["train_keys"]) and bool(inner)
                and R.digest(selection["internal_validation"]) == R.digest(expected))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def import_validation(cache, unit, destination):
    from final import runtime as R
    if not cache.resume:
        return False
    for root, _ in _matching_roots(cache):
        source = root / ("validation_" + R.digest(unit) + ".json")
        try:
            content = source.read_bytes()
            if not valid_validation(json.loads(content), cache.context, unit):
                continue
            _copy_exact(source, destination, R.hashlib.sha256(content).hexdigest())
            return True
        except (OSError, ValueError, KeyError, TypeError, EOFError):
            continue
    return False


def compatible_feature_dir(method, k, extra, optimized=False, tag=None, horizon=None):
    """Return an existing exact-input legacy namespace; never create or copy features."""
    from final import config as C, features as F
    if optimized != (method == "optimized"):
        return None
    if not all((C.WORK / name).is_file() for name in ("panel.npz", "stations_master.parquet", "pairs_kr.parquet")):
        return None
    if optimized and (not (C.RESULTS / "optimal_groups.parquet").is_file()
                      or not isinstance(extra, dict) or not extra.get("rule")):
        return None
    hz = ("all" if horizon is None else str(horizon)) if optimized else "shared"
    for record in approved_sources():
        fingerprint = F.inputs_fingerprint(optimized, extra, source_signature=legacy_feature_signature(record))
        directory = C.WORK / "features" / f"{tag or method}_k{k}_h{hz}_{fingerprint}"
        if directory.is_dir():
            return directory
    return None


def compatible_graph_codes(kind):
    """Exact reviewed source digests only; A/B-only approvals never admit graph states."""
    from final import runtime as R
    codes = {R.code_fingerprint()}
    if kind not in ("C", "D"):
        return codes
    for record in approved_sources():
        if record.get("graph_fit_compatible") is True and kind in record.get("models", ()):
            codes.add(record["code"])
    return codes


def import_graph_fit(store):
    """Copy a reviewed old fit to a new identity; keep original epoch bytes intact.

    Only the explicitly approved CODE field may differ. Tensor/sample hashes,
    held-out target, internal/outer role, phase, model, seed, all fit parameters,
    software, panel, coordinates and time axis must match exactly.
    """
    from final import config as C, runtime as R
    from final.graph_checkpoint import EpochStore, load_checkpoint_file
    identity = store.identity
    if identity.get("code") != R.code_fingerprint():
        return None, None
    kind = identity.get("model", {}).get("kind")
    for code in sorted(compatible_graph_codes(kind) - {identity["code"]}):
        legacy_identity = dict(identity, code=code)
        legacy_root = store.root.parent / R.digest(legacy_identity)
        if not legacy_root.is_dir():
            continue
        legacy = EpochStore(store.root.parent, legacy_identity)
        payload, source = legacy.load()
        if payload is None:
            continue
        if payload["identity"] != legacy_identity:
            raise ValueError("Reviewed graph checkpoint still requires exact fit identity")
        path = store.save(dict(payload, migration_from=dict(code=code, identity=legacy.signature,
                                                            file=source.name)))
        restored = load_checkpoint_file(path, store.signature)
        audit = C.RESULTS / "reports" / "checkpoint_migrations" / (store.signature + ".json")
        R.atomic_json(audit, dict(schema="reviewed-graph-fit-migration-v1", source_identity=legacy.signature,
                                  source_sha256=R.file_hash(source), target_identity=store.signature,
                                  target_sha256=R.file_hash(path), target_code=identity["code"]))
        print("imported reviewed graph checkpoint; completed epoch=" + str(restored["epoch"]), flush=True)
        return restored, path
    return None, None
