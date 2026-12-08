"""Share ONLY internal C/D stopping choices with identical development inputs.

Outer LOSO fits and their target-specific checkpoints remain independent.
The complete source identity, internal split, software and fit parameters key
the atomic record. Old choices are admitted only from a verified RunCache root.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from final import config as C, data as D, features as F, runtime as R


PATIENCE = 5
BATCH_SIZE = 256
SCHEMA = "shared-graph-epochs-v1"


def fit_parameters(quick=False):
    return dict(epochs=2 if quick else 30, bs=BATCH_SIZE, patience=PATIENCE,
                max_batches=20 if quick else 0)


_INPUT_HASHES = {}


def _prepared_content():
    """Hash the prepared bytes once per unchanged file stat within this process."""
    result = {}
    for name in F.CACHE_INPUTS:
        path = C.WORK / name
        if not path.is_file():
            result[name] = None
            continue
        before = path.stat()
        key = (str(path.resolve()), before.st_size, before.st_mtime_ns)
        if key not in _INPUT_HASHES:
            value = R.file_hash(path)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("Prepared input changed during shared epoch hashing")
            _INPUT_HASHES[key] = value
        result[name] = _INPUT_HASHES[key]
    return result


class SharedGraphEpochSelection:
    def __init__(self, cache, manifest, model_config, seed, hs, quick=False, resume=True):
        self.cache, self.manifest, self.resume = cache, manifest, resume
        self.published = False
        train, valid, excluded = (set(manifest[k]) for k in ("train_keys", "validation_keys", "excluded"))
        if (not train or not valid or train & valid or train & excluded or not valid <= excluded
                or manifest.get("train_years") != [2021, 2022] or manifest.get("validation_year") != 2023):
            raise ValueError("Shared stopping requires disjoint internal stations and 2021-2023 development only")
        self.maximum = fit_parameters(quick)["epochs"]
        self.identity = dict(schema=SCHEMA, context=cache.context,
                             internal_validation=manifest, model=model_config,
                             seed=int(seed), horizons=list(hs), params=fit_parameters(quick),
                             prepared_content=_prepared_content(),
                             software=dict(torch=str(torch.__version__).split("+", 1)[0],
                                           numpy=np.__version__, pandas=pd.__version__))
        self.path = C.RESULTS / "checkpoints" / "shared_graph_epochs" / (R.digest(self.identity) + ".json")

    def valid_selection(self, selection):
        try:
            return (type(selection["epochs"]) is int and 1 <= selection["epochs"] <= self.maximum
                    and R.digest(selection["internal_validation"]) == R.digest(self.manifest))
        except (KeyError, TypeError, ValueError):
            return False

    def load(self):
        if not self.resume or not self.path.is_file():
            return None
        try:
            if self.path.is_symlink() or self.path.stat().st_size > 2_000_000:
                raise ValueError("Invalid shared epoch record")
            record = json.loads(self.path.read_text(encoding="utf-8"))
            checksum = record.pop("sha256")
            if (checksum != R.digest(record) or record["schema"] != SCHEMA
                    or R.digest(record["identity"]) != R.digest(self.identity)
                    or not self.valid_selection(record["selection"])):
                raise ValueError("Shared epoch selection identity/checksum mismatch")
            print(f"reused shared {self.cache.context['model']} internal epochs={record['selection']['epochs']}", flush=True)
            return record["selection"]
        except (OSError, ValueError, KeyError, TypeError):
            print("invalid shared epoch record; verified selection required", flush=True)
            return None

    def save(self, selection, source):
        if not self.valid_selection(selection):
            raise ValueError("Shared epoch selection must match the internal split and epoch limit")
        if self.resume and self.load() is not None:
            return False
        record = dict(schema=SCHEMA, identity=self.identity, selection=selection, source=source)
        R.atomic_json(self.path, dict(record, sha256=R.digest(record)))
        self.published = True
        print(f"saved shared {self.cache.context['model']} internal epochs={selection['epochs']}; patience=5", flush=True)
        return True

    def import_existing(self, hs):
        """Read old/current per-target choices; never touch their files or predictions."""
        if not self.resume:
            return None
        from final.resume_compat import _matching_roots
        roots = [(self.cache.root, self.cache.signature), *_matching_roots(self.cache)]
        # Frozen outer rounds are only used to locate eligible stopping records.
        # Their concentration labels or scores are never read to choose epochs.
        rounds = D.rounds(self.cache.context["scheme"])
        for root, signature in roots:
            try:
                context = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
                if R.digest(context) != signature:
                    continue
            except (OSError, ValueError, TypeError):
                continue
            for held in rounds:
                unit = dict(held=sorted(held), h=None if self.cache.context["method"] != "optimized" else hs[0],
                            seed=self.identity["seed"])
                path = root / ("validation_" + R.digest(unit) + ".json")
                if not path.is_file() or path.is_symlink() or path.stat().st_size > 2_000_000:
                    continue
                try:
                    selection = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if self.valid_selection(selection) and self.legacy_fit_matches(selection, unit, context):
                    self.save(selection, dict(kind="verified-per-target-validation", signature=signature,
                                              unit=unit, file=path.name))
                    print("imported existing internal epoch choice from " + path.name, flush=True)
                    return selection
        return None

    def legacy_fit_matches(self, selection, unit, run_context):
        """Old selection metadata alone does not prove software/fit parameters.

        Require a finished, checksummed internal fit from the same reviewed
        run, with the selected best epoch and current model/software/parameters.
        """
        from final.graph_checkpoint import load_checkpoint_file
        if not self.valid_selection(selection):
            return False
        context = {k: v for k, v in run_context.items() if k not in ("code", "pipeline", "features")}
        context.update(unit, phase="val", stage="internal_validation")
        expected_params = dict(self.identity["params"], seed=self.identity["seed"])
        for record in sorted((C.RESULTS / "graph_training").glob("*/epoch_*.json")):
            try:
                commit = json.loads(record.read_text(encoding="utf-8"))
                if commit.get("finished") is not True:
                    continue
                payload = load_checkpoint_file(record.with_suffix('.pt'))
                identity = payload["identity"]
                if (identity.get("code") == run_context.get("code")
                        and R.digest(identity.get("context")) == R.digest(context)
                        and identity.get("software") == self.identity["software"]
                        and identity.get("model") == self.identity["model"]
                        and identity.get("params") == expected_params
                        and payload.get("best_ep", -1) + 1 == selection["epochs"]):
                    return True
            except (OSError, ValueError, KeyError, TypeError, EOFError, RuntimeError):
                continue
        return False
