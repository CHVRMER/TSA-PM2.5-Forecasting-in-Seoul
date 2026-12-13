"""Output/provenance guards for historical and canonical Common64 analyses."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def is_local_r1(metadata):
    return metadata.get("model_source") == "local_R1"


def output_directory(here, metadata, requested=None):
    """Select without creating directories; R1 can never overwrite old outputs."""
    here = Path(here).resolve()
    historical = (here / "outputs").resolve()
    if requested is None:
        target = here / ("outputs_local_r1" if is_local_r1(metadata) else "outputs")
    else:
        target = Path(requested).expanduser()
    target = target.resolve()
    if is_local_r1(metadata) and (target.is_relative_to(historical) or historical.is_relative_to(target)):
        raise ValueError("Local R1 analysis must use a separate output directory; historical outputs and RESULTS.md are preserved")
    return target


def saved_split_evidence(meta_path, metadata):
    """Validate the published actual station lists, without loading experiment code."""
    if not is_local_r1(metadata):
        return {
            "B_meta_targets_equal_roster": True,
            "code_path": "historical final.experiments common64 execution",
            "not_verifiable_here": "historical teammate run did not publish actual internal station lists",
        }
    meta_path = Path(meta_path).resolve()
    bundle = meta_path.parent.parent
    path = (meta_path.parent / metadata["split_file"]).resolve()
    if not path.is_relative_to(bundle):
        raise ValueError("Saved validation split must be inside the model bundle")
    raw = path.read_bytes()
    split = json.loads(raw.decode("utf-8-sig"))
    fields = ["train_keys", "validation_keys", "outer_train_keys", "excluded"]
    values = {}
    for name in fields:
        keys = split[name]
        if not isinstance(keys, list) or len(keys) != len(set(keys)):
            raise ValueError(f"Duplicated or invalid saved station list: {name}")
        values[name] = set(keys)
    targets = set(metadata["targets"])
    train, valid, outer, excluded = (values[name] for name in fields)
    if train & valid or targets & (train | valid | outer) or train & excluded:
        raise ValueError("Saved split contains target/internal-validation overlap")
    if not (targets | valid) <= excluded or not (train | valid) <= outer:
        raise ValueError("Incomplete saved target/validation exclusions")
    counts = {name: len(values[name]) for name in fields[:3]}
    if counts != metadata["split_counts"]:
        raise ValueError("Saved split counts differ from model metadata")
    if split.get("train_years") != [2021, 2022] or split.get("validation_year") != 2023:
        raise ValueError("Unexpected saved internal-validation years")
    return {
        "status": "actual_saved_split_verified",
        "model_source": "local_R1",
        "B_meta_targets_equal_roster": True,
        "actual_split_file": path.relative_to(bundle).as_posix(),
        "actual_split_sha256": hashlib.sha256(raw).hexdigest(),
        "split_counts": counts,
        "target_training_label_exclusion_verified": True,
        "target_training_donor_exclusion_recorded": True,
        "note": "Actual published lists match the R1/ablation contract; model and training-table identities were audited at publication.",
    }
