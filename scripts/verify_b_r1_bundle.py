"""Verify the published canonical Common64 R1 artifacts without training."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def verify(root):
    root = Path(root).resolve()
    manifest = load(root / "bundle_manifest.json")
    if manifest.get("model_source") != "local_R1":
        raise ValueError("Expected the canonical local_R1 publication")
    checked = []
    for item in manifest["files"]:
        path = root / item["path"]
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Unsafe published file path: {item['path']}")
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            raise ValueError(f"Published file checksum/size mismatch: {item['path']}")
        checked.append(item["path"])
    if len(checked) != len(set(checked)):
        raise ValueError("Duplicate manifest file paths")
    expected = set(checked) | {"bundle_manifest.json"}
    actual = {str(p.relative_to(root)).replace("\\", "/") for p in root.rglob("*") if p.is_file()}
    if expected != actual:
        raise ValueError(f"Unexpected/missing bundle files: {sorted(expected ^ actual)}")
    meta = load(root / "final/meta.json")
    parent = load(root / "evidence/ablation_reference_contract.json")
    split = load(root / "evidence/internal_validation_split.json")
    if split != parent["split"] or meta["parent_contract_id"] != parent["contract_id"]:
        raise ValueError("R1 metadata/split differs from the ablation reference contract")
    if len(meta["targets"]) != 64 or set(meta["targets"]) != set(parent["targets"]):
        raise ValueError("R1 target roster mismatch")
    targets = set(meta["targets"])
    for field in ("train_keys", "validation_keys", "outer_train_keys"):
        if targets & set(split[field]):
            raise ValueError(f"Evaluation target leaked into {field}")
    if set(split["train_keys"]) & set(split["validation_keys"]):
        raise ValueError("Internal training and validation station lists overlap")
    for h in (0, 3, 6, 12):
        directory = root / "checkpoints" / f"h{h}"
        selection = load(directory / "tuning/selection.json")
        complete = load(directory / "final/complete.json")
        info = meta["horizons"][str(h)]
        final_hash = sha(root / "final" / f"booster_h{h}.txt")
        if (selection["best_iteration"] != info["best_iteration"]
                or info["num_iterations"] != max(1, int(selection["best_iteration"] * parent["final_multiplier"]))
                or complete["tree_count"] != info["num_iterations"]
                or complete["model_sha256"] != final_hash
                or info["model_sha256"] != final_hash
                or sha(directory / "final/model.txt") != final_hash):
            raise ValueError(f"R1 selected rounds/final model identity differs: h={h}")
    return {"status": "verified", "model_source": "local_R1", "files": len(checked),
            "parent_contract_id": parent["contract_id"], "split_counts": meta["split_counts"],
            "horizons": [0, 3, 6, 12], "training_performed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parents[1] / "models/b_wind_k64_common64")
    args = parser.parse_args()
    print(json.dumps(verify(args.bundle), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
