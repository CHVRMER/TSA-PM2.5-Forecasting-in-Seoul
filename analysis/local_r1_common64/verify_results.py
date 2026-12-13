"""Verify the published three-experiment bundle and its canonical R1 references."""
from pathlib import Path
import argparse
import hashlib
import json


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def verify(bundle, repo):
    bundle, repo = Path(bundle).resolve(), Path(repo).resolve()
    manifest = json.loads((bundle / "publication_manifest.json").read_text(encoding="utf-8"))
    if manifest["model_source"] != "local_R1" or manifest["experiments"] != ["region_season_horizon", "ablation", "network_imbalance"]:
        raise ValueError("Unexpected result bundle identity")
    for item in manifest["files"]:
        path = bundle / item["path"]
        if path.is_symlink() or not path.resolve().is_relative_to(bundle):
            raise ValueError("Unsafe result path")
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            raise ValueError(f"Result checksum/size mismatch: {item['path']}")
    for item in manifest["canonical_R1_references"]:
        path = repo / item["path"]
        if not path.resolve().is_relative_to(repo) or sha(path) != item["sha256"]:
            raise ValueError(f"Canonical R1 reference mismatch: {item['path']}")
    return {"status": "verified", "model_source": "local_R1", "experiments": manifest["experiments"],
            "files": len(manifest["files"]), "canonical_R1_references": len(manifest["canonical_R1_references"]),
            "training_performed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundle = Path(__file__).resolve().parent
    parser.add_argument("--bundle", type=Path, default=bundle)
    parser.add_argument("--repo", type=Path, default=bundle.parents[1])
    args = parser.parse_args()
    print(json.dumps(verify(args.bundle, args.repo), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
