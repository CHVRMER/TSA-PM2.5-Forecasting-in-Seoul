"""Reaggregate saved R1 predictions against the saved main baseline; no fitting."""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
DEFAULT_PROJECT = HERE.parents[2]
DEFAULT_WORK = Path(os.environ.get("TSA_WORK", DEFAULT_PROJECT / "work/asos_final_v3_20261206"))
DEFAULT_BASELINE = HERE.parent / "shared/LocalFull50km_IDW_SpatialPersistence_Final64.parquet"
DEFAULT_ROSTER = HERE.parent / "shared/Evaluation_Targets64_v3_20261213.zip"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def historical_snapshot(project):
    paths = [project / "analysis/targets64_region_season_h/RESULTS.md",
             project / "docs/RESULTS_COMMON64_20261213.md"]
    for folder in (project / "analysis/targets64_region_season_h/outputs", project / "docs/common64_tables"):
        paths.extend(p for p in folder.rglob("*") if p.is_file())
    return {p.relative_to(project).as_posix(): sha(p) for p in sorted(paths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--roster-zip", type=Path, default=DEFAULT_ROSTER)
    parser.add_argument("--results", type=Path, default=DEFAULT_PROJECT / "work/local_r1_region_recomputed")
    args = parser.parse_args()
    project, work, baseline, results = (p.resolve() for p in (args.project, args.work, args.baseline, args.results))
    published = HERE / "results"
    if results.is_relative_to(published) or published.is_relative_to(results):
        raise ValueError("Published results are immutable; use a separate --results directory")
    old = project / "analysis/targets64_region_season_h"
    if results.is_relative_to(old) or old.is_relative_to(results):
        raise ValueError("Use a separate results directory; never overwrite historical analysis")
    if not work.is_dir() or not (work / "panel.npz").is_file():
        raise ValueError("Existing prepared PM inputs are required; this script does not prepare or train")
    meta_path = project / "models/b_wind_k64_common64/final/meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("model_source") != "local_R1" or meta.get("input_encoding") != "numeric_codes":
        raise ValueError("The published canonical local R1 is required")
    baseline_marker = json.loads(baseline.with_suffix(".complete.json").read_text(encoding="utf-8"))
    if (sha(baseline) != baseline_marker["sha256"] or baseline_marker["rows"] != 749120
            or set(baseline_marker["targets"]) != set(meta["targets"])):
        raise ValueError("Saved main baseline identity differs from final64")
    if meta["predictions_sha256"] != sha(meta_path.parent / "predictions.parquet"):
        raise ValueError("Published R1 predictions changed")
    for h, info in meta["horizons"].items():
        if info["model_sha256"] != sha(meta_path.parent / f"booster_h{h}.txt"):
            raise ValueError(f"Published R1 final model differs: h={h}")
    identity = {"version": "local-r1-region-season-h-v1", "model_source": "local_R1",
                "model_metadata_sha256": sha(meta_path), "predictions_sha256": meta["predictions_sha256"],
                "baseline_sha256": baseline_marker["sha256"], "panel_sha256": sha(work / "panel.npz"),
                "roster_zip_sha256": sha(args.roster_zip),
                "analysis_code": {p.name: sha(p) for p in sorted((HERE / "analysis_code").glob("*.py"))}}
    before = historical_snapshot(project)
    completion = results / "metrics_complete.json"
    if completion.is_file():
        saved = json.loads(completion.read_text(encoding="utf-8"))
        if saved["identity"] != identity:
            raise ValueError("Completed analysis identity differs; select a new results directory")
        for name, check in saved["output_sha256"].items():
            if sha(results / name) != check:
                raise ValueError(f"Completed analysis output changed: {name}")
        print(json.dumps({"status": "reused_metrics", "results": str(results)}, ensure_ascii=False))
        return
    results.mkdir(parents=True, exist_ok=True)
    dump(results / "historical_snapshot_before.json", before)
    dump(results / "run_identity.json", identity)
    os.environ["TSA_WORK"] = str(work)
    os.environ["TSA_HORIZONS"] = "0,3,6,12"
    os.environ["TSA_ANALYSIS_PROJECT"] = str(project)
    os.environ["TSA_ANALYSIS_BASELINE"] = str(baseline)
    for variable in ("TSA_DATA", "TSA_ASOS", "TSA_ASOS_META", "TSA_COHORT"):
        os.environ.pop(variable, None)
    code = HERE / "analysis_code"
    sys.path.insert(0, str(code))
    spec = importlib.util.spec_from_file_location("r1_region_analysis", code / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    started = time.monotonic()
    original_args = sys.argv
    sys.argv = [str(code / "run.py"), "--roster-zip", str(args.roster_zip), "--out-dir", str(results)]
    print("Analyzing saved local R1 against saved IDW/spatial persistence; no training.", flush=True)
    try:
        module.main()
    finally:
        sys.argv = original_args
    after = historical_snapshot(project)
    if after != before:
        raise RuntimeError("Historical results changed unexpectedly")
    if sha(baseline) != identity["baseline_sha256"] or sha(meta_path) != identity["model_metadata_sha256"]:
        raise RuntimeError("Read-only source changed during analysis")
    dump(results / "historical_preservation_audit.json", {"status": "verified", "files_checked": len(before),
         "all_original_hashes_unchanged": True, "baseline_unchanged": True, "model_metadata_unchanged": True,
         "model_training_performed": False})
    files = {p.name: sha(p) for p in results.iterdir() if p.is_file() and p.name != "metrics_complete.json"}
    dump(completion, {"status": "metrics_complete", "identity": identity, "seconds": time.monotonic()-started,
                      "output_sha256": files, "model_training_performed": False})
    print(json.dumps({"status": "metrics_complete", "seconds": time.monotonic()-started,
                      "results": str(results), "historical_files_unchanged": len(before)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
