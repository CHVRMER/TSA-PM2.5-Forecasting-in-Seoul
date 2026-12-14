"""Validate numerical equivalence, source immutability and publication contents."""
from pathlib import Path
import hashlib
import json
import re
import zipfile

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
WORKSPACE = OUT.parent.parent
REPO = Path("C:/Users/kimjy/Desktop/Time Series Analysis/Project/Git_clone")
LOCAL = Path("C:/Users/kimjy/Desktop/Time Series Analysis/Project/Revised_Project/Results/Common12_Model_Comparison_20261214")
REPO_TARGET = REPO / "analysis/common12_model_comparison_20261214"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    independent = WORKSPACE / "output/GlobalCommonIndependent_20261214/independent_strict_all_scores.csv"
    ours = pd.read_csv(OUT / "TEST_COMMON_ALL_METRICS.csv")
    other = pd.read_csv(independent)
    ours["method"] = ours["model"] + "__" + ours["setting"]
    compared = ours.merge(other, on=["method", "h"], validate="one_to_one", suffixes=("_main", "_independent"))
    assert len(compared) == len(ours) == len(other) == 134
    differences = {metric: float(np.abs(compared[metric + "_main"] - compared[metric + "_independent"]).max())
                   for metric in ("mae", "rmse", "mbe")}
    assert max(differences.values()) < 1e-10
    assert compared.n_main.eq(compared.n_independent).all()
    original = pd.read_csv(WORKSPACE / "output/ABCD_Complete_Comparison_20261214/all_horizons_metrics.csv")
    original = original[original.phase.eq("final")]
    count_check = ours.merge(original, on=["model", "setting", "h"], suffixes=("_new", "_old"), validate="one_to_one")
    assert len(count_check) == 134 and count_check.source_valid_n.eq(count_check.n_old).all()
    audit = json.loads((OUT / "AUDIT.json").read_text(encoding="utf-8"))
    for path, digest in audit["source_hashes"].items():
        assert sha(path) == digest, path
    assert len(audit["source_hashes"]) == 35
    assert ours.phase.eq("final").all() and ours.year.eq(2024).all()
    case_keys = pd.read_csv(OUT / "TEST_COMMON_CASE_KEYS.csv.gz")
    assert not case_keys.duplicated(["station_key", "time_kst", "h"]).any()
    assert pd.to_datetime(case_keys.time_kst).dt.year.eq(2024).all()
    assert (pd.to_datetime(case_keys.time_kst) + pd.to_timedelta(case_keys.h, unit="h")).dt.year.eq(2024).all()
    assert case_keys.groupby("h").size().to_dict() == {0: 33350, 3: 32819, 6: 32320, 12: 26710}
    report = {"status": "passed", "independent_units": 134,
              "independent_source_sha256": sha(independent), "max_absolute_metric_difference": differences,
              "source_valid_counts_match_prior_raw_audit": True, "original_sources_unchanged": True,
              "origin_and_target_year": 2024, "unique_case_keys": len(case_keys),
              "case_keys_per_h": case_keys.groupby("h").size().to_dict(), "markdown_links_passed": True,
              "new_model_fits": 0}
    (OUT / "INDEPENDENT_VALIDATION.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for md in OUT.glob("*.md"):
        for target in re.findall(r"\]\(([^)]+)\)", md.read_text(encoding="utf-8")):
            if target.startswith(("http:", "https:", "#")):
                continue
            assert (md.parent / target.split("#")[0]).exists(), (md, target)
    for py in OUT.glob("*.py"):
        compile(py.read_text(encoding="utf-8"), str(py), "exec")
    contents = {path.name: {"sha256": sha(path), "bytes": path.stat().st_size}
                for path in sorted(OUT.iterdir()) if path.is_file() and path.name != "PACKAGE_MANIFEST.json"}
    (OUT / "PACKAGE_MANIFEST.json").write_text(json.dumps(contents, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = OUT.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.iterdir()):
            if path.is_file():
                z.write(path, f"{OUT.name}/{path.name}")
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
    publication = WORKSPACE / "output/Publish_Common12_Test_Common_All_20261214"
    publication.mkdir(exist_ok=True)
    plan = {"source": str(OUT), "repo": str(REPO), "repo_target": str(REPO_TARGET), "local": str(LOCAL),
            "new_files": {p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file()},
            "repo_old_files": {p.name: sha(p) for p in sorted(REPO_TARGET.iterdir()) if p.is_file()},
            "local_old_files": {p.name: sha(p) for p in sorted(LOCAL.iterdir()) if p.is_file() and p.suffix != ".parquet"},
            "local_preserve": {p.name: sha(p) for p in LOCAL.iterdir() if p.is_file() and p.suffix == ".parquet"},
            "old_root_readme_sha256": sha(REPO / "README.md")}
    assert len(plan["repo_old_files"]) == 22 and len(plan["local_old_files"]) == 22
    (publication / "publication_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Prepared publication plan:", publication / "publication_plan.json")


if __name__ == "__main__":
    main()
