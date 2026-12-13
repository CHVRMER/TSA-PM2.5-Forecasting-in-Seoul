"""Independently score canonical R1/A rows; no imports from the analysis library."""
from pathlib import Path
import json
import argparse
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def score(frame, column):
    usable = frame.loc[np.isfinite(frame.y) & np.isfinite(frame[column])].copy()
    error = usable[column] - usable.y
    by_site = usable.assign(ae=np.abs(error), se=np.square(error), error=error).groupby("station_key").agg(
        mae=("ae", "mean"), mse=("se", "mean"), mbe=("error", "mean"))
    return {"mae": float(by_site.mae.mean()), "rmse": float(np.sqrt(by_site.mse).mean()),
            "mbe": float(by_site.mbe.mean()), "n": len(usable), "n_sites": len(by_site)}


def dates_ci(paired, n_boot=1000):
    dates = pd.DatetimeIndex(paired.tau_kst).tz_convert("Asia/Seoul").normalize().tz_localize(None)
    day_number = dates.to_numpy(dtype="datetime64[D]").astype(np.int64)
    blocks = day_number // 7
    sites = sorted(paired.station_key.unique())
    unique_blocks = np.unique(blocks)
    site_codes = pd.Index(sites).get_indexer(paired.station_key)
    block_codes = pd.Index(unique_blocks).get_indexer(blocks)
    flat = site_codes * len(unique_blocks) + block_codes
    size = len(sites) * len(unique_blocks)
    counts = np.bincount(flat, minlength=size).reshape(len(sites), len(unique_blocks))
    be = np.abs(paired.yhat_B.to_numpy() - paired.y.to_numpy())
    ae = np.abs(paired.yhat_ref.to_numpy() - paired.y.to_numpy())
    b_sums = np.bincount(flat, weights=be, minlength=size).reshape(counts.shape)
    a_sums = np.bincount(flat, weights=ae, minlength=size).reshape(counts.shape)
    rng = np.random.default_rng(11)
    draws = rng.integers(0, len(unique_blocks), size=(n_boot, len(unique_blocks)))
    ratios = []
    for draw in draws:
        n = counts[:, draw].sum(axis=1)
        if (n <= 0).any():
            continue
        b_mae = (b_sums[:, draw].sum(axis=1) / n).mean()
        a_mae = (a_sums[:, draw].sum(axis=1) / n).mean()
        ratio = b_mae / a_mae
        if np.isfinite(ratio):
            ratios.append(ratio)
    low, high = np.percentile(ratios, [2.5, 97.5])
    return {"ratio_lo": float(low), "ratio_hi": float(high),
            "skill_lo": float(100 * (1-high)), "skill_hi": float(100 * (1-low)),
            "ci_blocks": len(unique_blocks), "ci_valid_reps": len(ratios)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=REPO)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--out", type=Path, default=REPO / "work/local_r1_region_independent_audit")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.is_relative_to((HERE / "results").resolve()) or out.is_relative_to((HERE / "audits").resolve()):
        raise ValueError("Audit output must be separate from the published evidence")
    out.mkdir(parents=True, exist_ok=True)
    canonical = pd.read_parquet(args.results / "canonical_predictions.parquet")
    assert not canonical.duplicated(["station_key", "time_kst", "h"]).any()
    tau = canonical.time_kst + pd.to_timedelta(canonical.h, unit="h")
    assert (tau == canonical.tau_kst).all()
    assert canonical.time_kst.dt.year.eq(2024).all() and tau.dt.year.eq(2024).all()
    actual_common = np.isfinite(canonical.y) & np.isfinite(canonical.yhat_B) & np.isfinite(canonical.yhat_ref)
    assert np.array_equal(actual_common, canonical.common.to_numpy(bool))
    rows = []
    for h in (0, 3, 6, 12):
        part = canonical.loc[canonical.h.eq(h)]
        paired = part.loc[actual_common[canonical.h.eq(h)]]
        b_own, a_own = score(part, "yhat_B"), score(part, "yhat_ref")
        b_pair, a_pair = score(paired, "yhat_B"), score(paired, "yhat_ref")
        row = {"h": h, "n_expected": len(part), "n_truth": int(np.isfinite(part.y).sum()),
               "n_common": len(paired), "n_sites": paired.station_key.nunique(),
               "skill_pct": 100 * (1-b_pair["mae"]/a_pair["mae"])}
        for name, metrics in (("r1_own", b_own), ("a_own", a_own), ("r1_paired", b_pair), ("a_paired", a_pair)):
            row.update({f"{metric}_{name}": value for metric, value in metrics.items()})
        row.update(dates_ci(paired))
        rows.append(row)
    annual = pd.DataFrame(rows)
    published = pd.read_csv(args.project / "models/b_wind_k64_common64/evidence/annual_own_scores.csv")
    merged = annual.merge(published, on="h", validate="one_to_one")
    checks = {}
    for metric in ("mae", "rmse", "mbe"):
        delta = np.abs(merged[f"{metric}_r1_own"] - merged[f"{metric}_station_equal"])
        checks[metric] = float(delta.max())
        assert (delta < 1e-12).all()
    historical_a = json.loads((HERE / "audits/baseline_preservation_audit.json").read_text(encoding="utf-8"))
    all64 = pd.read_csv(args.results / "all64_season_h_scores.csv")
    affected = all64.loc[all64.season_scheme.eq("four") & all64.season_label.isin(["summer", "autumn"])]
    missing_correct = (len(affected) == 8 and affected.n_sites_expected.eq(64).all()
                       and affected.n_sites_with_common.eq(63).all()
                       and affected.ci_status.eq("missing_target_data").all()
                       and affected.skill_lo.isna().all() and affected.skill_hi.isna().all())
    report = {"status": "verified", "canonical_rows": len(canonical), "targets": canonical.station_key.nunique(),
              "no_duplicate_keys": True, "all_origins_and_targets_in_2024": True,
              "common_flags_match_direct_finite_checks": True,
              "own_r1_max_difference_from_published": checks,
              "baseline_1536_historical_cells_unchanged": historical_a["status"] == "verified",
              "missing_seasonal_fixed64_CI_correct": bool(missing_correct),
              "missing_seasonal_CI_cells": affected[["season_label", "h", "n_sites_expected", "n_sites_with_common", "missing_sites", "ci_status"]].to_dict("records"),
              "annual_rows": annual.to_dict("records"),
              "ci_method": "Independent direct NumPy aggregation; fixed targets, paired shared actual 7-day target-date blocks; default_rng(11),1000 draws; percentile95. No analysis library imported.",
              "source_modified": False, "training_performed": False}
    assert missing_correct
    (out / "independent_annual_audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    annual.to_csv(out / "annual_summary_verified.csv", index=False, encoding="utf-8-sig")
    print(annual[["h", "mae_r1_own", "mae_a_own", "mae_r1_paired", "mae_a_paired", "skill_pct", "skill_lo", "skill_hi", "n_common"]].round(6).to_string(index=False))
    print(json.dumps({"status": "verified", "missing_CI_correct": bool(missing_correct), "max_metric_difference": max(checks.values())}))


if __name__ == "__main__":
    main()
