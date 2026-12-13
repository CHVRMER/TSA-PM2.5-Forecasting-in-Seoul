"""Independently verify 24 published R1 ablation comparisons, without fitting."""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "2"

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KEYS = ["station_key", "time_kst", "h", "phase", "seed"]
HORIZONS = (0, 3, 6, 12)
GROUPS = ("G1", "G2", "G3", "G4", "G5", "G6")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def read_prediction(path):
    path = Path(path)
    marker = json.loads(path.with_suffix(".complete.json").read_text(encoding="utf-8"))
    if sha(path) != marker["sha256"]:
        raise ValueError(f"Prediction checksum mismatch: {path.name}")
    frame = pd.read_parquet(path)
    if len(frame) != marker["rows"] or frame.duplicated(KEYS).any():
        raise ValueError(f"Prediction row count/keys differ: {path.name}")
    if pd.DatetimeIndex(frame.time_kst).tz is None:
        raise ValueError("Timezone-aware prediction origins are required")
    return frame


def calculate(reference_bundle):
    reference_bundle = Path(reference_bundle)
    metadata = json.loads((reference_bundle / "final/meta.json").read_text(encoding="utf-8"))
    manifest = json.loads((HERE / "data_manifest.json").read_text(encoding="utf-8"))
    if metadata.get("model_source") != "local_R1" or metadata["parent_contract_id"] != manifest["parent_contract_id"]:
        raise ValueError("Expected the published matching local R1 reference")
    scores = pd.read_csv(HERE / "paired_scores.csv")
    annual = scores.loc[scores.season_scheme.eq("annual") & scores.aggregation_level.eq("all_targets")]
    rows = []
    for h in HORIZONS:
        ref = read_prediction(reference_bundle / f"evidence/predictions/R1__final__h{h}.parquet")
        times = pd.date_range("2024-01-01", "2024-12-31 21:00", freq="3h", tz="Asia/Seoul")
        times = times[(times + pd.Timedelta(hours=h)).year == 2024]
        # Convert explicitly to day resolution; pandas integer timestamp units vary.
        blocks = np.unique(times.normalize().tz_localize(None).to_numpy(dtype="datetime64[D]").astype(np.int64) // 7)
        tag = f"11|2024|{h}|annual|all".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(tag).digest()[:8], "little"))
        weights = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)), size=1000)
        for group in GROUPS:
            pred = read_prediction(HERE / f"predictions/{group}__final__h{h}.parquet")
            joined = pred[KEYS + ["y", "y_hat"]].merge(ref[KEYS + ["y", "y_hat"]], on=KEYS,
                        suffixes=("_a", "_r"), how="outer", validate="one_to_one", indicator=True)
            if (len(joined) != len(pred) or len(joined) != len(ref) or not joined._merge.eq("both").all()
                    or not np.array_equal(joined.y_a, joined.y_r, equal_nan=True)):
                raise ValueError(f"R1/ablation population or truth differs: {group}, h={h}")
            target = joined.time_kst + pd.Timedelta(hours=h)
            if not joined.time_kst.dt.year.eq(2024).all() or not target.dt.year.eq(2024).all():
                raise ValueError("Origin and target must both be in 2024")
            valid = np.isfinite(joined[["y_a", "y_hat_a", "y_hat_r"]]).all(axis=1)
            q = joined.loc[valid].copy()
            stations = sorted(pred.station_key.unique())
            if len(stations) != 64 or set(stations) != set(metadata["targets"]):
                raise ValueError("Evaluation roster differs from fixed64")
            individual = []
            for station, part in q.groupby("station_key", observed=True):
                a = part.y_hat_a.to_numpy() - part.y_a.to_numpy()
                r = part.y_hat_r.to_numpy() - part.y_r.to_numpy()
                individual.append({"mae_a": np.mean(np.abs(a)), "mae_r": np.mean(np.abs(r)),
                    "rmse_a": np.sqrt(np.mean(a**2)), "rmse_r": np.sqrt(np.mean(r**2)),
                    "mbe_a": np.mean(a), "mbe_r": np.mean(r)})
            if len(individual) != 64:
                raise ValueError("Missing annual target data")
            means = pd.DataFrame(individual).mean()
            si = pd.Categorical(q.station_key, categories=stations).codes
            days = (q.time_kst + pd.Timedelta(hours=h)).dt.normalize().dt.tz_localize(None).to_numpy(dtype="datetime64[D]").astype(np.int64)
            bi = np.searchsorted(blocks, days // 7)
            if not np.array_equal(blocks[bi], days // 7):
                raise ValueError("Unexpected target date block")
            count = np.zeros((64, len(blocks)))
            total_a, total_r = np.zeros_like(count), np.zeros_like(count)
            np.add.at(count, (si, bi), 1)
            np.add.at(total_a, (si, bi), np.abs(q.y_hat_a - q.y_a))
            np.add.at(total_r, (si, bi), np.abs(q.y_hat_r - q.y_a))
            denominator = weights @ count.T
            if (denominator <= 0).any():
                raise ValueError("A resample omitted an intended annual station")
            draws = ((weights @ total_a.T) / denominator).mean(axis=1) - ((weights @ total_r.T) / denominator).mean(axis=1)
            low, high = np.quantile(draws, [0.025, 0.975])
            values = {"mae_reference": float(means.mae_r), "mae_minus": float(means.mae_a),
                "delta_mae": float(means.mae_a - means.mae_r), "rmse_reference": float(means.rmse_r),
                "rmse_minus": float(means.rmse_a), "mbe_reference": float(means.mbe_r), "mbe_minus": float(means.mbe_a),
                "delta_mae_ci_lo": float(low), "delta_mae_ci_hi": float(high),
                "relative_increase_pct": float(100 * (means.mae_a / means.mae_r - 1))}
            saved = annual.loc[annual.group.eq(group) & annual.h.eq(h)].iloc[0]
            maximum = max(abs(value - saved[name]) for name, value in values.items())
            if maximum > 1e-9 or int(saved.n_common) != len(q) or int(saved.n_expected) != 64 * len(times):
                raise ValueError(f"Published annual comparison differs: {group}, h={h}, max={maximum}")
            rows.append({"group": group, "h": h, "n_common": len(q), "n_expected": len(pred),
                         "max_difference_from_report": maximum, **values})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-bundle", type=Path, default=HERE.parents[2] / "models/b_wind_k64_common64")
    parser.add_argument("--out", type=Path, help="Optional NEW audit directory outside the published ablation directory")
    args = parser.parse_args()
    if args.out:
        output = args.out.resolve()
        if output.is_relative_to(HERE) or HERE.is_relative_to(output):
            raise ValueError("Audit output must not overwrite the published results directory")
    rows = calculate(args.reference_bundle)
    report = {"status": "verified", "units": len(rows), "max_difference_from_report": max(x["max_difference_from_report"] for x in rows),
              "bootstrap_replicates": 1000, "model_training_performed": False, "original_results_modified": False,
              "calculation": "independent paired station-equal annual metrics and fixed-site target-date block bootstrap", "rows": rows}
    if args.out:
        output.mkdir(parents=True, exist_ok=True)
        (output / "annual_recheck.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        pd.DataFrame(rows).to_csv(output / "annual_recheck.csv", index=False)
    print(json.dumps({k: v for k,v in report.items() if k != "rows"}, ensure_ascii=False, indent=2))
    print(pd.DataFrame(rows)[["group", "h", "delta_mae", "delta_mae_ci_lo", "delta_mae_ci_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
