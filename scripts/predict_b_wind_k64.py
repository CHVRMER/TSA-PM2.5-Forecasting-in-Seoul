"""Predict with the canonical local R1 LightGBM Wind-K64 model, without training.

    python scripts/predict_b_wind_k64.py --verify-only
    python scripts/predict_b_wind_k64.py --targets 64 --threads 2
    python scripts/predict_b_wind_k64.py --targets 12 --phase val --verify-only

The 64-site R1 bundle uses original numeric category codes. The historical
12-site bundle uses pandas categorical values; the two encodings must not be
interchanged. A bundled replay checks model hashes, exact prediction keys and
prediction values. ``--verify-only`` does not write an output file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

MODELS = Path(__file__).resolve().parents[1] / "models"
KEYS = ["station_key", "time_kst", "h"]
PREDICTION_ATOL = 1e-9


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_file(path, expected=None, *, required=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required bundle file is missing: {path}")
    if required and not expected:
        raise ValueError(f"Missing required SHA256 for {path.name}")
    if expected and file_sha256(path) != expected:
        raise ValueError(f"SHA256 mismatch: {path.name}")


def encode(frame, columns, categories, input_encoding="raw_categories"):
    """Build the exact input representation declared by the saved model.

    Numeric codes retain both -1 and NaN. Unknown string categories remain
    missing under the historical pandas route, as in final.model_b._encode.
    """
    if len(columns) != len(set(columns)) or frame.columns.duplicated().any():
        raise ValueError("Duplicate model/input columns")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model input columns: {sorted(missing)}")
    if not set(categories) <= set(columns):
        raise ValueError("Category metadata contains a non-feature column")
    if input_encoding == "numeric_codes":
        x = frame.loc[:, columns].to_numpy(dtype=np.float64, copy=True)
        for name, levels in categories.items():
            values = x[:, columns.index(name)]
            observed = values[~np.isnan(values)]
            if (not np.isfinite(observed).all()
                    or not np.equal(observed, np.floor(observed)).all()
                    or ((observed < -1) | (observed >= len(levels))).any()):
                raise ValueError(f"Invalid original category codes: {name}")
        return x
    if input_encoding != "raw_categories":
        raise ValueError(f"Unsupported input encoding: {input_encoding}")
    x = frame.loc[:, columns].copy(deep=False)
    for name in x.columns:
        if x[name].dtype == bool:
            x[name] = x[name].astype(np.int8)
    for name, levels in categories.items():
        values = frame[name].astype("string")
        x[name] = pd.Categorical(values.where(values.isin(levels)), categories=levels)
    return x


def normalize_keys(frame, *, with_horizon=False):
    out = frame.copy(deep=False)
    needed = KEYS if with_horizon else KEYS[:2]
    if not set(needed) <= set(out):
        raise ValueError(f"Missing prediction keys: {needed}")
    if out.station_key.isna().any():
        raise ValueError("Missing station keys")
    out["station_key"] = out.station_key.astype("string")
    if out.station_key.str.len().eq(0).any():
        raise ValueError("Empty station keys")
    times = pd.to_datetime(out.time_kst, errors="raise")
    if times.isna().any() or times.dt.tz is None:
        raise ValueError("time_kst must contain nonmissing timezone-aware timestamps")
    out["time_kst"] = times.dt.tz_convert("Asia/Seoul")
    if with_horizon:
        values = pd.to_numeric(out.h, errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError("Noninteger or missing prediction horizons")
        out["h"] = values.astype(np.int64)
    if out.duplicated(needed).any():
        raise ValueError(f"Duplicate prediction/input keys: {needed}")
    return out


def horizon_rows(rows, horizon):
    """Keep origins whose verification timestamp is in the same calendar year."""
    verification = rows.time_kst + pd.Timedelta(hours=int(horizon))
    return rows.loc[verification.dt.year.eq(rows.time_kst.dt.year)]


def compare_predictions(prediction, reference, *, atol=PREDICTION_ATOL):
    """Require complete one-to-one coverage and finite, matching predictions."""
    pred = normalize_keys(prediction, with_horizon=True)
    ref = normalize_keys(reference, with_horizon=True)
    if "y_hat" not in pred or "y_hat" not in ref:
        raise ValueError("Comparison requires y_hat in both tables")
    merged = pred[KEYS + ["y_hat"]].merge(
        ref[KEYS + ["y_hat"]], on=KEYS, how="outer", validate="one_to_one",
        suffixes=("", "_ref"), indicator=True,
    )
    if len(merged) != len(pred) or len(merged) != len(ref) or not merged._merge.eq("both").all():
        raise ValueError("Prediction/reference key coverage differs; partial matching is not accepted")
    a = merged.y_hat.to_numpy(dtype=float)
    b = merged.y_hat_ref.to_numpy(dtype=float)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Nonfinite prediction/reference values")
    differences = np.abs(a - b)
    maximum = float(differences.max()) if len(differences) else 0.0
    if maximum > atol:
        raise ValueError(f"Prediction mismatch: max |difference|={maximum:.12g} > {atol:g}")
    return {"status": "verified", "rows": len(pred), "max_abs_diff": maximum,
            "mean_abs_diff": float(differences.mean()) if len(differences) else 0.0,
            "absolute_tolerance": float(atol)}


def _metadata(model_dir):
    path = Path(model_dir) / "meta.json"
    metadata = json.loads(path.read_text(encoding="utf-8-sig"))
    if not metadata.get("horizons"):
        raise ValueError("Model metadata has no horizons")
    for name in metadata["horizons"]:
        if str(int(name)) != name or int(name) not in (0, 3, 6, 12):
            raise ValueError(f"Unexpected model horizon: {name}")
    if metadata.get("input_encoding", "raw_categories") not in ("numeric_codes", "raw_categories"):
        raise ValueError("Unsupported bundle input encoding")
    return metadata


def predict_bundle(model_dir, inputs=None, *, threads=2, batch_size=4096):
    """Return predictions, metadata and checks; never write to the model bundle."""
    if threads < 1 or batch_size < 1:
        raise ValueError("threads and batch_size must be positive")
    directory = Path(model_dir)
    meta = _metadata(directory)
    bundled = inputs is None
    input_path = Path(inputs) if inputs is not None else directory / "inputs.parquet"
    verify_file(input_path, meta.get("inputs_sha256") if bundled else None)
    rows = normalize_keys(pd.read_parquet(input_path))
    if bundled:
        if "predict_year" not in meta or not rows.time_kst.dt.year.eq(int(meta["predict_year"])).all():
            raise ValueError("Bundled input origins differ from predict_year")
        if "targets" in meta and set(rows.station_key) != set(meta["targets"]):
            raise ValueError("Bundled input target keys differ from model metadata")
    encoding = meta.get("input_encoding", "raw_categories")
    year_policy = meta.get("year_policy", "same_origin_year" if encoding == "numeric_codes" else "historical_all_origins")
    if year_policy not in ("same_origin_year", "historical_all_origins"):
        raise ValueError("Unsupported verification year policy")
    if encoding == "numeric_codes" and year_policy != "same_origin_year":
        raise ValueError("Canonical R1 requires origin and verification in the same year")
    outputs = []
    checked_models = {}
    for h in sorted(map(int, meta["horizons"])):
        info = meta["horizons"][str(h)]
        model_path = directory / f"booster_h{h}.txt"
        verify_file(model_path, info.get("model_sha256"), required=encoding == "numeric_codes")
        booster = lgb.Booster(model_str=model_path.read_text(encoding="utf-8"))
        columns = list(info["columns"])
        if booster.feature_name() != columns:
            raise ValueError(f"Model/metadata feature order differs: h={h}")
        iterations = int(info.get("num_iterations", info.get("rounds", booster.current_iteration())))
        if iterations < 1 or iterations > booster.current_iteration():
            raise ValueError(f"Invalid saved iteration count: h={h}")
        if encoding == "numeric_codes" and booster.pandas_categorical is not None:
            raise ValueError("Numeric-code bundle unexpectedly contains pandas category metadata")
        current = horizon_rows(rows, h) if year_policy == "same_origin_year" else rows
        values = np.empty(len(current), dtype=np.float64)
        for begin in range(0, len(current), batch_size):
            end = min(begin + batch_size, len(current))
            x = encode(current.iloc[begin:end], columns, info.get("categories", {}), encoding)
            raw = np.asarray(booster.predict(x, num_iteration=iterations, num_threads=threads), dtype=float)
            if raw.shape != (end-begin,) or not np.isfinite(raw).all():
                raise ValueError(f"Nonfinite or incorrectly shaped model output: h={h}")
            values[begin:end] = np.maximum(raw, 0)
        outputs.append(pd.DataFrame({"station_key": current.station_key.to_numpy(),
                                     "time_kst": current.time_kst.to_numpy(), "h": h, "y_hat": values}))
        checked_models[str(h)] = {"rows": len(current), "num_iterations": iterations,
                                  "model_sha256": info.get("model_sha256")}
    prediction = normalize_keys(pd.concat(outputs, ignore_index=True), with_horizon=True)
    checks = {"models": checked_models, "input_encoding": encoding, "year_policy": year_policy,
              "prediction_comparison": {"status": "not_requested_custom_inputs"}}
    if bundled:
        reference_path = directory / "predictions.parquet"
        verify_file(reference_path, meta.get("predictions_sha256"))
        checks["prediction_comparison"] = compare_predictions(prediction, pd.read_parquet(reference_path))
        # Historical common12 boosters were refitted after the original run.
        # Their original run is an informational comparison, not an exact replay.
        old_reference = directory / "reference_predictions.parquet"
        if old_reference.is_file():
            ref = normalize_keys(pd.read_parquet(old_reference), with_horizon=True)
            joined = prediction.merge(ref[KEYS + ["y_hat"]], on=KEYS, validate="one_to_one",
                                      suffixes=("", "_ref"))
            checks["historical_original_run"] = {
                "role": "informational_not_the_saved_boosters", "matched_rows": len(joined),
                "reference_rows": len(ref),
                "max_abs_diff": float((joined.y_hat-joined.y_hat_ref).abs().max()) if len(joined) else None,
            }
        scores = {}
        for h in sorted(map(int, meta["horizons"])):
            label = f"y_h{h}"
            if label not in rows:
                continue
            current = prediction.loc[prediction.h.eq(h)].merge(
                rows[["station_key", "time_kst", label]], on=KEYS[:2], validate="one_to_one")
            finite = np.isfinite(current[label].to_numpy(dtype=float))
            valid = current.loc[finite].copy()
            valid["ae"] = (valid.y_hat-valid[label]).abs()
            scores[str(h)] = {"mae_station_equal": float(valid.groupby("station_key").ae.mean().mean()),
                              "n_valid": len(valid), "n_stations": int(valid.station_key.nunique())}
        checks["scores"] = scores
    return prediction, meta, checks


def predict(phase="final", inputs=None, *, targets="64", model_dir=None, threads=2, batch_size=4096):
    """Small importable compatibility entry point; CLI prints the full checks."""
    directory = Path(model_dir) if model_dir is not None else MODELS / f"b_wind_k64_common{targets}" / phase
    prediction, meta, _ = predict_bundle(directory, inputs, threads=threads, batch_size=batch_size)
    return prediction, meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["val", "final"], default="final")
    parser.add_argument("--targets", choices=["12", "64"], default="64")
    parser.add_argument("--model-dir", help="Explicit portable bundle directory (contains meta.json)")
    parser.add_argument("--inputs", help="Custom Parquet with the declared input encoding and timezone-aware keys")
    parser.add_argument("--out", help="Prediction output Parquet; ignored by --verify-only")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--verify-only", action="store_true", help="Replay/check without writing an output file")
    args = parser.parse_args(argv)
    directory = Path(args.model_dir) if args.model_dir else MODELS / f"b_wind_k64_common{args.targets}" / args.phase
    prediction, meta, checks = predict_bundle(directory, args.inputs, threads=args.threads, batch_size=args.batch_size)
    result = {"status": "verified" if not args.inputs else "predicted_custom_inputs",
              "model_dir": str(directory), "model_source": meta.get("model_source", "historical_common12"),
              "train_years": meta.get("train_years"), "predict_year": meta.get("predict_year"),
              "rows": len(prediction), "checks": checks, "verify_only": args.verify_only}
    if not args.verify_only:
        path = Path(args.out or f"b_wind_k64_common{args.targets}_{args.phase}_predictions.parquet")
        if path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Prediction output must not overwrite files inside the saved model bundle")
        path.parent.mkdir(parents=True, exist_ok=True)
        prediction.to_parquet(path, index=False)
        result["output"] = str(path)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
