"""Predict with the exported B (LightGBM) Wind-K64 common-12 model, without retraining.

    python scripts/predict_b_wind_k64.py --phase final            # 2024 (model trained 2021-23)
    python scripts/predict_b_wind_k64.py --phase val              # 2023 (model trained 2021-22)
    python scripts/predict_b_wind_k64.py --phase final --inputs my_rows.parquet --out my_pred.parquet
    python scripts/predict_b_wind_k64.py --targets 64                # 64-site model (final only)

Reads models/b_wind_k64_common12/<phase>/ (booster_h*.txt, meta.json, inputs.parquet) and writes
station_key, time_kst, h, y_hat. With the bundled inputs it also checks the result against the
bundled predictions.parquet (exact) and the original run (reference_predictions.parquet). Custom --inputs need the same feature
columns, built by final.data.eval_table with FeatureStore("wind", 64).
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

MODELS = Path(__file__).resolve().parents[1] / "models"
ROOT = MODELS / "b_wind_k64_common12"


def encode(frame, cols, categories):
    """Same encoding as final.model_b._encode: categories fixed to the training levels."""
    x = frame.loc[:, cols].copy(deep=False)
    for c in x.columns:
        if x[c].dtype == bool:
            x[c] = x[c].astype(np.int8)
    for c, levels in categories.items():
        x[c] = pd.Categorical(frame[c].astype("string"), categories=levels)
    return x


def predict(phase, inputs=None):
    d = ROOT / phase
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    rows = pd.read_parquet(inputs or d / "inputs.parquet")
    out = []
    for h, info in meta["horizons"].items():
        # model_str: LightGBM cannot open non-ASCII paths on Windows
        booster = lgb.Booster(model_str=(d / f"booster_h{h}.txt").read_text(encoding="utf-8"))
        yhat = booster.predict(encode(rows, info["columns"], info["categories"]))
        out.append(pd.DataFrame({"station_key": rows.station_key.astype("string").to_numpy(),
                                 "time_kst": rows.time_kst.to_numpy(), "h": int(h),
                                 "y_hat": np.clip(yhat, 0, None)}))
    return pd.concat(out, ignore_index=True), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["val", "final"], default="final")
    ap.add_argument("--inputs", help="parquet with the same feature columns (default: bundled inputs)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--targets", choices=["12", "64"], default="12", help="12- or 64-site bundle")
    a = ap.parse_args()
    global ROOT
    ROOT = MODELS / f"b_wind_k64_common{a.targets}"
    pred, meta = predict(a.phase, a.inputs)
    out = Path(a.out or f"b_wind_k64_common{a.targets}_{a.phase}_predictions.parquet")
    pred.to_parquet(out, index=False)
    print(f"{len(pred)} rows -> {out}  (trained {meta['train_years']}, predicting {meta['predict_year']})")
    if a.inputs is None:
        # predictions.parquet = these boosters' own output (must match exactly);
        # reference_predictions.parquet = the original Modal run, whose model was not saved
        # (retrained here with the same rounds/seed; multithreaded LightGBM differs slightly).
        for name, label in [("predictions.parquet", "bundled predictions"),
                            ("reference_predictions.parquet", "original run")]:
            if not (ROOT / a.phase / name).exists():
                continue  # 64-site bundle: boosters are the run's own, no separate original run
            r = pd.read_parquet(ROOT / a.phase / name)
            r["station_key"] = r.station_key.astype("string")
            m = pred.merge(r, on=["station_key", "time_kst", "h"], suffixes=("", "_ref"), validate="one_to_one")
            diff = (m.y_hat - m.y_hat_ref).abs()
            print(f"vs {label}: matched {len(m)}/{len(r)} rows, max |diff| = {diff.max():.3g}")
        rows = pd.read_parquet(ROOT / a.phase / "inputs.parquet",
                               columns=["station_key", "time_kst", *[f"y_h{h}" for h in meta["horizons"]]])
        rows["station_key"] = rows.station_key.astype("string")
        obs = rows.melt(["station_key", "time_kst"], var_name="h", value_name="y")
        obs["h"] = obs.h.str[3:].astype(int)
        e = pred.merge(obs, on=["station_key", "time_kst", "h"]).dropna(subset=["y"])
        e["ae"] = (e.y_hat - e.y).abs()
        mae = e.groupby(["h", "station_key"]).ae.mean().groupby("h").mean()
        print("station-equal MAE:", mae.round(3).to_dict())


if __name__ == "__main__":
    main()
