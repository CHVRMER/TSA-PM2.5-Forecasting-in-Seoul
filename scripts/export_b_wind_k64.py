"""Refit the B (LightGBM) Wind-K64 common-12 model with its saved rounds and export it.

Writes, per phase (val = train 2021-22 / predict 2023, final = train 2021-23 / predict 2024):
  booster_h{h}.txt   LightGBM model per horizon (h = 0, 3, 6, 12)
  inputs.parquet     exact model input rows for the twelve targets (keys, features, labels)
  meta.json          feature order, category levels, rounds, parameters, versions
  predictions.parquet / check.json   refit predictions and their match to the original run
  reference_predictions.parquet      the original run's predictions (for teammates to compare)

It reuses the original run's validation rounds (validation_<digest>.json under
TSA_RESULTS/checkpoints) and the same functions as final.experiments, so nothing is re-tuned.

    TSA_WORK=... TSA_RESULTS=.../results_common12 python scripts/export_b_wind_k64.py --phase final --out models
    # low memory (about 28 GB peak): one process per horizon, then join
    for h in 0 3 6 12; do python scripts/export_b_wind_k64.py --phase final --out models --horizon $h; done
    python scripts/export_b_wind_k64.py --phase final --out models --merge
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from final import config as C, data as D, runtime as R
from final import experiments as E, model_b as B
from final.common_protocol import DEFAULT_TARGETS

SETTING, SEED, SCHEME, SCENARIO = "wind_k64", 11, "common", "loso"


def validation_record(held, h):
    """The original run's validation JSON for this horizon (rounds + category levels)."""
    name = "validation_" + R.digest({"held": sorted(held), "h": h, "seed": SEED}) + ".json"
    hits = []
    for manifest in sorted((C.RESULTS / "checkpoints").glob("*/manifest.json")):
        ctx = json.loads(manifest.read_text(encoding="utf-8"))
        if (ctx.get("model"), ctx.get("setting"), ctx.get("scheme")) == ("B", SETTING, SCHEME) \
                and (manifest.parent / name).is_file():
            hits.append(manifest.parent / name)
    if not hits:
        raise FileNotFoundError(f"No B {SETTING} validation record for h={h}; run val first")
    records = {p: json.loads(p.read_text(encoding="utf-8")) for p in hits}
    rounds = {json.dumps(r["rounds"], sort_keys=True) for r in records.values()}
    if len(rounds) > 1:
        raise ValueError(f"Conflicting validation rounds for h={h}: {sorted(rounds)}")
    path = hits[0]
    return path, records[path]


def export_horizon(phase, h, held, out, cfg):
    """Refit one horizon and write booster_h{h}.txt plus its part files (one process per horizon keeps memory low)."""
    captured = {}
    real_fit, real_train = B.fit_predict, lgb.train

    def fit_capture(tr, ev, cols, seed, phase, rounds=None, horizons=None, categories=None, **kw):
        boosters = []

        def train_capture(*args, **kwargs):
            booster = real_train(*args, **kwargs)
            boosters.append(booster)
            return booster

        lgb.train = train_capture
        try:
            pred, used = real_fit(tr, ev, cols, seed, phase, rounds=rounds, horizons=horizons,
                                  categories=categories, **kw)
        finally:
            lgb.train = real_train
        # Same category universe fit_predict builds internally.
        captured.update(boosters=boosters, cols=list(cols), used=used, ev=ev, train_rows=len(tr),
                        categories=B.category_levels((tr, ev, None), cols, categories))
        return pred, used

    B.fit_predict = fit_capture
    t = time.time()
    vpath, selected = validation_record(held, h)
    store = E.store_for(cfg, horizon=h)
    ev = D.eval_table(store, held, phase, SCENARIO)
    p, _ = E._run_lightgbm(store, held, phase, None, ev, cfg, SEED, (h,), selected, vpath, False)
    booster, = captured["boosters"]
    n_round = int(captured["used"][h])
    booster.save_model(str(out / f"booster_h{h}.txt"), num_iteration=n_round)
    cols, ev = captured["cols"], captured["ev"]
    rows = ev[["station_key", "time_kst", *cols, f"y_h{h}"]].copy()
    rows["station_key"] = rows.station_key.astype("string")
    rows.to_parquet(out / f"part_inputs_h{h}.parquet", index=False)
    p = p[p.h == h][["station_key", "time_kst", "h", "y_hat"]].copy()
    p["station_key"] = p.station_key.astype("string")
    p.to_parquet(out / f"part_pred_h{h}.parquet", index=False)
    info = {"columns": cols, "rounds": n_round, "train_rows": captured["train_rows"],
            "validated_rounds": selected["rounds"][str(h)], "categories": captured["categories"]}
    (out / f"part_meta_h{h}.json").write_text(json.dumps(info, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"h={h}: rounds={n_round} features={len(cols)} train_rows={captured['train_rows']} "
          f"{time.time() - t:.0f}s", flush=True)


def merge(phase, held, out):
    """Join the per-horizon parts into inputs.parquet, predictions.parquet, meta.json and check.json."""
    meta = {"model": "B_lgbm", "setting": SETTING, "scheme": SCHEME, "scenario": SCENARIO,
            "phase": phase, "seed": SEED, "targets": held,
            "train_years": [2021, 2022] if phase == "val" else [2021, 2022, 2023],
            "predict_year": 2023 if phase == "val" else 2024,
            "params": B._params(SEED), "lightgbm": lgb.__version__,
            "pipeline_version": C.PIPELINE_VERSION, "horizons": {}}
    inputs, preds = None, []
    for h in C.HORIZONS:
        meta["horizons"][str(h)] = json.loads((out / f"part_meta_h{h}.json").read_text(encoding="utf-8"))
        rows = pd.read_parquet(out / f"part_inputs_h{h}.parquet")
        if inputs is None:
            inputs = rows
        else:
            if not inputs[["station_key", "time_kst"]].equals(rows[["station_key", "time_kst"]]):
                raise ValueError("Evaluation rows differ between horizons")
            for c in rows.columns:
                if c not in inputs:
                    inputs[c] = rows[c].to_numpy()
        preds.append(pd.read_parquet(out / f"part_pred_h{h}.parquet"))
    inputs.to_parquet(out / "inputs.parquet", index=False)
    pred = pd.concat(preds, ignore_index=True)
    pred.to_parquet(out / "predictions.parquet", index=False)
    ref_path = (C.RESULTS / "predictions" /
                f"B__{SETTING}__{SCHEME}__{phase}__{SCENARIO}_h0-3-6-12{E.scope_suffix(targets=held)}.parquet")
    check = {"reference": ref_path.name}
    if ref_path.is_file():
        ref = pd.read_parquet(ref_path, columns=["station_key", "time_kst", "h", "y_hat"])
        ref["station_key"] = ref.station_key.astype("string")
        m = pred.merge(ref, on=["station_key", "time_kst", "h"], suffixes=("", "_ref"), validate="one_to_one")
        diff = (m.y_hat - m.y_hat_ref).abs()
        check.update(rows=len(pred), ref_rows=len(ref), matched=len(m), max_abs_diff=float(diff.max()),
                     mean_abs_diff=float(diff.mean()))
        ref.to_parquet(out / "reference_predictions.parquet", index=False)
    (out / "check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    for f in out.glob("part_*"):
        f.unlink()
    print(json.dumps(check), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["val", "final"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--horizon", type=int, help="refit only this horizon (default: all, then merge)")
    ap.add_argument("--merge", action="store_true", help="only join existing per-horizon parts")
    a = ap.parse_args()
    held = sorted(DEFAULT_TARGETS)
    out = Path(a.out) / a.phase
    out.mkdir(parents=True, exist_ok=True)
    if not a.merge:
        for h in ([a.horizon] if a.horizon is not None else C.HORIZONS):
            export_horizon(a.phase, h, held, out, E.parse(SETTING))
    if a.merge or a.horizon is None:
        merge(a.phase, held, out)


if __name__ == "__main__":
    main()
