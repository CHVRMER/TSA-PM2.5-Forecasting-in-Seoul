"""Run final.experiments for model B and also save each horizon's booster + inputs (no extra training).

    python scripts/run_b_save.py --save-dir models/legacy_b_export/final -- \
        --model B --setting wind_k64 --scheme common --scenario loso --phase final --targets ...

Writes booster_h{h}.txt, inputs.parquet (keys, features, y_h*), predictions.parquet, meta.json.
Historical experiment exporter. This does not recreate the canonical local R1
validation split. Use a separate --save-dir; the published R1 bundle is protected.
Lives outside final/ so the run cache's code fingerprint is unchanged.
"""
import json
import runpy
import sys
from pathlib import Path

import lightgbm as lgb
import pandas as pd

from final import model_b as B

argv = sys.argv[1:]
i = argv.index("--save-dir")
out = Path(argv[i + 1])
canonical = Path(__file__).resolve().parents[1] / "models/b_wind_k64_common64"
if out.resolve() == canonical.resolve() or canonical.resolve() in out.resolve().parents:
    raise SystemExit("The canonical local R1 bundle is read-only. Choose a different --save-dir for a new experiment.")
rest = argv[i + 2:]
rest = rest[1:] if rest[:1] == ["--"] else rest
out.mkdir(parents=True, exist_ok=True)

real_fit, real_train = B.fit_predict, lgb.train


def fit_save(tr, ev, cols, seed, phase, **kw):
    boosters = []

    def train_capture(*a, **k):
        b = real_train(*a, **k)
        boosters.append(b)
        return b

    lgb.train = train_capture
    try:
        pred, used = real_fit(tr, ev, cols, seed, phase, **kw)
    finally:
        lgb.train = real_train
    (h,) = used  # experiments.py fits B one horizon per unit
    boosters[-1].save_model(str(out / f"booster_h{h}.txt"), num_iteration=int(used[h]))
    rows = ev[["station_key", "time_kst", *cols, f"y_h{h}"]].copy()
    rows["station_key"] = rows.station_key.astype("string")
    rows.to_parquet(out / f"part_inputs_h{h}.parquet", index=False)
    info = {"columns": list(cols), "rounds": int(used[h]), "train_rows": len(tr), "phase": phase,
            "params": B._params(seed), "categories": B.category_levels((tr, ev, None), cols, kw.get("categories"))}
    (out / f"part_meta_h{h}.json").write_text(json.dumps(info, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"saved booster_h{h}.txt rounds={used[h]}", flush=True)
    return pred, used


B.fit_predict = fit_save
sys.argv = ["final.experiments", *rest]
try:
    runpy.run_module("final.experiments", run_name="__main__")
finally:
    parts = sorted(out.glob("part_inputs_h*.parquet"))
    if parts:
        inputs = None
        for p in parts:
            r = pd.read_parquet(p)
            if inputs is None:
                inputs = r
            else:
                inputs = inputs.merge(r[["station_key", "time_kst", *[c for c in r.columns if c not in inputs]]],
                                      on=["station_key", "time_kst"], how="outer", validate="one_to_one")
        inputs.to_parquet(out / "inputs.parquet", index=False)  # parts kept: a resumed retry re-merges them
    meta = {"lightgbm": lgb.__version__, "args": rest,
            "horizons": {p.stem[11:]: json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("part_meta_h*.json"))}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
