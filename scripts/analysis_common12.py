"""Common-12 analysis, stages 1, 2 and 7 (local, no training).

1. Pick each model's setting by 2023 val (mean station-equal MAE over h = 0/3/6/12). 2024 is never used to choose.
2. 2024 final, chosen settings: station-equal MAE and paired MAE ratios (two-way block bootstrap, final.evaluate.compare)
   against B's chosen setting and against the best A baseline.
7. Alerts for the chosen settings (final.alerts): thresholds tuned on 2023 only, applied once to 2024.

Inputs (local, not committed): results/modal_common12/{a_extended,jdi}/predictions, results/modal_common12/opt,
results/runpod_d_opt/{base,predictions}. Output: docs/common12_tables/analysis_*.csv
Run: TSA_WORK=work/asos_final_v3 python -X utf8 scripts/analysis_common12.py
"""
import glob
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from final import alerts as AL  # noqa: E402
from final.evaluate import compare, score  # noqa: E402

DIRS = ["results/modal_common12/a_extended/predictions", "results/modal_common12/jdi/predictions",
        "results/modal_common12/opt", "results/runpod_d_opt/predictions", "results/runpod_d_opt/base"]
OUT = Path("docs/common12_tables")


def index():
    """{(model, setting, phase): path}; the first directory holding a (model, setting, phase) wins."""
    idx = {}
    for d in DIRS:
        for f in sorted(glob.glob(f"{d}/*__common__*.parquet")):
            _, setting, _, phase = Path(f).name.split("__")[:4]
            m = pd.read_parquet(f, columns=["model"]).model.unique() if "D__" not in Path(f).name else ["D"]
            for model in m:
                idx.setdefault((model, setting, phase), f)
    return idx


def frame(idx, model, setting, phase):
    d = pd.read_parquet(idx[(model, setting, phase)])
    if "model" in d:
        d = d[d.model.eq(model)] if model != "D" else d
    return d.assign(model=model, setting=setting, phase=phase).reset_index(drop=True)


def main():
    idx = index()
    models = sorted({m for m, _, _ in idx})

    # 1. setting choice by 2023
    val = []
    for (m, s, ph) in idx:
        if ph == "val":
            r = score(frame(idx, m, s, ph))[["h", "mae_station_equal"]].assign(model=m, setting=s)
            val.append(r)
    val = pd.concat(val)
    vt = val.pivot_table(index=["model", "setting"], columns="h", values="mae_station_equal")
    vt["mean"] = vt.mean(1)
    vt.round(3).to_csv(OUT / "analysis_val_by_setting.csv")
    chosen = vt["mean"].groupby(level=0).idxmin().map(lambda x: x[1]).to_dict()
    print("chosen by 2023 val:", chosen)

    # 2. 2024 final, chosen settings
    fin = {m: frame(idx, m, chosen[m], "final") for m in models if (m, chosen[m], "final") in idx}
    sc = pd.concat([score(d) for d in fin.values()])
    sc.to_csv(OUT / "analysis_final_chosen_scores.csv", index=False)
    # A_best: per horizon, the A model (at its chosen setting) with the lowest 2023 MAE at that horizon
    a_val = vt.loc[[(m, chosen[m]) for m in fin if m.startswith("A_")]].droplevel(1)
    best_h = {h: a_val[h].idxmin() for h in (0, 3, 6, 12)}
    print("A_best by 2023 val:", best_h)
    fin["A_best"] = pd.concat([fin[m][fin[m].h.eq(h)] for h, m in best_h.items()]).assign(model="A_best", setting="mixed")
    chosen["A_best"] = "mixed"
    rat = []
    for ref in ("B_lgbm", "A_best"):
        for m, d in fin.items():
            if m != ref:
                rat.append(compare(d, fin[ref]).assign(model=m, setting=chosen[m], ref=ref, ref_setting=chosen[ref]))
    rat = pd.concat(rat)
    rat.to_csv(OUT / "analysis_final_chosen_ratios.csv", index=False)
    print(sc.pivot_table(index="model", columns="h", values="mae_station_equal").round(2).to_string())
    print(rat[["ref", "model", "h", "mae_ratio", "ci_lo", "ci_hi"]].round(3).to_string(index=False))

    # 7. alerts: tune on 2023, apply to 2024
    al = []
    for m in fin:
        if m == "A_best":
            continue
        v = AL.load(idx[(m, chosen[m], "val")])
        t = AL.load(idx[(m, chosen[m], "final")])
        if m != "D":
            v, t = v[v.model.eq(m)], t[t.model.eq(m)]
        v, t = v.assign(model=m, setting=chosen[m]), t.assign(model=m, setting=chosen[m])
        tuned = AL.tune(v)
        al.append(AL.evaluate(t, tuned, (), n_boot=200))
        al.append(AL.evaluate(t, tuned, ("season",)))
    al = pd.concat(al, ignore_index=True)
    al.to_csv(OUT / "analysis_alerts_final.csv", index=False)
    top = al[al.season.isna() & al["mode"].eq("tuned")] if "season" in al else al[al["mode"].eq("tuned")]
    cols = ["model", "event", "h", "n_pos", "base_rate", "roc_auc", "pr_auc", "f1", "pod", "far", "csi", "status"]
    print(top[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
