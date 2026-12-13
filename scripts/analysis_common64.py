"""Common-64 analysis (local, no training): B LightGBM Wind-K64 vs main A baselines.

Reference per horizon: h0 A_idw full, h3/6/12 A_persist full (spatial persistence).
Paired station-equal MAE ratio on common valid rows, two-way block bootstrap (final.evaluate.compare),
overall and by stratum (region, density, coastal, <8 donors within 50 km, existing-12 vs added-52).
Also: on the 12 original sites, new 64-run B vs the old 12-run B (both wind_k64, seed 11).

Inputs (local, not committed): results/common64/predictions/*.parquet (pod run, target set e65f4a020caa),
results/modal_common12/jdi/predictions (old 12-site B). Output: docs/common64_tables/*.csv
Run: TSA_WORK=work/asos_final_v3 python -X utf8 scripts/analysis_common64.py
"""
import glob
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from final.evaluate import compare, score  # noqa: E402

PRED = "results/common64/predictions"
OLD12 = "results/modal_common12/jdi/predictions"
OUT = Path("docs/common64_tables")
ROSTER = Path("cohorts/targets64_v3")


def load(model, phase, d=PRED):
    f, = glob.glob(f"{d}/{model}__{'wind_k64' if model == 'B' else 'full'}__common__{phase}__*.parquet")
    p = pd.read_parquet(f)
    p["station_key"] = p.station_key.astype(str)
    return p


def strata():
    r = pd.read_csv(ROSTER / "selected_targets63_from_v2.csv", encoding="utf-8-sig")
    s = r[["station_key", "is_existing12", "fewer_than_8_donors_static"]].copy()
    # KR:632132 (Gangneung, replaces Sokcho): 5 input stations within 50 km, not in the original 12
    s.loc[len(s)] = ["KR:632132", False, True]
    keys = json.loads((ROSTER / "target_keys64.json").read_text(encoding="utf-8"))["targets"]
    assert sorted(s.station_key) == sorted(keys), "roster and target_keys64 disagree"
    s["group12"] = s.is_existing12.map({True: "existing12", False: "added52"})
    s["donors"] = s.fewer_than_8_donors_static.map({True: "lt8_within50km", False: "ge8_within50km"})
    return s[["station_key", "group12", "donors"]]


def ratios(b, a, by):
    rows = [compare(b, a).assign(stratum="all", level="all")]
    for col in by:
        for lv in sorted(b[col].dropna().astype(str).unique()):
            keep = b.station_key[b[col].astype(str).eq(lv)].unique()
            rows.append(compare(b[b.station_key.isin(keep)], a[a.station_key.isin(keep)])
                        .assign(stratum=col, level=lv, n_sites=len(keep)))
    return pd.concat(rows, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    st = strata()
    by = ["region_group", "density_tier", "coastal", "group12", "donors"]
    for phase in ("val", "final"):
        b = load("B", phase).merge(st, on="station_key", validate="many_to_one")
        a = load("A", phase).merge(st, on="station_key", validate="many_to_one")
        sc = pd.concat([score(b), score(a)])
        sc.to_csv(OUT / f"{phase}_scores.csv", index=False)
        r = ratios(b, a, by)
        r.to_csv(OUT / f"{phase}_ratios_B_vs_A.csv", index=False)
        print(f"== {phase}\n", sc.pivot_table(index="model", columns="h", values="mae_station_equal").round(3).to_string())
        print(r[r.stratum.eq("all")].round(3).to_string())
    # old 12-site B vs new 64-site B on the 12 original sites
    keep = st.station_key[st.group12.eq("existing12")]
    rows = []
    for phase in ("val", "final"):
        new, old = load("B", phase), load("B", phase, OLD12)
        assert set(old.station_key) == set(keep), "old 12-site file does not cover the 12 original sites"
        rows.append(compare(new[new.station_key.isin(keep)], old).assign(phase=phase))
    o = pd.concat(rows, ignore_index=True)
    o.to_csv(OUT / "existing12_new64_vs_old12.csv", index=False)
    print("== new64 / old12 on the 12 sites\n", o.round(3).to_string())


if __name__ == "__main__":
    main()
