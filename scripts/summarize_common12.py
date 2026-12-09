"""Summarise the twelve-site common runs: scores per model/setting/phase and paired ratios with CIs."""
import glob, os, sys
import pandas as pd
sys.path.insert(0, os.getcwd())
from final.evaluate import score, compare

R = "results/modal_common12"
def load(model, setting, phase):
    src = "a_extended" if model == "A" and setting != "full" else "jdi"
    f = glob.glob(f"{R}/{src}/predictions/{model}__{setting}__common__{phase}__*.parquet")
    assert len(f) == 1, (model, setting, phase, f)
    return pd.read_parquet(f[0])

settings = ["full", "nearest_k32", "nearest_k64", "wind_k32", "wind_k64"]
rows, ratios = [], []
for phase in ("val", "final"):
    for s in settings:
        preds = {m: load(m, s, phase) for m in "ABC"}
        for m, p in preds.items():
            sc = score(p); sc["setting"] = s; rows.append(sc)
        a = preds["A"]
        base = {h: a[a.model.eq("A_kriging" if h == 0 and s != "full" else "A_idw" if h == 0 else
                         "A_sarima_idw" if s != "full" else "A_persist") & a.h.eq(h)] for h in (0, 3, 6, 12)}
        simple = a[a.model.isin(["A_idw", "A_persist"])]
        for m in "BC":
            for bname, b in (("simple", simple), ("best_A", pd.concat(base.values()))):
                c = compare(preds[m], b, n_boot=1000)
                c["phase"], c["setting"], c["model"], c["baseline"] = phase, s, m, bname
                ratios.append(c)
        c = compare(preds["C"], preds["B"], n_boot=1000)
        c["phase"], c["setting"], c["model"], c["baseline"] = phase, s, "C", "B"
        ratios.append(c)
S = pd.concat(rows, ignore_index=True)
Q = pd.concat(ratios, ignore_index=True)
os.makedirs(f"{R}/summary", exist_ok=True)
S.to_csv(f"{R}/summary/scores.csv", index=False)
Q.to_csv(f"{R}/summary/ratios.csv", index=False)
print(S[["model","setting","phase","h","mae_station_equal","grade_acc_station_equal","csi_bad","coverage"]].round(3).to_string(index=False))
print(Q.columns.tolist())
