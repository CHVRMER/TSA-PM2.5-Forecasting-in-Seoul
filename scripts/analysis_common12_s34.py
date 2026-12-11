"""Common-12 analysis, stages 3 and 4 (local, no training).

3. Selection policies: per model, every setting vs wind_k64 (paired MAE ratio, 2023 val and 2024 final),
   and an error-vs-size figure (mean neighbours used vs mean MAE).
4. Conditions (2024 final, settings chosen by 2023 in analysis_common12.py): MAE by season, wind sector, density tier,
   coastal, region and nearest-station distance; paired B / A_best and D / B per condition;
   s08 rules: kept rate by horizon x distance band and by upwind / crosswind / downwind direction.
Run after analysis_common12.py: TSA_WORK=work/asos_final_v3 python -X utf8 scripts/analysis_common12_s34.py
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis_common12 import OUT, frame, index  # noqa: E402
from final import config as C  # noqa: E402
from final.evaluate import compare, score  # noqa: E402

FIG = Path("docs/common12_figures")
CHOSEN = {"A_kriging": "wind_k64", "A_sarima_idw": "wind_k64", "B_lgbm": "wind_k64", "C_gcngru": "wind_k32", "D": "nearest_k64"}
A_BEST = {0: "A_kriging", 3: "A_sarima_idw", 6: "A_sarima_idw", 12: "A_sarima_idw"}
COND = ["season", "wind_sector", "density_tier", "coastal", "region_group", "dist_bin"]
SECTOR_DIR = {"N": 0, "E": 2, "S": 4, "W": 6}                 # wind FROM this sector -> upwind stations lie there


def stage3(idx):
    rows, size = [], []
    for m in ("A_idw", "B_lgbm", "C_gcngru", "D"):
        for ph in ("val", "final"):
            base = frame(idx, m, "wind_k64", ph)
            for s in sorted({s for mm, s, p in idx if mm == m and p == ph}):
                d = frame(idx, m, s, ph)
                sc = score(d)
                size.append(dict(model=m, setting=s, phase=ph, mae=sc.mae_station_equal.mean(),
                                 n_selected=d.n_selected.mean() if "n_selected" in d else np.nan))
                if s != "wind_k64":
                    rows.append(compare(d, base).assign(model=m, setting=s, phase=ph, ref="wind_k64"))
    r, z = pd.concat(rows), pd.DataFrame(size)
    r.to_csv(OUT / "analysis_policy_ratios.csv", index=False)
    z.to_csv(OUT / "analysis_policy_size.csv", index=False)
    f = z[z.phase.eq("final")]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for m, g in f.groupby("model"):
        ax.scatter(g.n_selected, g.mae, label=m)
        for _, x in g.iterrows():
            ax.annotate(x.setting.replace("optimized", "opt"), (x.n_selected, x.mae), fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax.set_xlabel("mean neighbours used (n_selected)")
    ax.set_ylabel("2024 MAE, mean over horizons (µg/m³)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "policy_error_vs_size.png", dpi=150)
    t = r[r.phase.eq("final")].assign(cell=lambda d: d.mae_ratio.round(2).astype(str) + " (" + d.ci_lo.round(2).astype(str) + "–" + d.ci_hi.round(2).astype(str) + ")")
    print(t.pivot_table(index=["model", "setting"], columns="h", values="cell", aggfunc="first").to_string())
    print(f.round(2).to_string(index=False))


def with_conditions(d, meta):
    d = d.drop(columns=[c for c in COND + ["nearest_valid_km"] if c in d])
    return d.merge(meta, on=["station_key", "time_kst", "h"], how="left", validate="one_to_one")


def stage4(idx):
    fin = {m: frame(idx, m, s, "final") for m, s in CHOSEN.items()}
    a = pd.concat([fin[m][fin[m].h.eq(h)] for h, m in A_BEST.items()]).assign(model="A_best", setting="mixed")
    models = {"A_best": a, "B": fin["B_lgbm"], "C": fin["C_gcngru"], "D": fin["D"]}
    meta = fin["B_lgbm"][["station_key", "time_kst", "h", "season", "wind_sector", "density_tier", "coastal",
                          "region_group", "nearest_valid_km"]].copy()
    meta["dist_bin"] = pd.cut(meta.nearest_valid_km, [0, 2, 5, 10, 1e9], labels=["<2km", "2-5km", "5-10km", ">10km"]).astype(str)
    meta = meta.drop(columns="nearest_valid_km")
    models = {k: with_conditions(v, meta) for k, v in models.items()}
    mae, rat = [], []
    for c in COND:
        for k, d in models.items():
            mae.append(score(d, by=(c,))[["h", c, "mae_station_equal", "n_stations", "n"]].assign(model=k, cond=c).rename(columns={c: "level"}))
        for a_, b_ in (("B", "A_best"), ("D", "B"), ("C", "B")):
            for lv in sorted(meta[c].dropna().unique()):
                da, db = models[a_][models[a_][c].eq(lv)], models[b_][models[b_][c].eq(lv)]
                if len(da) and len(db):
                    rat.append(compare(da, db).assign(a=a_, b=b_, cond=c, level=lv))
    mae, rat = pd.concat(mae), pd.concat(rat)
    mae.to_csv(OUT / "analysis_conditions_mae.csv", index=False)
    rat.to_csv(OUT / "analysis_conditions_ratios.csv", index=False)
    t = rat.assign(cell=lambda d: d.mae_ratio.round(2).astype(str) + " (" + d.ci_lo.round(2).astype(str) + "–" + d.ci_hi.round(2).astype(str) + ")")
    print(t.pivot_table(index=["a", "b", "cond", "level"], columns="h", values="cell", aggfunc="first").to_string())


def s08_rules():
    o = pd.read_parquet("handoff/lightgbm_20261210/s08/optimal_groups.parquet")
    o = o[o.rule_level.ne("global")].copy()
    j = o.group.str[4:].astype(int)
    nb = len(C.DIST_BANDS) - 1
    o["dir8"], o["band"] = j // nb, j % nb
    bands = [f"{C.DIST_BANDS[i]:.0f}-{C.DIST_BANDS[i + 1]:.0f}km" for i in range(nb)]
    o["band"] = o.band.map(dict(enumerate(bands)))
    by_band = o.pivot_table(index="h", columns="band", values="kept", aggfunc="mean")[bands]

    w = o[o.wind_sector.isin(SECTOR_DIR)].copy()
    off = (w.dir8 - w.wind_sector.map(SECTOR_DIR)) % 8
    w["side"] = np.select([off.isin([0, 1, 7]), off.isin([3, 4, 5])], ["upwind", "downwind"], "crosswind")
    by_side = w.pivot_table(index="h", columns="side", values="kept", aggfunc="mean")[["upwind", "crosswind", "downwind"]]
    out = pd.concat({"band": by_band, "side": by_side}, axis=1)
    out.round(3).to_csv(OUT / "analysis_s08_kept_rate.csv")
    print(out.round(2).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    by_band.plot(ax=axes[0], marker="o")
    axes[0].set_title("s08 kept rate by distance band")
    by_side.plot(ax=axes[1], marker="o")
    axes[1].set_title("s08 kept rate by wind side")
    for ax in axes:
        ax.set_xlabel("horizon h")
        ax.set_ylabel("share of cells kept")
        ax.set_xticks([0, 3, 6, 12])
    fig.tight_layout()
    fig.savefig(FIG / "s08_kept_rate.png", dpi=150)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    idx = index()
    stage3(idx)
    stage4(idx)
    s08_rules()
