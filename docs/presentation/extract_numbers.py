import numpy as np
"""Pull every number the deck shows from the repo's published tables into deck_data.json.
Run from the repo root: python -X utf8 docs/presentation/extract_numbers.py"""
import json
import pandas as pd

C12 = "analysis/common12_model_comparison_20261214/"
R1 = "analysis/local_r1_common64/"
H = [0, 3, 6, 12]
d = {}

m = pd.read_csv(C12 + "PPT_METRICS_NUMERIC.csv", encoding="utf-8-sig")
d["c12"] = {met: m[m.metric == met][["family", "setting", "h0", "h3", "h6", "h12", "mean", "mean_improvement_pct"]]
            .round(3).fillna("").to_dict("records") for met in ("mae", "rmse", "mbe")}
cnt = pd.read_csv(C12 + "TEST_COMMON_COUNTS.csv", encoding="utf-8-sig")
d["c12_counts"] = cnt[["h", "calendar_expected", "truth_valid", "all_methods_common"]].to_dict("records")

# 36-system table, parsed from the published markdown
rows = [l.strip().strip("|").split("|") for l in open(C12 + "TEST_COMMON_FULL_36.md", encoding="utf-8") if l.startswith("| ") and "---" not in l]
d["c12_full"] = [[c.strip() for c in r] for r in rows]

a = pd.read_csv(R1 + "region_season_horizon/results/annual_summary_verified.csv", encoding="utf-8-sig")
d["r1_annual"] = a[["h", "mae_a_paired", "mae_r1_paired", "skill_pct", "skill_lo", "skill_hi"]].round(2).to_dict("records")

r = pd.read_csv(R1 + "region_season_horizon/results/region_season_h_scores.csv", encoding="utf-8-sig")
r = r[r.season_scheme == "two"]
d["region"] = {f"{g}|{s}|{h}": round(v, 1) for g, s, h, v in r[["group", "season_label", "h", "skill_pct"]].itertuples(index=False)}
d["region_n"] = r.groupby("group").n_sites_expected.max().to_dict()
s = pd.read_csv(R1 + "region_season_horizon/results/all64_season_h_scores.csv", encoding="utf-8-sig")
d["season"] = {f"{l}|{h}": round(v, 2) for sc, l, h, v in s[["season_scheme", "season_label", "h", "skill_pct"]].itertuples(index=False) if sc in ("two", "four")}

ab = pd.read_csv(R1 + "ablation/annual_comparison.csv", encoding="utf-8-sig")
ab = ab[ab.aggregation_level == "all_targets"]
d["ablation"] = [{"g": g, "name": n, "h": int(h), "d": round(x, 3), "lo": round(lo, 3), "hi": round(hi, 3)}
                 for g, n, h, x, lo, hi in ab[["group", "removed_group", "h", "delta_mae", "delta_mae_ci_lo", "delta_mae_ci_hi"]].itertuples(index=False)]

o = pd.read_csv(R1 + "network_imbalance/tables/own_scores.csv", encoding="utf-8-sig")
o = o[(o.aggregation_level == "all_targets") & (o.season_scheme == "annual") & (o.filter_name == "all")]
d["imbalance"] = {f"{c}|{h}": round(v, 3) for c, h, v in o[["condition", "h", "mae"]].itertuples(index=False)}

g = pd.read_csv(R1 + "network_imbalance/tables/cn_gains.csv", encoding="utf-8-sig")
g = g[(g.aggregation_level == "all_targets") & (g.season_scheme == "annual") & (g.filter_name == "all")]
d["cn_gain"] = [{"p": c[-1], "h": int(h), "d": round(x, 4), "lo": round(lo, 4), "hi": round(hi, 4)}
                for c, h, x, lo, hi in g[["contrast", "h", "delta_cn", "delta_cn_ci_lo", "delta_cn_ci_hi"]].itertuples(index=False)]

# SHAP cold/warm group magnitudes: the published table in SHAP_RESULTS.md section 1
lines = open("analysis/targets64_shap_20261213/local_R1/SHAP_RESULTS.md", encoding="utf-8").read().split("## 1.")[1].split("## 2.")[0]
d["shap"] = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines.splitlines() if l.startswith("| ") and "---" not in l]

# spot checks against numbers quoted in the teams' READMEs
assert abs(d["c12"]["mae"][2]["mean_improvement_pct"] - 9.497) < 1e-3
assert [x["skill_pct"] for x in d["r1_annual"]] == [-0.78, 6.44, 8.49, 9.68]
assert abs(d["imbalance"]["R1|12"] - 6.5596) < 1e-3
assert d["shap"][0][0] == "h" and len(d["shap"]) == 9
assert any(x["g"] == "G5" and x["h"] == 12 and x["d"] == 0.215 for x in d["ablation"])

# High-concentration (>= 36, AirKorea "bad") skill and correlation from R1 published per-row predictions.
# Computed here (not a published table): pooled common rows, 7-day block bootstrap for the CSI difference.
cp = pd.read_parquet(R1 + "region_season_horizon/results/canonical_predictions.parquet",
                     columns=["h", "y", "yhat_B", "yhat_ref", "common", "block"])
cp = cp[cp.common]
rng = np.random.default_rng(11)
def cnt(y, f):
    o, e = y >= 36, f >= 36
    return np.array([(o & e).sum(), (~o & e).sum(), (o & ~e).sum()], float)  # hit, false alarm, miss
def csi(c): return c[0] / c.sum()
d["alerts"] = []
for h, g in cp.groupby("h"):
    blocks = g.block.to_numpy(); ub, inv = np.unique(blocks, return_inverse=True)
    cb = np.zeros((len(ub), 3)); cr = np.zeros((len(ub), 3))
    np.add.at(cb, inv, np.stack([((g.y >= 36) & (g.yhat_B >= 36)), ((g.y < 36) & (g.yhat_B >= 36)), ((g.y >= 36) & (g.yhat_B < 36))], 1).astype(float))
    np.add.at(cr, inv, np.stack([((g.y >= 36) & (g.yhat_ref >= 36)), ((g.y < 36) & (g.yhat_ref >= 36)), ((g.y >= 36) & (g.yhat_ref < 36))], 1).astype(float))
    diffs = []
    for _ in range(1000):
        i = rng.integers(0, len(ub), len(ub))
        diffs.append(csi(cb[i].sum(0)) - csi(cr[i].sum(0)))
    B, A = cb.sum(0), cr.sum(0); hi = g.y >= 36
    d["alerts"].append({"h": int(h), "n_bad": int(hi.sum()), "rate": round(float(hi.mean()) * 100, 2),
        "csi_B": round(csi(B), 3), "csi_A": round(csi(A), 3), "pod_B": round(B[0] / (B[0] + B[2]), 3), "pod_A": round(A[0] / (A[0] + A[2]), 3),
        "far_B": round(B[1] / (B[0] + B[1]), 3), "far_A": round(A[1] / (A[0] + A[1]), 3),
        "dcsi": round(csi(B) - csi(A), 3), "dcsi_lo": round(float(np.percentile(diffs, 2.5)), 3), "dcsi_hi": round(float(np.percentile(diffs, 97.5)), 3),
        "mae_hi_B": round(float((g.yhat_B - g.y)[hi].abs().mean()), 2), "mae_hi_A": round(float((g.yhat_ref - g.y)[hi].abs().mean()), 2),
        "mbe_hi_B": round(float((g.yhat_B - g.y)[hi].mean()), 2), "mbe_hi_A": round(float((g.yhat_ref - g.y)[hi].mean()), 2),
        "r_B": round(float(np.corrcoef(g.y, g.yhat_B)[0, 1]), 3), "r_A": round(float(np.corrcoef(g.y, g.yhat_ref)[0, 1]), 3)})
assert len(d["alerts"]) == 4
assert len(d["cn_gain"]) == 12
json.dump(d, open("docs/presentation/deck_data.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print("ok", len(d["c12_full"]), "rows in full table;", len(d["ablation"]), "ablation rows")
