"""Build canonical predictions and all score tables for the 64-target region x season x horizon analysis.

Git Bash, from the repository root:
  export TSA_WORK="<prepared inputs folder>"   # README section 1 output (panel.npz, stations_master.parquet)
  "$PY" -X utf8 analysis/targets64_region_season_h/run.py --roster-zip <Evaluation_Targets64_v3_20261213.zip>
No training, no feature-cache rebuild: only the PM panel and the master table are read.
"""
import argparse
import io
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ["TSA_ANALYSIS_PROJECT"]).resolve()
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from final import config as C  # noqa: E402
from final import features as F  # noqa: E402
from final.evaluate import truth  # noqa: E402
import lib as L  # noqa: E402
import output_contract as O  # noqa: E402

ROSTER_ID = "6900234b88a3168eaf6d59049dfae16a45f258534d4a3b182b41f23f5ce9f6c5"
MUST_IN = ["KR:831481", "KR:336481", "KR:632132"]
MUST_OUT = ["KR:831494", "KR:336523", "KR:632461"]
B_FINAL = REPO / "models/b_wind_k64_common64/final/predictions.parquet"
B_META = REPO / "models/b_wind_k64_common64/final/meta.json"
B_INPUTS = REPO / "models/b_wind_k64_common64/final/inputs.parquet"
A_DIR = REPO / "results/asos_common64_A_v1/predictions"
OUT = HERE / "outputs"


def load_roster(zpath):
    z = zipfile.ZipFile(zpath)
    keys = json.loads(z.read("target_keys64.json").decode("utf-8"))
    sel = pd.read_csv(io.BytesIO(z.read("selected_targets64.csv")), encoding="utf-8-sig")
    assert keys["target_set_id"] == ROSTER_ID, keys["target_set_id"]
    ks = set(keys["targets"])
    assert len(ks) == 64 and ks == set(sel.station_key), "roster json/csv disagree"
    assert all(k in ks for k in MUST_IN) and not any(k in ks for k in MUST_OUT), "replacement check failed"
    from final.common_protocol import TARGETS64
    assert ks == set(TARGETS64), "roster differs from the code TARGETS64 used by the 64-target runs"
    return keys, sel


def load_ref(phase):
    saved = os.environ.get("TSA_ANALYSIS_BASELINE")
    if saved:
        path = Path(saved).resolve()
        a = pd.read_parquet(path)
        a["station_key"] = a.station_key.astype(str)
        a = a[[(m, s) == L.REF[int(h)][:2] for m, s, h in zip(a.model, a.setting, a.h)]]
        if "n_valid_donors" in a:
            a = a.rename(columns={"n_valid_donors": "n_selected"})
        if a.duplicated(["station_key", "time_kst", "h"]).any() or len(a) != 749120:
            raise ValueError("Saved baseline keys/population differ from final64")
        return path, a
    f, = sorted(A_DIR.glob(f"A__full__common__{phase}__loso_h0-3-6-12__targets-*.parquet"))
    a = pd.read_parquet(f)
    a["station_key"] = a.station_key.astype(str)
    a = a[[(m, s) == L.REF[h][:2] for m, s, h in zip(a.model, a.setting, a.h)]]
    assert not a.duplicated(["station_key", "time_kst", "h"]).any()
    return f, a


def canonical(year, b, a, sel):
    g = L.expected_grid(C.origins(), year, sel.station_key)
    g["year"] = year
    g = g.merge(b[["station_key", "time_kst", "h", "y_hat"]].rename(columns={"y_hat": "yhat_B"}),
                on=["station_key", "time_kst", "h"], how="left", validate="one_to_one", indicator="_b")
    g["B_row_saved"] = g.pop("_b").eq("both")
    ref = a[["station_key", "time_kst", "h", "y_hat", "model", "setting", "n_selected"]].rename(
        columns={"y_hat": "yhat_ref", "model": "reference_model", "setting": "reference_setting"})
    g = g.merge(ref, on=["station_key", "time_kst", "h"], how="left", validate="one_to_one")
    g["y"] = truth(g[["station_key", "time_kst", "h"]])
    for c in ("yhat_B", "yhat_ref"):
        bad = ~np.isfinite(g[c]) & g[c].notna()
        g.loc[bad, c] = np.nan                      # infinities are reported, not used
        g[f"{c}_nonfinite"] = bad
    g["truth_valid"] = np.isfinite(g.y)
    g["B_valid"] = g.truth_valid & np.isfinite(g.yhat_B)
    g["ref_valid"] = g.truth_valid & np.isfinite(g.yhat_ref)
    g["common"] = g.B_valid & g.ref_valid
    g["ref_failure"] = np.select([g.yhat_ref.isna() & g.reference_model.isna(), g.yhat_ref.isna()],
                                 ["reference_row_missing", "reference_nan(no valid donor or input)"], "")
    m_tau, m_o = g.tau_kst.dt.month.to_numpy(), g.time_kst.dt.month.to_numpy()
    g["season2_target"], g["season4_target"] = L.season2(m_tau), L.season4(m_tau)
    g["season2_origin"], g["season4_origin"] = L.season2(m_o), L.season4(m_o)
    g["block"] = L.week_block(g.tau_kst)
    meta = sel[["station_key", "station_name", "sido", "region_ko", "density_ko", "coastal_label",
                "is_existing12", "n_other_input_within_50km", "fewer_than_8_donors_static"]]
    g = g.merge(meta, on="station_key", validate="many_to_one")
    g["group12"] = np.where(g.is_existing12, "existing12", "additional52")
    g["model"], g["setting"], g["seed"], g["phase"] = "B_lgbm", "wind_k64", 11, "final" if year == 2024 else "val"
    g["reference_label"] = g.h.map({h: L.REF[h][2] for h in L.H})
    g["reference_model"] = g.reference_model.fillna(g.h.map({h: L.REF[h][0] for h in L.H}))
    g["reference_setting"] = g.reference_setting.fillna("full")
    return g


def long_by_scheme(g):
    two = g.assign(season_scheme="two", season_label=g.season2_target)
    four = g.assign(season_scheme="four", season_label=g.season4_target)
    return pd.concat([two, four], ignore_index=True)


def add_station_ci(cells, bs, keys):
    rows = []
    for k, part in bs.groupby(keys + ["station_key"], observed=True):
        lo, hi, nb, nv, stt = L.boot_ratio(part)
        rows.append((*k, lo, hi, nb, nv, stt))
    ci = pd.DataFrame(rows, columns=keys + ["station_key", "ratio_lo", "ratio_hi", "ci_blocks", "ci_valid_reps", "ci_status"])
    out = cells.merge(ci, on=keys + ["station_key"], how="left")
    out["ci_status"] = out.ci_status.fillna("no_common_cases")
    out["skill_lo"], out["skill_hi"] = L.ci_to_skill(out.ratio_lo, out.ratio_hi)
    return out


def groups(sel):
    g = {"all64": [("all64", sel.station_key.tolist())]}
    for col, name in (("region_ko", "region"), ("sido", "sido"), ("density_ko", "density"),
                      ("coastal_label", "coastal")):
        g[name] = [(v, sel.station_key[sel[col].eq(v)].tolist()) for v in sorted(sel[col].unique())]
    g["group12"] = [("existing12", sel.station_key[sel.is_existing12].tolist()),
                    ("additional52", sel.station_key[~sel.is_existing12].tolist())]
    g["donors50"] = [("lt8_within50km", sel.station_key[sel.fewer_than_8_donors_static].tolist()),
                     ("ge8_within50km", sel.station_key[~sel.fewer_than_8_donors_static].tolist())]
    return g


def group_tables(station_cells, bs, sel, keys):
    out = []
    for gtype, items in groups(sel).items():
        for label, mem in items:
            s = L.group_summary(station_cells, mem, keys)
            cis = []
            for k, part in bs[bs.station_key.isin(mem)].groupby(keys, observed=True):
                lo, hi, nb, nv, stt = L.boot_ratio(part, expected_stations=mem)
                cis.append((*k, lo, hi, nb, nv, stt))
            ci = pd.DataFrame(cis, columns=keys + ["ratio_lo", "ratio_hi", "ci_blocks", "ci_valid_reps", "ci_status"])
            s = s.merge(ci, on=keys, how="left")
            s.insert(0, "group_type", gtype); s.insert(1, "group", label)
            out.append(s)
    t = pd.concat(out, ignore_index=True)
    t["ci_status"] = t.ci_status.fillna("no_common_cases")
    t["skill_lo"], t["skill_hi"] = L.ci_to_skill(t.ratio_lo, t.ratio_hi)
    return t


def same_valid_time(g):
    """Align h0/h3/h6/h12 on the same station and target time tau; keep tau where all four are valid."""
    c = g[g.common][["station_key", "tau_kst", "h", "y", "yhat_B", "yhat_ref", "season2_target", "season4_target",
                     "region_ko", "block"]]
    full = c.groupby(["station_key", "tau_kst"]).h.transform("size").eq(len(L.H))
    c = c[full]
    rows = []
    for scheme, col in (("all", None), ("two", "season2_target"), ("four", "season4_target")):
        labels = ["all"] if col is None else L.SEASON_ORDER[scheme]
        for lab in labels:
            d = c if col is None else c[c[col].eq(lab)]
            for h in L.H:
                e = d[d.h.eq(h)].assign(aB=lambda x: (x.yhat_B - x.y).abs(), aR=lambda x: (x.yhat_ref - x.y).abs())
                st = e.groupby("station_key").agg(B=("aB", "mean"), R=("aR", "mean"), n=("aB", "size"))
                rows.append({"season_scheme": scheme, "season_label": lab, "h": h, "n_sites": len(st),
                             "n_common_tau": int(st.n.sum()), "mae_B_paired": st.B.mean(),
                             "mae_ref_paired": st.R.mean(),
                             "skill_pct": 100 * (1 - st.B.mean() / st.R.mean()) if len(st) else np.nan,
                             "sample_scope": "same_valid_tau_all_four_horizons"})
    return pd.DataFrame(rows)


def representative(paired):
    p = paired.copy()
    p["quality_ok"] = (p.n_common >= 200) & (p.n_dates >= 30) & (p.common_rate >= 0.8)
    p["quality_reason"] = np.select(
        [p.n_common < 200, p.n_dates < 30, p.common_rate < 0.8],
        ["n_common<200", "distinct_dates<30", "common_rate<0.8"], "")
    q = p[p.quality_ok & p.skill_pct.notna()].copy()
    scheme_rank = {"two": 0, "four": 1}
    season_rank = {s: i for i, s in enumerate(["cold", "warm", "spring", "summer", "autumn", "winter"])}
    q["_tie"] = list(zip(q.station_key, q.season_scheme.map(scheme_rank), q.season_label.map(season_rank), q.h))
    picks, raws = [], []
    for cls, mask, key in (("improved", q.skill_pct > 1, lambda d: -d.skill_pct),
                           ("worsened", q.skill_pct < -1, lambda d: d.skill_pct),
                           ("small_difference", q.skill_pct.abs() <= 1, lambda d: d.skill_pct.abs())):
        d = q[mask].assign(_k=lambda x: key(x)).sort_values(["_k", "_tie"])
        n_want = 3 if cls == "small_difference" else 5
        seen, got = set(), []
        for _, r in d.iterrows():
            if r.station_key in seen:
                continue
            seen.add(r.station_key); got.append(r)
            if len(got) == n_want:
                break
        for i, r in enumerate(got, 1):
            picks.append({**r.drop(labels=["_k", "_tie"]).to_dict(), "case_class": cls, "rank_in_class": i,
                          "n_available_in_class": int(mask.sum())})
        raw = d.drop(columns=["_k", "_tie"]).assign(case_class=cls)
        raw["raw_rank"] = range(1, len(raw) + 1)
        raws.append(raw)
    return pd.DataFrame(picks), pd.concat(raws, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roster-zip", required=True)
    ap.add_argument("--out-dir", help="Fresh output directory; local R1 defaults to outputs_local_r1 and rejects historical outputs")
    a = ap.parse_args()
    meta = json.loads(B_META.read_text(encoding="utf-8"))
    global OUT
    OUT = O.output_directory(HERE, meta, a.out_dir)
    exclusion_evidence = O.saved_split_evidence(B_META, meta)
    OUT.mkdir(parents=True, exist_ok=True)
    keys, sel = load_roster(a.roster_zip)
    sel = sel.copy(); sel["is_existing12"] = sel.is_existing12.astype(bool)
    sel["fewer_than_8_donors_static"] = sel.fewer_than_8_donors_static.astype(bool)
    assert set(meta["targets"]) == set(keys["targets"]) and meta["phase"] == "final" and meta["seed"] == 11
    assert meta["setting"] == "wind_k64" and meta["scheme"] == "common" and meta["model"] == "B"
    b = pd.read_parquet(B_FINAL); b["station_key"] = b.station_key.astype(str)
    assert not b.duplicated(["station_key", "time_kst", "h"]).any() and set(b.station_key) == set(keys["targets"])
    a_file, ref = load_ref("final")
    g = canonical(2024, b, ref, sel)
    assert len(g) == 749_120, len(g)
    assert (g.time_kst.dt.year == 2024).all() and (g.tau_kst.dt.year == 2024).all()
    exp = g.groupby("h").size().div(64).to_dict()
    assert exp == {0: 2928, 3: 2927, 6: 2926, 12: 2924}, exp
    # truth cross-check against the labels the B run stored with its inputs
    yi = pd.read_parquet(B_INPUTS, columns=["station_key", "time_kst", "y_h0", "y_h3", "y_h6", "y_h12"])
    yi["station_key"] = yi.station_key.astype(str)
    yl = yi.melt(["station_key", "time_kst"], var_name="h", value_name="y_run")
    yl["h"] = yl.h.str[3:].astype(int)
    chk = g[["station_key", "time_kst", "h", "y"]].merge(yl, on=["station_key", "time_kst", "h"], how="left")
    both = np.isfinite(chk.y) & np.isfinite(chk.y_run)
    truth_check = {"rows_compared": int(both.sum()),
                   "max_abs_diff": float(np.abs(chk.y - chk.y_run)[both].max()),
                   "finite_here_missing_in_run": int((np.isfinite(chk.y) & ~np.isfinite(chk.y_run)).sum()),
                   "finite_in_run_missing_here": int((~np.isfinite(chk.y) & np.isfinite(chk.y_run)).sum())}
    if (truth_check["finite_here_missing_in_run"] or truth_check["finite_in_run_missing_here"]
            or truth_check["max_abs_diff"] > 1e-8 or truth_check["rows_compared"] != 700568):
        raise ValueError(f"R1 input labels differ from prepared PM truth: {truth_check}")
    g.to_parquet(OUT / "canonical_predictions.parquet", index=False)

    lg = long_by_scheme(g)
    ckeys = ["season_scheme", "season_label", "h"]
    st = L.cell_table(lg, ["station_key"] + ckeys)
    assert len(st) == 1536, len(st)
    bs = L.block_sums(lg[lg.common], ckeys)
    st = add_station_ci(st, bs, ckeys)
    st.loc[st.n_common.eq(0), "ci_status"] = "no_common_cases"
    info = sel.set_index("station_key")[["station_name", "sido", "region_ko", "density_ko", "coastal_label",
                                         "is_existing12", "n_other_input_within_50km"]]
    st = st.merge(info, left_on="station_key", right_index=True)
    ids = dict(year=2024, phase="final", model="B_lgbm", setting="wind_k64", seed=11)
    for k, v in reversed(list(ids.items())):
        st.insert(0, k, v)
    st["reference_model"] = st.h.map(lambda h: L.REF[h][0]); st["reference_setting"] = "full"
    st["reference_label"] = st.h.map(lambda h: L.REF[h][2])
    own_cols = [c for c in st.columns if not c.startswith(("mae_", "rmse_", "mbe_", "skill", "ratio_", "ci_", "neighbors"))]
    st["sample_scope"] = "own_valid"
    st[own_cols + ["sample_scope"]].to_csv(OUT / "station_season_h_scores.csv", index=False)
    pc = [c for c in st.columns if c not in ("B_mae", "B_rmse", "B_mbe", "ref_mae", "ref_rmse", "ref_mbe")]
    paired = st[pc].assign(sample_scope="paired_common")
    paired.to_csv(OUT / "paired_station_season_h.csv", index=False)
    st[["station_key", *ckeys, "n_expected", "n_truth", "n_model_valid", "n_reference_valid", "n_common",
        "truth_availability", "model_output_rate", "reference_output_rate", "common_rate", "n_dates",
        "n_blocks", "neighbors_mean", "status"]].to_csv(OUT / "sample_availability.csv", index=False)

    gt = group_tables(st, bs, sel, ckeys)
    for k, v in reversed(list(ids.items())):
        gt.insert(0, k, v)
    gt["reference_model"] = gt.h.map(lambda h: L.REF[h][0]); gt["reference_setting"] = "full"
    gt["reference_label"] = gt.h.map(lambda h: L.REF[h][2]); gt["sample_scope"] = "paired_common(station-equal)"
    gt.to_csv(OUT / "group_season_h_scores_all.csv", index=False)
    gt[gt.group_type.eq("region")].to_csv(OUT / "region_season_h_scores.csv", index=False)
    gt[gt.group_type.eq("sido")].to_csv(OUT / "sido_season_h_scores.csv", index=False)
    gt[gt.group_type.eq("all64")].to_csv(OUT / "all64_season_h_scores.csv", index=False)
    e12 = gt[gt.group_type.eq("group12")].copy()
    dist = paired.groupby(["is_existing12", *ckeys]).skill_pct.describe(
        percentiles=[.25, .5, .75])[["count", "25%", "50%", "75%"]].reset_index()
    dist["group"] = np.where(dist.is_existing12, "existing12", "additional52")
    dist = dist.drop(columns="is_existing12").rename(columns={"count": "n_sites_skill", "25%": "site_skill_q25",
                                                              "50%": "site_skill_median", "75%": "site_skill_q75"})
    pos = paired.assign(group=np.where(paired.is_existing12, "existing12", "additional52")).groupby(
        ["group", *ckeys]).skill_pct.agg(n_sites_improved=lambda s: int((s > 0).sum()))
    e12 = e12.merge(dist, on=["group", *ckeys]).merge(pos.reset_index(), on=["group", *ckeys])
    e12.to_csv(OUT / "existing12_vs_additional52.csv", index=False)

    svt = same_valid_time(g)
    for k, v in reversed(list(ids.items())):
        svt.insert(0, k, v)
    svt.to_csv(OUT / "same_valid_time_horizon_scores.csv", index=False)

    reps, raw = representative(paired)
    reps.insert(0, "selection_note", "post-hoc: chosen after seeing 2024 results")
    reps.to_csv(OUT / "representative_13_cases.csv", index=False)
    raw.to_csv(OUT / "raw_ranked_cases.csv", index=False)

    # annual reconciliation: station-equal own MAE per h on all 2024 cases vs. the team's saved table
    ann = []
    for h in L.H:
        d = g[g.h.eq(h)]
        for col, lab in (("yhat_B", "B"), ("yhat_ref", "ref")):
            ok = np.isfinite(d.y) & np.isfinite(d[col])
            ann.append({"h": h, "method": lab, "mae_station_equal_own": d[ok].assign(
                a=(d[col] - d.y).abs()).groupby("station_key").a.mean().mean()})
    ann = pd.DataFrame(ann)
    try:
        if O.is_local_r1(meta):
            team = pd.read_csv(B_META.parent.parent / "evidence/annual_own_scores.csv").assign(method="B")
        else:
            team = pd.read_csv(REPO / "docs/common64_tables/final_scores.csv")
            team = team[team.h.isin(L.H)][["model", "h", "mae_station_equal"]]
            team["method"] = np.where(team.model.str.startswith("B"), "B", "ref")
            team = team[(team.method.eq("B")) | (team.model.eq(team.h.map(lambda h: L.REF[h][0]))) ]
        ann = ann.merge(team[["h", "method", "mae_station_equal"]].rename(
            columns={"mae_station_equal": "team_saved_mae_station_equal"}), on=["h", "method"], how="left")
    except FileNotFoundError:
        ann["team_saved_mae_station_equal"] = np.nan
    ann["abs_diff"] = (ann.mae_station_equal_own - ann.team_saved_mae_station_equal).abs()
    ann["reconciliation_source"] = "published_local_R1_annual_own_scores" if O.is_local_r1(meta) else "historical_teammate_scores"
    if O.is_local_r1(meta):
        ann = ann.rename(columns={"team_saved_mae_station_equal": "r1_saved_mae_station_equal"})
    if O.is_local_r1(meta):
        checks = ann.loc[ann.method.eq("B"), "abs_diff"]
        if len(checks) != 4 or checks.isna().any() or (checks > 1e-10).any():
            raise ValueError("Annual R1 own scores differ from the published model evidence")
    ann.to_csv(OUT / "check_annual_reconciliation.csv", index=False)

    git = lambda *c: subprocess.run(["git", "-C", str(REPO), *c], capture_output=True, text=True).stdout.strip()
    manifest = {
        "purpose": "post-hoc 64-target local R1 analysis, no training",
        "ci_population_rule": "retain fixed intended station set; missing member => missing_target_data and no CI; point estimate reports available members",
        "analysis_source": "copied existing analysis with strict truth and fixed-site CI guards; analysis_code SHA256 identifies the actual executed files",
        "model_source": meta.get("model_source", "historical_teammate_common64"),
        "output_directory": str(OUT),
        "historical_outputs_preserved": O.is_local_r1(meta),
        "code_commit": git("rev-parse", "HEAD"), "analysis_code": {p.name: L.sha256(p) for p in sorted(HERE.glob("*.py"))},
        "roster": {"zip": Path(a.roster_zip).name, "zip_sha256": L.sha256(a.roster_zip), "target_set_id": keys["target_set_id"],
                   "version": keys.get("version"), "n": 64, "includes": MUST_IN, "excludes": MUST_OUT,
                   "code_TARGETS64_equal": True, "repo_target_set_id_other_serialization": "e65f4a020caa..."},
        "inputs": {"B_final_predictions": {"path": str(B_FINAL.relative_to(REPO)), "sha256": L.sha256(B_FINAL)},
                   "B_meta": {"path": str(B_META.relative_to(REPO)), "sha256": L.sha256(B_META),
                              "experiment_design": meta.get("experiment_design"), "target_set_id": meta.get("target_set_id"),
                              "train_rows_by_h": {h: v["train_rows"] for h, v in meta["horizons"].items()},
                              "rounds_by_h": {h: v["rounds"] for h, v in meta["horizons"].items()}},
                   "A_reference_final": {"path": str(a_file), "sha256": L.sha256(a_file),
                                         "how": "reused previously saved Local-Full(50km) IDW/spatial-persistence predictions without regeneration"},
                   "truth_panel": {"path": "<TSA_WORK>/panel.npz",
                                   "sha256": L.sha256(Path(os.environ["TSA_WORK"]) / "panel.npz"),
                                   "time_axis": "final.config.HOURS (KST, hourly); tau = origin + h hours, same-year only"}},
        "truth_cross_check_vs_B_run_labels": truth_check,
        "definitions": {"seasons": "KST month of target time tau; two: cold 11-3 / warm 4-10; four: MAM/JJA/SON/DJF",
                        "skill_pct": "100*(1-MAE_B_paired/MAE_ref_paired), paired_common rows",
                        "group_aggregation": "station metrics first, then equal weight over stations",
                        "ci": "7-day KST date blocks of tau (anchor 1970-01-01 KST), 1000 reps, seed 11; same draw for all "
                              "member stations and both methods; min 5 blocks, min 900 valid reps; no multiple-comparison correction",
                        "expected_per_site": {"0": 2928, "3": 2927, "6": 2926, "12": 2924}, "expected_total": 749120},
        "training_exclusion_evidence": exclusion_evidence,
        "val_2023_appendix": ("not produced: local R1 deliberately skips external 2023 target refits; internal 2023 tuning is retained"
                              if O.is_local_r1(meta) else "not produced: historical Common64 B external val predictions not bundled"),
    }
    (OUT / "analysis_manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    if O.is_local_r1(meta):
        report = ["# 로컬 R1 지역·계절·지평 분석", "",
                  "현재 로컬 R1의 새 분석입니다. 과거 팀원 모델 outputs와 상위 RESULTS.md는 보존했습니다.",
                  "모델·분할 근거는 analysis_manifest.json, 계절별 대응 성능은 paired_station_season_h.csv를 확인해 주세요.",
                  "아래 연간 값은 방법별 자체 유효 사례의 지점 동일 가중 MAE입니다. 개선율은 공통 사례 표를 사용합니다.", "",
                  "| 지평 | 방법 | 연간 자체 MAE |", "|---|---|---:|"]
        for r in ann.itertuples():
            report.append(f"| {r.h} | {'R1' if r.method == 'B' else '주 기준선'} | {r.mae_station_equal_own:.6f} |")
        (OUT / "RESULTS.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    print(json.dumps(truth_check), "\n", ann.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
