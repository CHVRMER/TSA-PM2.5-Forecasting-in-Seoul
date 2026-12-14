"""Recompute every completed Common12 system on one shared 2024 test mask per h.

Only reads frozen predictions and PM observations; does not train or alter sources.
Use --raw/--panel/--modified to reproduce on a different checkout.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

HS = (0, 3, 6, 12)
POLICIES = ("full", "nearest_k64", "nearest_k32", "wind_k64", "wind_k32", "optimized_k64", "optimized_k32")
DISPLAY = {"full": "Local-Full(50km)", "nearest_k64": "Nearest-K64", "nearest_k32": "Nearest-K32",
           "wind_k64": "Wind-K64", "wind_k32": "Wind-K32", "optimized_k64": "Optimized-K64",
           "optimized_k32": "Optimized-K32", "target_current_observed": "목표 현재 실측 유지†"}
LABEL = {"A_idw": "일반 IDW", "A_persist": "공간 지속", "A_kriging": "보통 크리깅",
         "A_sarima_idw": "SARIMA+IDW", "A_modified_idw": "Modified IDW",
         "Temporal_persistence": "목표 실측 시간 지속†", "B_lgbm": "LightGBM",
         "C_gcngru": "GCN-GRU", "D_dcrnn": "DCRNN"}
CHOSEN = {"Baseline": ("A_idw", "A_persist", "full"),
          "A": ("A_kriging", "A_sarima_idw", "wind_k64"),
          "B": ("B_lgbm", "B_lgbm", "wind_k64"),
          "C": ("C_gcngru", "C_gcngru", "wind_k32"),
          "D": ("D_dcrnn", "D_dcrnn", "nearest_k64")}
SHORT = {"Baseline": "기준선 · Local-Full(50km)", "A": "A · Wind-K64",
         "B": "LightGBM · Wind-K64", "C": "GCN-GRU · Wind-K32", "D": "DCRNN · Nearest-K64"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def markdown(frame: pd.DataFrame) -> str:
    clean = lambda value: str(value).replace("|", "/")
    return "\n".join(["| " + " | ".join(map(clean, frame.columns)) + " |",
                      "| " + " | ".join(["---"] * len(frame.columns)) + " |"] +
                     ["| " + " | ".join(map(clean, row)) + " |"
                      for row in frame.itertuples(index=False, name=None)])


def score(frame: pd.DataFrame, prediction: str) -> tuple[dict, pd.DataFrame]:
    error = frame[prediction] - frame["truth"]
    values = pd.DataFrame({"station_key": frame.index.get_level_values("station_key"),
                           "ae": error.abs().to_numpy(), "se": error.to_numpy() ** 2,
                           "error": error.to_numpy()})
    site = values.groupby("station_key", observed=True).mean()
    site["rmse"] = np.sqrt(site["se"])
    assert len(site) == 12
    return {"mae": float(site["ae"].mean()), "rmse": float(site["rmse"].mean()),
            "mbe": float(site["error"].mean()), "mabe": float(site["error"].abs().mean()),
            "n": len(frame), "n_stations": 12}, site.reset_index()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--raw", type=Path, default=Path("C:/Users/kimjy/Desktop/common12_predictions_20261212"))
    ap.add_argument("--panel", type=Path, default=Path("C:/Users/kimjy/Desktop/Time Series Analysis/Project/Git_clone/work/asos_final_v3_20261206/panel.npz"))
    ap.add_argument("--modified", type=Path, default=Path(__file__).resolve().parent.parent / "Modified_IDW_Comparison_20261211/41a0ca086c381e51d824/predictions.parquet")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source_paths = [args.panel.resolve(), args.modified.resolve(), (args.raw / "manifest.csv").resolve()]
    source_hashes = {str(path): sha(path) for path in source_paths}
    manifest = pd.read_csv(args.raw / "manifest.csv")
    records: dict[tuple[str, str], pd.Series] = {}
    source_map = []
    for row in manifest.itertuples(index=False):
        if row.phase != "final" or row.setting not in POLICIES:
            continue
        path = (args.raw / row.file).resolve()
        source_hashes[str(path)] = sha(path)
        df = pd.read_parquet(path, columns=["station_key", "time_kst", "h", "y_hat", "model", "phase", "setting", "seed", "scheme", "scenario"])
        expected_seed = 0 if row.model == "A" else 11
        assert df.phase.eq("final").all() and df.seed.eq(expected_seed).all()
        assert df.scheme.eq("common").all() and df.scenario.eq("loso").all()
        assert set(df.time_kst.dt.year) == {2024}
        for model, part in df.groupby("model", sort=False):
            if row.file.startswith("A_extended/") and model in ("A_idw", "A_persist"):
                continue
            assert part.setting.eq(row.setting).all()
            key = (model, row.setting)
            assert key not in records, key
            s = part.set_index(["station_key", "time_kst", "h"])["y_hat"]
            assert not s.index.has_duplicates
            records[key] = s
            source_map.append({"model": model, "setting": row.setting, "file": str(path), "sha256": source_hashes[str(path)]})
    modified = pd.read_parquet(args.modified)
    modified = modified[modified.phase.eq("final") & modified.model.eq("A_modified_idw")]
    assert set(modified.time_kst.dt.year) == {2024}
    assert modified.seed.eq(0).all()
    for setting, part in modified.groupby("setting", sort=False):
        key = ("A_modified_idw", setting)
        s = part.set_index(["station_key", "time_kst", "h"])["y_hat"]
        assert not s.index.has_duplicates
        records[key] = s
        source_map.append({"model": key[0], "setting": setting, "file": str(args.modified.resolve()), "sha256": source_hashes[str(args.modified.resolve())]})
    assert len(records) == 46, len(records)
    targets = sorted(records[("A_idw", "full")].index.get_level_values("station_key").unique())
    assert len(targets) == 12
    with np.load(args.panel) as data:
        pm = data["pm25"]
        panel_keys = list(data["keys"])
        hours = pd.to_datetime(data["hours_utc"], unit="h", utc=True).tz_convert("Asia/Seoul")
    panel_index = {str(key): i for i, key in enumerate(panel_keys)}
    temporal = ("Temporal_persistence", "target_current_observed")
    units = list(records) + [temporal]
    unit_names = {unit: unit[0] + "::" + unit[1] for unit in units}
    metrics, sites, counts, exclusion, mask_rows, mask_proofs = [], [], [], [], [], {}
    for h in HS:
        origins = pd.date_range("2024-01-01", "2024-12-31 21:00:00", freq="3h", tz="Asia/Seoul")
        origins = origins[(origins + pd.Timedelta(hours=h)).year == 2024]
        index = pd.MultiIndex.from_product([targets, origins], names=["station_key", "time_kst"])
        times = pd.DatetimeIndex(index.get_level_values("time_kst"))
        rr = hours.get_indexer(times + pd.Timedelta(hours=h))
        cr = hours.get_indexer(times)
        cc = np.array([panel_index[key] for key in index.get_level_values("station_key")])
        assert (rr >= 0).all() and (cr >= 0).all()
        frame = pd.DataFrame({"truth": pm[rr, cc].astype(float)}, index=index)
        available = []
        for unit, series in records.items():
            if h not in series.index.get_level_values("h"):
                continue
            part = series.xs(h, level="h")
            frame[unit_names[unit]] = part.reindex(index).to_numpy(float)
            available.append(unit)
        if h > 0:
            frame[unit_names[temporal]] = pm[cr, cc].astype(float)
            available.append(temporal)
        truth_ok = np.isfinite(frame["truth"].to_numpy())
        common = np.isfinite(frame.to_numpy()).all(axis=1)
        operational_cols = ["truth"] + [unit_names[u] for u in available if u != temporal]
        operational = np.isfinite(frame[operational_cols].to_numpy()).all(axis=1)
        chosen_cols = ["truth"] + [unit_names[(pair[0] if h == 0 else pair[1], pair[2])] for pair in CHOSEN.values()]
        chosen_mask = np.isfinite(frame[chosen_cols].to_numpy()).all(axis=1)
        clean = frame.loc[common].copy()
        assert clean.index.get_level_values("station_key").nunique() == 12
        proof_text = "\n".join(f"{s}|{t.isoformat()}|{h}" for s, t in clean.index)
        mask_proofs[str(h)] = hashlib.sha256(proof_text.encode()).hexdigest()
        kept = clean.reset_index()[["station_key", "time_kst"]]
        kept["h"] = h
        mask_rows.append(kept)
        counts.append({"h": h, "calendar_expected": len(index), "truth_valid": int(truth_ok.sum()),
                       "representative5_common": int(chosen_mask.sum()),
                       "all_operational_common": int(operational.sum()), "all_methods_common": int(common.sum()),
                       "diagnostic_additional_exclusions": int(operational.sum() - common.sum()),
                       "n_methods_at_h": len(available), "n_stations": 12,
                       "coverage_calendar": float(common.mean())})
        for unit in available:
            col = unit_names[unit]
            valid = np.isfinite(frame[col].to_numpy())
            own = truth_ok & valid
            original, _ = score(frame.loc[own], col)
            result, per = score(clean, col)
            result.update(model=unit[0], setting=unit[1], h=h, phase="final", year=2024,
                          source_valid_n=original["n"])
            metrics.append(result)
            per["model"], per["setting"], per["h"] = unit[0], unit[1], h
            sites.append(per)
            for station_key in targets:
                ss = index.get_level_values("station_key") == station_key
                exclusion.append({"model": unit[0], "setting": unit[1], "h": h,
                                  "station_key": station_key, "truth_valid": int((truth_ok & ss).sum()),
                                  "prediction_missing_given_truth": int((truth_ok & ~valid & ss).sum()),
                                  "own_valid": int((own & ss).sum()), "common": int((common & ss).sum())})
    long = pd.DataFrame(metrics)
    assert len(long) == 134 and not long.duplicated(["model", "setting", "h"]).any()
    baseline = {h: long[(long.model.eq("A_idw") if h == 0 else long.model.eq("A_persist")) & long.setting.eq("full") & long.h.eq(h)].iloc[0] for h in HS}
    for m in ("mae", "rmse", "mabe"):
        long[m + "_improvement_pct"] = [100 * (1 - row[m] / baseline[int(row.h)][m]) for _, row in long.iterrows()]
    long.to_csv(out / "TEST_COMMON_ALL_METRICS.csv", index=False, encoding="utf-8-sig")
    pd.concat(sites, ignore_index=True).to_csv(out / "TEST_COMMON_PER_STATION.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(counts).to_csv(out / "TEST_COMMON_COUNTS.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(exclusion).to_csv(out / "TEST_COMMON_EXCLUSIONS.csv", index=False, encoding="utf-8-sig")
    pd.concat(mask_rows, ignore_index=True).to_csv(out / "TEST_COMMON_CASE_KEYS.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}, encoding="utf-8")
    ix = long.set_index(["model", "setting", "h"])
    def val(model, setting, h, metric="mae"):
        return float(ix.loc[(model, setting, h), metric]) if (model, setting, h) in ix.index else np.nan
    def make_system(label, setting, pieces):
        row = {"모델": label, "입력 선택": DISPLAY[setting]}
        vals = []
        for h in HS:
            value = val(pieces[h], setting, h) if h in pieces else np.nan
            row[f"h={h}"] = value
            vals.append(value)
        row["2024 평균 MAE"] = np.mean(vals) if np.isfinite(vals).all() else np.nan
        return row
    systems = [make_system("시간 지속†", temporal[1], {h: temporal[0] for h in HS[1:]})]
    for setting in POLICIES:
        systems.append(make_system("A 일반 IDW / 공간 지속", setting, {h: "A_idw" if h == 0 else "A_persist" for h in HS}))
    for setting in ("full", "nearest_k64", "wind_k64"):
        systems.append(make_system("Modified IDW — Choi·Chong", setting, {0: "A_modified_idw"}))
    for setting in POLICIES[1:5]:
        systems.append(make_system("A 크리깅 / SARIMA+IDW", setting, {h: "A_kriging" if h == 0 else "A_sarima_idw" for h in HS}))
    for family, model in (("B LightGBM", "B_lgbm"), ("C GCN-GRU", "C_gcngru"), ("D DCRNN", "D_dcrnn")):
        for setting in POLICIES:
            systems.append(make_system(family, setting, {h: model for h in HS}))
    full = pd.DataFrame(systems)
    assert len(full) == 36
    full.to_csv(out / "TEST_COMMON_FULL_36.csv", index=False, encoding="utf-8-sig")
    display = full.copy()
    for col in display.columns[2:]:
        display[col] = display[col].map(lambda x: "—" if pd.isna(x) else f"{x:.3f}")
    common_note = (
        "2024 test · 공통 12지점 · B–D seed 11 · 지평별 전체 지원 방법의 공통 사례 · 지점 동일 가중. "
        "원점과 정답은 모두 2024년입니다. 평균은 h=0/3/6/12 동일 가중입니다. "
        "각 지평에서 지원하지 않는 방법은 교집합 계산에서 제외하며, —는 미실행/적용 불가입니다."
    )
    scope_note = (
        "기준선은 Local-Full(50km)의 일반 IDW(h=0)·공간 지속(h>0)입니다. "
        "A 보완은 보통 크리깅(h=0)·SARIMA+IDW(h>0)입니다. "
        "†시간 지속은 목표 현재 PM 관측을 필요로 하는 참고 진단이며 센서 없는 운영 기준선이 아닙니다. "
        "Modified IDW는 논문 수식을 본 자료에 적용한 h=0 보조 기준선이며, 논문 발표 수치를 옮겨 적은 것이 아닙니다."
    )
    (out / "TEST_COMMON_FULL_36.md").write_text("# 전체 성능표 — 2024 test 공통 사례의 MAE\n\n" + markdown(display) + "\n\n" + common_note + "\n\n" + scope_note + "\n", encoding="utf-8")
    detail = []
    for unit in units:
        rr = {"모델": LABEL[unit[0]], "입력 선택": DISPLAY[unit[1]]}
        for h in HS:
            rr[f"h={h}"] = val(*unit, h)
        rr["2024 평균 MAE"] = np.mean([rr[f"h={h}"] for h in HS])
        detail.append(rr)
    detail = pd.DataFrame(detail)
    assert len(detail) == 47
    detail.to_csv(out / "TEST_COMMON_SUBMODELS_47.csv", index=False, encoding="utf-8-sig")
    detail_show = detail.copy()
    for col in detail_show.columns[2:]:
        detail_show[col] = detail_show[col].map(lambda x: "—" if pd.isna(x) else f"{x:.3f}")
    (out / "TEST_COMMON_SUBMODELS_47.md").write_text("# 하위 모델별 상세 성능 — 2024 test 공통 사례 MAE\n\n" + markdown(detail_show) + "\n\n" + common_note + "\n", encoding="utf-8")
    selected = []
    slides = {}
    for metric in ("mae", "rmse", "mbe"):
        metric_name = metric.upper()
        rows = []
        base_average = np.mean([baseline[h][metric] for h in HS])
        for family, (m0, mf, setting) in CHOSEN.items():
            values = [val(m0 if h == 0 else mf, setting, h, metric) for h in HS]
            row = {"모델·입력 선택": SHORT[family]}
            for h, value in zip(HS, values):
                row[f"h={h}"] = f"{value:+.3f}" if metric == "mbe" else f"{value:.3f}"
            average = float(np.mean(values))
            average_text = f"{average:+.3f}" if metric == "mbe" else f"{average:.3f}"
            if family != "Baseline" and metric != "mbe":
                average_text += f" ({100 * (1 - average / base_average):+.2f}%)"
            row[f"평균 {metric_name}"] = average_text
            rows.append(row)
            selected.append({"family": family, "metric": metric, "setting": setting, **{f"h{h}": v for h, v in zip(HS, values)},
                             "mean": average, "mean_improvement_pct": None if metric == "mbe" else 100 * (1 - average / base_average)})
        slide = pd.DataFrame(rows)
        slides[metric] = slide
        slide.to_csv(out / f"PPT_{metric_name}.csv", index=False, encoding="utf-8-sig")
        if metric == "mbe":
            metric_note = "MBE=평균(예측−관측). 양수는 과대추정, 음수는 과소추정입니다. 지점·지평 간 편향 상쇄가 있어 개선율은 표시하지 않습니다."
        else:
            metric_note = f"괄호는 평균 {metric_name}의 기준선 대비 개선율 100×(1−모델/기준선)입니다. "
            if metric == "rmse":
                metric_note += "RMSE는 지점별 RMSE를 계산한 뒤 동일 가중하며, 전체 행 pooled RMSE가 아닙니다."
        (out / f"PPT_{metric_name}.md").write_text(f"# 2024 test · {metric_name} — 대표 5개 시스템\n\n" + markdown(slide) + "\n\n" + common_note + "\n\n" + metric_note + "\n\n" + scope_note + "\n", encoding="utf-8")
    pd.DataFrame(selected).to_csv(out / "PPT_METRICS_NUMERIC.csv", index=False, encoding="utf-8-sig")
    counts_frame = pd.DataFrame(counts)
    html_parts = []
    for title, frame in [("전체 36개 시스템의 MAE", display)] + [(f"발표용 {m.upper()}", s) for m, s in slides.items()]:
        html_parts.append("<h2>" + html.escape(title) + "</h2><div class='scroll'>" + frame.to_html(index=False, escape=True, border=0) + "</div>")
    doc = "<!doctype html><html lang='ko'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Common12 2024 test 공통 사례 비교</title><style>body{font-family:Segoe UI,Malgun Gothic,sans-serif;margin:30px;color:#15243b;line-height:1.65}main{max-width:1200px;margin:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:9px 12px;border-bottom:1px solid #dae1eb;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#edf3fa}h2{margin-top:36px}.scroll{overflow:auto}p{font-size:14px}</style><main><h1>2024 test · 모든 비교표의 평가 사례 통일</h1><p>" + html.escape(common_note) + "</p>" + "".join(html_parts) + "<h2>평가 사례 수</h2>" + counts_frame.to_html(index=False, border=0) + "<p>" + html.escape(scope_note) + "</p><p>대표 설정은 2023 validation 평균 MAE로 선정했습니다. MBE는 예측−관측입니다. 모든 지표의 단위는 µg/m³입니다.</p></main></html>"
    (out / "ALL_TABLES.html").write_text(doc, encoding="utf-8")
    for path, checksum in source_hashes.items():
        assert sha(Path(path)) == checksum, path
    audit = {"year": 2024, "phase": "final", "seed": {"A_source_metadata": 0, "B_C_D": 11}, "targets": targets, "n_systems": 36,
             "n_submodels": 47, "n_metric_rows": 134,
             "sample_policy": "per-horizon intersection of truth and ALL completed methods supporting that horizon, including h0 Modified IDW and h>0 diagnostic target persistence",
             "model_selection_policy": "fixed2023validation average MAE; A Wind64, B Wind64, C Wind32, D Nearest64; no test reselection",
             "mask_sha256": mask_proofs, "counts": counts, "sources": source_map,
             "source_hashes": source_hashes, "sources_modified": False, "new_fits": 0,
             "metric_policy": "per-station mean then equal12; RMSE mean of station RMSE; horizon means equal4"}
    (out / "AUDIT.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(counts_frame.to_string(index=False))
    print(markdown(slides["mae"]))


if __name__ == "__main__":
    main()
