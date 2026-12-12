"""Results report PDF from the committed analysis tables: python -X utf8 scripts/report_pdf.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "docs/common12_tables"
FIG = ROOT / "docs/common12_figures"
OUT = ROOT / "docs/RESULTS_COMMON12_20261212.pdf"
H = [0, 3, 6, 12]

pdfmetrics.registerFont(TTFont("KR", "C:/Windows/Fonts/malgun.ttf"))
pdfmetrics.registerFont(TTFont("KRB", "C:/Windows/Fonts/malgunbd.ttf"))
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
S = {k: ParagraphStyle(k, fontName=f, fontSize=z, leading=z * 1.45, spaceAfter=a, textColor=c)
     for k, f, z, a, c in [("title", "KRB", 20, 6, colors.HexColor("#1E2761")), ("h1", "KRB", 14, 6, colors.HexColor("#1E2761")),
                           ("h2", "KRB", 11, 4, colors.black), ("body", "KR", 9.5, 4, colors.black),
                           ("small", "KR", 8, 3, colors.HexColor("#555555"))]}
P = lambda t, s="body": Paragraph(t, S[s])


def bullets(items):
    return [P(f"• {t}") for t in items]


def table(rows, widths=None, bold_rows=()):
    t = Table(rows, colWidths=widths, hAlign="LEFT")
    st = [("FONT", (0, 0), (-1, -1), "KR", 8.5), ("FONT", (0, 0), (-1, 0), "KRB", 8.5),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8ECF7")), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#B0B7C9")),
          ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    st += [("FONT", (0, r), (-1, r), "KRB", 8.5) for r in bold_rows]
    t.setStyle(TableStyle(st))
    return t


def ci(r):
    if not np.isfinite(r.ci_lo):
        return f"{r.mae_ratio:.2f} (CI 없음, 지점 {int(r.n_stations)}곳)"
    return f"{r.mae_ratio:.2f} ({r.ci_lo:.2f}–{r.ci_hi:.2f})" + (" *" if (r.ci_hi < 1 or r.ci_lo > 1) else "")


def ratio_row(df, label, **q):
    m = df
    for k, v in q.items():
        m = m[m[k] == v]
    out = [label]
    for h in H:
        x = m[m.h == h]
        out.append(ci(x.iloc[0]) if len(x) and np.isfinite(x.iloc[0].mae_ratio) else "–")
    return out


def map_figure(path):
    st = ROOT / "service/store"
    if not (st / "fields.npz").exists():
        return None
    z, s = np.load(st / "fields.npz"), np.load(st / "stations.npz")
    g = pd.read_parquet(st / "grid.parquet")
    q = z["q"].astype("f4")
    o = q.shape[0] - 1
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "pm", [(0, "#3b7ddd"), (15 / 150, "#2fa84f"), (35 / 150, "#f0a020"), (75 / 150, "#d7301f"), (1, "#78143c")])
    fig, ax = plt.subplots(1, 2, figsize=(10, 5.4))
    t_now = pd.Timestamp(int(z["origins"][o]), unit="s", tz="UTC").tz_convert("Asia/Seoul")
    hrs = s["hours"]
    for a, h in zip(ax, (0, 2)):
        v = q[o, h, 1]
        a.scatter(g.lon, g.lat, c=v, cmap=cmap, vmin=0, vmax=150, marker="s", s=22, linewidths=0)
        if h == 0:
            k = np.where(hrs == z["origins"][o])[0]
            if len(k):
                pm = s["pm"][k[0]].astype("f4")
                a.scatter(s["lon"], s["lat"], c=pm, cmap=cmap, vmin=0, vmax=150, s=10, edgecolors="k", linewidths=0.3)
        a.set_title(("현재 추정 + 측정소 실측(점)" if h == 0 else "+6시간 예측 (중앙값)") + f"\n기준 {t_now:%Y-%m-%d %H시}", fontsize=10)
        a.set_xlim(124.5, 130.5); a.set_ylim(33, 38.8); a.set_aspect(1.2); a.set_xticks([]); a.set_yticks([])
    fig.colorbar(plt.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 150), cmap=cmap), ax=ax, shrink=0.8, label="PM2.5 (µg/m³)")
    fig.savefig(path, dpi=160, bbox_inches="tight"); plt.close(fig)
    return path


def main():
    sc = pd.read_csv(T / "analysis_final_chosen_scores.csv")
    rc = pd.read_csv(T / "analysis_final_chosen_ratios.csv")
    val = pd.read_csv(T / "analysis_val_by_setting.csv")
    pol = pd.read_csv(T / "analysis_policy_ratios.csv")
    cond = pd.read_csv(T / "analysis_conditions_ratios.csv")
    abl = pd.read_csv(T / "analysis_ablation_ratios.csv")
    ablc = pd.read_csv(T / "analysis_ablation_conditions.csv")
    ext = pd.read_csv(T / "analysis_extreme_cn.csv")
    al = pd.read_csv(T / "analysis_alerts_final.csv")
    story = []

    # 1. summary
    story += [P("PM2.5 미측정 지점 추정·예측 — 결과 요약", "title"),
              P("12곳 공통 방식(Common12), seed 11, 2026-12-12 기준 · 수치는 docs/common12_tables/의 CSV에서 직접 읽음", "small"),
              Spacer(1, 6), P("핵심 결론", "h1")]
    story += bullets([
        "<b>A 최선(크리깅·SARIMA+IDW)보다 유의하게 좋은 모델은 B(LightGBM)뿐</b>: h3에서 8%, h6에서 6% 오차 감소(95% CI가 1 미만). C(GCN-GRU)·D(DCRNN)는 A 최선과 유의한 차이 없음.",
        "h0–h3에서 B가 C·D보다 8–10% 낫고 유의함. h12에서는 B·C·D가 사실상 같음.",
        "관측소 선택 정책: Full·Nearest·Wind는 차이 1–2%로 사실상 같음. <b>s08 Optimized는 네 모델 모두 6–13% 나쁨</b>. D만 Full에서 19–30% 나빠짐.",
        "중국 입력: h0·h3은 국내 자료만으로 비열등(CI 상한 ≤ 1.05). h6·h12, 특히 서풍일 때 중국 입력이 오차를 7–9% 줄임.",
        "중국 입력이 학습 범위를 벗어난 0.3%의 시각이 C 상위 오차 100개 중 46%, D는 19%를 차지. 신경망은 입력 범위 제한(clipping)이 필요함. B는 5%.",
        "지형·토지피복·해안 피처는 h0 오차를 7%(해안 지점 9%) 줄이고, 긴 지평에서는 효과 없음.",
        "고농도(≥36) 경보는 B의 PR-AUC가 모든 지평에서 가장 높음. ≥76은 2024년 사례가 60시간뿐이라 신뢰구간이 넓고, ≥151은 평가 불가.",
    ])
    story += [Spacer(1, 6), P("실험 설정", "h1")]
    story += bullets([
        "대상: 평가 12곳을 학습에서 빼고(leave-one-station-out) 주변 측정소로 추정. 지평 h = 0(현재 추정), 3, 6, 12시간.",
        "val: 2021–22 학습 → 2023 예측(설정 선택용). final: 2021–23 재학습 → 2024 예측(한 번만 평가).",
        "지표: 측정소 동일 가중 MAE. 비교는 같은 사례끼리의 MAE 비율, 측정소 × 7일 블록 2중 부트스트랩 95% CI. 표의 * = CI가 1을 포함하지 않음(유의).",
        "모델: A = 비학습 기준선(IDW, 크리깅, persistence, SARIMA+IDW), B = LightGBM, C = GCN-GRU, D = DCRNN.",
    ])

    # 2. stage 1+2
    story += [PageBreak(), P("1. 2023 val로 고른 설정", "h1")]
    v = val[val.model.isin(["B_lgbm", "C_gcngru", "D"])].copy()
    rows = [["모델", "설정", "h0", "h3", "h6", "h12", "평균"]]
    for _, r in v.sort_values(["model", "mean"]).iterrows():
        rows.append([r.model, r.setting] + [("–" if pd.isna(r[str(h)]) else f"{r[str(h)]:.2f}") for h in H] + [f"{r['mean']:.2f}"])
    story += [P("2023 val MAE (설정별, 낮을수록 좋음). 모델마다 평균이 가장 낮은 설정을 2024 평가에 씀.", "small"), table(rows)]
    story += [Spacer(1, 4), P("선택: B wind_k64, C wind_k32, D nearest_k64. A 최선은 h0 크리깅(wind_k64), h3–12 SARIMA+IDW(wind_k64). Optimized는 어느 모델에서도 선택되지 않음.")]

    story += [Spacer(1, 8), P("2. 2024 final 통합 비교 (연구 질문 1)", "h1")]
    mae = {}
    for m in ["B_lgbm", "C_gcngru", "D"]:
        x = sc[sc.model == m].set_index("h").mae_station_equal
        mae[m] = [x.get(h, np.nan) for h in H]
    ab = rc[(rc.model == "A_best") & (rc.ref == "B_lgbm")].set_index("h").mae_a
    mae = {"A 최선": [ab.get(h, np.nan) for h in H], **mae}
    rows = [["모델", "h0", "h3", "h6", "h12"]] + [[k] + [f"{x:.2f}" for x in v] for k, v in mae.items()]
    story += [P("2024 MAE (µg/m³)", "h2"), table(rows, bold_rows=(2,))]
    ref = rc[rc.ref == "A_best"]
    rows = [["비교 (MAE 비율, 95% CI)", "h0", "h3", "h6", "h12"]]
    rows += [ratio_row(ref, f"{m} / A 최선", model=m) for m in ["B_lgbm", "C_gcngru", "D"]]
    refb = rc[(rc.ref == "B_lgbm") & rc.model.isin(["C_gcngru", "D"])]
    rows += [ratio_row(refb, f"{m} / B", model=m) for m in ["C_gcngru", "D"]]
    story += [Spacer(1, 4), P("짝비교 (1보다 작으면 앞 모델이 나음)", "h2"), table(rows)]

    # 3. policy
    story += [PageBreak(), P("3. 관측소 선택 정책 (연구 질문 3)", "h1")]
    p = pol[pol.phase == "final"]
    rows = [["모델 / 설정 ÷ wind_k64", "h0", "h3", "h6", "h12"]]
    for m in ["B_lgbm", "C_gcngru", "D"]:
        for s_ in ["full", "nearest_k64", "optimized_k64", "optimized_k32"]:
            if len(p[(p.model == m) & (p.setting == s_)]):
                rows.append(ratio_row(p, f"{m} {s_}", model=m, setting=s_))
    story += [P("2024 final, 각 설정 MAE ÷ 같은 모델의 wind_k64 MAE", "small"), table(rows)]
    if (FIG / "policy_error_vs_size.png").exists():
        story += [Spacer(1, 4), Image(str(FIG / "policy_error_vs_size.png"), width=150 * mm, height=85 * mm, kind="proportional")]
    story += bullets(["Optimized는 지평별 칸 제한(s08)을 쓰는데, 실제 재학습에서는 정보를 잃어 오차가 커짐. B는 원래 지평별 학습이므로 B의 차이는 순수한 선택 규칙의 효과."])

    # 4. conditions
    story += [PageBreak(), P("4. 조건별 비교 (연구 질문 2)", "h1")]
    rows = [["조건 (B ÷ A 최선)", "h0", "h3", "h6", "h12"]]
    for c_, lv in [("dist_bin", None), ("wind_sector", "W"), ("region_group", None), ("season", None)]:
        sub = cond[(cond.a == "B") & (cond.cond == c_)]
        for level in ([lv] if lv else sub.level.dropna().unique()):
            rows.append(ratio_row(sub, f"{c_}={level}", level=level))
    story += [table(rows)]
    if (FIG / "s08_kept_rate.png").exists():
        story += [Spacer(1, 4), P("s08 규칙이 남긴 칸 비율: 지평이 길수록 먼 칸(30–50 km)과 풍상 칸을 남김", "h2"),
                  Image(str(FIG / "s08_kept_rate.png"), width=150 * mm, height=70 * mm, kind="proportional")]

    # 5-6. China, terrain, extremes
    story += [PageBreak(), P("5. 중국 입력과 극단 사례", "h1")]
    rows = [["모델", "중국 입력 범위 밖 행 비율", "상위 오차 100개 중 범위 밖", "최대 과대예측", "범위 밖 MAE", "그 외 MAE"]]
    for _, r in ext.iterrows():
        rows.append([r.model, f"{r.share_rows_cn_over:.1%}", f"{r.share_top100_cn_over:.0%}", f"+{r.max_overpred:.0f}",
                     f"{r.mae_cn_over:.1f}", f"{r.mae_other:.1f}"])
    story += [table(rows)]
    story += [Spacer(1, 6), P("B 제거 재학습 (기준 nearest_k8, 2024 final)", "h2")]
    f = abl[abl.phase == "final"]
    rows = [["제거 ÷ 기준", "h0", "h3", "h6", "h12"], ratio_row(f, "중국 입력 제거", setting="ablate_china"),
            ratio_row(ablc, "중국 입력 제거, 서풍", setting="ablate_china", cond="W"),
            ratio_row(f, "지형 피처 제거", setting="ablate_terrain"),
            ratio_row(ablc, "지형 피처 제거, 해안", setting="ablate_terrain", cond="coastal")]
    story += [table(rows)]
    story += bullets(["비열등성 기준: 비율 CI 상한 ≤ 1.05. h0·h3은 국내 자료만으로 충분, h6·h12는 아님.",
                      "지형 피처는 현재 추정(h0)에서 의미 있고 해안 지점에서 효과가 가장 큼."])

    # 7. alerts
    story += [Spacer(1, 8), P("6. 고농도 경보 평가 (2023에서 임계 조정 → 2024 적용)", "h1")]
    a = al[(al.event == "E36") & (al["mode"] == "tuned") & al.season.isna()]
    rows = [["모델 (≥36 나쁨)", "h0", "h3", "h6", "h12"]]
    for m in ["A_kriging", "A_sarima_idw", "B_lgbm", "C_gcngru", "D"]:
        x = a[a.model == m].set_index("h")
        rows.append([m] + [f"{x.pr_auc[h]:.2f} / {x.f1[h]:.2f}" if h in x.index else "–" for h in H])
    story += [P("PR-AUC / F1", "small"), table(rows)]
    n76 = al[(al.event == "E76") & (al.model == "B_lgbm") & (al.h == 0) & al.season.isna()].n_pos
    story += [P(f"≥76(매우나쁨)은 2024년 12곳에서 양성 {int(n76.iloc[0]) if len(n76) else '–'}건이라 신뢰구간이 넓음. ≥151은 사례가 없어 평가 불가.", "small")]

    # 8. map
    story += [PageBreak(), P("7. 지도 서비스 (1단계 데모)", "h1")]
    mp = map_figure(ROOT / "docs/common12_figures/map_demo.png")
    if mp:
        story += [Image(str(mp), width=170 * mm, height=95 * mm, kind="proportional")]
    story += bullets([
        "10 km 격자 1,637칸 × 기준 시각 112개(2024-12-18 – 12-31, 3시간 간격) × 지평 0·3·6·12, 분위수 q10·q50·q90.",
        "지도 모델은 2021–23년 국내 측정소 504곳 전부로 학습한 LightGBM 분위수 모델(nearest_k8). 2024 화면은 시연이며 성능 평가가 아님.",
        "FastAPI 서버 + Leaflet 화면: 시간 슬라이더, 지평 버튼, 클릭하면 위치별 중앙값과 80% 구간·최근접 측정소 거리.",
        "실시간(에어코리아·기상청 API)과 공개 배포는 2단계. 실시간에는 중국 입력이 없으므로 중국 입력을 뺀 모델을 쓸 예정(5절 근거).",
    ])
    story += [Spacer(1, 8), P("한계", "h1")]
    story += bullets([
        "평가 지점이 12곳(목적 표집)이고 seed가 1개뿐. 전국 120곳 LOSO는 비용 때문에 하지 않음.",
        "2024는 재평가 연도로 한 번만 사용. C·D는 일부 시각에 예측이 비어 공통 사례로만 비교함.",
        "GEMS 위성 AOD 외부 기준선은 자료 확보 문제로 보류.",
    ])

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title="PM2.5 Common12 결과 요약")
    doc.build(story, onLaterPages=lambda c, d: (c.setFont("KR", 7.5), c.drawRightString(A4[0] - 18 * mm, 10 * mm, f"{d.page}")))
    print(OUT)


if __name__ == "__main__":
    main()
