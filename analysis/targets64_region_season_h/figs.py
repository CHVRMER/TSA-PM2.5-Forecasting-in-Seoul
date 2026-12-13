"""Figures from outputs/*.csv (run after run.py). Static PNGs.

Colors: sequential blue ramp for MAE (one shared range over all panels), diverging blue (improvement) /
red (worse) with a gray midpoint for skill (shared +-30% range, clipped), categorical slots 1-4 of the
reference palette for seasons with marker shapes as a second encoding.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, Normalize
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "outputs"
FIG = OUT / "figures"
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                     "ytick.color": "#666666", "text.color": "#191919"})
SEQ = LinearSegmentedColormap.from_list("seq", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#dc3c3d", "#f0a0a0", "#efefef", "#9dc8f7", "#1757ac"])
SEASONS = {"four": ["spring", "summer", "autumn", "winter"], "two": ["cold", "warm"]}
KO = {"spring": "봄", "summer": "여름", "autumn": "가을", "winter": "겨울", "cold": "추운(11–3월)", "warm": "따뜻한(4–10월)"}
CAT = {"spring": ("#257de0", "o"), "summer": ("#f47230", "s"), "autumn": ("#00b894", "^"), "winter": ("#f2a600", "D")}
REGIONS = ["수도권", "충청", "강원", "호남", "영남", "제주"]
SKILL_LIM = 30


def low_quality(d):
    return (d.n_common < 200) | (d.common_rate < 0.8) | (d.n_dates < 30)


def heatmaps(p, value, scheme, norm, cmap, label, fname, fmt):
    d = p[p.season_scheme.eq(scheme)].copy()
    d["region_rank"] = d.region_ko.map({r: i for i, r in enumerate(REGIONS)})
    order = (d[["station_key", "region_ko", "region_rank", "sido", "station_name"]].drop_duplicates()
             .sort_values(["region_rank", "sido", "station_name"]))
    rows = [f"{r} · {n}" for r, n in zip(order.region_ko, order.station_name)]
    cols = SEASONS[scheme]
    fig, axes = plt.subplots(1, 4, figsize=(2.2 * len(cols) + 6, 15), sharey=True, constrained_layout=True)
    for ax, h in zip(axes, (0, 3, 6, 12)):
        m = d[d.h.eq(h)].pivot(index="station_key", columns="season_label", values=value).reindex(order.station_key)[cols]
        bad = d[d.h.eq(h)].assign(b=low_quality).pivot(index="station_key", columns="season_label", values="b") \
            .reindex(order.station_key)[cols]
        im = ax.imshow(np.ma.masked_invalid(m.to_numpy(float)), aspect="auto", cmap=cmap, norm=norm)
        im.cmap.set_bad("#f9f9f9")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.iat[i, j]
                if not np.isfinite(v):
                    ax.text(j, i, "없음", ha="center", va="center", fontsize=6, color="#666666")
                elif bad.iat[i, j]:
                    ax.text(j, i, "×", ha="center", va="center", fontsize=8, color="#191919")
        ax.set_xticks(range(len(cols)), [KO[c] for c in cols], rotation=0)
        ax.set_title(f"h = {h}" + (" (같은 시각 추정)" if h == 0 else " (예측)"), fontsize=10)
        ax.set_yticks(range(len(rows)), rows, fontsize=7)
        for b in np.flatnonzero(order.region_ko.to_numpy()[1:] != order.region_ko.to_numpy()[:-1]):
            ax.axhline(b + 0.5, color="#ffffff", lw=2)
    cb = fig.colorbar(im, ax=axes, shrink=0.35, pad=0.01)
    cb.set_label(label)
    fig.suptitle(f"64개 평가 지점 × {'사계절' if scheme == 'four' else '두 계절'} × 지평 — {label}\n"
                 "2024 final, B LightGBM Wind-K64 (seed 11). × = 공통 유효 200개 미만·가용률 80% 미만·날짜 30일 미만, "
                 "없음 = 공통 유효 사례 0", fontsize=10, color="#191919")
    fig.savefig(FIG / fname, dpi=150)
    plt.close(fig)


def region_dots(g):
    d = g[g.group_type.isin(["region", "all64"]) & g.season_scheme.eq("four")].copy()
    d["group"] = d.group.replace({"all64": "전체 64"})
    xs = REGIONS + ["전체 64"]
    fig, axes = plt.subplots(4, 1, figsize=(10, 12), sharex=True, constrained_layout=True)
    off = {s: k for s, k in zip(SEASONS["four"], (-0.24, -0.08, 0.08, 0.24))}
    for ax, h in zip(axes, (0, 3, 6, 12)):
        ax.axhline(0, color="#c2c2c2", lw=1)
        ax.grid(axis="y", color="#e7e7e7", lw=0.6)
        for s in SEASONS["four"]:
            e = d[d.h.eq(h) & d.season_label.eq(s)].set_index("group").reindex(xs)
            x = np.arange(len(xs)) + off[s]
            col, mk = CAT[s]
            ok = e.skill_lo.notna()
            ax.vlines(x[ok], e.skill_lo[ok], e.skill_hi[ok], color=col, lw=2)
            ax.scatter(x, e.skill_pct, color=col, marker=mk, s=40, edgecolor="#ffffff", lw=1.5, zorder=3,
                       label=KO[s] if h == 0 else None)
            ax.scatter(x[~ok], e.skill_pct[~ok], facecolor="#ffffff", edgecolor=col, marker=mk, s=40, zorder=4)
        ax.set_ylabel(f"h={h}\nMAE 개선율 (%)")
    n = d.groupby("group").n_sites_expected.first()
    axes[-1].set_xticks(range(len(xs)), [f"{x}\n({int(n.get(x, 64))}곳)" for x in xs])
    axes[0].legend(ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.35))
    fig.suptitle("권역 × 사계절 × 지평: 주 기준선 대비 MAE 개선율과 95% 날짜 블록 구간 (점별, 다중비교 보정 없음)\n"
                 "양수 = B가 더 정확. 속이 빈 표시 = 구간 미제공(유효 반복 900회 미만 등). 지점 동일 가중", fontsize=10)
    fig.savefig(FIG / "region_season4_skill_ci.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(OUT / "paired_station_season_h.csv")
    st = pd.read_csv(OUT / "station_season_h_scores.csv")
    p = p.merge(st[["station_key", "season_scheme", "season_label", "h", "B_mae"]],
                on=["station_key", "season_scheme", "season_label", "h"])
    vmax = float(np.ceil(np.nanpercentile(p.B_mae, 99)))
    for scheme in ("four", "two"):
        heatmaps(p, "skill_pct", scheme, TwoSlopeNorm(0, -SKILL_LIM, SKILL_LIM), DIV,
                 f"MAE 개선율 (%), ±{SKILL_LIM}에서 잘림", f"heatmap_skill_{scheme}.png", "{:.0f}")
        heatmaps(p, "B_mae", scheme, Normalize(0, vmax), SEQ,
                 f"B MAE (µg/m³, own_valid), 공통 범위 0–{vmax:.0f}", f"heatmap_mae_B_{scheme}.png", "{:.1f}")
    region_dots(pd.read_csv(OUT / "group_season_h_scores_all.csv"))
    print("figures:", sorted(x.name for x in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
