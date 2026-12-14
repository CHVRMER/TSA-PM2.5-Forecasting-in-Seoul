"""Publication-style figures for the deck, drawn only from deck_data.json.
Run from the repo root:  python -X utf8 docs/presentation/make_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Wedge, FancyArrowPatch

DIR = Path(__file__).parent
OUT = DIR / "img"
OUT.mkdir(exist_ok=True)
D = json.load(open(DIR / "deck_data.json", encoding="utf-8"))

plt.rcParams.update({
    "font.family": "Arial", "axes.unicode_minus": False,
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.alpha": 0.18, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.8, "lines.markersize": 5, "savefig.dpi": 300, "savefig.bbox": "tight",
})
# Okabe-Ito, colour-blind safe; our model (LightGBM / R1) gets vermillion
OK = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "blue": "#0072B2",
      "verm": "#D55E00", "pink": "#CC79A7", "grey": "#8C8C8C", "dark": "#1E3247"}
SYS = {"Baseline": ("Baseline (IDW / persistence)", OK["grey"], "o", "--"),
       "A": ("A Kriging · SARIMA+IDW", OK["sky"], "s", "-"),
       "B": ("B LightGBM", OK["verm"], "D", "-"),
       "C": ("C GCN-GRU", OK["green"], "^", "-"),
       "D": ("D DCRNN", OK["blue"], "v", "-")}
H, HL = [0, 3, 6, 12], ["h0", "h3", "h6", "h12"]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def fam(metric, k):
    return next(r for r in D["c12"][metric] if r["family"] == k)


# 1. Common12: MAE by horizon (a) and mean improvement (b)
def fig_c12():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={"width_ratios": [1.35, 1]})
    for k, (lab, col, mk, ls) in SYS.items():
        r = fam("mae", k)
        a.plot(H, [r[f"h{h}"] for h in H], color=col, marker=mk, ls=ls, label=lab, zorder=3 if k == "B" else 2,
               lw=2.4 if k == "B" else 1.6)
    a.set_xticks(H, HL); a.set_xlabel("Horizon"); a.set_ylabel("MAE (µg/m³)")
    a.set_title("(a) MAE by horizon", loc="left"); a.legend(loc="upper left")
    ks = ["B", "D", "A", "C"]
    for metric, off, hatch in (("mae", -0.18, None), ("rmse", 0.18, "///")):
        v = [fam(metric, k)["mean_improvement_pct"] for k in ks]
        bars = b.barh(np.arange(4) + off, v, 0.34, color=[SYS[k][1] for k in ks], hatch=hatch,
                      edgecolor="white" if hatch is None else "white", linewidth=0.6, alpha=1 if hatch is None else 0.55)
        for y, x in zip(np.arange(4) + off, v):
            b.text(x + (0.25 if x >= 0 else -0.25), y, f"{x:+.1f}", va="center", ha="left" if x >= 0 else "right", fontsize=8)
    b.axvline(0, color="#333", lw=0.8)
    b.set_yticks(range(4), [SYS[k][0] for k in ks]); b.invert_yaxis(); b.grid(axis="y", visible=False)
    b.set_xlabel("Improvement over baseline (%)"); b.set_xlim(-7, 15)
    b.set_title("(b) Mean improvement: solid MAE, hatched RMSE", loc="left")
    fig.tight_layout(); save(fig, "fig_c12")


# 2. Common12: bias by horizon
def fig_bias():
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.axhline(0, color="#333", lw=0.9)
    for k, (lab, col, mk, ls) in SYS.items():
        r = fam("mbe", k)
        ax.plot(H, [r[f"h{h}"] for h in H], color=col, marker=mk, ls=ls, label=lab, lw=2.4 if k == "B" else 1.6)
    ax.set_xticks(H, HL); ax.set_xlabel("Horizon"); ax.set_ylabel("MBE = predicted - observed (µg/m³)")
    ax.annotate("over-prediction", xy=(12, 1.58), xytext=(8.3, 1.85), fontsize=8.5, color=OK["verm"],
                arrowprops=dict(arrowstyle="->", color=OK["verm"], lw=0.8))
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout(); save(fig, "fig_bias")


# 3. Neighbour policies: Cleveland dot plot of mean MAE per model x policy
def fig_policy():
    rows = D["c12_full"][1:]
    pols = ["Local-Full(50km)", "Nearest-K64", "Nearest-K32", "Wind-K64", "Wind-K32", "Optimized-K64", "Optimized-K32"]
    plab = ["Full (50 km)", "Nearest-K64", "Nearest-K32", "Wind-K64", "Wind-K32", "Optimized-K64", "Optimized-K32"]
    mods = [("A plain IDW", "A 일반 IDW / 공간 지속", OK["grey"], "o"), ("B LightGBM", "B LightGBM", OK["verm"], "D"),
            ("C GCN-GRU", "C GCN-GRU", OK["green"], "^"), ("D DCRNN", "D DCRNN", OK["blue"], "v")]
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    ax.axhspan(4.5, 6.5, color="#F4D3CF", alpha=0.35, lw=0)
    ax.text(6.42, 4.62, "Optimized-K", fontsize=8.5, color="#A03A2C", ha="right")
    for j, (lab, key, col, mk) in enumerate(mods):
        ys, xs = [], []
        for i, p in enumerate(pols):
            r = next((r for r in rows if r[0] == key and r[1] == p), None)
            if r and r[6] not in ("—", ""):
                xs.append(float(r[6])); ys.append(i + (j - 1.5) * 0.12)
        ax.plot(xs, ys, mk, color=col, label=lab, ms=6, ls="none", zorder=3)
    ax.set_yticks(range(len(pols)), plab); ax.invert_yaxis()
    ax.set_xlabel("2024 MAE, mean of four horizons (µg/m³)"); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout(); save(fig, "fig_policy")


# 4. R1: skill with 95% CI
def fig_r1():
    r = D["r1_annual"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.5), gridspec_kw={"width_ratios": [1, 1.1]})
    x = np.arange(4)
    a.bar(x - 0.18, [v["mae_a_paired"] for v in r], 0.36, color=OK["grey"], label="Baseline", edgecolor="white")
    a.bar(x + 0.18, [v["mae_r1_paired"] for v in r], 0.36, color=OK["verm"], label="LightGBM R1", edgecolor="white")
    a.set_xticks(x, HL); a.set_ylabel("MAE (µg/m³)"); a.set_title("(a) Paired MAE, 64 sites", loc="left"); a.legend(loc="upper left")
    s = np.array([v["skill_pct"] for v in r]); lo = np.array([v["skill_lo"] for v in r]); hi = np.array([v["skill_hi"] for v in r])
    b.axhline(0, color="#333", lw=0.9)
    b.errorbar(x, s, yerr=[s - lo, hi - s], fmt="o", color=OK["verm"], ecolor=OK["verm"], capsize=5, ms=7, lw=1.6)
    for xi, si, h_ in zip(x, s, hi):
        b.text(xi + 0.08, si, f"{si:+.2f}%", fontsize=8.5, va="center")
    b.set_xticks(x, HL); b.set_ylabel("MAE improvement (%)"); b.set_xlim(-0.4, 3.6)
    b.set_title("(b) Improvement with 95% block-bootstrap CI", loc="left")
    fig.tight_layout(); save(fig, "fig_r1")


def heat(ax, M, rows, cols, title, fmt="{:+.1f}", vmax=14):
    im = ax.imshow(M, cmap="RdBu", norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(rows)), rows); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8.5, color="white" if abs(v) > vmax * 0.6 else "#222")
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=1.5); ax.tick_params(which="minor", length=0)
    ax.set_title(title, loc="left")
    return im


# 5. Region x season x horizon heatmap
def fig_region():
    regs = ["수도권", "강원", "충청", "호남", "영남", "제주"]
    EN = {"수도권": "Capital", "강원": "Gangwon", "충청": "Chungcheong", "호남": "Honam", "영남": "Yeongnam", "제주": "Jeju"}
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.9), sharey=True)
    for ax, (se, nm) in zip(axes, (("cold", "(a) Cold season (Oct–Mar)"), ("warm", "(b) Warm season (Apr–Sep)"))):
        M = np.array([[D["region"][f"{g}|{se}|{h}"] for h in H] for g in regs] + [[D["season"][f"{se}|{h}"] for h in H]])
        im = heat(ax, M, [f"{EN[g]} ({D['region_n'][g]})" for g in regs] + ["All 64 sites"], HL, nm)
        ax.axhline(5.5, color="#222", lw=1.2)
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02); cb.set_label("MAE improvement over baseline (%)")
    save(fig, "fig_region")


def fig_season4():
    se = [("spring", "Spring"), ("summer", "Summer"), ("autumn", "Autumn"), ("winter", "Winter")]
    M = np.array([[D["season"][f"{k}|{h}"] for h in H] for k, _ in se])
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    im = heat(ax, M, [n for _, n in se], HL, "Improvement by season × horizon (%)", fmt="{:+.2f}")
    fig.colorbar(im, ax=ax, shrink=0.85, pad=0.03)
    save(fig, "fig_season4")


# 6. Ablation forest plot
def fig_ablation():
    G = [("G1", "Domestic PM history"), ("G2", "Wind"), ("G3", "Pressure"), ("G4", "Temp · humidity · rain"), ("G5", "China"), ("G6", "Terrain · land cover")]
    cols = [OK["grey"], OK["sky"], OK["green"], OK["verm"]]
    fig, ax = plt.subplots(figsize=(7.4, 4.1))
    ax.axvline(0, color="#333", lw=0.9)
    for j, h in enumerate(H):
        for i, (g, _) in enumerate(G):
            a = next(x for x in D["ablation"] if x["g"] == g and x["h"] == h)
            y = i + (j - 1.5) * 0.17
            sig = a["lo"] > 0 or a["hi"] < 0
            ax.errorbar(a["d"], y, xerr=[[a["d"] - a["lo"]], [a["hi"] - a["d"]]], fmt="o", color=cols[j],
                        mfc=cols[j] if sig else "white", ms=5, capsize=2.5, lw=1.2, label=HL[j] if i == 0 else None)
    ax.set_yticks(range(len(G)), [n for _, n in G]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("ΔMAE = model without group - R1 (µg/m³)   → further right = more important")
    ax.legend(title="Horizon (open marker: CI includes 0)", loc="upper right", title_fontsize=8.5)
    fig.tight_layout(); save(fig, "fig_ablation")


# 7. SHAP group magnitudes by horizon, two seasons
def fig_shap():
    names = ["Current domestic PM", "Domestic PM history", "China", "Wind", "Temp · humidity · rain", "Pressure", "Terrain"]
    cols = [OK["dark"], OK["grey"], OK["verm"], OK["sky"], OK["green"], OK["pink"], OK["orange"]]
    mk = ["o", "s", "D", "^", "v", "P", "X"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for ax, (se, nm) in zip(axes, (("추운", "(a) Cold season"), ("따뜻한", "(b) Warm season"))):
        for c in range(7):
            v = [float(next(r for r in D["shap"] if r[0] == str(h) and r[1] == se)[2 + c]) for h in H]
            ax.plot(H, v, color=cols[c], marker=mk[c], label=names[c], lw=2.4 if c in (0, 2) else 1.3,
                    alpha=1 if c in (0, 2) else 0.75)
        ax.set_xticks(H, HL); ax.set_xlabel("Horizon"); ax.set_title(nm, loc="left")
    axes[0].set_ylabel("Mean |group SHAP| (µg/m³)")
    axes[1].legend(loc="upper right", ncol=1, fontsize=8)
    fig.tight_layout(); save(fig, "fig_shap")


# 8. China gain by policy with CI
def fig_cn():
    P = [("R", "R64 original Wind-K64", OK["verm"]), ("S", "S32 top 32 stations", OK["blue"]), ("P", "P20 same info, compressed", OK["green"])]
    fig, ax = plt.subplots(figsize=(6.6, 3.7))
    ax.axhline(0, color="#333", lw=0.9)
    for j, (p, lab, col) in enumerate(P):
        rows = sorted((x for x in D["cn_gain"] if x["p"] == p), key=lambda x: x["h"])
        x = np.arange(4) + (j - 1) * 0.16
        d = np.array([r["d"] for r in rows]); lo = np.array([r["lo"] for r in rows]); hi = np.array([r["hi"] for r in rows])
        ax.errorbar(x, d, yerr=[d - lo, hi - d], fmt="o-", color=col, capsize=3, ms=5, lw=1.4, label=lab)
    ax.set_xticks(range(4), HL); ax.set_xlabel("Horizon")
    ax.set_ylabel("Gain from adding China, ΔMAE (µg/m³)")
    ax.set_title("ΔMAE = MAE(without China) - MAE(with China)", loc="left", fontsize=9.5, weight="normal")
    ax.legend(loc="upper left")
    fig.tight_layout(); save(fig, "fig_cn")


# 9. Feature-engineering schematic: 8 directions x 4 distance bands, Wind-K score
def fig_cells():
    fig = plt.figure(figsize=(7.6, 3.7))
    ax = fig.add_axes([0.0, 0.02, 0.46, 0.92]); ax.set_aspect("equal"); ax.axis("off")
    bands = [0, 5, 15, 30, 50]; R = lambda km: np.sqrt(km / 50)  # sqrt radius so the 5 km ring is visible
    wind_from = 292.5  # example: wind from WNW
    for i in range(8):
        c = 90 - i * 45   # compass -> math angle
        for b in range(4):
            rel = np.cos(np.radians(i * 45 - wind_from))
            col = plt.cm.Oranges(0.15 + 0.55 * (rel + 1) / 2)
            ax.add_patch(Wedge((0, 0), R(bands[b + 1]), c - 22.5, c + 22.5, width=R(bands[b + 1]) - R(bands[b]),
                               facecolor=col, edgecolor="white", lw=1.2))
    rng = np.random.default_rng(3)
    pts = rng.uniform(0, 1, (60, 2)); ang = pts[:, 0] * 360; km = 50 * pts[:, 1] ** 1.4
    xs, ys = R(km) * np.sin(np.radians(ang)), R(km) * np.cos(np.radians(ang))
    score = km * (1 + (1 - np.cos(np.radians(ang - wind_from))))
    sel = score <= np.sort(score)[23]
    ax.scatter(xs[~sel], ys[~sel], s=12, c="white", edgecolors="#555", lw=0.7, zorder=3)
    ax.scatter(xs[sel], ys[sel], s=18, c=OK["blue"], edgecolors="white", lw=0.5, zorder=4)
    ax.plot(0, 0, marker="*", ms=16, color=OK["verm"], mec="white", zorder=5)
    for nm, a in (("N", 0), ("E", 90), ("S", 180), ("W", 270)):
        ax.text(1.1 * np.sin(np.radians(a)), 1.1 * np.cos(np.radians(a)), nm, ha="center", va="center", fontsize=10, weight="bold")
    for km in (5, 15, 30, 50):
        ax.text(0.03, R(km) - 0.05, f"{km} km", fontsize=7.5, color="#444")
    wx, wy = np.sin(np.radians(wind_from)), np.cos(np.radians(wind_from))
    ax.add_patch(FancyArrowPatch((1.22 * wx, 1.22 * wy), (0.62 * wx, 0.62 * wy), arrowstyle="-|>", mutation_scale=18, color="#222", lw=2))
    ax.text(1.3 * wx, 1.3 * wy + 0.05, "wind", fontsize=9, ha="center")
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.25, 1.3)
    ax.set_title("32 cells: 8 directions × 4 distance bands", fontsize=10.5, weight="bold")
    # right: Wind-K score curve
    b = fig.add_axes([0.56, 0.16, 0.41, 0.7])
    th = np.linspace(0, 180, 181)
    for lam, ls in ((0.0, ":"), (0.5, "--"), (1.0, "-")):
        b.plot(th, 1 + lam * (1 - np.cos(np.radians(th))), ls=ls, color=OK["blue"] if lam == 1 else OK["grey"], label=f"λ = {lam:g}" + (" (used)" if lam == 1 else ""))
    b.set_xticks([0, 45, 90, 135, 180], ["0°\nupwind", "45°", "90°\ncross", "135°", "180°\ndownwind"])
    b.set_xlabel("Bearing vs. wind-source direction Δθ")
    b.set_ylabel("Distance multiplier  score / d")
    b.set_title("Wind-K score = d · (1 + λ(1 - cos Δθ))", loc="left", fontsize=10)
    b.legend(loc="upper left")
    save(fig, "fig_cells")


# 10. Feature budget: 287 features by group
def fig_budget():
    G = [("Neighbour PM per cell (32 × lags 0/1/3/6 h)", 128, OK["verm"]), ("Stations per cell", 32, "#F2A27A"),
         ("Cell terrain (height gap, ridge barrier)", 64, OK["green"]), ("Target weather (ASOS interpolation)", 21, OK["sky"]),
         ("China, 3 regions (lags 0/6/12/24 h)", 21, OK["blue"]), ("Time (season, hour cycles)", 9, OK["grey"]),
         ("Target terrain · land cover", 9, OK["orange"]), ("Categorical (density, region, coast)", 3, OK["pink"])]
    assert sum(g[1] for g in G) == 287
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    y = np.arange(len(G))
    ax.barh(y, [g[1] for g in G], color=[g[2] for g in G], height=0.62, edgecolor="white")
    for yi, g in zip(y, G):
        ax.text(g[1] + 2, yi, str(g[1]), va="center", fontsize=9)
    ax.set_yticks(y, [g[0] for g in G]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Number of features (total 287)"); ax.set_xlim(0, 145)
    fig.tight_layout(); save(fig, "fig_budget")



# 11. High-concentration (>= 36) skill
def fig_alerts():
    a = sorted(D["alerts"], key=lambda r: r["h"]); x = np.arange(4)
    fig, (p, q, r) = plt.subplots(1, 3, figsize=(11.4, 3.5))
    p.bar(x - 0.18, [v["csi_A"] for v in a], 0.36, color=OK["grey"], label="Baseline", edgecolor="white")
    p.bar(x + 0.18, [v["csi_B"] for v in a], 0.36, color=OK["verm"], label="LightGBM R1", edgecolor="white")
    for xi, v in zip(x, a):
        sig = v["dcsi_lo"] > 0 or v["dcsi_hi"] < 0
        p.text(xi, max(v["csi_A"], v["csi_B"]) + 0.015, f"{v['dcsi']:+.3f}" + ("*" if sig else ""), ha="center", fontsize=8)
    p.set_xticks(x, HL); p.set_ylabel("CSI (≥36 µg/m³)"); p.set_ylim(0, 0.62)
    p.set_title("(a) CSI; ΔCSI above bars (*: 95% CI excludes 0)", loc="left", fontsize=9.5); p.legend(loc="upper right")
    for k, col, mk in (("A", OK["grey"], "o"), ("B", OK["verm"], "D")):
        q.plot(x, [v[f"pod_{k}"] for v in a], color=col, marker=mk, ls="-", label=f"POD {'baseline' if k == 'A' else 'R1'}")
        q.plot(x, [v[f"far_{k}"] for v in a], color=col, marker=mk, ls="--", mfc="white", label=f"FAR {'baseline' if k == 'A' else 'R1'}")
    q.set_xticks(x, HL); q.set_ylim(0, 0.75); q.set_title("(b) Hit rate POD (solid) · false alarms FAR (dashed)", loc="left", fontsize=9.5)
    q.legend(loc="upper left", ncol=2, fontsize=7.5)
    r.axhline(0, color="#333", lw=0.9)
    r.bar(x - 0.18, [v["mbe_hi_A"] for v in a], 0.36, color=OK["grey"], edgecolor="white")
    r.bar(x + 0.18, [v["mbe_hi_B"] for v in a], 0.36, color=OK["verm"], edgecolor="white")
    r.set_xticks(x, HL); r.set_ylabel("MBE (µg/m³)"); r.set_title("(c) Bias when observed ≥36 (under-prediction)", loc="left", fontsize=9.5)
    fig.tight_layout(); save(fig, "fig_alerts")


# 12. Same-protocol h0 comparison with literature-style baselines (Common12)
def fig_prior():
    rows = D["c12_full"][1:]
    pick = [("A 일반 IDW / 공간 지속", "Local-Full(50km)", "IDW (standard)", OK["grey"]),
            ("Modified IDW — Choi·Chong", "Local-Full(50km)", "Modified IDW\n(Choi & Chong 2022)", OK["sky"]),
            ("A 크리깅 / SARIMA+IDW", "Wind-K64", "Kriging", OK["green"]),
            ("B LightGBM", "Wind-K64", "LightGBM (this study)", OK["verm"])]
    v = [float(next(r for r in rows if r[0] == m and r[1] == p)[2]) for m, p, _, _ in pick]
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    y = np.arange(len(pick))
    ax.barh(y, v, color=[c for *_, c in pick], height=0.6, edgecolor="white")
    for yi, x in zip(y, v):
        ax.text(x + 0.01, yi, f"{x:.3f}  ({(v[0] - x) / v[0] * 100:+.1f}%)", va="center", fontsize=8.5)
    ax.set_yticks(y, [l for _, _, l, _ in pick]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlim(3.4, 4.05); ax.set_xlabel("h0 MAE (µg/m³) · brackets: change vs. standard IDW")
    ax.set_title("Same protocol (Common12, 2024, common cases)", loc="left", fontsize=10)
    fig.tight_layout(); save(fig, "fig_prior")

for f in (fig_prior, fig_alerts, fig_c12, fig_bias, fig_policy, fig_r1, fig_region, fig_season4, fig_ablation, fig_shap, fig_cn, fig_cells, fig_budget):
    f()
