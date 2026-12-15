"""Chart-only four-season story; verified Common64 local R1, 2024 test."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET
import zipfile

OUT = Path(__file__).resolve().parent
REPO = Path("C:/Users/kimjy/Desktop/Time Series Analysis/Project/Git_clone")
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mplconfig"))
sys.path.insert(0, str(OUT.parent / "_plot_dependencies"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
import numpy as np

BLUE, RED, NAVY, MUTED = "#4472C2", "#CD3B3B", "#132A50", "#596576"
FONT = Path("C:/Users/kimjy/AppData/Local/Microsoft/Windows/Fonts/Helvetica.ttf")
BOLD = FONT.with_name("Helvetica Bold.ttf")
SOURCES = {
    "annual": REPO / "analysis/local_r1_common64/region_season_horizon/results/annual_summary_verified.csv",
    "performance": REPO / "analysis/local_r1_common64/region_season_horizon/results/region_season_h_scores.csv",
    "shap": REPO / "analysis/targets64_shap_20261213/local_R1/regional_sido_all64_importance.csv",
    "ablation": REPO / "analysis/local_r1_common64/ablation/seasonal_review_regions.csv",
}
REGIONS = [("수도권", "Capital", 16), ("충청", "Chungcheong", 12), ("강원", "Gangwon", 6),
           ("호남", "Honam", 12), ("영남", "Yeongnam", 16), ("제주", "Jeju", 2)]
SEASONS = [("spring", "Spring"), ("summer", "Summer"), ("autumn", "Autumn"), ("winter", "Winter")]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def export_data(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for item in fig.findobj(match=lambda x: isinstance(x, matplotlib.text.Text)):
        if item.get_visible() and item.get_text():
            box = item.get_window_extent(renderer)
            assert box.x0 >= -1 and box.x1 <= fig.bbox.width + 1, item.get_text()
            assert box.y0 >= -1 and box.y1 <= fig.bbox.height + 1, item.get_text()
    fig.savefig(OUT / (name + ".png"), dpi=300, bbox_inches="tight", pad_inches=.12, facecolor="white")
    fig.savefig(OUT / (name + ".svg"), bbox_inches="tight", pad_inches=.12, facecolor="white")
    ET.parse(OUT / (name + ".svg"))
    assert "Helvetica-" in (OUT / (name + ".svg")).read_text(encoding="utf-8")
    plt.close(fig)


def clean_axes(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#C7CFDA")
    ax.tick_params(length=0, pad=10)
    ax.grid(axis="x", color="#E6EAF0", linewidth=.8)
    ax.set_axisbelow(True)


def heatmap(rows, annual, with_horizons, show_partial_counts=False):
    fig = plt.figure(figsize=(14, 7.2 if with_horizons else 5.9))
    if with_horizons:
        for x, row in zip((.045, .285, .525, .765), annual):
            value = float(row["skill_pct"])
            fig.text(x, .94, f"h={row['h']}", fontsize=15, color=MUTED)
            fig.text(x, .862, f"{value:+.2f}%", fontsize=27, weight="bold", color=BLUE if value > 0 else RED)
            fig.text(x, .811, f"95% CI [{float(row['skill_lo']):+.2f}, {float(row['skill_hi']):+.2f}]", fontsize=11, color=MUTED)
        box, cbox = [.205, .13, .69, .59], [.925, .13, .017, .59]
    else:
        box, cbox = [.205, .17, .69, .72], [.925, .17, .017, .72]
    ax = fig.add_axes(box)
    lookup = {(r["group"], r["season_label"]): r for r in rows}
    values = np.array([[float(lookup[region, season]["skill_pct"]) for season, _ in SEASONS]
                       for region, _, _ in REGIONS])
    assert values.shape == (6, 4) and np.max(np.abs(values)) < 20
    cmap = LinearSegmentedColormap.from_list("requested_red_white_blue", [RED, "white", BLUE], N=257)
    assert np.allclose(np.array(cmap(0.)[:3]) * 255, [205, 59, 59])
    assert np.allclose(np.array(cmap(1.)[:3]) * 255, [68, 114, 194])
    mesh = ax.pcolormesh(np.arange(5), np.arange(7), values, cmap=cmap,
                         norm=TwoSlopeNorm(vmin=-20, vcenter=0, vmax=20),
                         edgecolors="white", linewidth=3.5, rasterized=False)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(4)+.5, [v for _, v in SEASONS], fontsize=16)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(6)+.5, [f"{name} ({n})" for _, name, n in REGIONS], fontsize=15)
    ax.tick_params(length=0, pad=12)
    partial_cells = []
    for i, (region, _, n) in enumerate(REGIONS):
        for j, (season, _) in enumerate(SEASONS):
            row, value = lookup[region, season], values[i, j]
            valid = int(row["n_sites_with_common"])
            partial = valid != n
            color = "white" if abs(value) >= 13 else NAVY
            ax.text(j+.5, i+.43 if partial and show_partial_counts else i+.5, f"{value:+.2f}%", ha="center", va="center",
                    fontsize=18, color=color, weight="bold" if (i, j) == (0, 3) else "normal")
            if partial:
                if show_partial_counts:
                    ax.text(j+.5, i+.77, f"{valid}/{n} sites", ha="center", va="center", fontsize=10.5, color=color)
                partial_cells.append([region, season, valid, n])
    assert partial_cells == [["수도권", "autumn", 15, 16], ["호남", "summer", 11, 12]]
    ax.add_patch(Rectangle((3.02, .02), .96, .96, facecolor="none", edgecolor=NAVY, linewidth=2.6, zorder=10))
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = fig.add_axes(cbox)
    cb = fig.colorbar(mesh, cax=cax, ticks=(-20, -10, 0, 10, 20))
    cb.solids.set_rasterized(False)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=12, length=0, pad=6)
    cb.set_label("MAE reduction (%)", fontsize=13, labelpad=12)
    fig.legend(handles=[Patch(facecolor="none", edgecolor=NAVY, linewidth=2,
                              label="Capital · Winter · h=6")], loc="lower center",
               bbox_to_anchor=(.55, .015), frameon=False, fontsize=13)
    save(fig, "01_performance_four_seasons_with_horizons" if with_horizons else "01_heatmap_h6_four_seasons")


def shap_chart(rows):
    top = rows[:8]
    labels = {"Current": "Domestic current PM2.5", "China": "China regional inputs",
              "Calendar": "Calendar / time", "History": "Domestic PM history", "Wind": "Wind inputs",
              "Terrain": "Terrain", "Weather": "Temperature / humidity / rain", "Pressure": "Pressure"}
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.subplots_adjust(left=.31, right=.97, bottom=.16, top=.97)
    values = [float(r["I_net"]) for r in top]
    bars = ax.barh(np.arange(8), values, height=.63, color=BLUE)
    assert all(abs(b.get_width()-v) < 1e-12 for b, v in zip(bars, values))
    ax.set_yticks(np.arange(8), [labels[r["group"]] for r in top], fontsize=15)
    ax.invert_yaxis()
    ax.set_xlim(0, 11)
    ax.set_xticks((0, 2, 4, 6, 8, 10))
    ax.tick_params(labelsize=15)
    for i, value in enumerate(values):
        ax.text(value+.12, i, f"{value:.2f}", va="center", fontsize=17)
    ax.set_xlabel("Grouped SHAP importance (µg/m³)", fontsize=16, labelpad=16)
    clean_axes(ax)
    assert not fig.texts
    save(fig, "02_shap_capital_winter_h6")


def ablation_chart(rows):
    labels = {"G1": "Past PM history", "G2": "Direct wind inputs", "G3": "Pressure and changes",
              "G4": "Temperature / humidity / rain + quality", "G5": "China regional inputs", "G6": "Terrain and coast"}
    fig, ax = plt.subplots(figsize=(14, 6))
    fig.subplots_adjust(left=.35, right=.97, bottom=.18, top=.91)
    for i, row in enumerate(rows):
        value, lo, hi = [float(row[k]) for k in ("delta_mae", "delta_mae_ci_lo", "delta_mae_ci_hi")]
        assert lo <= value <= hi
        ax.errorbar(value, i, xerr=[[value-lo], [hi-value]], fmt="o", color=BLUE,
                    markersize=8, elinewidth=2, capsize=5)
        ax.text(.431, i, f"{value:+.3f}", va="center", ha="right", fontsize=15)
    ax.set_yticks(np.arange(6), [labels[r["group"]] for r in rows], fontsize=14)
    ax.invert_yaxis()
    ax.set_xlim(-.38, .44)
    ax.set_xticks((-.3, -.15, 0, .15, .3))
    ax.tick_params(labelsize=14)
    ax.axvline(0, color=NAVY, linewidth=1.1, zorder=0)
    ax.set_xlabel("Change in MAE = MAE after removal − MAE of R1 (µg/m³)", fontsize=14, labelpad=16)
    clean_axes(ax)
    handles = [Line2D([0], [0], color=BLUE, marker="o", linewidth=0, markersize=7, label="Point estimate"),
               Line2D([0], [0], color=BLUE, linewidth=2, marker="|", markersize=10, label="95% CI")]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1.01), frameon=False, ncol=2, fontsize=12)
    assert not fig.texts
    save(fig, "03_ablation_capital_winter_h6")


def main():
    hashes = {str(p): sha(p) for p in SOURCES.values()}
    prior = json.loads((OUT.parent / "R1_ThreeSlide_Story_20261214/audit.json").read_text(encoding="utf-8"))
    assert all(prior["source_sha256"][str(p)] == hashes[str(p)] for p in SOURCES.values())
    for f in (FONT, BOLD):
        fm.fontManager.addfont(str(f))
    assert fm.FontProperties(fname=str(FONT)).get_name() == "Helvetica"
    plt.rcParams.update({"font.family": "Helvetica", "svg.fonttype": "path", "axes.unicode_minus": True,
                         "text.color": NAVY, "axes.labelcolor": NAVY, "xtick.color": MUTED, "ytick.color": NAVY})
    annual = sorted(read(SOURCES["annual"]), key=lambda r: int(r["h"]))
    assert [int(r["h"]) for r in annual] == [0, 3, 6, 12]
    regional = [r for r in read(SOURCES["performance"]) if r["group_type"] == "region" and r["season_scheme"] == "four" and r["h"] == "6"]
    assert len(regional) == 24
    case = next(r for r in regional if r["group"] == "수도권" and r["season_label"] == "winter")
    shap = [r for r in read(SOURCES["shap"]) if r["aggregation_level"] == "region_ko" and r["area"] == "수도권"
            and r["season_scheme"] == "four" and r["season_label"] == "winter" and r["h"] == "6"]
    shap.sort(key=lambda r: float(r["I_net"]), reverse=True)
    ablation = [r for r in read(SOURCES["ablation"]) if r["station_key"] == "__region__:Capital"
                and r["season_scheme"] == "season4" and r["season_label"] == "winter" and r["h"] == "6"]
    ablation.sort(key=lambda r: r["group"])
    assert len(shap) == 11 and [r["group"] for r in ablation] == [f"G{i}" for i in range(1, 7)]
    assert case["n_common"] == "10715" and case["n_sites_with_common"] == "16"
    assert all(r["n_common"] == case["n_common"] for r in ablation)
    assert all(abs(float(r["mae_reference"]) - float(case["mae_B_paired"])) < 1e-10 for r in ablation)
    assert all(r["n_sites"] == "16" and abs(float(r["mae"]) - float(case["mae_B_paired"])) < 1e-8 for r in shap)
    assert all(abs(float(r["availability"])*int(case["n_expected"]) - 10715) < 1e-5 for r in shap)
    assert abs(100*(1-float(case["mae_B_paired"])/float(case["mae_ref_paired"])) - float(case["skill_pct"])) < 1e-10
    for name, rows in [("annual_horizons.csv", annual), ("region_four_seasons_h6.csv", regional),
                       ("shap_capital_winter_h6_all_groups.csv", shap), ("ablation_capital_winter_h6.csv", ablation)]:
        export_data(name, rows)
    heatmap(regional, annual, True)
    heatmap(regional, annual, False)
    shap_chart(shap)
    ablation_chart(ablation)
    assert all(sha(Path(p)) == value for p, value in hashes.items())
    audit = {"status": "verified", "source_sha256": hashes, "source_files_unchanged": True,
             "new_fits": 0, "new_predictions": 0, "new_shap_computations": 0,
             "case": {"region": "Capital", "season": "Winter (Dec, Jan, Feb)", "h": 6, "sites": 16,
                      "n_common": 10715, "mae_r1": float(case["mae_B_paired"]), "mae_baseline": float(case["mae_ref_paired"]),
                      "skill_pct": float(case["skill_pct"])},
             "font": "Helvetica", "font_sha256": sha(FONT), "heatmap_cells": 24,
             "heatmap_color_limits": [-20, 20], "red_rgb": [205, 59, 59], "blue_rgb": [68, 114, 194],
             "partial_cells_display_actual_site_counts": False, "partial_site_counts_presented_orally": True,
             "heatmap_case_outline": "Capital Winter h6",
             "shap_display_groups": [r["group"] for r in shap[:8]], "ablation_display_groups": [r["group"] for r in ablation],
             "all_text_inside_canvas": True, "no_main_titles_or_commentary": True}
    (OUT / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    archive = OUT / "R1_FourSeason_ThreeCharts_20261214.zip"
    items = [p for p in OUT.iterdir() if p.suffix in {".svg", ".png", ".csv", ".json", ".md"}]
    manifest = {p.name: sha(p) for p in items}
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for p in items:
            z.write(p, p.name)
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(name)).hexdigest() == digest for name, digest in manifest.items())
    print(json.dumps({"status": "verified", "figures": 4, "main_story_charts": 3, "n_case": 10715,
                      "new_fits": 0, "source_files_unchanged": True}))


if __name__ == "__main__":
    main()
