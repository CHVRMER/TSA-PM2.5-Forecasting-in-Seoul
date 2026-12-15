"""Render network-imbalance presentation assets from completed verified tables."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET
import zipfile

OUT = Path(__file__).resolve().parent
BASE = Path("C:/Users/kimjy/Desktop/Time Series Analysis/Project/Git_clone/analysis/local_r1_common64/network_imbalance")
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mplconfig"))
sys.path.insert(0, str(OUT.parent / "_plot_dependencies"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
import numpy as np

BLUE, RED, NAVY, GRAY = "#4472C2", "#CD3B3B", "#132A50", "#647183"
FONT = Path("C:/Users/kimjy/AppData/Local/Microsoft/Windows/Fonts/Helvetica.ttf")
BOLD = FONT.with_name("Helvetica Bold.ttf")
SOURCES = {
    "findings": BASE / "tables/annual_key_findings.csv",
    "verified_contrasts": BASE / "audits/annual_contrasts_verified.csv",
    "verified_scores": BASE / "audits/annual_own_scores_verified.csv",
    "source_counts": BASE / "diagnostics/source_counts_station_mean.csv",
    "completion": BASE / "tables/analysis_manifest.json",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def export_csv(name, rows):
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
    assert all(not ax.get_title() for ax in fig.axes)
    fig.savefig(OUT / (name + ".png"), dpi=300, bbox_inches="tight", pad_inches=.14, facecolor="white")
    fig.savefig(OUT / (name + ".svg"), bbox_inches="tight", pad_inches=.14, facecolor="white")
    ET.parse(OUT / (name + ".svg"))
    assert "Helvetica-" in (OUT / (name + ".svg")).read_text(encoding="utf-8")
    plt.close(fig)


def design(means):
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    fig.subplots_adjust(left=.02, right=.98, bottom=.02, top=.98)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 5.7)
    ax.axis("off")
    for x, label in ((.15, "Domestic input policy"), (7.12, "Without China"), (11.38, "With China")):
        ax.text(x, 5.4, label, fontsize=17, weight="bold", ha="left" if x < 1 else "center", va="center")
    policies = [
        ("Original (R64)", "Wind-K64: up to 64 stations", f"Mean: {means['R']:.2f} physical stations", "R0", "R1", GRAY, "#F0F3F6"),
        ("Reduced (S32)", "First 32 from the same Wind-K64 ranking", f"Mean: {means['S']:.2f} physical stations", "S0", "S1", BLUE, "#EDF2FA"),
        ("Pooled (P20)", "Same stations; group diameter up to 20 km", f"Mean: {means['R']:.2f} stations / {means['P']:.2f} groups", "P0", "P1", RED, "#FCF0F0"),
    ]
    for y, (label, detail, count, without, with_cn, color, fill) in zip((3.7, 2.05, .4), policies):
        ax.text(.15, y+.94, label, fontsize=21, weight="bold", color=color, va="center")
        ax.text(.15, y+.53, detail, fontsize=13.5, va="center")
        ax.text(.15, y+.16, count, fontsize=13.5, color=GRAY, va="center")
        for left, code in ((5.25, without), (9.50, with_cn)):
            ax.add_patch(FancyBboxPatch((left, y), 3.75, 1.3, boxstyle="round,pad=.04,rounding_size=.12",
                                       edgecolor=color, facecolor=fill, linewidth=1.2))
            ax.text(left+1.875, y+.65, code, fontsize=29, weight="bold", ha="center", va="center", color=color)
    save(fig, "01_six_condition_design")


def interactions(rows):
    fig, ax = plt.subplots(figsize=(12.5, 6.0))
    fig.subplots_adjust(left=.15, right=.975, bottom=.19, top=.84)
    ax.axhline(0, color=NAVY, linewidth=1.1, linestyle="--", zorder=1)
    for contrast, color, marker, offset in (("I_source", BLUE, "o", -.14), ("I_pool", RED, "s", .14)):
        subset = sorted((r for r in rows if r["contrast"] == contrast), key=lambda r: int(r["h"]))
        values = np.array([float(r["estimate"]) for r in subset])
        lo = np.array([float(r["ci_lo"]) for r in subset])
        hi = np.array([float(r["ci_hi"]) for r in subset])
        assert np.all(lo <= values) and np.all(values <= hi)
        ax.errorbar(np.arange(4)+offset, values, yerr=np.vstack([values-lo, hi-values]), fmt=marker,
                    color=color, ecolor=color, markersize=9, capsize=6, elinewidth=2.1, zorder=3)
    ax.set_xticks(np.arange(4), ["h=0", "h=3", "h=6", "h=12"], fontsize=17)
    ax.set_xlim(-.55, 3.55)
    ax.set_ylim(-.065, .075)
    ax.set_yticks((-.06, -.04, -.02, 0, .02, .04, .06))
    ax.tick_params(length=0, labelsize=15, pad=10)
    ax.set_xlabel("Horizon (hours)", fontsize=17, labelpad=15)
    ax.set_ylabel("Change in China's MAE benefit\nvs. Original (µg/m³)", fontsize=16, labelpad=17)
    ax.grid(axis="y", color="#E5EAF0", linewidth=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#C7CFDA")
    handles = [Line2D([0], [0], color=BLUE, marker="o", linewidth=0, markersize=8, label="Reduced − Original"),
               Line2D([0], [0], color=RED, marker="s", linewidth=0, markersize=8, label="Pooled − Original"),
               Line2D([0], [0], color=GRAY, linewidth=1.8, marker="|", markersize=9, label="95% CI")]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.07), frameon=False, ncol=3,
              fontsize=14, handlelength=1.3, columnspacing=2.0)
    save(fig, "02_china_benefit_change_by_horizon")


def h6_table(rows):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    fig.subplots_adjust(left=.02, right=.98, bottom=.02, top=.98)
    ax.axis("off")
    labels = ["Domestic\npolicy", "China benefit\n(µg/m³)", "MAE with China\n(µg/m³)"]
    values = [[r["policy"], f"{r['china_benefit']:+.3f}", f"{r['mae_with_china']:.3f}"] for r in rows]
    table = ax.table(cellText=values, colLabels=labels, colWidths=[.35, .31, .34], cellLoc="center",
                     bbox=[0, .025, 1, .95])
    table.auto_set_font_size(False)
    table.set_fontsize(17)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("#DDE3EC")
        cell.set_linewidth(.8)
        cell.PAD = .13
        if i == 0:
            cell.set_facecolor("#EDF1F7")
            cell.get_text().set_weight("bold")
            cell.get_text().set_fontsize(15)
        else:
            cell.set_facecolor("white" if i % 2 else "#F7F9FC")
            if j == 0:
                cell.get_text().set_color([GRAY, BLUE, RED][i-1])
    save(fig, "03_h6_china_benefit_and_final_mae")


def main():
    hashes = {str(path): sha(path) for path in SOURCES.values()}
    completion = json.loads(SOURCES["completion"].read_text(encoding="utf-8"))
    assert completion["all_six_conditions_complete"] and completion["final_prediction_units"] == 24
    for path in (FONT, BOLD):
        fm.fontManager.addfont(str(path))
    assert fm.FontProperties(fname=str(FONT)).get_name() == "Helvetica"
    plt.rcParams.update({"font.family": "Helvetica", "svg.fonttype": "path", "axes.unicode_minus": True,
                         "text.color": NAVY, "axes.labelcolor": NAVY, "xtick.color": GRAY, "ytick.color": GRAY})
    published = read(SOURCES["findings"])
    verified = {(r["contrast"], int(r["h"])): r for r in read(SOURCES["verified_contrasts"])}
    for row in published:
        other = verified[row["contrast"], int(row["h"])]
        for key in ("estimate", "ci_lo", "ci_hi"):
            assert abs(float(row[key])-float(other[key])) < 1e-10
        assert row["n_common"] == other["n_common"] and row["n_stations_valid"] == "64"
    chart_rows = [r for r in published if r["contrast"] in ("I_source", "I_pool")]
    assert len(chart_rows) == 8
    scores = {(r["condition"], int(r["h"])): r for r in read(SOURCES["verified_scores"])}
    summary = []
    for policy, code in (("Original", "R"), ("Reduced", "S"), ("Pooled", "P")):
        a, b = scores[code+"0", 6], scores[code+"1", 6]
        gain = float(a["mae"]) - float(b["mae"])
        expected = next(r for r in published if r["contrast"] == "cn_"+code and r["h"] == "6")
        assert abs(gain-float(expected["estimate"])) < 1e-12
        assert a["n"] == b["n"] == expected["n_common"] == "175126"
        summary.append({"policy": policy, "policy_code": code, "h": 6, "china_benefit": gain,
                        "mae_without_china": float(a["mae"]), "mae_with_china": float(b["mae"]), "n_common": 175126})
    for h in (0, 3, 6, 12):
        r_gain = float(scores["R0", h]["mae"]) - float(scores["R1", h]["mae"])
        for code, contrast in (("S", "I_source"), ("P", "I_pool")):
            gain = float(scores[code+"0", h]["mae"]) - float(scores[code+"1", h]["mae"])
            assert abs(gain-r_gain-float(verified[contrast, h]["estimate"])) < 1e-12
    source_counts = read(SOURCES["source_counts"])
    s, p = [[r for r in source_counts if r["policy"] == policy] for policy in ("S", "P")]
    assert len(s) == len(p) == 64 and all(r["n_origins"] == "2928" for r in s+p)
    means = {"R": float(np.mean([float(r["n_R"]) for r in s])),
             "S": float(np.mean([float(r["n_policy"]) for r in s])),
             "P": float(np.mean([float(r["n_tokens"]) for r in p]))}
    assert abs(means["R"]-float(np.mean([float(r["n_R"]) for r in p]))) < 1e-12
    assert abs(means["R"]-32.469) < .001 and abs(means["S"]-23.644) < .001 and abs(means["P"]-14.925) < .001
    design(means)
    interactions(chart_rows)
    h6_table(summary)
    export_csv("interaction_values_and_ci.csv", chart_rows)
    export_csv("h6_table_values.csv", summary)
    assert all(sha(Path(path)) == digest for path, digest in hashes.items())
    report = {"status": "verified", "source_sha256": hashes, "original_files_unchanged": True,
              "year": 2024, "targets": 64, "seed": 11, "font": "Helvetica", "font_sha256": sha(FONT),
              "summary_h": 6, "summary_n_common": 175126, "input_means": means,
              "interaction_points": 8, "intervals": "paired date-block pointwise 95% CI; 1,000 replicates",
              "no_chart_titles": True, "no_explanatory_notes_in_images": True, "new_training": False,
              "palette_rgb": {"Reduced": [68, 114, 194], "Pooled": [205, 59, 59]},
              "h6_reduced_with_china_mae_change_pct": 100*(summary[1]["mae_with_china"]/summary[0]["mae_with_china"]-1)}
    (OUT / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    items = [f for f in OUT.iterdir() if f.suffix in {".svg", ".png", ".csv", ".json", ".md"}]
    manifest = {f.name: sha(f) for f in items}
    archive = OUT / "R1_Network_Imbalance_Visuals_20261214.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in items:
            z.write(f, f.name)
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert all(hashlib.sha256(z.read(name)).hexdigest() == digest for name, digest in manifest.items())
    print(json.dumps({"status": "verified", "figures": 3, "interaction_points": 8,
                      "h6_summary_cases": 175126, "new_training": False, "originals_unchanged": True}))


if __name__ == "__main__":
    main()
