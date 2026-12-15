"""Separate the two canonical R1 heatmaps with exact requested color endpoints.

Without a real Helvetica font file, export Helvetica-specified SVG only.
Provide --font-path /path/Helvetica.ttf to render genuine-font PNGs as well.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mplconfig"))
sys.path.insert(0, str(OUT.parent / "_plot_dependencies"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

SOURCE = OUT.parent / "R1_Region_Season_Horizon_PPT_20261214/shown_region_season_numbers.csv"
REGIONS = [("수도권", "Capital", 16), ("충청", "Chungcheong", 12), ("강원", "Gangwon", 6),
           ("호남", "Honam", 12), ("영남", "Yeongnam", 16), ("제주", "Jeju", 2)]
SEASONS = [("spring", "Spring"), ("summer", "Summer"), ("autumn", "Autumn"), ("winter", "Winter")]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-path", type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    before = sha(SOURCE)
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(row["group"], row["season_label"], int(row["h"])): row for row in rows}
    assert len(lookup) == 48
    actual_font = args.font_path
    if actual_font is None:
        matches = [f.fname for f in fm.fontManager.ttflist if f.name.lower() == "helvetica"]
        actual_font = Path(matches[0]) if matches else None
    if actual_font is not None:
        actual_font = actual_font.resolve()
        assert actual_font.is_file()
        fm.fontManager.addfont(str(actual_font))
        family = fm.FontProperties(fname=str(actual_font)).get_name()
        assert "helvetica" in family.lower(), family
    else:
        # This layout font is used only for internal preview. SVG font declarations
        # below are changed to Helvetica; no substitute-font PNG is published.
        family = "Arial"
    plt.rcParams.update({"font.family": family, "svg.fonttype": "path" if actual_font else "none", "axes.unicode_minus": True})
    colors = ["#CD3B3B", "#FFFFFF", "#4472C2"]
    cmap = LinearSegmentedColormap.from_list("requested_red_white_blue", colors, N=257)
    norm = TwoSlopeNorm(vmin=-25, vcenter=0, vmax=25)
    assert np.allclose(np.array(cmap(0.0)[:3]) * 255, [205, 59, 59])
    assert np.allclose(np.array(cmap(1.0)[:3]) * 255, [68, 114, 194])
    produced = []
    for horizon in (0, 12):
        fig = plt.figure(figsize=(9.2, 6.7), facecolor="white")
        ax = fig.add_axes([.235, .225, .72, .635])
        values = np.array([[float(lookup[(region, season, horizon)]["skill_pct"]) for season, _ in SEASONS]
                           for region, _, _ in REGIONS])
        mesh = ax.pcolormesh(np.arange(5), np.arange(7), values, cmap=cmap, norm=norm,
                             edgecolors="white", linewidth=3.5, shading="flat", rasterized=False)
        ax.invert_yaxis()
        ax.set_aspect("auto")
        ax.set_xticks(np.arange(4) + .5, [name for _, name in SEASONS], fontsize=17)
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(6) + .5, [f"{name} ({n})" for _, name, n in REGIONS], fontsize=15)
        ax.tick_params(axis="both", length=0, pad=12)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"h = {horizon}", fontsize=22, fontweight="normal", pad=23)
        for ri, (region, _, _) in enumerate(REGIONS):
            for ci, (season, _) in enumerate(SEASONS):
                row = lookup[(region, season, horizon)]
                value = float(row["skill_pct"])
                partial = row["n_sites_expected"] != row["n_sites_with_common"]
                sign = "+" if value >= 0 else "−"
                label = f"{sign}{abs(value):.1f}%" + ("*" if partial else "")
                ax.text(ci + .5, ri + .5, label, ha="center", va="center", fontsize=20,
                        fontweight="normal", color="white" if abs(value) >= 15 else "#17283f")
        cax = fig.add_axes([.35, .125, .49, .022])
        bar = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[-25, -15, 0, 15, 25])
        bar.solids.set_rasterized(False)
        bar.outline.set_visible(False)
        bar.ax.tick_params(length=0, labelsize=12, pad=6)
        bar.set_label("MAE reduction (%)", fontsize=14, labelpad=7)
        fig.text(.235, .027, "* Capital autumn: 15/16 sites; Honam summer: 11/12.", fontsize=10, color="#505050")
        path = OUT / f"heatmap_h{horizon}_Helvetica.svg"
        fig.savefig(path, facecolor="white")
        if actual_font is None:
            content = path.read_text(encoding="utf-8").replace("Arial", "Helvetica")
            path.write_text(content, encoding="utf-8")
        else:
            png = OUT / f"heatmap_h{horizon}_Helvetica.png"
            fig.savefig(png, dpi=300, facecolor="white")
            produced.append(png.name)
        preview_dir = OUT / ".preview"
        preview_dir.mkdir(exist_ok=True)
        fig.savefig(preview_dir / f"heatmap_h{horizon}_layout_preview.png", dpi=150, facecolor="white")
        plt.close(fig)
        tree = ET.parse(path)
        texts = tree.findall(".//{http://www.w3.org/2000/svg}text")
        if actual_font is None:
            assert len(texts) >= 35
            assert all("Helvetica" in t.attrib.get("style", "") for t in texts), [t.attrib for t in texts]
        else:
            assert not texts and "Helvetica-" in path.read_text(encoding="utf-8")
        assert "#cd3b3b" in path.read_text(encoding="utf-8").lower()
        assert "#4472c2" in path.read_text(encoding="utf-8").lower()
        produced.append(path.name)
    assert sha(SOURCE) == before
    report = {"source": str(SOURCE), "source_sha256": before, "source_unchanged": True,
              "horizons": [0, 12], "regional_cells_per_image": 24,
              "font_family_specified": "Helvetica", "actual_font_file": str(actual_font) if actual_font else None,
              "actual_font_sha256": sha(actual_font) if actual_font else None,
              "raster_deliverables_use_real_helvetica": bool(actual_font),
              "svg_requires_font_available_in_viewer": actual_font is None,
              "red_rgb": [205, 59, 59], "blue_rgb": [68, 114, 194], "midpoint_rgb": [255, 255, 255],
              "shared_color_limits_pct": [-25, 25], "files": produced}
    (OUT / "audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
