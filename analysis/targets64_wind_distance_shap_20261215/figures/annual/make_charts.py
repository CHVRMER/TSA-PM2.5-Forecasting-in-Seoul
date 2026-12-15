"""Plot verified SHAP results only; never change a model, SHAP or source table."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET

OUT = Path(__file__).resolve().parent
OUT.mkdir(parents=True, exist_ok=True)
os.environ['MPLCONFIGDIR'] = str(OUT / '.mplconfig')
sys.path.insert(0, str(OUT.parent / '_plot_dependencies'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
import numpy as np

SOURCE = OUT.parent / 'R1_Wind_Distance_SHAP_20261215/results'
HS = (0, 3, 6, 12)
BANDS = ('0-5', '5-15', '15-30', '30-50')
HORIZON_COLORS = {0: '#8C8C8C', 3: '#4DB5E8', 6: '#009E73', 12: '#D55E00'}
FONT = Path('C:/Windows/Fonts/arial.ttf')
BOLD = Path('C:/Windows/Fonts/arialbd.ttf')
NAVY = '#20364F'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(name):
    with (SOURCE / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#E8EDF3', linewidth=.9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#C5CEDA')
    ax.tick_params(axis='both', labelsize=18, length=0, pad=10, colors=NAVY)


def save(fig, stem):
    # Catch clipped labels and accidental title/note additions before saving.
    assert not fig._suptitle and all(not ax.get_title() for ax in fig.axes)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in fig.findobj(match=lambda artist: isinstance(artist, matplotlib.text.Text)):
        if text.get_visible() and text.get_text():
            b = text.get_window_extent(renderer)
            assert b.x0 >= -2 and b.y0 >= -2 and b.x1 <= fig.bbox.x1+2 and b.y1 <= fig.bbox.y1+2, text.get_text()
    for ext in ('svg', 'png', 'pdf'):
        fig.savefig(OUT / f'{stem}.{ext}', dpi=240, facecolor='white')
    root = ET.parse(OUT / f'{stem}.svg').getroot()
    assert root.attrib.get('width') and root.attrib.get('height')
    plt.close(fig)


def main():
    complete = json.loads((SOURCE / 'COMPLETE.json').read_text())
    assert complete['status'] == 'complete' and complete['n_sites'] == 64 and complete['n_boot'] == 1000
    before = {name: sha(SOURCE / name) for name in ('profiles.csv', 'upwind_downwind_contrasts.csv')}
    assert all(before[name] == complete['outputs'][name] for name in before)
    for path in (FONT, BOLD):
        assert path.exists(); fm.fontManager.addfont(str(path))
    regular, bold = fm.FontProperties(fname=str(FONT)), fm.FontProperties(fname=str(BOLD))
    assert regular.get_name() == 'Arial' and bold.get_name() == 'Arial'
    plt.rcParams.update({'font.family':'Arial', 'svg.fonttype':'path', 'pdf.fonttype':42,
                         'axes.unicode_minus':True, 'text.color':NAVY, 'axes.labelcolor':NAVY,
                         'xtick.color':NAVY, 'ytick.color':NAVY})

    differences = [r for r in load('upwind_downwind_contrasts.csv')
                   if r['season'] == 'annual' and r['pm_group'] == 'all_pm']
    profiles = [r for r in load('profiles.csv') if r['season'] == 'annual' and r['view'] == 'relative'
                and r['pm_group'] == 'all_pm' and r['wind_condition'] == 'noncalm']
    d = {(int(r['h']), r['distance_km']):r for r in differences}
    p = {(int(r['h']), r['distance_km'], r['direction']):r for r in profiles}
    assert len(d) == 16 and len(p) == 64
    audit = []
    for h in HS:
        for band in BANDS:
            r = d[h,band]; up, down = p[h,band,'upwind'], p[h,band,'downwind']
            assert int(r['n_common_sites']) == int(up['n_sites']) == int(down['n_sites']) == 64
            assert abs(float(r['estimate'])-(float(up['I_net'])-float(down['I_net']))) < 1e-9
            assert float(r['ci_low']) <= float(r['estimate']) <= float(r['ci_high'])
            audit.append(dict(h=h, distance_km=band, upwind=float(up['I_net']), downwind=float(down['I_net']),
                difference=float(r['estimate']), paired_ci_low=float(r['ci_low']), paired_ci_high=float(r['ci_high']),
                ci_includes_zero=float(r['ci_low']) <= 0 <= float(r['ci_high'])))
    write_csv('plot_numbers.csv', audit)

    # One forest plot: all four distances and horizons, using PAIRED differences.
    fig, ax = plt.subplots(figsize=(12.8, 6.8))
    fig.subplots_adjust(left=.16, right=.98, bottom=.18, top=.86)
    style(ax)
    ax.axvline(0, color=NAVY, linewidth=1.3, zorder=2)
    offsets = (-.27, -.09, .09, .27)
    plotted = []
    for j, h in enumerate(HS):
        color = HORIZON_COLORS[h]
        for b, band in enumerate(BANDS):
            r = d[h,band]; value, lo, hi = [float(r[k]) for k in ('estimate','ci_low','ci_high')]
            hollow = lo <= 0 <= hi
            ax.errorbar(value, b+offsets[j], xerr=np.array([[value-lo], [hi-value]]),
                        fmt='o', markersize=8.5, markerfacecolor='white' if hollow else color,
                        markeredgecolor=color, markeredgewidth=1.6, ecolor=color,
                        elinewidth=1.9, capsize=4, capthick=1.6, zorder=3)
            plotted.append(dict(h=h, band=band, hollow=hollow, estimate=value, ci_low=lo, ci_high=hi))
    ax.set_yticks(range(4), ['0–5 km', '5–15 km', '15–30 km', '30–50 km'])
    ax.set_ylim(3.55,-.55); ax.set_xlim(-.055,.455)
    ax.set_xticks([-.05,0,.1,.2,.3,.4], ['−0.05','0','0.10','0.20','0.30','0.40'])
    ax.set_xlabel('Upwind − downwind SHAP importance (µg/m³)', fontsize=20, labelpad=18)
    handles = [Line2D([0],[0],marker='o',color=HORIZON_COLORS[h],linewidth=1.9,
                      markerfacecolor=HORIZON_COLORS[h],markersize=8,label=f'h={h}') for h in HS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.57,.988), ncol=4,
               frameon=False, fontsize=19, handlelength=1.6, columnspacing=2.0)
    save(fig, 'wind_relative_SHAP_difference_all_distances_Arial')

    # Absolute comparison originally requested: both groups and their own CIs.
    fig, ax = plt.subplots(figsize=(12.8, 6.5))
    fig.subplots_adjust(left=.105, right=.98, bottom=.18, top=.86)
    style(ax)
    colors = {'upwind':'#4472C2', 'downwind':'#8C8C8C'}
    for i, h in enumerate(HS):
        for direction, offset in [('upwind',-.12),('downwind',.12)]:
            r = p[h,'30-50',direction]
            value, lo, hi = [float(r[k]) for k in ('I_net','ci_low','ci_high')]
            assert lo <= value <= hi
            ax.errorbar(value,i+offset,xerr=np.array([[value-lo],[hi-value]]),fmt='o',
                        color=colors[direction],markersize=9,elinewidth=2,capsize=4,capthick=1.6,zorder=3)
            ax.text(hi+.025,i+offset,f'{value:.3f}',ha='left',va='center',fontsize=18,
                    color=colors[direction],fontproperties=regular)
    ax.set_yticks(range(4),[f'h={h}' for h in HS]);ax.set_ylim(3.5,-.5);ax.set_xlim(0,1.43)
    ax.set_xticks(np.arange(0,1.401,.2))
    ax.set_xlabel('Grouped SHAP importance (µg/m³)',fontsize=20,labelpad=18)
    handles = [Line2D([0],[0],marker='o',color=colors[g],linewidth=2,markersize=9,
                      label=f'{g.capitalize()} · 30–50 km') for g in ('upwind','downwind')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.99),ncol=2,
               frameon=False,fontsize=19,handlelength=1.6,columnspacing=2.3)
    save(fig, 'upwind_downwind_30_50km_SHAP_Arial')

    assert all(sha(SOURCE / name)==value for name,value in before.items())
    audit_record = dict(status='verified',font_family='Arial',font_files=[str(FONT),str(BOLD)],
        source_preserved=True,source_sha256=before,horizons=list(HS),distance_bands=list(BANDS),
        pm_scope='Current lag0 + history lag1/3/6; net SHAP sum per group before absolute value',
        weighting='site-equal, annual 2024 test, 64 held-out sites',
        wind_population='Original origin wind speed >=1.5 m/s, finite wind direction',
        uncertainty='Pointwise 95% calendar 7-day block bootstrap, 1000 paired resamples',
        forest_markers=plotted, titles=False, explanatory_notes_inside_figures=False)
    (OUT/'audit.json').write_text(json.dumps(audit_record,indent=2),encoding='utf-8')
    print(json.dumps({'status':'verified','figures':2,'formats':['svg','png','pdf'],
                      'font':'Arial','source_preserved':True,'point_count':len(plotted)},indent=2))


if __name__ == '__main__':
    main()
