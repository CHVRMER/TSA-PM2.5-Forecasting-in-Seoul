from pathlib import Path
import csv
import hashlib
import json
import os
import sys

OUT = Path(__file__).resolve().parent
COMPACT = '--compact' in sys.argv
os.environ['MPLCONFIGDIR'] = str(OUT / '.mplconfig')
sys.path.insert(0, str(OUT.parent / '_plot_dependencies'))
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from PIL import Image

SOURCE = Path(r'C:/Users/kimjy/Desktop/Time Series Analysis/Project/Git_clone/analysis/common12_model_comparison_20261214/TEST_COMMON_ALL_METRICS.csv')
font = Path(r'C:/Windows/Fonts/arial.ttf')
bold = Path(r'C:/Windows/Fonts/arialbd.ttf')
for path in (font, bold):
    fm.fontManager.addfont(str(path))
assert fm.FontProperties(fname=str(font)).get_name() == 'Arial'
assert Path(fm.findfont(fm.FontProperties(family='Arial'))).resolve() == font.resolve()
mpl.rcParams.update({'font.family':'Arial', 'font.size':15, 'axes.labelsize':16,
                     'axes.titlesize':17, 'axes.titleweight':'bold',
                     'svg.fonttype':'none', 'pdf.fonttype':42,
                     'axes.unicode_minus':True})

with SOURCE.open(encoding='utf-8-sig', newline='') as handle:
    rows = list(csv.DictReader(handle))

specs = [
    ('Standard IDW\n(baseline)' if COMPACT else 'Standard IDW (baseline)', 'A_idw', 'full', '#8C8C8C', '3.781', '+0.0'),
    ('Modified IDW\n(Choi & Chong 2022)', 'A_modified_idw', 'full', '#56B4E9', '3.853', '-1.9'),
    ('Kriging', 'A_kriging', 'wind_k64', '#009E73', '3.641', '+3.7'),
    ('LightGBM (this study)', 'B_lgbm', 'wind_k64', '#D55E00', '3.598', '+4.8'),
]
selected = []
for label, model, setting, color, value_text, pct_text in specs:
    matches = [r for r in rows if r['model'] == model and r['setting'] == setting
               and int(r['h']) == 0 and int(r['year']) == 2024 and r['phase'] == 'final']
    assert len(matches) == 1, (model, setting, len(matches))
    row = matches[0]
    assert int(row['n']) == 33350 and int(row['n_stations']) == 12
    assert f"{float(row['mae']):.3f}" == value_text
    selected.append(dict(label=label, model=model, setting=setting,
                         mae=float(row['mae']), color=color,
                         value_text=value_text, expected_pct=pct_text))

baseline = selected[0]['mae']
for row in selected:
    row['improvement_pct'] = 100 * (1 - row['mae'] / baseline)
    assert f"{row['improvement_pct']:+.1f}" == row['expected_pct']

fig, ax = plt.subplots(figsize=(12.4, 6.95))
fig.subplots_adjust(left=.235 if COMPACT else .325,
                    right=.985 if COMPACT else .975, top=.90, bottom=.15)
ys = list(range(len(selected)))
ax.barh(ys, [r['mae'] for r in selected], height=.57,
        color=[r['color'] for r in selected], edgecolor='none')
ax.set_yticks(ys, [r['label'] for r in selected])
ax.invert_yaxis()
ax.set_xlim(3.4, 4.05)
ax.set_xticks([3.4, 3.5, 3.6, 3.7, 3.8, 3.9, 4.0])
ax.set_axisbelow(True)
ax.grid(axis='x', color='#EEEEEE', linewidth=1)
ax.tick_params(axis='y', pad=9, length=5, width=1.2)
ax.tick_params(axis='x', length=6, width=1.2)
for side in ('top', 'right'):
    ax.spines[side].set_visible(False)
for side in ('left', 'bottom'):
    ax.spines[side].set_linewidth(1.2)
ax.set_title('Same protocol (Common12, 2024, common cases)', pad=15)
ax.set_xlabel('h0 MAE (µg/m³) · brackets: change vs. standard IDW', labelpad=12)
for y, row in zip(ys, selected):
    pct = f"{row['improvement_pct']:+.1f}"
    ax.text(row['mae'] + .009, y, f"{row['mae']:.3f} ({pct}%)",
            va='center', ha='left', fontsize=15, color='black', clip_on=False)

for text in fig.findobj(mpl.text.Text):
    assert 'Arial' in text.get_fontfamily(), (text.get_text(), text.get_fontfamily())
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
if COMPACT:
    label_left = min(text.get_window_extent(renderer).x0 for text in ax.get_yticklabels())
    new_left = fig.subplotpars.left + (.05 * fig.dpi - label_left) / fig.bbox.width
    fig.subplots_adjust(left=new_left)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
for text in [ax.title, ax.xaxis.label, *ax.get_yticklabels(), *ax.texts]:
    box = text.get_window_extent(renderer)
    assert box.x0 >= 0 and box.y0 >= 0 and box.x1 <= fig.bbox.width and box.y1 <= fig.bbox.height, (text.get_text(), box)

stem = 'modified_idw_comparison_Arial_baseline_top' + ('_compact' if COMPACT else '')
save_options = {'bbox_inches':'tight', 'pad_inches':.04} if COMPACT else {}
fig.savefig(OUT / f'{stem}.png', dpi=300, facecolor='white', **save_options)
fig.savefig(OUT / f'{stem}.svg', facecolor='white', **save_options)
fig.savefig(OUT / ('preview_compact.png' if COMPACT else 'preview.png'),
            dpi=125, facecolor='white', **save_options)
plt.close(fig)

audit = {'source':str(SOURCE), 'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
         'font':'Arial', 'font_file':str(font), 'baseline_top':True,
         'display_order':[r['label'] for r in selected], 'values':selected,
         'png_size':Image.open(OUT / f'{stem}.png').size,
         'scope':'Common12, 2024 test, h0, 33350 common cases, 12 sites',
         'compact':COMPACT, 'source_files_modified':False}
(OUT / ('audit_compact.json' if COMPACT else 'audit.json')).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'png':str(OUT/f'{stem}.png'), 'svg':str(OUT/f'{stem}.svg'),
                  'size':audit['png_size'], 'font':'Arial'}, ensure_ascii=False))
