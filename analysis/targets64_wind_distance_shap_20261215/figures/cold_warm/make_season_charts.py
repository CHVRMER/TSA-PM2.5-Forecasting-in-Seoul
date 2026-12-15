"""Render existing 30-50 km seasonal SHAP profiles; original files are read-only."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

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
HS = (0,3,6,12)
COLORS = {'upwind':'#4472C2','downwind':'#8C8C8C'}
NAVY = '#20364F'
TITLES = {'cold':'(a) Cold season', 'warm':'(b) Warm season'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(name):
    with (SOURCE / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def draw(ax, season, points):
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#E8EDF3',linewidth=.9)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#C5CEDA')
    ax.tick_params(axis='both',labelsize=18,length=0,pad=9,colors=NAVY,labelleft=True)
    ax.set_title(TITLES[season],loc='left',fontsize=22,fontweight='bold',pad=17)
    for i,h in enumerate(HS):
        for direction,offset in [('upwind',-.12),('downwind',.12)]:
            r=points[season,h,direction]
            value,lo,hi=[float(r[k]) for k in ('I_net','ci_low','ci_high')]
            assert lo <= value <= hi and int(r['n_sites'])==64
            ax.errorbar(value,i+offset,xerr=np.array([[value-lo],[hi-value]]),fmt='o',
                        color=COLORS[direction],markersize=8.5,elinewidth=1.9,
                        capsize=4,capthick=1.6,zorder=3)
            ax.text(hi+.024,i+offset,f'{value:.3f}',ha='left',va='center',fontsize=19,
                    color=COLORS[direction])
    ax.set_yticks(range(4),[f'h={h}' for h in HS])
    ax.set_ylim(3.5,-.5)
    ax.set_xlim(0,1.65)
    ax.set_xticks([0,.4,.8,1.2,1.6])


def legend(fig,x=.55):
    handles=[Line2D([0],[0],marker='o',color=COLORS[g],linewidth=1.9,markersize=8.5,
                    label=f'{g.capitalize()} · 30–50 km') for g in ('upwind','downwind')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(x,.985),ncol=2,
               frameon=False,fontsize=20,handlelength=1.6,columnspacing=2.2)


def save(fig,stem):
    assert not fig._suptitle
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for text in fig.findobj(match=lambda item:isinstance(item,matplotlib.text.Text)):
        if text.get_visible() and text.get_text():
            b=text.get_window_extent(renderer)
            assert b.x0>=-2 and b.y0>=-2 and b.x1<=fig.bbox.x1+2 and b.y1<=fig.bbox.y1+2,text.get_text()
    for ext in ('png','svg'):
        fig.savefig(OUT/f'{stem}.{ext}',dpi=240,facecolor='white')
    plt.close(fig)


def main():
    for path in ('C:/Windows/Fonts/arial.ttf','C:/Windows/Fonts/arialbd.ttf'):
        fm.fontManager.addfont(path)
        assert fm.FontProperties(fname=path).get_name()=='Arial'
    plt.rcParams.update({'font.family':'Arial','svg.fonttype':'path','axes.unicode_minus':True,
                         'text.color':NAVY,'axes.labelcolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY})
    complete=json.loads((SOURCE/'COMPLETE.json').read_text())
    files=('profiles.csv','upwind_downwind_contrasts.csv')
    before={f:sha(SOURCE/f) for f in files}
    assert complete['status']=='complete' and complete['n_sites']==64
    assert all(before[f]==complete['outputs'][f] for f in files)
    rows=[r for r in read_csv('profiles.csv') if r['view']=='relative' and r['wind_condition']=='noncalm'
          and r['pm_group']=='all_pm' and r['distance_km']=='30-50'
          and r['direction'] in ('upwind','downwind') and r['season'] in ('cold','warm')]
    points={(r['season'],int(r['h']),r['direction']):r for r in rows}
    assert len(points)==len(rows)==16
    gaps=[r for r in read_csv('upwind_downwind_contrasts.csv') if r['pm_group']=='all_pm'
          and r['distance_km']=='30-50' and r['season'] in ('cold','warm')]
    assert len(gaps)==8
    numbers=[]
    for r in gaps:
        h,season=int(r['h']),r['season']
        up,down=points[season,h,'upwind'],points[season,h,'downwind']
        assert abs(float(up['I_net'])-float(down['I_net'])-float(r['estimate']))<1e-9
        numbers.append(dict(season=season,h=h,upwind=float(up['I_net']),downwind=float(down['I_net']),
            paired_difference=float(r['estimate']),paired_ci_low=float(r['ci_low']),
            paired_ci_high=float(r['ci_high']),n_sites=int(r['n_common_sites'])))
    with (OUT/'plot_numbers.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(numbers[0]));writer.writeheader();writer.writerows(numbers)
    fig,axes=plt.subplots(1,2,figsize=(18,6.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.065,right=.985,bottom=.16,top=.79,wspace=.16)
    for ax,season in zip(axes,('cold','warm')):draw(ax,season,points)
    legend(fig,.53)
    fig.supxlabel('Grouped SHAP importance (µg/m³)',fontsize=21,y=.045)
    save(fig,'upwind_downwind_30_50km_cold_warm_Arial')
    for season in ('cold','warm'):
        fig,ax=plt.subplots(figsize=(11.5,6.8))
        fig.subplots_adjust(left=.11,right=.98,bottom=.17,top=.78)
        draw(ax,season,points);legend(fig,.55)
        ax.set_xlabel('Grouped SHAP importance (µg/m³)',fontsize=20,labelpad=18)
        save(fig,f'upwind_downwind_30_50km_{season}_Arial')
    assert all(sha(SOURCE/f)==before[f] for f in files)
    record=dict(status='verified',font='Arial',source_preserved=True,source_sha256=before,
        comparison='2024 test, 64 held-out sites, site-equal mean absolute net domestic PM cell SHAP',
        pm_lags=[0,1,3,6],wind_speed_min_ms=1.5,wind_direction='origin meteorological FROM; cell-centre relative bearings',
        seasons={'cold':'Nov-Mar, target timestamp','warm':'Apr-Oct, target timestamp'},
        cold_is_not_winter=True,point_count=16,ci='Pointwise 95%; 1000 paired calendar-date 7-day block resamples',
        same_axis_limits=[0,1.65],panel_titles=list(TITLES.values()),overall_title=None,explanatory_notes_inside_plot=False)
    (OUT/'audit.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps({'status':'verified','pngs':3,'source_preserved':True,'same_axis_limits':[0,1.65],
                      'plot_numbers':numbers},indent=2))


if __name__=='__main__':
    main()
