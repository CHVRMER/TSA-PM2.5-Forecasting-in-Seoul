"""Plot frozen paired SHAP differences by season, distance and horizon."""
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
BANDS = ('0-5','5-15','15-30','30-50')
COLORS = {0:'#8C8C8C',3:'#4DB5E8',6:'#009E73',12:'#D55E00'}
NAVY = '#20364F'
TITLES = {'cold':'(a) Cold season','warm':'(b) Warm season'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(name):
    with (SOURCE/name).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def draw(ax,season,points):
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#E8EDF3',linewidth=.9)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#C5CEDA')
    ax.tick_params(axis='both',labelsize=18,length=0,pad=9,colors=NAVY,labelleft=True)
    ax.set_title(TITLES[season],loc='left',fontsize=22,fontweight='bold',pad=17)
    ax.axvline(0,color=NAVY,linewidth=1.3,zorder=2)
    for j,h in enumerate(HS):
        for i,band in enumerate(BANDS):
            r=points[season,h,band]
            value,lo,hi=[float(r[k]) for k in ('estimate','ci_low','ci_high')]
            color=COLORS[h]
            ax.errorbar(value,i+(-.27,-.09,.09,.27)[j],
                xerr=np.array([[value-lo],[hi-value]]),fmt='o',markersize=8.5,
                markerfacecolor='white' if lo<=0<=hi else color,
                markeredgecolor=color,markeredgewidth=1.6,ecolor=color,
                elinewidth=1.9,capsize=4,capthick=1.6,zorder=3)
    ax.set_yticks(range(4),['0–5 km','5–15 km','15–30 km','30–50 km'])
    ax.set_ylim(3.55,-.55)
    ax.set_xlim(-.08,.67)
    ax.set_xticks([0,.2,.4,.6],['0','0.20','0.40','0.60'])


def legend(fig,x=.55):
    handles=[Line2D([0],[0],marker='o',color=COLORS[h],linewidth=1.9,
                    markersize=8.5,label=f'h={h}') for h in HS]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(x,.985),ncol=4,
               frameon=False,fontsize=20,handlelength=1.6,columnspacing=2.0)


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
    for font in ('C:/Windows/Fonts/arial.ttf','C:/Windows/Fonts/arialbd.ttf'):
        fm.fontManager.addfont(font)
        assert fm.FontProperties(fname=font).get_name()=='Arial'
    plt.rcParams.update({'font.family':'Arial','svg.fonttype':'path','axes.unicode_minus':True,
                         'text.color':NAVY,'axes.labelcolor':NAVY,'xtick.color':NAVY,'ytick.color':NAVY})
    complete=json.loads((SOURCE/'COMPLETE.json').read_text())
    before={name:sha(SOURCE/name) for name in ('profiles.csv','upwind_downwind_contrasts.csv')}
    assert complete['status']=='complete' and complete['n_sites']==64 and complete['n_boot']==1000
    assert all(before[name]==complete['outputs'][name] for name in before)
    rows=[r for r in read_csv('upwind_downwind_contrasts.csv')
          if r['season'] in ('cold','warm') and r['pm_group']=='all_pm']
    points={(r['season'],int(r['h']),r['distance_km']):r for r in rows}
    assert len(rows)==len(points)==32
    p={(r['season'],int(r['h']),r['distance_km'],r['direction']):r
       for r in read_csv('profiles.csv') if r['season'] in ('cold','warm')
       and r['pm_group']=='all_pm' and r['view']=='relative' and r['wind_condition']=='noncalm'}
    markers=[]
    for r in rows:
        season,h,band=r['season'],int(r['h']),r['distance_km']
        value,lo,hi=[float(r[k]) for k in ('estimate','ci_low','ci_high')]
        assert lo<=value<=hi and int(r['n_common_sites'])==64 and int(r['valid_bootstrap'])==1000
        up,down=[float(p[season,h,band,d]['I_net']) for d in ('upwind','downwind')]
        assert abs(up-down-value)<1e-9
        markers.append(dict(season=season,h=h,distance_km=band,upwind=up,downwind=down,
            difference=value,paired_ci_low=lo,paired_ci_high=hi,hollow=lo<=0<=hi))
    with (OUT/'plot_numbers.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(markers[0]));writer.writeheader();writer.writerows(markers)
    xlabel='Upwind − downwind SHAP importance (µg/m³)'
    fig,axes=plt.subplots(1,2,figsize=(18,6.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.09,right=.985,bottom=.16,top=.79,wspace=.19)
    for ax,season in zip(axes,('cold','warm')):draw(ax,season,points)
    legend(fig,.55);fig.supxlabel(xlabel,fontsize=21,y=.045)
    save(fig,'SHAP_difference_distances_cold_warm_Arial')
    for season in ('cold','warm'):
        fig,ax=plt.subplots(figsize=(12.8,6.8))
        fig.subplots_adjust(left=.16,right=.98,bottom=.18,top=.78)
        draw(ax,season,points);legend(fig,.57)
        ax.set_xlabel(xlabel,fontsize=20,labelpad=18)
        save(fig,f'SHAP_difference_distances_{season}_Arial')
    assert all(sha(SOURCE/name)==value for name,value in before.items())
    audit=dict(status='verified',font='Arial',point_count=32,hollow_points=sum(r['hollow'] for r in markers),
        source_preserved=True,source_sha256=before,shared_axis_limits=[-.08,.67],
        headers=list(TITLES.values()),overall_title=None,explanatory_annotations_inside_plot=False,
        scope='2024 test, 64 held-out sites, site-equal; domestic PM lags 0/1/3/6; origin wind speed >=1.5 m/s',
        seasons={'cold':'Nov-Mar at target time','warm':'Apr-Oct at target time'},
        estimand='Difference of mean absolute net SHAP: upwind minus downwind, not MAE difference',
        ci='Pointwise 95%, 1000 paired calendar-date 7-day block bootstrap replicates')
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
