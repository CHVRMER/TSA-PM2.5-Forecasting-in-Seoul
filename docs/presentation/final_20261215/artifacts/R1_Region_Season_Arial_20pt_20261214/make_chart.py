"""Replot the verified scientific heatmap with larger, genuine Arial numerals."""
from pathlib import Path
import os, sys, csv, json, hashlib

OUT = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(OUT/'.mplconfig')
sys.path.insert(0,str(OUT.parent/'_plot_dependencies'))
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import TwoSlopeNorm
from PIL import Image

SOURCE = OUT.parent/'Targets64_R1_Region_Season_Horizon_20261213/results'
REFERENCE = Path(r'C:/Users/kimjy/AppData/Local/Temp/codex-clipboard-86865e08-d161-49bc-97bd-2f740fe290d3.png')
REGIONS = [('수도권','Capital',16),('강원','Gangwon',6),('충청','Chungcheong',12),
           ('호남','Honam',12),('영남','Yeongnam',16),('제주','Jeju',2),('all64','All 64 sites',64)]
EXPECTED = {
 'cold':[[-1.4,7.3,7.7,10.0],[1.9,8.6,9.5,11.0],[-2.7,8.6,9.1,11.9],
         [0.9,7.5,7.7,10.7],[-7.1,4.0,10.7,13.5],[-3.0,-1.9,0.3,7.8],[-2.2,6.8,8.6,11.3]],
 'warm':[[1.4,8.1,9.3,9.6],[13.7,14.1,15.5,9.0],[-1.1,7.4,9.1,9.0],
         [0.8,4.0,6.8,7.2],[-5.5,2.1,6.9,6.9],[-10.3,-7.3,-5.8,-3.3],[0.3,6.1,8.4,8.1]]}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

rows=[]
for name in ['region_season_h_scores.csv','all64_season_h_scores.csv']:
    with (SOURCE/name).open(encoding='utf-8-sig',newline='') as stream:
        rows += list(csv.DictReader(stream))
lookup={(r['group'],r['season_label'],int(r['h'])):r for r in rows if r['season_scheme']=='two'}
values={season:np.array([[float(lookup[(key,season,h)]['skill_pct']) for h in (0,3,6,12)]
                         for key,_,_ in REGIONS]) for season in ('cold','warm')}
for season in values:
    np.testing.assert_allclose(np.round(values[season],1),EXPECTED[season],rtol=0,atol=1e-10)

# Read the reference only to verify its colour mapping; do not alter the bitmap.
im=Image.open(REFERENCE).convert('RGB')
cmap=mpl.colormaps['RdBu']
observed=[]; numbers=[]
for panel,season in enumerate(('cold','warm')):
    x0,x1=(234,843) if panel==0 else (964,1572)
    for r in range(7):
        for c in range(4):
            observed.append(im.getpixel((round(x0+(c+.18)*(x1-x0)/4),round(56+(r+.22)*569/7))))
            numbers.append(values[season][r,c])
observed=np.array(observed,dtype=float); numbers=np.array(numbers)
errors=[]
for limit in np.arange(10,20.001,.01):
    predicted=cmap(TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)(numbers),bytes=True)[:,:3]
    errors.append((float(np.mean((predicted-observed)**2)),float(limit)))
error,limit=min(errors)
limit=round(limit,2)
assert error<25,(error,limit)

regular=Path(r'C:/Windows/Fonts/arial.ttf'); bold=Path(r'C:/Windows/Fonts/arialbd.ttf')
for font in (regular,bold): fm.fontManager.addfont(str(font))
assert fm.FontProperties(fname=str(regular)).get_name()=='Arial'
mpl.rcParams.update({'font.family':'Arial','font.size':17,'svg.fonttype':'path',
                     'pdf.fonttype':42,'axes.unicode_minus':False})
norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit)
fig=plt.figure(figsize=(17.35,6.83),facecolor='white')
axs=[fig.add_axes([234/1735,58/683,609/1735,569/683]),
     fig.add_axes([964/1735,58/683,608/1735,569/683])]
for i,(ax,season,title) in enumerate(zip(axs,('cold','warm'),
                                        ('(a) Cold season (Nov-Mar)','(b) Warm season (Apr-Oct)'))):
    img=ax.imshow(values[season],cmap=cmap,norm=norm,aspect='auto',interpolation='nearest')
    ax.set_xticks(range(4),['h0','h3','h6','h12'],fontsize=18)
    ax.set_yticks(range(7),[name if key=='all64' else f'{name} ({n})' for key,name,n in REGIONS] if i==0 else ['']*7,
                  fontsize=18)
    ax.set_xticks(np.arange(-.5,4,1),minor=True)
    ax.set_yticks(np.arange(-.5,7,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1.5,alpha=.25)
    ax.tick_params(which='minor',length=0)
    ax.tick_params(which='major',length=6,width=1.2,pad=7)
    ax.axhline(5.5,color='#303030',linewidth=1.8)
    for spine in ax.spines.values(): spine.set_visible(False)
    ax.set_title(title,loc='left',fontsize=21,fontweight='bold',pad=12)
    for r in range(7):
        for c in range(4):
            value=values[season][r,c]
            ax.text(c,r,f'{value:+.1f}',ha='center',va='center',fontsize=20,fontweight='bold',
                    color='white' if abs(value)>8.2 else '#202020')
cax=fig.add_axes([1604/1735,102/683,25/1735,484/683])
bar=fig.colorbar(img,cax=cax,ticks=[-10,-5,0,5,10])
bar.ax.tick_params(labelsize=17,length=6)
bar.set_label('MAE improvement over baseline (%)',fontsize=18,labelpad=10)
fig.savefig(OUT/'region_season_Arial_20pt.png',dpi=300,facecolor='white')
fig.savefig(OUT/'region_season_Arial_20pt.svg',facecolor='white')
fig.savefig(OUT/'preview.png',dpi=100,facecolor='white')
plt.close(fig)
with (OUT/'shown_values.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(['season','region','h','skill_pct','shown_value'])
    for season in ('cold','warm'):
        for r,(_,name,_) in enumerate(REGIONS):
            for c,h in enumerate((0,3,6,12)):
                writer.writerow([season,name,h,values[season][r,c],f'{values[season][r,c]:+.1f}'])
audit={'font':'Arial','annotation_font_size_pt':20,'annotation_weight':'bold','values_checked':56,
       'all_shown_values_match_reference':True,'colour_map':'RdBu','colour_limit':limit,
       'reference_colour_mean_squared_error':error,'cold_months':[11,12,1,2,3],
       'warm_months':[4,5,6,7,8,9,10],'season_definition':'target time t+h',
       'title_month_labels_shown':True,'reference_sha256':sha(REFERENCE),
       'sources':{name:sha(SOURCE/name) for name in ['region_season_h_scores.csv','all64_season_h_scores.csv']},
       'font_sha256':sha(regular),'outputs':['region_season_Arial_20pt.png','region_season_Arial_20pt.svg']}
(OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(audit,ensure_ascii=False,indent=2))
