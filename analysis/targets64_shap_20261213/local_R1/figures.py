import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager
from pathlib import Path
import numpy as np,pandas as pd,json,sys,shutil
O=Path(__file__).resolve().parent
P=O.parents[2]/'models/b_wind_k64_common64'
F=O/'figures';F.mkdir(exist_ok=True)
font='/System/Library/Fonts/AppleSDGothicNeo.ttc'
if Path(font).exists():mpl.rcParams['font.family']=[font_manager.FontProperties(fname=font).get_name(),'DejaVu Sans']
mpl.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'font.size':10,'axes.titleweight':'bold','axes.titlecolor':'#164057','figure.facecolor':'white'})
def finish(fig,name):
 if shutil.disk_usage(F).free<3.1e9:raise OSError('disk')
 fig.savefig(F/(name+'.png'),dpi=150,bbox_inches='tight');plt.close(fig)
meta=json.load(open(P/'final/meta.json'))['horizons']['0']
ro=pd.read_csv(P/'evidence/selected_targets64.csv').set_index('station_key')
labels=['cold','warm','spring','summer','autumn','winter']
L=['추운','따뜻한','봄','여름','가을','겨울']
names=dict(zip(labels,L))
tr=dict(zip('Current History Network Calendar Context Wind Pressure Weather Quality China Terrain'.split(),'현재농도 이력 관측망 시간 지역 바람 기압 기온·습도·강수 기상품질 중국 지형'.split()))
def show(ax,a,xx,yy,title,cm='YlGnBu',mx=None):
 im=ax.imshow(a,aspect='auto',cmap=cm,vmin=0,vmax=mx,interpolation='nearest')
 ax.set_xticks(range(len(xx)),xx,rotation=45,ha='right');ax.set_yticks(range(len(yy)),yy,fontsize=8)
 ax.set_title(title);ax.set_facecolor('#ddd');return im
def figset(h):
 def get(s):return pd.read_csv(O/f'{s}{h}.csv')
 g=get('groups');m=get('macro');c=get('macro_cells')
 sm=ro.sort_values(['region_ko','sido','station_name'])
 for val,title in [('I_net','순기여 크기 (µg/m³)'),('share','그룹 비중')]:
  fig,axs=plt.subplots(1,6,figsize=(23,14),sharey=True,layout='constrained')
  for ax,l in zip(axs,labels):
   a=g[g.season_label==l].pivot(index='station_key',columns='group',values=val).reindex(index=sm.index,columns=tr)
   im=show(ax,a,list(tr.values()),[v.sido+' '+v.station_name+' '+k[3:] for k,v in sm.iterrows()],names[l],mx=g[val].max())
  fig.colorbar(im,ax=axs,shrink=.55);fig.suptitle(f'R1   /   h + {h}시간     {title}     ·     회색은 평가 자료 없음',fontsize=18)
  finish(fig,f'sites_{val}_{h}')
 for level in ['region_ko','sido']:
  fig,axs=plt.subplots(2,3,figsize=(16,9),layout='constrained')
  b=m[m.aggregation_level==level]
  for l,ax in zip(labels,axs.flat):
   t=b[b.season_label==l];a=t.pivot(index='area',columns='group',values='I_net')[list(tr)]
   n=t.drop_duplicates('area').set_index('area')
   im=show(ax,a,list(tr.values()),[f'{k}  {n.n_sites[k]}/{n.n_expected_sites[k]}' for k in a.index],names[l],mx=b.I_net.max())
  fig.colorbar(im,ax=axs,shrink=.65);fig.suptitle(f'h + {h}시간    지점 동일 가중 순기여 크기 (µg/m³)   ·   유효/전체 지점')
  finish(fig,f'{level}_{h}')
 fig,axs=plt.subplots(3,6,figsize=(19,9),layout='constrained')
 c=c[c.aggregation_level=='all64']
 for j,(var,title) in enumerate([('I_net','PM 순기여'),('current_rate','현재 가용률'),('history_rate','이력 가용률')]):
  for ax,l in zip(axs[j],labels):
   a=c[c.season_label==l].sort_values('cell')[var].to_numpy().reshape(8,4)
   im=show(ax,a,['0–5','5–15','15–30','30–50'],'N NE E SE S SW W NW'.split(),names[l]+' · '+title,'YlGnBu' if j==0 else 'YlOrBr',c[var].max() if j==0 else 1)
  fig.colorbar(im,ax=axs[j],shrink=.8)
 fig.suptitle(f'h + {h}시간    절대 방위 × 거리(km)    /    지점 동일 가중    ·    µg/m³ 및 비율')
 finish(fig,f'cells_{h}')
 fig,axs=plt.subplots(2,3,figsize=(16,8),layout='constrained')
 for ax,l in zip(axs.flat,labels):
  w=g[g.season_label==l]
  for j,(status,color) in enumerate([('existing12','#047a83'),('additional52','#e88648')]):
   y=w[w.roster_group==status]
   for k,a in enumerate(tr):
    z=y[y.group==a].I_net.dropna();ax.scatter(k+(j-.5)*.32+np.linspace(-.08,.08,len(z)),z,c=color,s=7,alpha=.55,label=status if k==0 else None)
  ax.set_xticks(range(len(tr)),tr.values(),rotation=45,ha='right');ax.set_title(names[l])
 axs[0,0].legend();fig.suptitle(f'h + {h}시간    기존 12곳과 추가 52곳   /   지점별 순기여 크기 (µg/m³)')
 finish(fig,f'cohort_{h}')
 scatter=np.load(O/f'scatter{h}.npy')
 t=get('macro_features');t=t[t.aggregation_level=='all64'].groupby('feature').mean_abs.mean().nlargest(6)
 fig,axs=plt.subplots(2,3,figsize=(14,7),layout='constrained')
 for ax,c1 in zip(axs.flat,t.index):
  v,p=scatter[:,:,meta['columns'].index(c1)].T;ax.scatter(v,p,s=3,c='#127782',alpha=.2)
  if c1 in meta['categories']:ax.set_xticks(range(len(meta['categories'][c1])),meta['categories'][c1])
  ax.axhline(0,lw=.5,color='grey');ax.set_title(c1);ax.set_ylabel('SHAP (µg/m³)')
 fig.suptitle(f'h + {h}시간    입력값과 기여    /    지점당 80건 시각화 표본, 결측 입력 제외')
 finish(fig,f'dependence_{h}')
 if not (O/f'cases{h}.csv').exists():return
 for (site,l,kind),w in get('cases').groupby(['station_key','season_label','kind']):
  z=w.iloc[0];pos=w[w.phi>0].nlargest(5,'phi');neg=w[w.phi<0].nsmallest(5,'phi')
  top=pd.concat([pos,neg]).sort_values('phi',key=abs,ascending=False)
  v=list(top.phi)+[z.raw-z.base-top.phi.sum()];starts=z.base+np.r_[0,np.cumsum(v)[:-1]]
  def val(c,x):
   if pd.isna(x):return 'NA'
   if c in meta['categories']:return meta['categories'][c][int(x)] if x>=0 else 'NA'
   return f'{x:.3g}'
  tick=[r.feature+' = '+val(r.feature,r.value) for r in top.itertuples()]+['기타 기여 합']
  fig,ax=plt.subplots(figsize=(10,6));fig.subplots_adjust(left=.29,top=.79,bottom=.16)
  ax.barh(range(len(v)),v,left=starts,color=['#D36A3B' if a>0 else '#127782' for a in v],height=.6)
  ax.set_yticks(range(len(v)),tick);ax.invert_yaxis();ax.set_xlim(min(starts.min(),z.raw)-.19*max(1,np.ptp(starts)),max(starts.max(),z.raw)+.19*max(1,np.ptp(starts)))
  for j,(a,b) in enumerate(zip(starts,v)):ax.annotate(f'{b:+.2f}',(a+b,j),xytext=(4 if b>0 else -4,0),textcoords='offset points',va='center',ha='left' if b>0 else 'right')
  ax.axvline(z.base,color='grey',ls=':');ax.axvline(z.raw,color='#173755',ls='--')
  fig.suptitle(f'{ro.loc[site,"station_name"]}  {site}   ·   {names[l]}   h+{h}   {kind}   /   정답 시각 {z.tau}',fontsize=14)
  ax.set_title(f'기준 {z.base:.2f}    →    원시 {z.raw:.2f}    +    보정 {z["clip"]:.2f}    =    예측 {z.final:.2f}     |    실제 {z.truth:.2f}',pad=15)
  ax.set_xlabel(f'농도 (µg/m³)      ·      기준선 {z.reference:.2f}     |     절대오차   R1 {z.abs_B:.2f}   기준선 {z.abs_A:.2f}')
  finish(fig,f'case_{site[3:]}_{l}_{h}_{kind}')
for h in map(int,sys.argv[1:]):figset(h)
