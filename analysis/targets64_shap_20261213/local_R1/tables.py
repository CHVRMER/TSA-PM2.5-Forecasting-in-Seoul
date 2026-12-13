from insights import *
L=dict(zip(labels,['추운','따뜻한','봄','여름','가을','겨울']))
tr=dict(zip('Current History Network Calendar Context Wind Pressure Weather Quality China Terrain'.split(),'현재농도 농도이력 관측망 시간 지역 바람 기압 기온·습도·강수 기상품질 중국 지형'.split()))
def table(header,rows):
 return '\n'.join(['| '+' | '.join(header)+' |','|'+'---|'*len(header)]+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'
def val(x):return f'{x:.2f}'
def blocks():
 a=m[m.aggregation_level.eq('all64')]
 rows=[]
 for h in H:
  for l in labels[:2]:
   w=a[a.h.eq(h)&a.season_label.eq(l)].set_index('group')
   rows.append([h,L[l]]+[val(w.loc[k,'I_net']) for k in ['Current','History','China','Wind','Weather','Pressure','Terrain']]+[val(w.mae.iloc[0]),val(w.skill_pct.iloc[0])])
 yield table(['h','계절','현재','이력','중국','바람','기온·습도·강수','기압','지형','자체 MAE','개선율 %'],rows)
 lead=pd.read_csv(O/'regional_leaders.csv')
 rows=[]
 for k,w in lead[(lead.aggregation_level=='region_ko')&(lead.h==12)].groupby('area'):
  v=w.set_index('season_label')
  rows.append([k]+[f'{tr[v.group[l]]} {v.group_net[l]:.2f} · {v.direction[l]} {rings[int(v.cell[l])%4]}' for l in labels])
 yield table(['권역']+list(L.values()),rows)
 rows=[]
 for r in pd.read_csv(O/'representative_profiles.csv').itertuples():
  s=r.station_key[3:];url=f'figures/case_{s}_{r.season_label}_{r.h}_'
  rows.append([dict(gain='개선',loss='악화',near='작은 차이')[r.category],r.station_name,L[r.season_label],r.h,r.n_common,f'{r.skill_pct:+.3f}',f'{tr[r.group]} {r.I_net:.2f}',f'{r.direction} {r.distance_km}',f'{r.current_rate:.0%}',f'{r.neighbors:.1f}',f'[전형]({url}typical.png) · [곤란]({url}hard.png)'])
 yield table(['구분','지점','계절','h','공통 건수','개선율 %','주 그룹','주 셀 km','해당 셀 가용률','이웃 수','시점별 그림'],rows)
 rows=[]
 for h in H:
  v=read(O/f'verify{h}.json');d=read(O/'model_input_audit.json')[str(h)]
  rows.append([h,d['trees'],f"{d['n']:,}",f"{v['n']:,}",f"{v['base']:.6f}",f"{v['max_error']:.2e}",d['clip_count'],f"{d['pilot']['rows_s']:.1f}"])
 yield table(['h','트리','재예측','SHAP','기준값','최대 합산 오차','전체 음수 건수','파일럿 행/초'],rows)
 rows=[]
 for h in H:
  r=[f'[h={h}](groups{h}.csv)']+[f'[{title}](figures/{key}_{h}.png)' for key,title in [('sites_I_net','절대'),('sites_share','비중'),('region_ko','권역'),('sido','시도'),('cohort','12·52'),('cells','셀'),('dependence','입력값')]]
  rows.append(r)
 yield table(['지점별 표','중요도','정규화','권역','시도','분포','방향·거리','입력 관계'],rows)
if __name__=='__main__':
 t=(O/'report_template.md').read_text()
 for i,b in enumerate(blocks()):t=t.replace(f'@@{i}',b)
 assert '@@' not in t
 for p in re.findall(r'\]\(([^)]+)\)',t):assert (O/p).exists(),p
 save(O/'SHAP_RESULTS.md',t.encode())
