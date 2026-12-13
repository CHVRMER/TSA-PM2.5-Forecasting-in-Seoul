from compute import *
from final.features import _idw
from final.model_a import idw_persist
W=R/'work/asos_final_terrain_v1'
a=np.load(W/'panel.npz')
keys=list(a['keys']);pairs=pd.read_parquet(W/'pairs_kr.parquet')
x=pd.read_parquet(F/'inputs.parquet')
assert len(x)==64*2928 and not x.duplicated(['station_key','time_kst']).any()
def row(t):return ((t-pd.Timestamp('1970-01-01',tz='UTC'))//pd.Timedelta(hours=1)-a['hours_utc'][0]).to_numpy()
for h in H:
 y=frame(x,h)
 np.testing.assert_allclose(a['pm25'][row(y.tau),y.station_key.map(keys.index)],y.y,equal_nan=True)
out=[]
for site,w in x.groupby('station_key',observed=True):
 p=pairs[pairs.target==site].sort_values('dist_km')
 assert (p.dist_km<=50).all() and site not in set(p.neighbor)
 v=a['pm25'][np.ix_(row(w.time_kst),p.neighbor.map(keys.index).to_numpy(int))].astype(float)
 np.testing.assert_equal(np.minimum(64,np.isfinite(v).sum(1)),w[[f'cell{i:02}_n' for i in range(32)]].sum(axis=1).to_numpy())
 out.append(w[['station_key','time_kst']].assign(idw_all_l0=_idw(v,1/np.maximum(p.dist_km.to_numpy(),.1)**2)))
ref=idw_persist(pd.concat(out),True).rename(columns={'y_hat':'ref'})
z=pd.read_parquet(F/'predictions.parquet').merge(ref,how='left',validate='1:1')
old=pd.read_csv(R/'analysis/targets64_region_season_h/outputs/paired_station_season_h.csv')
tables=[];allrows=[]
for h in H:
 w=frame(x,h)[['station_key','time_kst','tau','y']].merge(z[z.h==h],validate='1:1')
 w['two'],w['four']=season(w.tau)
 w['own_valid']=w.y.notna()&w.y_hat.notna();w['paired_common']=w.own_valid&w.ref.notna()
 w['date']=w.tau.dt.date
 w['error']=w.y_hat-w.y;w['abs_B']=w.error.abs();w['abs_A']=(w.ref-w.y).abs()
 for scheme in ['two','four']:
  for (site,label),u in w.groupby(['station_key',scheme],observed=True):
   a1=u[u.own_valid];b=u[u.paired_common];ma=b.abs_A.mean();mb=b.abs_B.mean()
   tables.append(dict(station_key=site,season_scheme=scheme,season_label=label,h=h,n_expected=len(u),n_valid=len(a1),n_common=len(b),n_dates=b.date.nunique(),availability=len(a1)/len(u),common_rate=len(b)/len(u),mae=a1.abs_B.mean(),rmse=np.sqrt((a1.error**2).mean()),mbe=a1.error.mean(),mean_y=a1.y.mean(),mae_B_paired=mb,mae_ref_paired=ma,skill_pct=100*(1-mb/ma) if ma>0 else np.nan,reference='A_idw/full' if not h else 'A_persist/full'))
 allrows.append(w)
t=pd.DataFrame(tables);assert len(t)==1536
test=t.merge(old,on=['station_key','season_scheme','season_label','h'],validate='1:1')
print(len(test),abs(test.mae_ref_paired_x-test.mae_ref_paired_y).max(),(test.n_common_x!=test.n_common_y).sum(),flush=True)
assert len(test)==1536 and (test.n_common_x==test.n_common_y).all()
np.testing.assert_allclose(test.mae_ref_paired_x,test.mae_ref_paired_y,atol=1e-5,equal_nan=True)
t=t.assign(year=2024,phase='final',model_run_id='local_R1',setting='wind_k64',seed=11,aggregation_level='site',sample_scope='own_valid; skill paired_common')
save(O/'performance.csv',t.to_csv(index=False).encode())
z=pd.concat(allrows);z['month']=z.tau.dt.month
z['N']=z.groupby(['station_key','h','month'],observed=True).own_valid.transform('sum')
z['n']=z.N;z['inclusion_probability']=z.own_valid.astype(float);z['weight']=np.where(z.own_valid,1.,np.nan);z['additional']=False
save(O/'shap_sample_manifest.parquet',z.to_parquet(index=False))
t=t[(t.n_common>=200)&(t.n_dates>=30)&(t.common_rate>=.8)]
res=[]
for category,mask,n in [('gain',t.skill_pct>1,5),('loss',t.skill_pct< -1,5),('near',t.skill_pct.abs()<=1,3)]:
 r=t[mask].assign(category=category,sort_key=(-t.skill_pct if category=='gain' else t.skill_pct if category=='loss' else t.skill_pct.abs()))
 res.append(r.sort_values(['sort_key','station_key','season_scheme','season_label','h']).drop_duplicates('station_key').head(n))
r=pd.concat(res);print(r[['category','station_key','season_label','h','skill_pct']])
save(O/'representative_13_conditions.csv',r.to_csv(index=False).encode())
dump('reference_audit.json',dict(source='local reconstructed full via final.features._idw + final.model_a.idw_persist',truth_rows=len(z),matched_cells=len(test),max_ref_mae_diff=abs(test.mae_ref_paired_x-test.mae_ref_paired_y).max(),local={n:sha(W/n) for n in ['panel.npz','pairs_kr.parquet']},network=read(E/'network_contract.json')['input_sha256']))
