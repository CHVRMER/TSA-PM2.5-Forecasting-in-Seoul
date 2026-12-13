from audit import *
import re
cols=M['horizons']['0']['columns']
def group(c):
 if c.startswith('CN_'):return 'China'
 if c.startswith('cell'):
  s=c.split('_')[1]
  if s=='l0':return 'Current'
  if s in ['l1','l3','l6']:return 'History'
  if s=='n':return 'Network'
  if s in ['dz','barrier']:return 'Terrain'
 for g,names in dict(Calendar=cols[:9],Network=['density_tier'],Context=['region_group','coastal'],Wind='u10 v10 ws wd westerly calm wind_sector'.split(),Pressure='psfc mslp d3_psfc d3_mslp'.split(),Weather='t2m rh2m prcp prcp6h prcp_strict d3_t2m'.split(),Quality='rain3h_complete rain3h_assumedzero_count rain3h_coverage_hours weather_donor_count'.split(),Terrain='elev relief_1km relief_5km slope_deg urban_1km green_1km urban_3km green_3km coast_km'.split()).items():
  if c in names:return g
 raise ValueError(c)
groups=[group(c) for c in cols]
def season(t):
 m=t.dt.month
 return np.where(m.between(4,10),'warm','cold'),np.array(['winter','spring','summer','autumn'])[m//3%4]
def run():
 d=read(O/'model_input_audit.json')
 assert all(d[str(h)]['max']<=1e-4 for h in H)
 assert all(sha(F/n if (F/n).exists() else E/n)==v for n,v in d['hashes'].items())
 uid=hashlib.sha256(str((d['hashes'],sha(Path(__file__)),sha(O/'audit.py'),groups,lgb.__version__)).encode()).hexdigest()
 folder=O/'shap_parts'/uid;folder.mkdir(parents=True,exist_ok=True)
 dump('analysis_manifest.json',dict(id=uid,status='running',seed=11,threads=4,scope='own_valid census',precision='float64',version=lgb.__version__,phase='final',year=2024,setting='wind_k64',season='KST verification month, cold Nov-Mar, warm Apr-Oct, DJF MAM JJA SON',ci='1970-01-01 KST 7d x 1000 seed 11',hashes=d['hashes']))
 x=pd.read_parquet(F/'inputs.parquet');p=pd.read_parquet(F/'predictions.parquet')
 for h in H[::-1]:
  b,i=load(h);assert i['columns']==cols
  y=frame(x,h);y=y[y.y.notna()].merge(p[p.h==h],on=['station_key','time_kst'],validate='1:1')
  assert len(y)==d[str(h)]['valid']
  for j,(site,w) in enumerate(y.groupby('station_key',observed=True)):
   f=folder/f'{h}_{site[3:]}.parquet';m=f.with_suffix('.json')
   if m.exists() and f.exists() and read(m)['sha256']==sha(f) and read(m)['n']==len(w):continue
   print(h,j,site,flush=True);guard(len(w)*5000)
   a,r=calc(b,encode(w,cols,i['categories'],'numeric_codes'))
   np.testing.assert_allclose(np.maximum(r,0),w.y_hat,atol=1e-4,rtol=0)
   z=w[['station_key','time_kst','tau','h','y','y_hat']].reset_index(drop=True)
   z['raw']=r;z['clip_adjustment']=np.maximum(r,0)-r
   z['two'],z['four']=season(z.tau)
   z=pd.concat([z,pd.DataFrame(a,columns=cols+['base'])],axis=1)
   save(f,z.to_parquet(index=False,compression='zstd'))
   v=pd.read_parquet(f);pd.testing.assert_frame_equal(z,v)
   dump(m,dict(n=len(w),site=site,h=h,start=str(w.time_kst.min()),end=str(w.time_kst.max()),sha256=sha(f),error=abs(a.sum(1)-r).max(),base=a[0,-1]))
 u=read(O/'analysis_manifest.json');u['status']='shap_complete';dump('analysis_manifest.json',u)
if __name__=='__main__':run()
