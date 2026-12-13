from pathlib import Path
import sys,json,hashlib,shutil,time,resource,os
import numpy as np,pandas as pd,lightgbm as lgb
O=Path(__file__).resolve().parent
R=O.parents[2]
sys.path.insert(0,str(R))
from scripts.predict_b_wind_k64 import encode
from scripts.verify_b_r1_bundle import verify
P=R/'models/b_wind_k64_common64'
F=P/'final'
E=P/'evidence'
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def guard(size):
 if shutil.disk_usage(O).free<3e9+67108864+size:raise OSError('low space')
def save(p,data):
 guard(len(data));tmp=p.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(p)
def dump(name,x):save(O/name,json.dumps(x,ensure_ascii=False,indent=2).encode())
M=read(F/'meta.json')
T=set(M['targets'])
H=[0,3,6,12]
def load(h):
 i=M['horizons'][str(h)]
 b=lgb.Booster(model_file=str(F/f'booster_h{h}.txt'))
 assert b.feature_name()==i['columns'] and b.num_trees()==i['num_iterations']
 return b,i
def frame(x,h):
 y=x.loc[(x.time_kst+pd.Timedelta(hours=h)).dt.year==2024].copy()
 y['tau']=y.time_kst+pd.Timedelta(hours=h)
 y['y']=y[f'y_h{h}']
 return y
def calc(b,z):
 k=dict(num_threads=4,num_iteration=b.num_trees())
 r=b.predict(z,raw_score=True,**k)
 a=b.predict(z,pred_contrib=True,**k)
 assert a.shape==(len(r),z.shape[1]+1) and np.ptp(a[:,-1])<1e-9
 np.testing.assert_allclose(a.sum(1),r,atol=1e-6,rtol=1e-8)
 return a,r
if __name__=='__main__':
 d=verify(P);d['version']=lgb.__version__;d['threads']=4
 assert M['seed']==11 and M['setting']=='wind_k64' and M['target_set_id']=='6900234b88a3168eaf6d59049dfae16a45f258534d4a3b182b41f23f5ce9f6c5'
 assert T==set(pd.read_csv(E/'selected_targets64.csv').station_key)==set(read(R/'cohorts/targets64_v3/target_keys64.json')['targets'])
 s=read(E/'internal_validation_split.json')
 for f,k in zip(['internal_train','internal_valid','outer','evaluation'],['train_keys','validation_keys','outer_train_keys',None]):
  u=read(E/(f+'_table_metadata.json'));assert set(u['keys'])==set(u['exclusions'])==(set(s[k]) if k else T)
  assert all((T<=set(v) and a not in T) if k else [a]==v for a,v in u['exclusions'].items())
  d[f]=dict(n=len(u['keys']),exclusions_checked=True)
 d['hashes']={p.name:sha(p) for p in [*F.glob('*'),E/'selected_targets64.csv']}
 x=pd.read_parquet(F/'inputs.parquet');p=pd.read_parquet(F/'predictions.parquet')
 assert str(x.time_kst.dt.tz)=='Asia/Seoul' and x.time_kst.dt.year.eq(2024).all()
 assert len(p)==749120 and not p.duplicated(['station_key','time_kst','h']).any()
 for h in H:
  b,i=load(h);y=frame(x,h);z=encode(y,i['columns'],i['categories'],'numeric_codes')
  r=b.predict(z,num_iteration=b.num_trees(),raw_score=True,num_threads=4)
  ref=y[['station_key','time_kst']].merge(p[p.h==h],how='left',validate='1:1')
  diff=np.abs(np.maximum(r,0)-ref.y_hat.to_numpy())
  assert diff.max()<=1e-4
  d[str(h)]=dict(n=len(y),valid=int(y.y.notna().sum()),max=diff.max(),mean=diff.mean(),quantiles=np.quantile(diff,[.5,.95,.99]).tolist(),trees=b.num_trees(),objective=b.params['objective'],schema=y[i['columns']].dtypes.astype(str).to_dict(),encoded_dtype=str(z.dtype),categories=i['categories'],clip_count=int((r<0).sum()))
 dump('model_input_audit.json',d)
 for h in H:
  b,i=load(h);y=frame(x,h);y=y[y.y.notna()]
  q=y.groupby(['station_key',y.tau.dt.quarter],observed=True).sample(1,random_state=11)
  z=encode(q,i['columns'],i['categories'],'numeric_codes')
  start=time.perf_counter();a,r=calc(b,z);elapsed=time.perf_counter()-start
  save(O/f'pilot_keys_h{h}.csv',q[['station_key','time_kst','tau']].to_csv(index=False).encode())
  v=dict(n=len(q),seconds=elapsed,rows_s=len(q)/elapsed,hours=elapsed*len(y)/len(q)/3600,base=a[0,-1],max_error=abs(a.sum(1)-r).max(),bytes_estimate=a.nbytes*len(y)/len(q),peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  print(h,v,flush=True);d[str(h)]['pilot']=v;dump('model_input_audit.json',d)
