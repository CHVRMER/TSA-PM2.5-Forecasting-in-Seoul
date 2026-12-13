from compute import *
from collections import defaultdict
from itertools import combinations
ro=pd.read_csv(E/'selected_targets64.csv').set_index('station_key').sort_index()
sites=ro.index.tolist()
G=list(dict.fromkeys(groups))
A=np.array([[float(g==k) for k in G] for g in groups])
assert len(cols)==len(set(cols))==287 and (A.sum(1)==1).all()
directions='N NE E SE S SW W NW'.split()
rings=['[0,5)','[5,15)','[15,30)','[30,50]']
cell=lambda j:f'cell{j:02}'
pm=[[cols.index(cell(j)+'_l'+str(l)) for j in range(32)] for l in (0,1,3,6)]
cnt=[cols.index(cell(j)+'_n') for j in range(32)]
def csv(n,t):save(O/(n+'.csv'),t.to_csv(index=False,float_format='%.10g').encode('utf-8-sig'))
def dictionary():
 ab=read(E/'ablation_group_manifest.json')['groups']
 rows=[]
 for c,g in zip(cols,groups):
  j=int(c[4:6]) if c.startswith('cell') else None
  s=c.split('_')[-1];lag=int(s[1:]) if re.fullmatch('l[0-9]+',s) else None
  unit='µg/m³' if lag!=None else 'count' if s=='n' or 'count' in c else 'km' if s=='km' else 'm' if s in ['barrier','dz'] or c.startswith(('elev','relief')) else '°' if s in ['bearing','wd','deg'] else 'm/s' if c in ['u10','v10','ws','westerly'] else 'mm' if c.startswith('prcp') else '°C' if s=='t2m' else '%' if s=='rh2m' else 'hPa' if g=='Pressure' else 'code/indicator or scaled value'
  rows.append(dict(feature=c,group=g,cell=j,direction=directions[j//4] if j!=None else '',km=rings[j%4] if j!=None else '',lag_hours=lag,unit=unit,ablation='|'.join(k for k,v in ab.items() if c in v['removed']),categories=str(M['horizons']['0']['categories'].get(c,''))))
 csv('feature_group_dictionary',pd.DataFrame(rows))
def strata():
 for a in ['region_ko','sido','roster_group','density_ko','coastal_label']:
  for k,w in ro.groupby(a):yield a,k,w.index.tolist()
 yield 'all64','all64',sites
def rank(z):
 return pd.Series(-z).rank(method='min').to_numpy()
def share(z):
 return z/z.sum() if z.sum()>0 else np.full_like(z,np.nan)
def mean(z):
 return z.mean(0) if len(z) else np.full(z.shape[1:],np.nan)
def boot(store,label,rng):
 blocks=sorted(set().union(*(set(x) for x in store.values())))
 num=np.zeros((64,len(blocks),len(G)*2));den=np.zeros((64,len(blocks)))
 for j,s in enumerate(sites):
  for b,(n,x) in store[s].items():
   k=blocks.index(b);num[j,k]=x;den[j,k]=n
 w=rng.multinomial(len(blocks),np.ones(len(blocks))/len(blocks),size=1000)
 counts=den@w.T
 with np.errstate(invalid='ignore',divide='ignore'):
  vals=(w@num)/counts[:,:,None]
 return vals,den
labels=['cold','warm','spring','summer','autumn','winter']
def summary(h):
 m=read(O/'analysis_manifest.json');folder=O/'shap_parts'/m['id']
 x=pd.read_parquet(F/'inputs.parquet').set_index(['station_key','time_kst'])
 perf=pd.read_csv(O/'performance.csv');perf=perf[perf.h==h]
 cases=pd.read_csv(O/'representative_13_conditions.csv')
 sample=pd.read_parquet(O/'shap_sample_manifest.parquet');sample=sample[(sample.h==h)&sample.own_valid].set_index(['station_key','time_kst'])
 store={l:{} for l in labels};features=[];cells=[];gr=[];examples=[];scatter=[];total=0;errors=[];bases=[]
 for site in sites:
  f=folder/f'{h}_{site[3:]}.parquet';a=read(f.with_suffix('.json'));assert a['sha256']==sha(f)
  w=pd.read_parquet(f).set_index(['station_key','time_kst']);assert w.index.is_unique
  assert set(w.index)==set(sample.loc[[site]].index)
  total+=len(w);v=x.loc[w.index,cols].to_numpy(float);p=w[cols].to_numpy(float)
  np.testing.assert_allclose(w.base+p.sum(1),w.raw,atol=1e-6,rtol=1e-8)
  errors.append(a['error']);bases.append(a['base'])
  net=p@A;activity=abs(p)@A
  np.testing.assert_allclose(net.sum(1),p.sum(1),atol=1e-9)
  days=(w.tau.dt.normalize()-pd.Timestamp('1970-01-01',tz='Asia/Seoul')).dt.days.to_numpy()//7
  cp=p[:,pm];cv=np.isfinite(v[:,pm]);sel=v[:,cnt]
  for scheme,ls in [('two',labels[:2]),('four',labels[2:])]:
   tsum=np.zeros((2,len(cols)));ns=0
   for l in ls:
    mask=w[scheme].to_numpy()==l;n=int(mask.sum());ns+=n
    arg=dict(h=h,station_key=site,season_scheme=scheme,season_label=l,n_valid=n)
    def table(**kwargs):return pd.DataFrame({**arg,**kwargs})
    f1=mean(abs(p[mask]));f2=mean(p[mask])
    if n:tsum+=np.stack([f1,f2])*n
    features.append(table(feature=cols,mean_abs=f1,signed=f2,rank=rank(f1)))
    z=net[mask];u=mean(abs(z));q=w[mask]
    gr.append(table(group=G,I_net=u,signed=mean(z),I_activity=mean(activity[mask]),share=share(u),rank=rank(u),clip_rate=(q.raw<0).mean(),clip_mean=q.clip_adjustment.mean(),status='empty' if not n else 'ok' if u.sum()>0 else 'zero'))
    vals=np.column_stack([abs(z),z]);blocks=days[mask]
    store[l][site]={b:((blocks==b).sum(),vals[blocks==b].sum(0)) for b in np.unique(blocks)}
    c=cp[mask];ok=cv[mask];valid=ok.any(1);cn=c.sum(1)
    with np.errstate(invalid='ignore',divide='ignore'):conditional=(abs(cn)*valid).sum(0)/valid.sum(0)
    cells.append(table(cell=np.arange(32),direction=np.repeat(directions,4),distance_km=rings*8,I_net=mean(abs(cn)),signed=mean(cn),current=mean(abs(c[:,0])),history=mean(abs(c[:,1:].sum(1))),selection_rate=mean(sel[mask]>0),neighbors=mean(sel[mask]),current_rate=mean(ok[:,0]),history_rate=mean(ok[:,1:].any(1)),all_history_rate=mean(ok[:,1:].all(1)),conditional=conditional))
    match=cases[(cases.h==h)&(cases.station_key==site)&(cases.season_label==l)]
    if len(match):
     r=sample.loc[q.index];r=r[r.paired_common].sort_values('tau')
     used=set()
     for tag,quant in [('typical',.5),('hard',.9)]:
      k=(r.abs_B-r.abs_B.quantile(quant)).abs().idxmin()
      if k in used:continue
      used.add(k);j=w.index.get_loc(k)
      examples.append(pd.DataFrame(dict(**arg,category=match.iloc[0].category,kind=tag,origin=k[1],tau=w.tau.iloc[j],feature=cols,value=v[j],phi=p[j],base=w.base.iloc[j],raw=w.raw.iloc[j],clip=w.clip_adjustment.iloc[j],final=w.y_hat.iloc[j],truth=w.y.iloc[j],reference=r.loc[k,'ref'],abs_B=r.loc[k,'abs_B'],abs_A=r.loc[k,'abs_A'])))
   assert ns==len(p);np.testing.assert_allclose(tsum/ns,[abs(p).mean(0),p.mean(0)],atol=1e-9)
  idx=np.random.default_rng(11+sites.index(site)).choice(len(w),min(80,len(w)),replace=False)
  scatter.append(np.stack([v[idx],p[idx]],axis=1))
 assert total==len(sample) and np.ptp(bases)<1e-9
 np.save(O/f'scatter{h}.npy',np.concatenate(scatter))
 if examples:csv(f'cases{h}',pd.concat(examples))
 g=pd.concat(gr);c=pd.concat(cells);f=pd.concat(features)
 keep=['station_key','season_scheme','season_label','h','n_valid']
 g=g.merge(perf,on=keep,validate='m:1').join(ro[['station_name','region_ko','sido','density_ko','coastal_label','roster_group']],on='station_key')
 csv(f'groups{h}',g)
 for name,tab in [('features',f),('cells',c)]:
  csv(name+str(h),tab.assign(model_run_id='local_R1',year=2024,phase='final',setting='wind_k64',seed=11,sample_scope='own_valid',aggregation_level='site'))
 rng=np.random.default_rng(11);bt={l:boot(store[l],l,rng) for l in labels}
 ci=[];diff=[];macro=[];mc=[];mf=[]
 for level,key,members in [('site',s,[s]) for s in sites]+list(strata()):
  estimates={};sim={}
  for l in labels:
   args=dict(h=h,aggregation_level=level,area=key,season_scheme='two' if l in labels[:2] else 'four',season_label=l,n_expected_sites=len(members))
   b,den=bt[l];ids=[sites.index(s) for s in members if den[sites.index(s)].sum()]
   args.update(n_sites=len(ids),missing='|'.join(s for s in members if sites.index(s) not in ids))
   ww=g[(g.season_label==l)&g.station_key.isin(members)]
   avg=ww.groupby('group')[['I_net','signed','I_activity','mae','rmse','mbe','mae_B_paired','mae_ref_paired','availability','mean_y','clip_rate','clip_mean']].mean().reindex(G)
   estimates[l]=avg.I_net.to_numpy()
   sim[l]=b[ids].mean(0) if ids and (den[ids]>0).sum(1).min()>=5 else np.full((1000,len(G)*2),np.nan)
   good=np.isfinite(sim[l]).all(1);n=good.sum()
   lo,hi=np.quantile(sim[l][good],[.025,.975],axis=0) if n>=900 else np.full((2,2*len(G)),np.nan)
   ci.append(pd.DataFrame(dict(**args,group=G,valid_reps=n,net_lo=lo[:len(G)],net_hi=hi[:len(G)],signed_lo=lo[len(G):],signed_hi=hi[len(G):],I_net=estimates[l],signed=avg.signed.to_numpy(),status='ok' if n>=900 else 'insufficient')))
   if level=='site':continue
   avg=avg.reset_index();avg['share']=share(estimates[l]);avg['rank']=rank(estimates[l])
   avg['skill_pct']=100*(1-avg.mae_B_paired/avg.mae_ref_paired)
   macro.append(avg.assign(**args))
   for tab,k,columns,dest in [(c,'cell',['I_net','signed','current','history','selection_rate','neighbors','current_rate','history_rate','conditional'],mc),(f,'feature',['mean_abs','signed'],mf)]:
    dest.append(tab[(tab.season_label==l)&tab.station_key.isin(members)].groupby(k)[columns].mean().reset_index().assign(**args))
  for l,r in [('cold','warm')]+list(combinations(labels[2:],2)):
   delta=(sim[l]-sim[r])[:,:len(G)];good=np.isfinite(delta).all(1)
   lo,hi=np.quantile(delta[good],[.025,.975],axis=0) if good.sum()>=900 else np.full((2,len(G)),np.nan)
   diff.append(pd.DataFrame(dict(h=h,aggregation_level=level,area=key,contrast=l+'-'+r,group=G,delta=estimates[l]-estimates[r],lo=lo,hi=hi,valid_reps=good.sum())))
 for name,t in [('ci',ci),('contrast',diff),('macro',macro),('macro_cells',mc),('macro_features',mf)]:
  csv(name+str(h),pd.concat(t).assign(model_run_id='local_R1',year=2024,phase='final',setting='wind_k64',seed=11,sample_scope='own_valid'))
 dump(f'verify{h}.json',dict(n=total,base=bases[0],max_error=max(errors),keys=True,hashes=True,seasonal_recombination=True,empty=int((perf.n_valid==0).sum())))
if __name__=='__main__':
 dictionary()
 for h in map(int,sys.argv[1:]):summary(h)
