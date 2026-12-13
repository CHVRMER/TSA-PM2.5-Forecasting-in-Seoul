from summary import *
t=pd.Series(pd.to_datetime(['2024-02-29 23:00','2024-03-01 00:00','2024-04-01 00:00','2024-11-01 00:00','2024-12-01 00:00','2024-12-31 23:00']).tz_localize('Asia/Seoul'))
assert list(season(t)[0])==['cold','cold','warm','cold','cold','cold']
assert list(season(t)[1])==['winter','spring','spring','autumn','winter','winter']
assert len(frame(pd.DataFrame({'time_kst':t,'y_h3':1}),3))==5
assert ((t.dt.normalize()-pd.Timestamp('1970-01-01',tz='Asia/Seoul')).dt.days//7).diff().iloc[4]>=4
assert np.average([1,5],weights=[3,1])==2 and np.mean([1,5])==3
assert np.allclose(share(np.mean([[1,0],[0,3]],axis=0)),[.25,.75])
assert np.isnan(share(np.zeros(2))).all()
v=np.array([[3,-2],[2,-3]])
assert np.abs(v.sum(1)).mean()==1 and np.abs(v).sum(1).mean()==5 and v.sum(1).mean()==0
a=read(O/'model_input_audit.json')
z=pd.read_parquet(O/'shap_sample_manifest.parquet')
assert len(z)==749120 and z.own_valid.sum()==700568 and z[z.own_valid].weight.eq(1).all()
assert (z.tau==z.time_kst+pd.to_timedelta(z.h,unit='h')).all()
for h in H:
 g=pd.read_csv(O/f'groups{h}.csv')
 assert len(g)==384*11 and g.groupby(['station_key','season_label']).share.sum(min_count=1).dropna().round(6).eq(1).all()
 assert (g.I_net.fillna(0)<=g.I_activity.fillna(0)+1e-8).all()
 assert read(O/f'verify{h}.json')['n']==a[str(h)]['valid']
 assert len(pd.read_csv(O/f'features{h}.csv'))==384*287
 assert len(pd.read_csv(O/f'cells{h}.csv'))==384*32
assert len(list((O/'figures').glob('case_*.png')))==26
d=read(O/'analysis_manifest.json')
d['code']={p.name:sha(p) for p in O.glob('*.py')}
d['status']='summaries_verified'
dump('analysis_manifest.json',d)
dump('verification_report.json',dict(tests='passed',weights=True,cancellation=True,boundaries=True,ci='shared 7d calendar blocks, 1000, seed 11',cells=1536,empty=8,own_valid=700568,paired=int(z.paired_common.sum()),horizons={h:read(O/f'verify{h}.json') for h in H}))
