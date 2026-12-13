from summary import *
d=pd.read_csv(O/'feature_group_dictionary.csv')
d['source']=d.group.map(dict(Current='KR PM',History='KR PM',China='CN regional',Weather='ASOS',Wind='ASOS',Pressure='ASOS',Quality='ASOS',Network='KR network',Calendar='origin KST',Terrain='static',Context='station'))
d['derived']=d.feature.str.startswith(('CN_','cell','d3_','rain3h','doy','hour'))|d.group.isin(['Calendar','Wind','Weather','Quality','Pressure'])
def desc(r):
 c=r.feature
 if c.startswith('cell'):
  return f'{r.direction} {r.km} km '+dict(n='선택된 현재 유효 관측소 수',dz='평균 표고차',barrier='최대 지형 장벽').get(c.split('_')[-1],'국내 PM 시차별 IDW')
 if c.startswith('CN_'):return c.split('_')[1]+' '+dict(n='유효 수',km='거리',bearing='방위각').get(c.split('_')[-1],'권역 PM')
 return dict(doy_sin='연중 주기 사인',doy_cos='연중 주기 코사인',doy2_sin='연중 2차 사인',doy2_cos='연중 2차 코사인',hour_sin='시각 사인',hour_cos='시각 코사인',month='월',weekend='주말',season='원점 계절',density_tier='밀도',region_group='권역',coastal='해안',u10='동향 성분',v10='북향 성분',t2m='기온',rh2m='상대습도',psfc='지면기압',prcp='3시간 강수',ws='풍속',wd='풍향',westerly='서풍 성분',mslp='해면기압',prcp6h='6시간 강수',prcp_strict='엄격한 3시간 강수',rain3h_complete='강수 완전성',rain3h_assumedzero_count='무강수 간주 수',rain3h_coverage_hours='강수 가용 시간',weather_donor_count='기상 제공 수',d3_t2m='3시간 기온 변화',d3_psfc='3시간 지면기압 변화',d3_mslp='3시간 해면기압 변화',calm='약풍',wind_sector='풍향 구간',elev='표고',relief_1km='1km 기복',relief_5km='5km 기복',slope_deg='경사',urban_1km='1km 도시 비율',urban_3km='3km 도시 비율',green_1km='1km 녹지 비율',green_3km='3km 녹지 비율',coast_km='해안 거리')[c]
d['description']=d.apply(desc,axis=1);d.loc[d.feature.eq('rain3h_coverage_hours'),'unit']='h'
csv('feature_group_dictionary',d)
m=read(O/'analysis_manifest.json');folder=O/'shap_parts'/m['id']
x=pd.read_parquet(O/'shap_sample_manifest.parquet');x=x[x.own_valid]
annual=[];paired=[]
for h in H:
 r=pd.read_parquet(E/f'predictions/R1__final__h{h}.parquet')
 k=['station_key','time_kst'];r=r[r.y.notna()].set_index(k)
 u=x[x.h==h].set_index(k)
 assert u.index.is_unique and r.index.is_unique and len(r)==len(u)
 for s in sites:
  a=pd.read_parquet(folder/f'{h}_{s[3:]}.parquet').set_index(k)
  np.testing.assert_allclose(a.raw,r.loc[a.index,'raw_prediction'],atol=1e-6,rtol=0)
  np.testing.assert_allclose(a.y,r.loc[a.index,'y'],atol=1e-6,rtol=0)
  b=u.loc[a.index];net=a[cols].to_numpy()@A
  for scheme,ls in [('annual',['year']),('two',labels[:2]),('four',labels[2:])]:
   for l in ls:
    mask=a[scheme].eq(l).to_numpy() if scheme!='annual' else np.ones(len(a),bool)
    if scheme!='annual':mask=mask&b.paired_common.to_numpy()
    w=mean(abs(net[mask]));target=annual if scheme=='annual' else paired
    target.append(pd.DataFrame(dict(h=h,station_key=s,season_scheme=scheme,season_label=l,group=G,I_net=w,share=share(w),signed=mean(net[mask]),n=mask.sum(),model_run_id='local_R1',year=2024,phase='final',setting='wind_k64',seed=11,aggregation_level='site',sample_scope='own_valid' if scheme=='annual' else 'paired_common')))
csv('annual_groups',pd.concat(annual));csv('paired_groups',pd.concat(paired))
v=read(O/'verification_report.json');v['original_raw_and_y_checked']=len(x);dump('verification_report.json',v)
print('OK',len(x))
