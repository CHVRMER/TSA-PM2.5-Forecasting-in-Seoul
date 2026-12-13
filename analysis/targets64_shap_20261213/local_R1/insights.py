from summary import *
def combine(name):
 return pd.concat([pd.read_csv(O/f'{name}{h}.csv') for h in H if (O/f'{name}{h}.csv').exists()],ignore_index=True)
g=combine('groups');c=combine('cells');m=combine('macro');mc=combine('macro_cells');mf=combine('macro_features');ci=combine('ci')
if __name__=='__main__':
 print(m[m.aggregation_level.eq('all64')&m.season_label.isin(labels[:2])].pivot(index=['h','season_label'],columns='group',values='I_net').round(3).to_string())
 if len(m.h.unique())<4:sys.exit()
 table=pd.read_csv(O/'representative_13_conditions.csv')
 cases=combine('cases');csv('representative_timestamps',cases)
 key=['station_key','season_label','h']
 rep=table.merge(g[g['rank']==1][key+['group','I_net','station_name','region_ko']],on=key,validate='1:1')
 avail=c.groupby(key).agg(active_cells=('selection_rate','sum'),neighbors=('neighbors','sum'),history_cells=('history_rate','sum')).reset_index()
 best=c[c.I_net.notna()].sort_values(['I_net','cell'],ascending=[False,True]).drop_duplicates(key)
 rep=rep.merge(best[key+['direction','distance_km','current_rate','history_rate','conditional','I_net']].rename(columns={'I_net':'cell_I_net'}),on=key).merge(avail,on=key)
 csv('representative_profiles',rep)
 print(rep[['category','station_name','season_label','h','skill_pct','group','direction','distance_km','current_rate','neighbors']].round(2).to_string(index=False))
 a=m[m.aggregation_level.eq('region_ko')&m['rank'].eq(1)]
 print(a.groupby(['h','group']).size())
 print(a[a.group.ne('Current')][['h','area','season_label','group','I_net']].head(15))
 print(m[(m.aggregation_level=='roster_group')&m.group.eq('China')&m.season_label.isin(labels[:2])].pivot(index=['h','season_label'],columns='area',values='I_net'))
 z=g.merge(avail,on=key)
 z['condition']=np.select([z.skill_pct>1,z.skill_pct< -1,z.skill_pct.abs()<=1],['gain','loss','near'],'na')
 z=z[(z.n_common>=200)&(z.n_dates>=30)&(z.common_rate>=.8)]
 profiles=z.groupby(['h','season_scheme','condition','group']).agg(n=('station_key','size'),I_net=('I_net','mean'),neighbors=('neighbors','mean'),history_cells=('history_cells','mean'),availability=('availability','mean'),mean_y=('mean_y','mean')).reset_index()
 csv('performance_profiles',profiles)
 print(profiles[(profiles.group=='Current')&(profiles.season_scheme=='four')].round(2).to_string(index=False))
 for name,tab in [('regional_sido_all64_importance',m),('existing12_vs_additional52',m[m.aggregation_level=='roster_group']),('shap_vs_performance',g),('cell_pm_importance_and_availability',c),('group_importance_ci',ci),('group_season_contrasts',combine('contrast'))]:csv(name,tab)
 kk=['aggregation_level','area','h','season_label']
 leader=mc.sort_values('I_net',ascending=False).drop_duplicates(kk).merge(mf.sort_values('mean_abs',ascending=False).drop_duplicates(kk)[kk+['feature','mean_abs']],on=kk)
 leader=leader.merge(m[m['rank']==1][kk+['group','I_net','skill_pct']].rename(columns={'I_net':'group_net'}),on=kk)
 leader['direction']=leader.cell.map(lambda j:directions[j//4]);leader['km']=leader.cell.map(lambda j:rings[j%4])
 csv('regional_leaders',leader)
 print(leader[(leader.aggregation_level=='region_ko')&leader.h.eq(12)&leader.season_label.isin(['summer','winter'])][['area','season_label','direction','km','feature','group','skill_pct']].to_string(index=False))
 print(g.groupby('h').clip_rate.max())
 print(combine('contrast').query("aggregation_level=='all64' and group=='China' and contrast=='cold-warm'")[['h','delta','lo','hi']])
