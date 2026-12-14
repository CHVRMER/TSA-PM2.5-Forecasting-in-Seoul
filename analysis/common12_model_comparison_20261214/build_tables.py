"""Assemble completed Common12 results only; no fitting or source mutation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
HS=(0,3,6,12)
SETTINGS=['full','nearest_k64','nearest_k32','wind_k64','wind_k32','optimized_k64','optimized_k32']
DISPLAY={'full':'Local-Full(50km)','nearest_k64':'Nearest-K64','nearest_k32':'Nearest-K32',
         'wind_k64':'Wind-K64','wind_k32':'Wind-K32','optimized_k64':'Optimized-K64','optimized_k32':'Optimized-K32',
         'target_current_observed':'목표 현재 실측 유지†'}

def fmt(x):return '—' if pd.isna(x) else f'{x:.3f}'
def markdown(frame):
    def clean(x):return str(x).replace('|',' / ')
    return '| '+' | '.join(map(clean,frame.columns))+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+\
           '\n'.join('| '+' | '.join(clean(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))

def main():
    base=pd.read_csv(OUT/'raw_recomputed_long.csv').rename(columns={'n_valid':'n'})
    base['source_family']='original_ABCD_raw_predictions'
    mod=pd.read_csv(OUT/'modified_idw_recomputed_scores.csv')
    mod=mod[mod.model.eq('A_modified_idw')].copy()
    mod['source_family']='additional_paper_formula_baseline'
    mod['source_file']='../Modified_IDW_Comparison_20261211/41a0ca086c381e51d824/predictions.parquet'
    temporal=pd.read_csv(OUT/'temporal_persistence_own_scores.csv')
    temporal['source_family']='observed_target_diagnostic'
    temporal['source_file']='temporal_persistence_own_predictions.parquet'
    long=pd.concat([base,mod,temporal],ignore_index=True)
    assert len(long)==268 and not long.duplicated(['model','setting','phase','h']).any()
    long['sensorless_valid']=~long.model.eq('Temporal_persistence')
    long['calendar_expected']=[(2920 if p=='val' else 2928)*12-int(h//3)*12 for p,h in zip(long.phase,long.h)]
    long['calendar_coverage']=long.n/long.calendar_expected
    long['n_stations']=long.n_stations.astype(int)
    long.to_csv(OUT/'all_horizons_metrics.csv',index=False,encoding='utf-8-sig')
    indexed=long.set_index(['model','setting','phase','h'])
    def value(model,setting,phase,h,col='mae_station_equal'):
        key=(model,setting,phase,h)
        return indexed.loc[key,col] if key in indexed.index else np.nan
    def row(label,setting,pieces):
        d={'모델':label,'입력 설정':DISPLAY[setting]}
        for phase in ('val','final'):
            vals=[value(model,setting,phase,h) for h,model in pieces]
            for (h,model),v in zip(pieces,vals):d[f'{phase}_h{h}']=v
            d[f'{phase}_mean4']=float(np.mean(vals)) if len(vals)==4 and np.isfinite(vals).all() else np.nan
        return d
    compact=[row('시간 지속†','target_current_observed',[(h,'Temporal_persistence') for h in HS[1:]])]
    for s in SETTINGS:
        compact.append(row('A 일반 IDW / 공간 지속',s,[(h,'A_idw' if h==0 else 'A_persist') for h in HS]))
    for s in ('full','nearest_k64','wind_k64'):
        compact.append(row('Modified IDW (Choi·Chong)',s,[(0,'A_modified_idw')]))
    for s in SETTINGS[1:5]:
        compact.append(row('A 크리깅 / SARIMA+IDW',s,[(h,'A_kriging' if h==0 else 'A_sarima_idw') for h in HS]))
    for label,model in [('B LightGBM','B_lgbm'),('C GCN-GRU','C_gcngru'),('D DCRNN','D_dcrnn')]:
        for s in SETTINGS:compact.append(row(label,s,[(h,model) for h in HS]))
    compact=pd.DataFrame(compact)
    for phase in ('val','final'):
        for h in HS:
            if f'{phase}_h{h}' not in compact:compact[f'{phase}_h{h}']=np.nan
    cols=['모델','입력 설정','val_mean4',*[f'final_h{h}' for h in HS],'final_mean4']
    compact=compact[cols+ [f'val_h{h}' for h in HS]]
    assert len(compact)==36
    compact.to_csv(OUT/'comparison_compact36.csv',index=False,encoding='utf-8-sig')
    labels={'A_idw':'일반 IDW','A_persist':'공간 지속','A_kriging':'보통 크리깅',
            'A_sarima_idw':'SARIMA+IDW','A_modified_idw':'Modified IDW',
            'Temporal_persistence':'목표 실측 시간 지속†','B_lgbm':'LightGBM','C_gcngru':'GCN-GRU','D_dcrnn':'DCRNN'}
    detail=[]
    for (model,setting),part in long.groupby(['model','setting'],sort=False):
        d={'model':model,'모델':labels[model],'setting':setting,'입력 설정':DISPLAY[setting],
           'sensorless_valid':model!='Temporal_persistence'}
        for phase in ('val','final'):
            ph=part[part.phase.eq(phase)]
            d[f'{phase}_supported_horizons']=','.join(map(str,sorted(ph.h.unique())))
            for h in HS:d[f'{phase}_h{h}']=value(model,setting,phase,h)
            vals=[d[f'{phase}_h{h}'] for h in HS]
            d[f'{phase}_mean4']=float(np.mean(vals)) if np.isfinite(vals).all() else np.nan
            future=[d[f'{phase}_h{h}'] for h in HS[1:]]
            d[f'{phase}_future_mean3']=float(np.mean(future)) if np.isfinite(future).all() else np.nan
        detail.append(d)
    detail=pd.DataFrame(detail);assert len(detail)==47
    detail.to_csv(OUT/'comparison_detail47.csv',index=False,encoding='utf-8-sig')
    chosen=[]
    for model in ('B_lgbm','C_gcngru','D_dcrnn'):
        options=detail[detail.model.eq(model)&detail.val_mean4.notna()].sort_values(['val_mean4','setting'])
        chosen.append(options.iloc[0].to_dict())
    pd.DataFrame(chosen).to_csv(OUT/'validation_selected_representatives.csv',index=False,encoding='utf-8-sig')
    for h in HS:
        options=long[long.phase.eq('final')&long.h.eq(h)&long.sensorless_valid]
        best=options.loc[options.mae_station_equal.idxmin()]
        print('best_final',h,best.model,best.setting,best.mae_station_equal)
    headers={'val_mean4':'2023 4지평 평균','final_h0':'2024 h=0','final_h3':'h=3','final_h6':'h=6','final_h12':'h=12','final_mean4':'2024 4지평 평균'}
    show=compact[cols].copy()
    for c in cols[2:]:show[c]=show[c].map(fmt)
    show=show.rename(columns=headers)
    (OUT/'TABLE_36.md').write_text(markdown(show)+'\n',encoding='utf-8')
    detail_show=detail[['모델','입력 설정','val_mean4',*[f'final_h{h}' for h in HS],'final_mean4']].copy()
    for col in detail_show.columns[2:]:detail_show[col]=detail_show[col].map(fmt)
    (OUT/'TABLE_47.md').write_text(markdown(detail_show.rename(columns=headers))+'\n',encoding='utf-8')
    print('rows',len(long),'compact',len(compact),'detail',len(detail))
    print('representatives',[(r['model'],r['setting'],r['val_mean4'],r['final_mean4']) for r in chosen])

if __name__=='__main__':main()
