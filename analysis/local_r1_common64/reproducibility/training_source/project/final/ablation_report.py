"""Dependency-free HTML and standalone SVG heatmaps for paired results."""
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd

from final.runtime import atomic_bytes


def render(tables, output, status):
    output=Path(output)
    paired=tables['paired_scores']
    sections=['<!doctype html><html lang="ko"><meta charset="utf-8"><title>Wind-K64 피처 제거</title>',
        '<style>body{font-family:system-ui;max-width:1200px;margin:32px auto;padding:0 20px} '
        'table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}svg{max-width:100%;height:auto}</style>',
        '<h1>64곳 Wind-K64 피처 그룹 제거</h1>',
        '<p>ΔMAE = 제거 모델 − 모든 피처 기준 모델. 양수는 제거 후 악화입니다.</p>',
        f'<p>비교 상태: {escape(status["status"])}. 완료 제거 예측 단위: '
        f'{status["prediction_units"]}/{status["expected_ablation_prediction_units"]}.</p>',
        '<p>날짜 블록 CI는 고정 모델·지점의 날짜 변동에 조건부입니다. 다중비교·학습 변동을 포함하지 않습니다.</p>']
    if paired.empty:
        sections.append('<p>기준 시점별 예측을 기다리고 있습니다. 자체 성능은 own_scores.csv에 있습니다.</p>')
    else:
        annual=paired.loc[paired.aggregation_level.eq('all_targets') & paired.season_scheme.eq('annual')]
        for phase,part in annual.groupby('phase',sort=True):
            matrix=part.pivot(index='group',columns='h',values='delta_mae').reindex(columns=[0,3,6,12])
            cells=matrix.to_numpy(float)
            finite=np.abs(cells[np.isfinite(cells)])
            bound=float(finite.max()) if len(finite) and finite.max()>0 else 1.
            width,height=640,110+len(matrix)*46
            svg=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
                 '<rect width="100%" height="100%" fill="white"/>',
                 f'<text x="16" y="25" font-family="sans-serif" font-size="17">{escape(phase)} ΔMAE (µg/m³): positive = worse</text>']
            for j,h in enumerate(matrix.columns):
                svg.append(f'<text x="{155+j*115}" y="60" font-family="sans-serif">h={h}</text>')
            for i,(group,row) in enumerate(matrix.iterrows()):
                y=76+i*46
                svg.append(f'<text x="24" y="{y+25}" font-family="sans-serif">{escape(str(group))}</text>')
                for j,value in enumerate(row):
                    ratio=min(1.,abs(value)/bound) if np.isfinite(value) else 0.
                    light=int(250-120*ratio)
                    color=f'rgb(250,{light},{light})' if value>=0 else f'rgb({light},{light},250)'
                    label=f'{value:+.3f}' if np.isfinite(value) else 'NA'
                    if not np.isfinite(value):color='#eeeeee'
                    x=125+j*115
                    svg.append(f'<rect x="{x}" y="{y}" width="110" height="42" fill="{color}"/>')
                    svg.append(f'<text x="{x+22}" y="{y+26}" font-family="sans-serif" font-size="16">{label}</text>')
            svg.append('</svg>')
            name=f'annual_delta_mae_{phase}.svg'
            atomic_bytes(output/name,'\n'.join(svg).encode('utf-8'))
            sections.append(f'<h2>{escape(phase)} 연간 지점 동일 가중</h2><img src="{name}" alt="ΔMAE heatmap">')
            cols=[c for c in ['group','h','mae_reference','mae_minus','delta_mae',
                'delta_mae_ci_lo','delta_mae_ci_hi','n_stations_valid','coverage','ci_status'] if c in part]
            sections.append(part[cols].to_html(index=False,escape=True,float_format=lambda x:f'{x:.4f}'))
    sections.append('<p>지역·시도·두 계절·사계절·지점별 전체 결과는 CSV를 확인해주세요. '
                    'SHAP은 예측값 기여이며 이 표는 재학습 후 오차 변화입니다.</p></html>')
    atomic_bytes(output/'index.html','\n'.join(sections).encode('utf-8'))
