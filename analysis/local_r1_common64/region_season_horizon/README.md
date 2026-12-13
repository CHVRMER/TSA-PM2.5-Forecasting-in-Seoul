# 지역 × 계절 × 지평 — 현재 로컬 R1

현재 기준 모델은 [`models/b_wind_k64_common64/`](../../../models/b_wind_k64_common64/README.md)의 로컬 R1입니다. 이전 팀원 모델의 결과는 `analysis/targets64_region_season_h/outputs/`에 별도로 보존되어 있습니다. 이번 게시를 위해 모델 학습·튜닝·s08 변경을 실행하지 않았습니다.

## 주요 결과

| 지평 | 주 기준선 대응 MAE | R1 대응 MAE | MAE 개선율 [점별 95% 구간] |
|---|---:|---:|---:|
| h=0 | 4.027773 | 4.059187 | −0.78% [−1.63, +0.03] |
| h=3 | 4.993210 | 4.671560 | +6.44% [+5.38, +7.39] |
| h=6 | 6.008018 | 5.498035 | +8.49% [+6.82, +10.17] |
| h=12 | 7.264025 | 6.560804 | +9.68% [+7.14, +12.00] |

같은 시각 추정에서 R1의 일관된 우세는 확인되지 않았고, 미래 예측에서는 공간 지속보다 오차가 감소했습니다. 같은 모델의 예측을 계절별로 집계했으며 계절별 전용 모델을 학습하지 않았습니다.

- 평가: 최종 확정 64곳, 2024년 final, seed 11, h=0·3·6·12.
- 계절: 정답 시각 t+h의 KST 월. 추운 11–3월/따뜻한 4–10월 및 봄·여름·가을·겨울 모두 분석.
- 주 기준선: **Local-Full(50km)**, h=0 일반 IDW, h>0 원점 IDW를 유지하는 공간 지속.
- 지점별 지표를 먼저 계산한 뒤 지점을 동일 가중. 개선율은 같은 정답·두 예측이 유효한 대응 사례에서 계산.
- 지점×두/사계절×지평은 **1,536셀**, 전체 달력 키는 **749,120개**.
- 실제 정답 날짜의 7일 공통 블록 1,000회, 고정 지점·모델의 점별 95% 구간. 학습 불확실성·다중비교 보정은 포함하지 않습니다.

**여름 장흥읍·가을 대부동의 정답이 없어 해당 전체 요약은 유효 63곳 평균입니다.** 고정 64곳의 구간은 `missing_target_data`로 비워 둡니다. 기존 분석에서 누락 지점을 제외해 구간을 계산하던 처리를 바로잡았으며, 구간 변경을 모두 모델 차이로 해석하지 않습니다.

## 결과와 검산

- [상세 보고서](results/REVIEW_R1.md), [권역·계절 해석](regional_seasonal_interpretation.md).
- [대화형 표·그림](results/figures_r1/index.html), SVG 5개. GitHub에서는 HTML을 내려받아 브라우저에서 엽니다.
- [연간 대응 지표](results/annual_summary_verified.csv), [전체 계절 요약](results/all64_season_h_scores.csv).
- [지점별 대응 표](results/paired_station_season_h.csv), [권역 표](results/region_season_h_scores.csv), [표본 가용성](results/sample_availability.csv).
- [개선 5·악화 5·차이 작음 3개 사례](results/representative_13_cases.csv), [전체 후보](results/raw_ranked_cases.csv).
- [시점별 정답·R1·기준선 원표](results/canonical_predictions.parquet), [실행 명세](results/analysis_manifest.json).
- [독립 연간 검산](audits/independent_annual_audit.json), [기준선 유지 검산](audits/baseline_preservation_audit.json), [원본 보존 검산](results/historical_preservation_audit.json).

보관된 A 기준선은 [`../shared/`](../shared/)에 동일 바이트로 게시했습니다. 과거 팀원 분석의 1,536셀에서 A의 유효 수·MAE·RMSE·MBE가 모두 일치했습니다(최대 수치 차이 3.55e−15). 원래 팀원의 A 원표 자체는 로컬에 없어, 그 파일과의 바이트·개별 시점 동일성까지 주장하지 않습니다. 과거·현재 정답 749,120개와 결측 위치는 직접 대조해 일치함을 확인했습니다.

원본 결과·학습 모델·체크포인트를 변경하지 않았습니다. 원래 실행한 분석 핵심 코드의 SHA는 결과 manifest와 같으며, 게시용 진입점은 개인 PC 경로를 없애고 새 출력 경로를 기본값으로 설정했습니다. 이 차이는 `publication_manifest.json`에 기록했습니다.

## 재현 — Git Bash

저장소 루트에서 실행합니다. 다음은 학습하지 않습니다. 기존 PM 준비 폴더가 있을 때 전체 재집계를 실행할 수 있습니다.

```bash
PY="/c/path/to/python.exe"
REGION="analysis/local_r1_common64/region_season_horizon"

# 게시된 원표만 이용한 독립 연간 재검산; PM 캐시가 없어도 가능
"$PY" -B -X utf8 "$REGION/audit_independent_annual.py"

# 기존 PM 준비 자료를 이용해 계절·지역별 전체 재집계
"$PY" -B -u -X utf8 "$REGION/run_r1_analysis.py" \
  --work "C:/path/to/existing/prepared_work"

# 게시 CSV를 새 그림 폴더로 렌더링
"$PY" -B -X utf8 "$REGION/plot_r1_analysis.py" \
  --results "$REGION/results" --out "work/local_r1_region_figures"

# 작은 무결성 회귀 검사
"$PY" -B -X utf8 "$REGION/analysis_code/test_reanalysis_integrity.py"
```

기본 재집계 출력은 `work/local_r1_region_recomputed/`, 독립 검산 출력은 `work/local_r1_region_independent_audit/`입니다. 게시 결과와 과거 팀원 분석 폴더에 쓰는 것을 막습니다. 동일 입력·핵심 코드의 완료 집계는 출력 해시를 확인한 뒤 재사용합니다. 중간에 끊긴 집계는 같은 명령으로 다시 계산하며 새로운 모델 학습은 하지 않습니다.
