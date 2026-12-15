# Common64 R1: 풍향 상대 방향·거리·계절·지평별 SHAP

최종 발표 준비 중 추가한 **국내 PM 셀의 모델 의존도 분석**입니다. 기존 공식 로컬 R1의 2024년 SHAP을 재집계했으며, 새 모델 학습·예측·SHAP 재계산은 수행하지 않았습니다. 지도 서비스 코드는 이 묶음에 포함하지 않습니다.

[최종 발표 자료 안내](../../docs/presentation/final_20261215/README.md) · [공식 R1 실험 통제 조건](../../docs/EXPERIMENT_CONTROLS_COMMON64_R1_20261213.md) · [기존 SHAP 공통 지점 보정](../targets64_shap_20261213/local_R1/common_sites/README.md)

## 완료 범위와 보관 구조

- 공식 로컬 R1, seed 11, 최종 64개 평가 지점, h=0·3·6·12, 2024 test.
- 총 **700,568행**, 지점×지평 **256개 청크**, 부트스트랩 **1,000회**의 전체 분석이 완료됐습니다.
- 원래 전체 실행 시간은 약 56.9초이며, 해당 환경의 과거 실행 기록입니다.
- [완료 기록](results/COMPLETE.json)의 11개 결과 파일 SHA-256, [실행 계약](results/contract.json)의 실행 코드 SHA-256 및 원본 자료 식별자를 보존합니다.
- `source/`는 실행 당시 원본 코드·설명·검증 기록입니다. `source/VALIDATION.json`은 **4개 지점 파일럿과 재개 검증 기록**이며, 그 안의 `full_analysis_executed: false`를 전체 분석 미완료로 읽으면 안 됩니다. 전체 완료 근거는 `results/COMPLETE.json`입니다.
- `results/`는 전체 실행의 최상위 결과 13개를 보존합니다. `site_profiles.parquet`는 지점별 집계 진단표이며 원본 행별 SHAP의 복제본이 아닙니다.
- `figures/annual`, `figures/cold_warm`, `figures/distance_cold_warm`은 발표용 그림과 원수치·검산 기록·원래 생성 코드를 보존합니다.
- 실행 잠금, `parts/` 재개 캐시, 파일럿·재개 시험 디렉터리, 글꼴 캐시와 중복 ZIP은 게시하지 않습니다. 기존 모델·예측·원본 SHAP은 이 폴더에 재복제하지 않습니다.

## 분석 조건

- 국내 현재 PM(lag 0), 국내 PM 이력(lag 1·3·6), 현재와 이력을 합한 전체 PM을 **서로 다른 설명 뷰**로 제공합니다. 전체 PM을 현재·이력에 다시 더하지 않습니다.
- 본문용 풍상·풍하 비교는 현재·이력을 합한 `all_pm`의 `I_net`입니다. 한 사례의 해당 그룹 SHAP을 먼저 합하고 절댓값을 취한 뒤 평균합니다. `signed`는 부호 있는 합의 평균, `I_activity`는 합치기 전 절댓값의 합이므로 서로 구분합니다.
- 전체 요약은 지점별 평균을 먼저 계산한 **지점 동일 가중 평균**입니다. 단위는 µg/m³이며 MAE 감소량이 아닙니다.
- 거리대는 [0,5), [5,15), [15,30), [30,50] km입니다. 원래 N·NE·E·SE·S·SW·W·NW의 45도 셀을 원점의 기상학적 FROM 풍향에 대해 재분류합니다.
- 상대각 [-45°,45°)는 풍상, [135°,225°)는 풍하이며 나머지는 좌·우 측풍입니다. 각 영역은 절대방향 셀 2개로 구성됩니다.
- 풍향은 이름이 같은 SHAP 기여 열이 아니라 **원래 모델 입력 X의 원점 풍향**입니다. 과거 PM도 원점 풍향으로 분류하며 과거 시각별 이동 경로를 복원하지 않습니다.
- 상대방향 분석은 풍속 **1.5m/s 이상**이고 풍향이 유효한 비약풍 사례입니다. 전체 원표의 약 43.9%이며 전체 test 사례와 같은 표본이 아닙니다. 약풍·풍향 결측은 상대방향 분석에서 제외합니다.
- 계절은 **정답 시각 t+h의 KST 월** 기준입니다. Cold=11–3월, Warm=4–10월, 봄=3–5월, 여름=6–8월, 가을=9–11월, 겨울=12·1·2월입니다. Cold는 겨울만을 뜻하지 않습니다.

## 핵심 결과

30–50km의 연간 풍상·풍하 `I_net`은 다음과 같습니다. 마지막 열은 두 개별 구간을 뺀 값이 아니라 **대응 재표집한 풍상−풍하 차이의 점별 95% 신뢰구간**입니다.

| 지평 | 풍상측 | 풍하측 | 풍상−풍하 차이 [95% CI] |
|---|---:|---:|---:|
| h0 | 0.701 | 0.612 | +0.090 [0.064, 0.114] |
| h3 | 1.060 | 0.711 | +0.349 [0.282, 0.420] |
| h6 | 0.991 | 0.706 | +0.285 [0.227, 0.344] |
| h12 | 0.650 | 0.526 | +0.125 [0.094, 0.156] |

같은 거리대의 계절별 방향 차이는 다음과 같습니다.

| 지평 | 추운 계절의 풍상−풍하 차이 | 따뜻한 계절의 풍상−풍하 차이 |
|---|---:|---:|
| h0 | +0.150 | +0.038 |
| h3 | +0.499 | +0.220 |
| h6 | +0.410 | +0.179 |
| h12 | +0.177 | +0.083 |

두 계절 모두 풍상측 값이 높고, 방향 차이는 h3·h6에서 크며 추운 계절에 더 크게 관찰됩니다. 다만 **계절별 방향 차이의 크기를 나란히 제시하는 것과, 그 차이의 계절 상호작용을 검정하는 것은 다릅니다.** 개별 중요도나 각 계절 방향 차이의 CI만으로 `(풍상−풍하)_cold − (풍상−풍하)_warm`의 유의성을 판정하지 않습니다.

별도 [공통 지점 계절 대조표](results/season_contrasts_common_sites.csv)는 같은 그룹 중요도의 계절 차이를 평가합니다. 예를 들어 h6·30–50km **풍상측 중요도 자체**는 추운 계절 1.105, 따뜻한 계절 0.898이며, 공통 64곳에서 Cold−Warm은 **+0.207 [0.085, 0.343]**입니다. 이는 위의 **풍상−풍하 차이가 계절에 따라 얼마나 달라지는지**와 다른 비교량입니다.

발표에 사용한 결론은 다음 범위입니다.

> Upwind PM inputs at 30–50 km had higher SHAP importance than downwind inputs, with larger gaps at h3 and h6 and in the cold season.

## 그림과 수치 확인

- 본문용 두 계절 비교: [PNG](figures/cold_warm/upwind_downwind_30_50km_cold_warm_Arial.png) · [SVG](figures/cold_warm/upwind_downwind_30_50km_cold_warm_Arial.svg) · [원수치](figures/cold_warm/plot_numbers.csv).
- Appendix용 전체 거리대·두 계절 방향 차이: [PNG](figures/distance_cold_warm/SHAP_difference_distances_cold_warm_Arial.png) · [SVG](figures/distance_cold_warm/SHAP_difference_distances_cold_warm_Arial.svg) · [원수치](figures/distance_cold_warm/plot_numbers.csv).
- 연간 30–50km 비교: [PNG](figures/annual/upwind_downwind_30_50km_SHAP_Arial.png) · [SVG](figures/annual/upwind_downwind_30_50km_SHAP_Arial.svg).
- 연간 전체 거리대 방향 차이: [PNG](figures/annual/wind_relative_SHAP_difference_all_distances_Arial.png) · [SVG](figures/annual/wind_relative_SHAP_difference_all_distances_Arial.svg).
- [전체 중요도](results/profiles.csv), [풍상−풍하 대응 차이](results/upwind_downwind_contrasts.csv), [가용성·표본 진단](results/coverage.csv), [원표 행 검산](results/source_row_audit.csv), [그룹 사전](results/cell_group_dictionary.csv).

## 해석과 신뢰구간의 제한

1. Wind-K로 **이미 선택된 입력 안에서**의 모델 의존도입니다. 풍상·풍하의 가용성도 다릅니다. h6·30–50km의 PM 가용률은 풍상측 약 82.5%, 풍하측 약 68.8%였습니다. 방향 자체의 독립적인 정확도 개선으로 해석하지 않습니다.
2. 셀 중심 방향을 사용하므로 개별 관측소의 정확한 상대방향이나 개별 관측소 SHAP이 아닙니다. 근거리 셀의 낮은 SHAP을 근거리 관측소의 불필요성으로 해석하지 않습니다.
3. 국내 셀만 비교하며 중국 3권역 입력은 이 거리대에 포함하지 않습니다. 실제 수송 경로·중국발 오염의 기여율·인과효과를 입증하지 않습니다.
4. 입력 NaN에도 모델의 결측 분기 SHAP이 존재하므로 기여를 0으로 바꾸거나 해당 행을 일괄 삭제하지 않았습니다. 가용성 진단을 함께 확인해야 합니다.
5. 실제 정답 날짜의 7일 블록을 1,000회 재표집하고 같은 날짜 가중치를 지점·방향·거리·계절에 대응 적용합니다. 겨울의 2월과 12월을 붙이지 않습니다.
6. 계절 대조는 양쪽에 자료가 있는 공통 지점 집합을 고정합니다. 최소 블록 수·유효 재표집 기준을 충족하지 않으면 CI를 비워 둡니다.
7. CI는 고정 모델·선정 지점의 날짜 구성 변동에 대한 **다중비교 보정 없는 점별 95% 구간**입니다. 시드·재학습·새 지역 일반화의 모든 불확실성을 포함하지 않으며 유의한 셀 수를 세는 확증 분석이 아닙니다.

## 재현 안내

분석 결과 열람에는 재계산이 필요하지 않습니다. 전체 재집계에는 공식 R1 입력과 원본 SHAP이 필요합니다. 원본 SHAP의 예상 위치와 해시는 기존 `analysis/targets64_shap_20261213/local_R1/raw_artifact_manifest.json` 및 이 묶음의 `results/contract.json`을 확인하세요. 원표가 별도 배포되어 있다면 먼저 해당 파일을 준비해야 합니다. 원자료 식별자가 다르면 검사를 우회하지 않습니다.

저장소 루트에서 다음과 같이 실행할 수 있습니다. **출력은 소스 저장소 밖의 새 디렉터리**로 지정해야 합니다.

```bash
python -B -u analysis/targets64_wind_distance_shap_20261215/source/wind_distance_shap.py \
  --project "$PWD" \
  --out ../TSA_wind_shap_reproduction_20261215 \
  --horizons 0 3 6 12 \
  --n-boot 1000
```

Python 환경에는 NumPy·pandas·PyArrow와 그림 생성을 위한 Matplotlib이 필요합니다. 단위 검사는 다음과 같습니다.

```bash
python -B -m unittest discover \
  -s analysis/targets64_wind_distance_shap_20261215/source \
  -p test_wind_distance_shap.py -v
```

`source/`와 각 그림 폴더의 생성 코드는 **실행 당시 원본 스냅샷**입니다. 원본 코드 SHA와 기존 계약을 보존하기 위해 임의로 경로를 바꾸지 않았습니다. 다음 환경 의존성을 확인해야 합니다.

- 핵심 분석의 기본 `--project`와 `run_analysis.sh`의 기본 Python 경로는 원래 Windows 환경입니다. 위처럼 `--project`를 명시하고 사용하는 Python 환경을 지정하세요.
- 그림 생성 코드는 원래 `R1_Wind_Distance_SHAP_20261215/results` 형제 디렉터리 배치, 로컬 `_plot_dependencies` 탐색 경로, Windows Arial 글꼴 경로를 사용합니다. **게시된 새 그림 폴더에서 바로 실행하는 이식용 실행기가 아닙니다.**
- 그림을 다시 만들려면 원래 형제 디렉터리 배치를 구성하거나 별도 작업 복사본에서 입력·출력·글꼴 경로를 수정해야 합니다. 수정본은 새 코드·검산 기록으로 관리하고 원본 감사 기록을 수정본의 실행 근거처럼 사용하지 않습니다.
- 실행 코드 자체의 해시도 재개 계약에 포함됩니다. 코드를 바꿨다면 새 출력 디렉터리를 사용하고 기존 계약 ID나 SHA를 고쳐 재개하지 않습니다.

보관 원본의 줄바꿈을 포함한 바이트를 유지하도록 게시 경로에 scoped `.gitattributes`를 적용합니다. 이 보관 작업은 기존 모델·예측·원본 SHAP 및 지도 서비스 구현을 변경하는 작업이 아닙니다.
