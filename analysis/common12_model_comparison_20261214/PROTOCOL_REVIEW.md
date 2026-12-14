# Common12 전체 모델 표의 비교 규칙 검토

2026-12-14 KST. 로컬 원본·문서·코드의 읽기 전용 검토이며 학습·Git 네트워크·원본 수정은 수행하지 않았다.

## 포함해야 하는 실제 하위 모델

원래 32행 표의 `A 기본`은 서로 다른 모델 ID인 h=0 `A_idw`와 h>0 `A_persist`를 합친 시스템이다. `A 보완`은 h=0 `A_kriging`과 h>0 `A_sarima_idw`를 합쳤다. 따라서 실제 하위 모델을 완전히 분리하면 IDW 7행·공간 지속 7행·크리깅 4행·SARIMA+IDW 4행·B/C/D 각7행, 총43행이다.

추가 완료된 문헌 기준선은 `A_modified_idw`의 Local-Full/Nearest-K64/Wind-K64 3행(h=0만)이다. 목표의 실제 현재값을 유지하는 시간 지속은 미래 3/6/12시간 1행의 진단 기준선이다. 총47행의 상세 표가 가능하다. 기존 A 복합 시스템 11행을 그대로 유지한다면 기존32행+보충4행=36행 표가 된다. 두 형식을 혼합해 같은 결과를 중복 집계하지 않는다.

## 명칭과 기준선의 역할

- A의 미래 보완은 **SARIMA+IDW**다. 구현에서 `statsmodels.tsa.SARIMAX` 클래스를 사용하지만 `exog`를 전달하지 않는다. SARIMAX 또는 기상 외생변수 모델이라고 설명하지 않는다. order=(1,0,1), seasonal_order=(1,0,1,24), 이웃별 log1p 농도 시계열 예측 후 IDW 결합이다.
- A의 h=0 보완은 **ordinary kriging**이다. 이것이 Choi & Chong의 Modified IDW는 아니다.
- Choi & Chong 방식은 별도로 구현한 **Modified IDW(h=0)** 문헌 비교 기준선이다. h=3/6/12에 직접 결과가 없으며, 미래 열이나 네 지평 평균을 임의로 채우지 않는다. 논문 보정식의 현 프로젝트 데이터 적용이며 논문 원자료·전처리 전체 재현과 구분한다.
- 운영 가능한 주 기준선은 계속 **h=0 Local-Full(50km) 일반 IDW / h>0 그 현재 추정치를 유지하는 공간 지속**이다. Modified IDW를 문헌 기준선으로 추가했다고 이 분모를 바꾸지 않는다.
- 목표 실제 현재값 y_s(t)을 사용하는 시간 지속은 **센서가 있는 경우의 진단 기준선**이다. 센서 미설치 상황에서 사용할 수 없다. h=0에서 실제 정답을 그대로 사용하는 자명한 0오차를 공식 기준선 표에 넣지 않는다. 미래 예측 MAE가 0의 이론적 하한이라는 뜻도 아니다.

## 표의 집계

1. 평가 집단은 기존 Common12, 원본 Modal B 예측 및 당시 A/C/D 결과다. 이후 팀원 Common64 모델이나 로컬 canonical R1을 이 표의 B 한 행으로 바꾸지 않는다. 입력·학습 제외 지점이 달라 별도 실험이다.
2. h=0·3·6·12를 모두 가진 경우에만 네 지평 평균을 계산한다. 한 지평 또는 미래 세 지평 평균을 네 지평 평균과 직접 순위 매기지 않는다.
3. 기존 자체 유효 사례별 점수 표와 공통 사례의 대응 점수 표는 다르다. 예를 들어 기존 B Wind-K64 h=0 자체 유효 MAE≈3.6050, IDW·Modified IDW와 세 방법 공통 사례에서는3.5983949240이다. 어느 하나를 오기라고 바꾸지 않는다.
4. 순수 선택 정책 효과 비교에는 공통 사례를 맞춰야 한다. A Optimized는 이웃0개로 추정 실패가 많아, 자체 유효 사례의 오차와 coverage를 함께 봐야 한다.
5. A_extended에 들어 있는 일반 IDW·공간 지속은 원래 A 사본과 동일하므로 중복 모델로 세지 않는다.
6. 원점·정답 모두 해당 평가 연도인 사례만 평가한다. 원본 저장 행 수 그대로를 coverage 분모로 사용하지 않는다.

## 모델 선정과 학습 방식

- B의 Wind-K64는 네 지평 평균 MAE가 2023년 검증과2024년 평가 모두 전역 최저였다는 당시 결과와 일치한다. 그러나 B Nearest-K64와의2023년 평균 차이는 매우 작아 풍향 선택의 큰 효과를 주장하지 않는다.
- 가족별 대표 모델을 고를 때는 **2023년 검증으로 선택**해야 한다. 기존 검증 기준으로 C는 Wind-K32, D는 Nearest-K64이며,2024년 최저 설정 C/D Wind-K64와 다르다.2024년 최고 설정을 사후 고른 표는 탐색적 최저값으로 표시한다.
- C/D의 Local-Full·Nearest·Wind는 공동 다중 지평 출력, Optimized는 지평별 규칙에 따라 별도 적합이다. Optimized 차이를 순수 관측소 선택 효과로 설명하지 않는다. B는 기본적으로 지평별 모델이므로 같은 주의가 동일한 방식으로 적용되는 것은 아니다.
- DCRNN K32의 h=12 극단 예측은 원표에 남는다. MAE만 보고 극단 오차 위험을 생략하지 말고 RMSE도 확인한다.
- 이 순위는12곳·한 모델 시드·2024년 재평가 조건의 결과다. 전국 일반화나 각 계절에서의 우월성은 이후64곳 분석과 구분한다.

## 직접 확인한 근거

- `C:/Users/kimjy/Desktop/Time Series Analysis/Project/Git_clone/final/model_a.py`: A 하위 모델, no-exog SARIMA, 크리깅 구현.
- `C:/Users/kimjy/.codex/worktrees/targets64-ablation/TSA/docs/EXPERIMENT_HANDOFF.md`의 다중 지평 설명.
- 같은 저장소 `docs/MODAL_COMMON12_ABC_20261210.md`: `common_c_opt` 지평별 C Optimized 실행.
- `docs/DCRNN_OPTIMIZED_HANDOFF_20261210.md`: D Optimized 독립 지평과 기본 공동4출력 구분.
- `output/Common12_Predictions_Review_20261212/README.md`:70개 Parquet 검토·중복 A·연도 경계·Modified IDW와 시간 지속 대응 비교.
- `output/Common12_Predictions_Review_20261212/modified_idw/scores.csv`: 세 선택 조건의h=0 문헌 기준선.
- `output/Annotation_Response_20261212/mape/best_settings_by_phase.csv`: 검증/평가별 가족별 최저 설정이 다름.
- `output/Common12_Common64_AlignedBaseline_20261213/RESULTS.md`: 기존Common12 Modal 예측과 당시 팀원Common64 예측 구분, 공간 지속 주 기준선 통일.
