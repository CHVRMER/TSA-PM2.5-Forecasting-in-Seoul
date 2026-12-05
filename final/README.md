# Final: 미관측 지점 PM₂.₅ 시공간 추정 파이프라인

기상 조건 기반 관측소 선택을 이용해, 측정소가 없거나 고장 난 지점의 PM₂.₅를 주변 관측망·기상·지형으로 추정합니다(h=0). 3·6·12시간 뒤 농도도 예측합니다.
중간 발표(서울 중구 예측) 코드는 [`legacy/`](../legacy/README.md)와 태그 `v0.1-intermediate`에 있습니다.

> 상태: 설계대로 구현한 1차 코드입니다. 실제 데이터로 확인한 것과 아직 확인하지 않은 것은 맨 아래에 따로 적었습니다.

## 실행 순서

```bash
export TSA_DATA=/path/to/data_v5            # Dataset/, Model/ 이 있는 폴더
python -m final.s01_data                    # ① PM2.5 패널 + 측정소 마스터(입력 후보·평가 대상 120곳·폴드)
python -m final.s04_terrain                 # ⑤-3 지형(선택). 해안 정보가 있으면 평가 대상을 다시 층화 추출
python -m final.s03_met                     # ④ 전국 ASOS IDW 보간 → met_at_station.parquet (기본: MET_MODE="asos")
python -m final.features --pairs            # ⑤ 50 km 이웃 관계표(32칸)
python -m final.checks                      # ⑬ 누수 검사
python -m final.s08_optimize                # ⑧ 조건별 최적 칸(2023까지만 사용)
python -m final.experiments --model B --setting nearest_k8 --scheme fold --phase val
python -m final.evaluate results/final/predictions/*.parquet --by season density_tier
```

`--phase final`은 2024년을 읽으므로, 모든 설정을 2023년에서 확정한 뒤 설정마다 한 번만 실행합니다.

## 파일

| 파일 | 단계 | 내용 |
|---|---|---|
| `config.py` | 공통 | 기간·기준 시각(GDAS1 3시간)·반경·칸·K·λ·약풍 기준·시드. `(val)` 표시는 2023년에서 확정할 값 |
| `s01_data.py` | ①② | 국내 573곳 + 중국 600 km 이내 21곳(랴오닝 14, 산둥 5, 지린 2) 시간별 패널, 측정소 마스터, 평가 대상 층화 추출, 6폴드 |
| `s03_met.py` | ④ | 기본: 전국 ASOS를 임의 좌표로 IDW 보간(가까운 5곳, 100 km 이내, 목표 1 km 이내 ASOS 제외, 바람은 u·v), ASOS-LOSO 검증. GDAS1 모드(ARL 해독 + 잔차 보정)는 필요할 때 `MET_MODE`로 전환 |
| `s04_terrain.py` | ⑤-3 | DEM·WorldCover·해안선 → 표고·경사·기복·시가지/녹지 비율·해안 거리, 쌍별 지형 장벽 |
| `features.py` | ⑤⑥⑦ | 이웃 관계표, 시점별 선택(Full / Nearest-K / Wind-K / Optimized-K), 피처 표, 캐시(FeatureStore) |
| `data.py` | ⑨ | LOSO·폴드 회차, 학습·평가 표 조립, 피처 그룹(제거 실험용) |
| `s08_optimize.py` | ⑧ | 칸 드롭아웃 LightGBM → 평균 절대 TreeSHAP → 2023 검증 MAE 후진 제거 → 조건별 최소 칸 조합 + 선택 빈도 |
| `model_a.py` | ⑩ A | IDW(h=0), 공간 지속(h>0), 정규 크리깅, 이웃별 SARIMA + IDW |
| `model_b.py` | ⑩ B | LightGBM(지평별) |
| `model_cd.py` | ⑩ C·D | 목표 노드를 가린 부분 그래프 GCN-GRU / DCRNN(거리 그래프, 비교용 바람 방향 그래프) |
| `experiments.py` | ⑪ | 모델 × 설정 × 회차 × 단계 실행, 공통 형식 예측 저장 |
| `evaluate.py` | ⑪ | 측정소 동일 가중 MAE·RMSE·MBE·R², 조건별 분해, 7일 블록 부트스트랩 비교 |
| `checks.py` | ⑬ | 목표 누수·미래값 누수·폴드 누수 검사 |
| `importance.py` | 설명 | LOSO 목표마다 어느 이웃 **측정소**에 기댔는지(슬롯 SHAP을 선택 기록으로 측정소에 연결, 계절·풍향별) + 상위 측정소를 실제로 빼 본 MAE 변화(제거 검증) + 풍상·풍하 기여 비교(`upwind_test__*.csv`, Holm 보정) |
| `alerts.py` | 고농도 경보 | 나쁨(≥36)·매우나쁨(≥76)·주의보(75 이상 2시간)·경보(≥151) 사건별 ROC-AUC, PR-AUC, F1, POD, FAR, CSI(분위수 모델은 초과확률·Brier). 임계는 단순/2023 검증 F1 최대 두 가지, 7일 블록 부트스트랩 CI. 고농도 시작 시점별 선행 시간(`onsets__*.csv`), 두 모델 비교 `--lead-compare`. `python -m final.alerts PRED [--tune-on VAL_PRED]` |
| `hypotheses.py` | 가설 판정표 | [가설 문서](../docs/hypotheses.md)에서 다른 모듈에 없는 판정: 거리별 구간 포함률(H1-3), 계절별 거리 감쇠(H2-2), 조건별 선택 칸 Jaccard(H2-3), 배치로 오차 예측(A-3), 2024 월별 추세(B-2), 결측 시 성능 저하 비(C-2). `python -m final.hypotheses CMD FILES` |
| `unmonitored.py` | 미관측 지점 | 예측 격자, 검증 시나리오(버퍼·거리 맞춤), 분위수 LightGBM + conformal 예측구간, AOA, 신뢰성·공간 일반화 지표, 격자 추론 |

## 미관측 지점 추정

기존 측정소 LOSO는 "센서가 고장 난 지점"에 해당합니다. 한 번도 측정한 적 없는 지점은 가장 가까운 측정소가 더 멀고(5 km 격자 기준 중앙값 10.3 km, LOSO는 4.3 km), 도시 밖 조건으로 외삽하게 됩니다. 그래서 검증을 세 층으로 쌓습니다.

| 시나리오 (`--scenario`) | 평가 때 숨기는 측정소 | 의미 |
|---|---|---|
| `loso` | 목표 하나 | 고장 난 센서 |
| `buffer5` / `10` / `20` / `50` | 목표 반경 r km 안의 모든 입력 측정소 | 오차–거리 곡선 |
| `matched` | 목표마다 반경을 뽑아, 남은 최근접 측정소 거리 분포가 예측 격자의 분포와 같아지게 함 (NNDM 방식) | 미관측 지점 대표 오차 |
| `drop<p>[_<rep>]` | 목표 + 국내 입력 측정소 p % (시드 고정 무작위, 1년 내내 같은 측정소) | 실시간 자료 일부 누락(가설 C-2) |

정확도 외 평가 지표는 두 축입니다.

| 축 | 지표 | 함수 |
|---|---|---|
| 신뢰성 | 80% 예측구간 포함률(PICP), 구간 폭, 분위수별 pinball, CRPS(분위수 근사) | `reliability` |
| 공간 일반화 | 최근접 측정소 거리 구간별 MAE 곡선과 기울기(µg/m³ per km), 버퍼 반경별 MAE / LOSO MAE, AOA 안 격자 비율 | `error_distance`, `degradation`, `aoa` |

예측구간은 분위수 LightGBM(0.1·0.25·0.5·0.75·0.9)에 conformal 보정(CQR)을 더한 것입니다. 보정량은 2023년 `matched` 결과에서 최근접 측정소 거리 구간별로 정합니다.

```bash
python -m final.unmonitored grid --km 5
python -m final.unmonitored intervals --setting nearest_k8 --scenario matched --phase val
python -m final.unmonitored aoa --setting nearest_k8
python -m final.unmonitored train-grid --setting nearest_k8      # 지도용: 모든 측정소로 학습, 점수 계산에는 쓰지 않음
python -m final.unmonitored predict-grid --setting nearest_k8 --day 2024-01-15
python -m final.unmonitored report
```

## 핵심 규칙

- 목표 측정소의 PM₂.₅는 어떤 피처에도 들어가지 않습니다. 이웃 후보에서 제외되고, 정답으로만 쓰입니다.
- 학습 회차에서는 평가 대상 측정소를 정답과 이웃 후보에서 모두 뺍니다. 평가 때는 목표 하나만 빼거나(LOSO), 목표가 속한 25 km 블록을 통째로 뺍니다(희소 시나리오).
- 이웃 제외는 50 km 안에서만 피처를 바꿉니다. 그래서 회차마다 근처 측정소의 피처만 다시 계산합니다(FeatureStore 캐시).
- 기준 시각은 GDAS1 시각(하루 8번)입니다. PM₂.₅ 입력과 정답은 시간별 원자료를 씁니다.

## 확인 상태

| 항목 | 상태 |
|---|---|
| PM 패널·마스터·이웃 관계표·피처 | 실제 데이터로 생성 확인. 입력 후보 국내 469곳(75% 커버리지 기준), 평가 대상 120곳 |
| 목표 누수·미래값 누수 검사 | 통과: 목표 값을 +1000 해도 272개 피처 불변, 기준 시각 이후 값을 바꿔도 불변 |
| A (IDW·크리깅·공간 지속) | 폴드 1개 빠른 실행 확인. 2023년 h=0 MAE: IDW 3.98, 크리깅 3.89 |
| B (LightGBM) | 폴드 1개 빠른 실행 확인(학습 측정소 15곳, 200회) |
| C·D | 코드만 작성. 빠른 실행(40배치)에서 일부 지평이 발산해 아직 검증되지 않음 |
| SARIMA+IDW, s08 최적화, 지형, 기상 | 아직 실행하지 않음. 전국 ASOS 시간 자료(97곳, 2020-12 ~ 2024-12)는 확보, DEM·WorldCover는 아직 없음 |
| 측정소별 중요도 | 목표 1곳·학습 측정소 15곳으로 동작 확인. 예: SHAP 상위 2곳을 빼도 MAE가 오히려 줄어 "기대지만 대체 가능"한 경우가 나옴 |
| 고농도 경보 평가·가설 판정 | 합성 자료 자체 점검 통과(`python -m final.test_alerts`, `python -m final.test_hypotheses`), 예측 파일 형식으로 동작 확인. 실제 수치는 2023·2024 예측 재실행 후 산출 |
| 미관측 지점 모듈 | 격자 생성(5,019점), 시나리오별 제외, 격자 지점 피처, conformal 보정(합성 자료 PICP 0.80) 확인. 실제 학습·AOA·격자 추론은 아직 실행하지 않음 |

## 관측망 규모와 국외 자료

조교님 피드백("국내외 관측소 수의 큰 차이를 다뤄라")에 대한 보완 실험입니다. 원자료는 그대로 두고, 실험마다 **입력 관측망만** 바꿉니다. 각 관측망에서 같은 모델을 국내만 / 국내 + 중국으로 두 번 돌려, 국외 자료의 추가 이득을 비교합니다.

| 국내 입력 (`--network`) | 내용 | 답하는 질문 |
|---|---|---|
| `full` | 국내 입력 측정소 전체(469곳) | 실제 관측망에서 국외 자료가 더하는 이득 |
| `subset:<n>:<r>` | 50 km 블록을 돌아가며 고르게 뽑은 n곳, 반복 r회(시드 고정). n=21은 중국 측정소 수와 같음 | 관측소 수를 줄이면 국외 이득이 커지는가, 특정 조합에만 의존하는가 |
| `group:<D>` | 측정망 유형별 완전 연결 군집(최대 지름 D km, 최대 8곳), 메도이드 위치에 구성원 평균 | 중복 정보를 압축하면 국외 이득이 달라지는가 |

가상 관측소(그룹) 누수 규칙:
- 그룹은 좌표와 측정망 유형만으로 한 번 정하고 고정합니다.
- 그룹 평균은 표본마다 다시 계산합니다. 그 표본의 정답 측정소와 제외된 측정소를 구성원과 분모에서 모두 뺍니다.
- 남은 구성원이 2곳 이상이면 유효 2곳 이상이면서 70% 이상일 때만 평균을 냅니다. 원래 1곳인 그룹은 그 1곳 값을 씁니다. 나머지는 결측입니다.
- 실제 자료 검사 결과, 목표나 제외 측정소의 값을 +1000 해도 피처가 변하지 않았습니다.

그룹 수(입력 469곳 기준):

| 최대 지름 | 가상 관측소 | 평균 구성원 | 단독 그룹 |
|---|---|---|---|
| 10 km | 253 | 1.85 | 150 |
| 20 km | 169 | 2.78 | 55 |
| 30 km | 134 | 3.50 | 27 |

평가(`compare`):
- 조건 정의는 2024년 전에 고정합니다: 전체 / 고농도 시각(실측 ≥ 36 µg/m³) / 고농도일(일평균 ≥ 36) / 추운 계절 / 서풍.
- 조건별로 국외 이득(%)과 7일 블록 부트스트랩 구간, 편향(MBE) 변화를 보고합니다.
- "국내만으로 충분하다"는 비열등성으로 판정합니다: MAE(국내)/MAE(국내 + 국외)의 상측 신뢰한계 ≤ 1.05.

```bash
python -m final.network groups --diameter 20
python -m final.network run --network subset:21:0 --setting nearest_k8 --scheme fold --phase val
python -m final.network compare --network subset:21:0 --setting nearest_k8 --scheme fold --phase val
# 서울 24·48시간 보완 실험(다른 작업 폴더 사용)
TSA_HORIZONS=24,48 TSA_WORK=work/final_h48 python -m final.network run --network full --targets KR:111121 --phase val
```
