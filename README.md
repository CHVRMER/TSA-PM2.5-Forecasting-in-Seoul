# 측정소가 없는 곳의 PM₂.₅ 추정과 예측

**Team06 · 시계열데이터분석및실습** · 저장소 이름은 중간발표 주제(서울 중구 예측)에서 이어졌습니다.

측정소가 없거나 고장 난 지점의 PM₂.₅를 주변 관측망, 지상 기상(ASOS), 중국 관측으로 **지금(h=0) 추정**합니다. 같은 입력으로 **3·6·12시간 뒤 농도도 예측**합니다.
최종 목표는 측정소가 없는 지역까지 전국 PM₂.₅를 보여 주는 지도 서비스입니다([설계](docs/map-service/design.md)).

## 연구 질문

| | 질문 |
|---|---|
| **RQ1** | 학습에서 보지 못한 위치의 PM₂.₅를 얼마나 정확하게 추정·예측할 수 있는가? |
| **RQ2** | 풍향·거리·계절에 따라 유용한 관측소가 달라지는가? |

📄 **[가설과 수행 과정 → `docs/hypotheses.md`](docs/hypotheses.md)**: 두 질문을 어떤 단계로 답하는지, 질문별 가설(H1-1 ~ H2-4), 모델 A·B·C·D별 가설과 판정 기준, 각 결과가 지도 서비스에 주는 의미를 정리했습니다.

## 방법 한눈에 보기

```
측정소 PM2.5 패널 (국내 573 + 중국 21)        전국 ASOS 97곳 (IDW 보간)
          │                                          │
          ▼                                          ▼
 목표 지점 주변 50 km 이웃 ── 8방위 × 4거리 = 32칸 ── 목표 지점 기상
          │  선택: Full / Nearest-K / Wind-K / Optimized-K
          ▼
 피처 (이웃 PM2.5 시차, 칸 평균, 망 밀도, 기상, 중국 권역 평균 + 수송 시차, 달력)
          │  목표 측정소 자신의 값은 절대 입력하지 않음
          ▼
 모델  A: IDW · 크리깅 · 공간 지속 · SARIMA+IDW
       B: LightGBM (점 예측 / 분위수 + conformal 예측구간)
       C·D: 목표 노드를 가린 그래프 신경망 (GCN-GRU, DCRNN)
          │
          ▼
 평가  정확도 · 신뢰성 · 공간 일반화 · 고농도 경보 · 설명(SHAP + 제거 검증)
```

## 데이터

| 구분 | 내용 |
|---|---|
| PM₂.₅ | 에어코리아 국내 측정소 시간 자료 2021–2024(입력 후보 469곳, 커버리지 75% 이상) + 서울 중구 600 km 안 중국 21곳(랴오닝 14, 산둥 5, 지린 2) |
| 기상 | 기상청 ASOS 전국 97곳 시간 자료(풍향·풍속 → u·v, 기온, 습도, 기압, 강수). 임의 좌표로 IDW 보간 |
| 평가 대상 | 지역·밀도별로 층화 추출한 측정소 120곳, 6폴드 |
| 분할 | 학습 2021–2022 · 검증 2023(모든 설정·임계 확정) · 테스트 2024(설정마다 한 번만) |

원자료는 용량 때문에 저장소에 없습니다. `TSA_DATA` 환경변수로 위치를 지정합니다.

## 평가: 정확도만 보지 않습니다

| 축 | 지표 | 코드 |
|---|---|---|
| 정확도 | 측정소 동일 가중 MAE, RMSE, MBE, R²; 7일 블록 부트스트랩 비교 | `final/evaluate.py` |
| 신뢰성 | 80% 예측구간 포함률(PICP), 구간 폭, pinball, CRPS | `final/unmonitored.py` |
| 공간 일반화 | 최근접 측정소 거리별 오차 곡선과 기울기, 버퍼 반경별 성능 저하, 모델이 믿을 만한 범위(AOA) | `final/unmonitored.py` |
| 고농도 경보 | 나쁨 ≥36 · 매우나쁨 ≥76 · 주의보(75 이상 2시간) · 경보 ≥151별 ROC-AUC, PR-AUC, F1, 적중률(POD), 오경보율(FAR), CSI | `final/alerts.py` |
| 설명 | 목표 지점마다 어떤 이웃 측정소에 기댔는지(SHAP), 그 측정소를 실제로 빼면 오차가 얼마나 변하는지 | `final/importance.py` |
| 관측망 규모 | 국내 관측망을 줄이거나 묶었을 때 국외 자료의 이득, 비열등성 판정 | `final/network.py` |

검증 시나리오는 네 가지입니다.

| 시나리오 | 평가할 때 숨기는 측정소 | 의미 |
|---|---|---|
| `loso` | 목표 하나 | 고장 난 센서 |
| `buffer<r>` | 목표 반경 r km 안 전부 | 측정소에서 멀어질 때의 오차 |
| `matched` | 남은 최근접 거리 분포가 전국 5 km 격자와 같아지도록 | 실제 미측정 지점의 대표 오차 |
| `drop<p>` | 목표 + 국내 입력 측정소 p % (무작위, 1년 내내 같은 측정소) | 실시간 자료가 일부 안 들어올 때 |

누수 검사(`final/checks.py`)는 세 가지를 확인합니다: 목표값 누수, 미래값 누수, 폴드 누수.

## 빠른 시작

```bash
pip install -r requirements.txt
export TSA_DATA=/path/to/data_v5
python -m final.s01_data            # PM2.5 패널, 측정소 마스터, 평가 대상·폴드
python -m final.s03_met             # 전국 ASOS → 측정소·격자 기상
python -m final.features --pairs    # 50 km 이웃 관계표
python -m final.checks              # 누수 검사
python -m final.experiments --model B --setting nearest_k8 --scheme fold --phase val --scenario matched
python -m final.evaluate results/final/predictions/*.parquet --by season density_tier
python -m final.alerts results/final/predictions/B__nearest_k8__fold__val__matched.parquet
```

전체 실행 순서와 옵션은 [`final/README.md`](final/README.md)에 있습니다.

## 폴더

| 경로 | 내용 |
|---|---|
| [`final/`](final/README.md) | 최종 파이프라인 코드 |
| [`docs/hypotheses.md`](docs/hypotheses.md) | 연구 질문별 수행 과정과 가설, 판정 기준 |
| [`docs/map-service/`](docs/map-service/design.md) | 지도 서비스 [설계](docs/map-service/design.md)와 [1단계 구현 계획](docs/map-service/plan-phase1.md) |
| [`EDA/`](EDA/README.md) | 탐색 분석 |
| [`legacy/`](legacy/README.md) | 중간발표 단계: 서울 중구 3–24시간 예측, 모델 A(SARIMAX)·B(LightGBM)·C(GRU/GCN-GRU)·D(DCRNN/Graph WaveNet) 코드와 결과 |
| `results/final/` | 파이프라인 출력(저장소에 올리지 않음) |

## 진행 상황

| 항목 | 상태 |
|---|---|
| 데이터 패널, 이웃 관계표, 피처, 누수 검사 | 실제 자료로 확인 |
| 전국 ASOS 시간 자료 | 확보(97곳, 2020-12 ~ 2024-12). 기상 피처 생성은 다음 단계 |
| 모델 A·B | 빠른 실행으로 동작 확인 |
| 모델 C·D | 코드 작성, 아직 검증 전 |
| 신뢰성·공간 일반화·경보·설명 모듈 | 코드와 자체 점검 완료, 실제 수치는 2023·2024 실행 후 |
| 지도 서비스 | 설계와 구현 계획 완료, 구현 전 |

최종 결과표는 2023 검증과 2024 테스트를 모두 실행한 뒤 이 자리에 채웁니다. 중간발표 결과는 [`legacy/README.md`](legacy/README.md)에 있습니다.

## 브랜치와 태그

| 이름 | 내용 |
|---|---|
| `main` | 최종 파이프라인, 평가 모듈, 지도 서비스 문서 |
| 태그 `v0.1-intermediate` | 중간발표 시점 스냅숏. 지금은 추적하지 않는 대용량 결과(`score_rows.parquet`, 결과 zip)도 여기서 받을 수 있습니다 |

## 자료 현황

| 자료 | 상태 | 비고 |
|---|---|---|
| 측정소 PM2.5(국내 573 + 중국 21) | 있음 | `work/final/panel.npz`, 2020-12-29 ~ 2025-01-01 12시 |
| ASOS 기상(시간별) | 있음 | `asos_hourly_2021_2024.parquet`: 344만 행, 97개 지점, 2020-12 ~ 2024-12, 월별 원본 49개 |
| ASOS 지점 좌표 | 있음 | `asos_stations.csv` (97곳) |
| 예측 격자·측정소 쌍·가상 측정소 묶음 | 있음 | `grid.parquet`, `pairs_kr.parquet`, `groups_d*.parquet` |
| 지형(DEM 표고) | 없음 | `data/dem` 비어 있음 |
| 토지피복(WorldCover) | 없음 | `data/worldcover` 비어 있음 |
| 해안선 | 없음 | `data/coastline.csv` 없음 |
| GDAS1 | 없음 | ASOS만 쓰기로 해서 받지 않음 |

### 자료는 있지만 아직 처리하지 않은 것

- **기상 가공 파일이 없습니다.** `met_at_station.parquet`는 `python -m final.s03_met`을 실행해야 생깁니다. 이 파일이 있어야 모델이 기상 피처를 씁니다.
- **`load_asos()`를 먼저 고쳐야 합니다.** 지금 코드는 CSV만 읽으므로, parquet을 읽도록 바꿔야 합니다([지도 계획 Task 1](docs/map-service/plan-phase1.md)).
- **ASOS 강수량의 91%가 결측입니다.** 기상청 자료는 비가 오지 않은 시간을 빈칸으로 두는 것으로 보여, 가공할 때 0으로 채울 계획입니다. 이 해석은 추정이며 아직 확인하지 않았습니다.
