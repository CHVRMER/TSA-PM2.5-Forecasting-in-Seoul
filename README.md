# TSA-PM2.5-Forecasting-in-Seoul

**Team06 · 시계열데이터분석및실습**

측정소가 없거나 고장 난 지점의 PM₂.₅를 주변 관측망, 기상(ASOS), 중국 관측으로 추정합니다(h=0). 3·6·12시간 뒤 농도도 예측합니다.
평가는 정확도(MAE)만 보지 않습니다. 함께 보는 항목은 다음과 같습니다.

- 신뢰성: 예측구간이 실제로 맞는 비율, 구간 폭
- 공간 일반화: 측정소에서 멀어질 때 오차가 얼마나 커지는지, 모델이 믿을 만한 범위(AOA)
- 고농도 경보 성능: F1, ROC-AUC, PR-AUC

## 폴더

| 폴더 | 내용 |
|---|---|
| [`final/`](final/README.md) | 최종 파이프라인. 데이터 패널 → 기상 보간 → 이웃 선택·피처 → 모델 A(IDW·크리깅·SARIMA)/B(LightGBM)/C·D(그래프 신경망) → 평가 |
| [`EDA/`](EDA/README.md) | 탐색 분석 |
| [`legacy/`](legacy/README.md) | 중간발표 단계 코드·결과: 서울 중구 예측, 모델 A–D, LightGBM 작업본 |
| `results/` | 최종 파이프라인 출력(`results/final/`, 저장소에는 올리지 않음) |

## 최종 파이프라인 주요 모듈

| 모듈 | 하는 일 |
|---|---|
| `final/experiments.py`, `final/evaluate.py` | LOSO·폴드 실험, 측정소 동일 가중 MAE, 블록 부트스트랩 비교 |
| `final/unmonitored.py` | 미측정 지점: 격자, 거리 맞춤 검증, 분위수 + conformal 예측구간, AOA |
| `final/importance.py` | 목표 지점마다 어떤 이웃 측정소에 기댔는지(SHAP) + 제거 검증 |
| `final/network.py` | 국내 측정망 규모·대표 지점 × 국외 자료 유무 실험 |
| `final/alerts.py` | 고농도 경보 평가: 나쁨 ≥36, 매우나쁨 ≥76, 주의보(75 이상 2시간), 경보 ≥151 |
| `final/checks.py` | 누수 검사(목표값·미래값·폴드) |

실행 순서는 [`final/README.md`](final/README.md)에 있습니다. 원자료(`data_v5`, ASOS)는 용량 때문에 저장소에 없습니다. `TSA_DATA` 환경변수로 위치를 지정합니다.

## 분할

| 연도 | 쓰임 |
|---|---|
| 2021–2022 | 학습 |
| 2023 | 검증: 모든 설정·임계를 여기서 확정 |
| 2024 | 테스트: 설정마다 한 번만 실행 |

## 브랜치와 태그

| 이름 | 내용 |
|---|---|
| `main` | 최종 파이프라인 + 경보 평가 (이 문서) |
| `map-service` | 미측정 지역까지 보여 주는 PM₂.₅ 지도 서비스 설계·구현 계획(구현 전) |
| 태그 `v0.1-intermediate` | 중간발표 시점 스냅숏. 지금은 추적하지 않는 대용량 결과(`score_rows.parquet`, 결과 zip)도 이 태그에서 받을 수 있습니다 |

## 결과

최종 결과는 2023 검증과 2024 테스트를 모두 실행한 뒤 이 자리에 채웁니다. 중간발표 결과는 [`legacy/README.md`](legacy/README.md)에 있습니다.
