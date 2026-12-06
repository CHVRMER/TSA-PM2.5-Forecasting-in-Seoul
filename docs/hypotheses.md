# 연구 질문과 가설

> **현재 정책과 이 문서의 범위 (2026-12-06)**
> 실행·판정 기준은 [프로젝트 README](../README.md), [팀·AI 인계 문서](EXPERIMENT_HANDOFF.md), [현재 파이프라인](../final/PIPELINE.md)을 따릅니다. 현재 입력은 국내 504곳 + 중국 21곳(3권역), 평가 대상은 2024 이전 가용률·좌표 정보로 고정한 120곳, 기상은 감사된 ASOS 96지점입니다.
> 주 평가는 엄격한 LOSO이며 설정 선택은 내부 미관측 개발 지점의 2023 holdout만 사용합니다. 기본값은 3시간 기준 시각, h=0·3·6·12, 모든 이웃 정책에 같은 32칸(`cells`) 표현입니다. `fold`·`matched`·buffer·network 분석은 보조/확장으로 구분합니다.
> 측정소별 SHAP을 위한 슬롯 표현은 별도 진단 모델입니다. 주 비교의 `cells` 모델 성능과 같은 모델의 설명으로 혼용하지 않습니다.
> 아래는 가설과 확장 설계를 보존한 문서입니다. GDAS/HYSPLIT/ERA5는 보류 상태이고 s08 선택·dropout은 국내 입력만 대상으로 합니다. 국외 입력 30% dropout 실험은 현재 구현·성과가 아닙니다. 기존 진단 수치는 현재 코드로 전국 재학습한 새 성과를 뜻하지 않습니다. 수정 검증은 [최신 검증 기록](../final/VALIDATION_20261206.json)을 확인합니다.

모델 네 개를 만들어 정확도 순위만 매기면 "어느 모델이 낫다"로 끝납니다. 이 문서는 각 모델이 깔고 있는 가정을 가설로 바꿔, 결과가 **어떤 조건에서 어떤 구조가 맞는가**와 **지도 서비스를 어떻게 만들어야 하는가**를 답하도록 정리합니다.

## 연구 질문

| | 질문 |
|---|---|
| **RQ1** | 학습에서 보지 못한 위치의 PM₂.₅를 얼마나 정확하게 추정·예측할 수 있는가? |
| **RQ2** | 풍향·거리·계절에 따라 유용한 관측소가 달라지는가? |

## 연구 질문별 수행 과정

### RQ1: 보지 못한 위치를 얼마나 정확하게 추정·예측하는가

| 단계 | 하는 일 | 코드 | 관련 가설 |
|---|---|---|---|
| 1. 미측정 상황 만들기 | 고정한 평가 대상 120곳에서 목표 하나를 숨기는 엄격한 LOSO를 주 평가로 씁니다. 원안의 지역·밀도 층화 6폴드와 다음 공간 시나리오는 보조/확장 설계입니다: 목표 하나(`loso`), 반경 r km 안 전부(`buffer5/10/20/50`), 남은 최근접 거리 분포를 전국 5 km 격자에 맞춘 경우(`matched`). 목표 측정소 값은 입력에 절대 넣지 않습니다 | `final/unmonitored.py grid`, `final/experiments.py --scenario`, 누수 검사 `final/checks.py` | – |
| 2. 추정·예측 | 모델 A·B·C·D로 지금(h=0)과 3·6·12시간 뒤를 예측합니다. 외부 평가 대상을 제외한 내부 미관측 개발 지점의 2023 holdout으로 설정을 정합니다 | `final/experiments.py --phase val` | – |
| 3. 정확도 | 측정소 동일 가중 MAE·RMSE·R²를 시나리오, 예측 시간, 최근접 거리 구간별로 계산합니다 | `final/evaluate.py`, `final/unmonitored.py` (`error_distance`, `degradation`) | H1-1, H1-2, H1-4, A-1, A-2, C-1 |
| 4. 믿을 만한 정도 | 80% 예측구간의 포함률·폭을 거리별로 보고, 모델이 믿을 만한 범위(AOA)를 구합니다 | `final/unmonitored.py intervals`, `aoa`; `final/hypotheses.py coverage`, `geometry` | H1-3, A-3 |
| 5. 고농도 | 미측정 지점에서도 고농도(≥36, ≥76, 주의보)를 잡는지 봅니다 | `final/alerts.py` | X-1, D-2 |
| 6. 확인 | 2024 테스트로 설정마다 한 번 실행해 판정이 유지되는지 봅니다 | 같은 명령 `--phase final` | B-2 |

**답의 형태:** 아래 표 하나로 답합니다. 표는 그대로 지도 범례와 신뢰도 표시가 됩니다.

| 최근접 측정소 거리 | 지금 MAE | +3 h | +6 h | +12 h | 80% 구간 포함률 | 고농도(≥76) 적중률·오경보율 |
|---|---|---|---|---|---|---|
| 0–2 km | | | | | | |
| 2–5 km | | | | | | |
| 5–10 km | | | | | | |
| 10–20 km | | | | | | |
| 20–50 km | | | | | | |

여기에 "포함률이 0.75 밑으로 떨어지거나 AOA를 벗어나는 거리"를 함께 적습니다. 그 거리부터는 지도에 "추정 불가"로 표시합니다.

### RQ2: 풍향·거리·계절에 따라 유용한 관측소가 달라지는가

| 단계 | 하는 일 | 코드 | 관련 가설 |
|---|---|---|---|
| 1. 이웃을 위치로 나누기 | 목표 주변 50 km 안 이웃을 8방위 × 4거리대 = 32칸에 넣습니다 | `final/features.py --pairs` | – |
| 2. 기댄 정도 측정 | 별도 슬롯 진단 모델의 TreeSHAP를 측정소 단위로 집계해, 목표 × 이웃 × 계절 × 풍향 구간별 평균 \|SHAP\|를 냅니다 | `final/importance.py` | H2-1, H2-2 |
| 3. 풍상·풍하로 바꾸기 | 이웃의 방위(목표 기준)와 그 시각 풍향을 비교해, 이웃을 풍상·측면·풍하로 다시 나누고, 거리대·계절별로 풍상−풍하 기여 차이를 Wilcoxon으로 검정합니다 | `final/importance.py` (`wind_rel`, `upwind_test` → `upwind_test__*.csv`) | H2-1 |
| 4. 꼭 필요한지 확인 | SHAP 상위 측정소를 실제로 빼고 다시 예측해 ΔMAE를 봅니다 | `final/importance.py --top 5` | H2-4 |
| 5. 조건별 최적 선택 | 계절 × 풍향 × 밀도 조건마다 32칸 중 쓸 칸을 고르고(Optimized-K), 거리 기준(Nearest-K)·바람 기준(Wind-K)과 정확도를 비교합니다 | `final/s08_optimize.py`, `final/hypotheses.py jaccard`, `final/experiments.py --setting {nearest_k8, wind_k8, optimized_k8}` | H2-3, B-1 |
| 6. 그래프 구조로 다시 확인 | 바람 방향 그래프와 거리 그래프의 DCRNN을 비교합니다. 모델이 달라도 같은 결론이 나오는지 보는 단계입니다 | `final/experiments.py --model D --setting nearest_k8_windgraph` | D-1 |
| 7. 확인 | 2024 테스트에서 상위 측정소 목록과 조건별 선택이 유지되는지 봅니다 | 같은 명령 `--phase final` | – |

**답의 형태:**
- 계절별 그림 한 장: 풍상 기준 방위(가로) × 거리대(세로)에 평균 기여를 색으로 칠합니다. 풍상 칸이 진하고, 추운 계절에 먼 칸까지 진해지면 "달라진다"는 답입니다.
- 결정 하나: 조건별 선택(Optimized-K)이나 Wind-K가 비열등 이상이면, 지도 엔진은 시각마다 바람에 맞춰 이웃을 고릅니다. 아니면 Nearest-K로 고정합니다.

## 공통 규칙

- **사전 고정:** 가설·확인 방법·판정 기준·설정은 내부 개발 지점의 2023 holdout에서 정하고 2024 테스트 전에 고정합니다. 원안의 "2023 검증 결과를 보기 전에 고정"은 사전등록 설계 원칙이며 사전등록을 완료했다는 실적 주장이 아닙니다. 외부 평가 지점의 2023 정답으로 설정을 고르지 않고, 2024 테스트는 확인용으로 설정마다 한 번만 씁니다.
- **다중 비교:** 가설이 많으면 우연히 맞는 결과가 생깁니다. 같은 표 안의 검정에는 Holm 보정을 합니다.
- **기각도 결과로 남깁니다.** "그래프 구조는 도움이 되지 않았다"도 서비스 설계를 바꾸는 발견입니다.
- **신뢰구간:** 측정소를 동일하게 가중하고 비교 모델이 같은 7일 시간 블록을 공유해 재표집하는 부트스트랩 95% CI를 씁니다(`final/evaluate.py: compare`와 같은 방식). 고농도와 기상이 며칠씩 이어지는 점을 반영합니다.
- **판정 기준 표기:**

  | 표기 | 뜻 |
  |---|---|
  | 우세 | MAE 비율(대상/비교) CI 상한 < 1 |
  | 차이 없음 | CI가 1을 포함 |
  | 비열등 | CI 상한 ≤ 1.05 |
  | 열세 | CI 하한 > 1 |

- 모든 확인 방법은 `final/`의 모듈로 실행할 수 있습니다. 다른 모듈에 없는 판정표는 `final/hypotheses.py`가 만듭니다. 자체 점검은 `python -m final.test_alerts`, `python -m final.test_hypotheses`입니다(합성 자료).

---

## RQ1. 보지 못한 위치의 추정·예측 정확도

| ID | 가설 | 확인 방법 | 판정 기준 | 서비스에 주는 의미 |
|---|---|---|---|---|
| H1-1 (공간 확장) | 실제 미측정 지점을 흉내 낸 `matched` 시나리오의 오차는 고장 난 센서(`loso`)보다 크다. 오차는 최근접 측정소 거리에 따라 커진다 | 시나리오별 측정소 동일 가중 MAE, 거리 구간별 MAE 곡선과 기울기(`unmonitored.error_distance`, `degradation`) | MAE(matched)/MAE(loso) CI 하한 > 1, 기울기 CI 하한 > 0 | 주 성능은 LOSO로 보고하고 `matched`는 미측정 공간의 추가 민감도 분석으로 구분합니다. 기울기는 거리별 신뢰도 표시의 확장 근거가 됩니다 |
| H1-2 | 학습 모델(B)은 공간 보간(A: IDW·크리깅)보다 미측정 지점에서 정확하다. 그 차이는 측정소에서 먼 곳일수록 커진다 | `matched`에서 B/A MAE 비율, 거리 구간별 비율 | 전체 B/A 우세, 먼 구간(>10 km)의 비율이 가까운 구간보다 작음 | 지도 엔진에 B를 쓰는 근거가 됩니다. 기각되면 계산이 싼 A로 충분합니다 |
| H1-3 | 예측구간(분위수 + conformal)은 미측정 지점에서도 80% 포함률을 유지하고, 측정소에서 멀수록 넓어진다 | 거리 구간별 PICP·구간 폭(`hypotheses.py coverage`) | 모든 거리 구간에서 PICP 0.75–0.85, 구간 폭이 거리에 따라 증가 | 지지되면 "불확실성" 레이어와 팝업의 80% 구간을 그대로 보여 줍니다. 포함률이 무너지는 거리부터는 "추정 불가"로 바꿉니다 |
| H1-4 | 공간 추정의 이점은 예측 시간이 길어질수록 줄어든다. 12시간 뒤에는 공간 지속(지금 추정값 유지)과 차이가 작다 | 예측 시간별 B/공간 지속 MAE 비율 | h=0·3에서 우세, h=12에서 비율이 1에 가까워짐(h=0보다 큼) | 슬라이더의 미래 칸마다 "얼마나 믿을 만한가"를 범례에 적는 근거가 됩니다 |

## RQ2. 풍향·거리·계절에 따라 유용한 관측소가 달라지는가

"유용한 관측소"는 두 가지로 판정합니다.
1. 모델이 그 관측소에 기댄 정도: 측정소별 평균 |SHAP|
2. 그 관측소를 빼면 실제로 오차가 커지는 정도: 제거 검증 ΔMAE

| ID | 가설 | 확인 방법 | 판정 기준 | 서비스에 주는 의미 |
|---|---|---|---|---|
| H2-1 (풍향) | 같은 거리대에서 바람이 불어오는 쪽(풍상) 관측소의 기여가 반대쪽(풍하)보다 크다 | 목표 × 풍향 구간별 측정소 SHAP(`final/importance.py`), 이웃의 상대 방위를 풍상/풍하로 나눠 거리대별 비교 | 120개 목표의 풍상−풍하 차이 중앙값 > 0, Wilcoxon(Holm) p < 0.05 | 이웃 선택을 거리 기준에서 바람 기준(Wind-K)으로 바꾸는 근거가 됩니다. 팝업에 "주로 풍상 ○○ 측정소에 기댐" 설명을 붙일 수 있습니다 |
| H2-2 (거리) | 관측소 기여는 거리에 따라 줄지만, 줄어드는 속도는 추운 계절에 더 느리다(먼 관측소와 중국 권역의 기여가 커진다) | 목표·계절마다 측정소 \|SHAP\|를 거리에 회귀한 기울기를 구하고, 추운 계절과 따뜻한 계절을 목표별로 짝지어 비교(`hypotheses.py decay`). 원안의 s08 `china` 그룹 계절별 비교는 별도 확장 제안입니다. 현재 s08은 국내 칸만 선택·dropout하므로 이 국외 분석이 구현됐다고 해석하지 않습니다 | 추운 계절 기울기가 더 완만한 목표가 과반, Wilcoxon p < 0.05 | 계절에 따라 이웃 반경이나 중국 자료 사용을 달리하는 근거가 됩니다 |
| H2-3 (계절·조건) | 계절 × 풍향 조건마다 최적 칸 조합이 다르다. 조건별 선택(Optimized-K)은 고정 선택(Nearest-K)보다 같거나 낫다 | 밀도대가 같은 조건쌍끼리 선택 칸의 Jaccard(`hypotheses.py jaccard`, 입력은 s08의 `optimal_groups.parquet`), Optimized-K/Nearest-K MAE 비율(`evaluate.compare`) | 조건 간 선택 칸의 Jaccard < 0.7인 조건쌍이 과반, MAE 비율 비열등 | 지지되면 지도 엔진에서 시각마다 조건별 이웃을 고릅니다. 기각되면 고정 선택으로 단순하게 유지합니다 |
| H2-4 (대체 가능성) | SHAP 상위 관측소 중 상당수는 빼도 오차가 거의 늘지 않는다. 기댄다고 해서 꼭 필요한 것은 아니다 | 제거 검증(`importance.py --top 5`): 상위 측정소를 뺀 ΔMAE | 상위 5곳 중 ΔMAE CI가 0을 포함하는 비율 ≥ 50% | 실시간으로 일부 측정소가 빠져도 지도가 버티는지 판단합니다. 대체 불가능한 측정소 목록은 "핵심 측정소" 결측 경고에 씁니다 |

---

## 모델별 가설

각 모델이 깔고 있는 가정을 기본 가설로 하나, 서비스 운영에 직접 쓰이는 가설로 하나씩 둡니다.

### 기본 가설

| ID | 모델 | 깔고 있는 가정 | 가설 | 확인 방법 | 판정 기준 | 서비스에 주는 의미 | RQ |
|---|---|---|---|---|---|---|---|
| A-1 | A: IDW·크리깅 | 농도가 공간적으로 매끄러워 가까운 측정소만으로 충분하다 | A의 오차는 거리에 따라 가장 가파르게 커지고, 측정소가 듬성한 곳·해안·산지에서 크게 나빠진다. 크리깅이 IDW보다 나은 경우는 상관 거리가 측정소 간격보다 긴 계절뿐이다 | 모델별 오차–거리 기울기, 버퍼 반경별 성능 저하, 밀도·지역별 분해, 계절별 크리깅/IDW 비율 | A의 기울기가 B보다 큼(CI 비겹침), 크리깅 우세는 한 계절에서만 | "신뢰도 낮음" 경고 거리와 격자 범위를 근거 있게 정합니다. 촘촘한 도시에서 A가 B만큼 맞으면 클릭 즉석 추정에 A를 써서 응답을 빠르게 합니다 | RQ1 |
| A-2 | A: SARIMA+IDW | 이웃 측정소의 시간 패턴이 미래를 말해 준다 | 3시간 뒤까지는 공간 지속을 이기지만, 12시간 뒤에는 이점이 사라진다 | 예측 시간별 SARIMA+IDW/공간 지속 MAE 비율 | h=3 우세, h=12 차이 없음 또는 열세 | 슬라이더의 +3·+6·+12시간 칸마다 쓸 모델을 정합니다. 어떤 모델도 지속 예측을 못 이기는 시간대는 지도에서 빼거나 "참고용"으로 표시합니다 | RQ1 |
| B-1 | B: LightGBM | 이웃과 목표의 관계가 기상에 따라 달라진다(비선형 상호작용) | A 대비 이득이 서풍·추운 계절·고농도 시각에 몰린다. Wind-K가 Nearest-K를 이기는 것도 그 조건에서다 | 조건별 B/A 이득과 CI(`network.conditions`와 같은 조건), 조건별 Wind-K/Nearest-K 비율 | 조건별 이득 차이가 CI 밖, Wind-K 우세가 해당 조건에서만 | 지도 엔진의 이웃 선택 방식(지금 Nearest-K 고정)을 결과로 정합니다 | RQ2 |
| C-1 | C: GCN-GRU | 학습된 공간 연결과 시간 기억이 전파를 잡는다 | 지금 농도(h=0)에서는 B와 차이가 없고, 예측 시간이 길수록(6·12시간) 이득이 커진다 | 예측 시간별 C/B MAE 비율 | h=0 차이 없음, h=12 우세 | 지지되면 "현재는 B, +6·+12시간은 C"로 나눠 씁니다(모델 교체 구조가 이미 있음). 기각되면 B 하나로 유지해 배치 비용을 아낍니다 | RQ1 |
| D-1 | D: DCRNN | 수송은 방향이 있는 확산이다 | 바람 방향 그래프가 거리 그래프보다 낫고, 그 차이는 중국발 유입 사례와 긴 예측 시간에서 커진다 | `nearest_k8_windgraph` 대 `nearest_k8`(D), 유입 조건(서풍·추운 계절·중국 권역 고농도)별 비율 | 유입 조건 h=12에서 바람 그래프 우세 | 지지되면 "국외 유입 가능성" 표시의 근거가 됩니다. 기각되면 계산이 비싼 그래프 모델을 서비스에서 뺍니다 | RQ2 |

### 서비스 운영 가설

| ID | 모델 | 가설 | 확인 방법 | 판정 기준 | 서비스에 주는 의미 | RQ |
|---|---|---|---|---|---|---|
| A-3 | A: IDW·크리깅 | 미측정 지점의 오차는 모델을 돌리지 않아도 측정소 배치만으로 예측할 수 있다. 배치는 최근접 거리, 20 km 안 측정소 수, 8방위 중 빈 방향 수로 본다 | `matched`·버퍼 시나리오의 지점별 h=0 MAE(로그)를 배치 지표로 선형 회귀. 평가 대상 폴드로 나눠 학습·평가하고 최근접 거리 하나만 쓸 때와 순위상관 비교(`hypotheses.py geometry`) | 순위상관 차이(배치 지표 − 거리 하나)의 측정소 부트스트랩 CI 하한 > 0 | 격자 칸마다 "예상 오차"를 미리 계산해 신뢰도 지도로 보여 줍니다. "30 km 넘으면 경고" 같은 일괄 기준을 칸별 기준으로 바꿉니다 | RQ1 |
| B-2 | B: LightGBM | 2021–2023으로 학습한 모델은 2024년에도 재학습 없이 성능을 유지한다. 단, 측정망이 바뀐 지역(2024년에 자료가 크게 줄어든 입력 측정소 주변)에서는 떨어진다 | 2024년 측정소 동일 가중 월별 MAE의 추세 기울기(측정소 부트스트랩 CI)와 MAE(2024)/MAE(2023)을, 2024년 자료 비율이 2023년보다 20%p 넘게 떨어진 입력 측정소 20 km 안의 평가 대상과 나머지로 나눠 계산(`hypotheses.py trend`). 원안의 입력 12곳·평가 대상 36곳은 과거 cohort의 기록이며 현재 고정 cohort에서는 재산출해야 합니다. 좌표가 바뀐 측정소는 처음부터 입력이 아니라서 이 정의에 쓰지 않습니다 | 나머지 지역의 기울기 CI가 0 포함, 측정망 변경 주변만 MAE 비율이 더 큼 | 실시간 서비스(2단계)의 재학습 주기와, 측정망 변경 지역만 재학습·경고하는 규칙을 정합니다 | RQ1 |
| C-2 | C: GCN-GRU | 실시간으로 일부 측정소 자료가 늦게 들어와도 C는 B보다 덜 무너진다. 시간 기억이 빈 값을 메우기 때문이다 | 평가 때 국내 입력 측정소의 10·30%를 무작위로 빼는 시나리오 `drop10`, `drop30`(반복은 `drop30_1`, `drop30_2` …, 시드 고정)으로 C와 B를 예측하고, [MAE(C drop)/MAE(C loso)] / [MAE(B drop)/MAE(B loso)]를 7일 블록 부트스트랩 CI와 함께 계산(`hypotheses.py dropout`). 빠지는 측정소는 1년 내내 같습니다(시각마다 바뀌는 결측은 아직 지원하지 않음) | C의 저하 폭/B의 저하 폭 CI 상한 < 1 | 지지되면 자료가 불완전한 시각에 C로 바꿔 씁니다. 기각되면 결측 측정소 비율에 따른 "자료 지연" 표시 기준을 정합니다 | RQ1 |
| D-2 | D: DCRNN | 바람 방향 그래프의 DCRNN은 고농도 시작 시점을 B보다 먼저 잡는다(경보 선행 시간이 길다) | 고농도(≥76) 사례별 시작 시각을 정하고, 사례마다 경보를 낸 가장 긴 예측 시간(선행 시간)과 시작 시각의 예측 시간별 적중률 비교(`final/alerts.py --lead-compare D파일 B파일 --tune-on D검증 B검증`, `onsets__*.csv`). 경보 임계는 2023년에 모델별로 맞춘 값만 씁니다. 늘 경보를 내는 모델은 선행 시간이 길어지므로, 같은 출력의 모델별 오경보율(FAR)을 함께 봅니다 | 선행 시간 평균 차이(D−B)의 7일 블록 부트스트랩 CI 하한 > 0, 그리고 D의 E76 오경보율이 B보다 높지 않음 | "+6시간 주의보 가능" 목록은 선행 시간이 긴 모델로, 평소 농도 지도는 B로 나눠 쓰는 근거가 됩니다 | RQ1 |

### 공통 가설

| ID | 가설 | 확인 방법 | 판정 기준 | 서비스에 주는 의미 |
|---|---|---|---|---|
| X-1 (경보) | 평균 오차가 비슷한 모델끼리도 고농도 탐지력은 다르다 | 모델별 E76·주의보(ADV)의 PR-AUC, 적중률, 오경보율(`final/alerts.py`, 기준선은 2023에서 선택) | MAE 비율은 비열등인데 PR-AUC 차이 CI가 0을 포함하지 않는 모델 쌍이 존재 | 경보 레이어를 그릴 모델과 범례에 적을 적중률·오경보율을 정합니다. 평균 지도와 경보 지도의 모델이 달라도 됩니다 |

---

## 확장 분석 실행 예시 (과거 fold·matched 원안)

다음 명령은 원안의 재현·확장 참고용이며 현재 주 평가의 실행 순서가 아닙니다. 엄격한 LOSO, 내부 2023 설정 선택, 공통 `cells` 표현을 쓰는 현재 명령은 [인계 문서](EXPERIMENT_HANDOFF.md)와 [파이프라인](../final/PIPELINE.md)을 먼저 확인합니다.

1. 기상: `python -m final.s03_met`
2. 2023 검증 예측. 모델 × 설정 × 시나리오(`loso`, `matched`, `buffer5/10/20/50`, C·B는 `drop10`·`drop30`도)로 돌립니다.

   ```bash
   python -m final.experiments --model A --setting nearest_k8 --scheme fold --phase val --scenario matched
   python -m final.experiments --model B --setting nearest_k8 --scheme fold --phase val --scenario matched
   python -m final.experiments --model B --setting wind_k8 --scheme fold --phase val --scenario matched
   python -m final.experiments --model C --setting nearest_k8 --scheme fold --phase val --scenario matched
   python -m final.experiments --model D --setting nearest_k8_windgraph --scheme fold --phase val --scenario matched
   python -m final.unmonitored intervals --setting nearest_k8 --scheme fold --scenario matched --phase val
   python -m final.importance --setting nearest_k8 --scheme fold --top 5
   python -m final.s08_optimize
   python -m final.hypotheses jaccard
   python -m final.hypotheses decay results/final/importance_by_station__nearest_k8__fold.parquet
   python -m final.hypotheses coverage results/final/intervals/B_quantile__nearest_k8__fold__matched__val.parquet
   python -m final.hypotheses geometry results/final/predictions/A__nearest_k8__fold__val__matched.parquet results/final/predictions/A__nearest_k8__fold__val__buffer10.parquet --model A_idw
   python -m final.hypotheses dropout results/final/predictions/C__nearest_k8__fold__val__loso.parquet results/final/predictions/C__nearest_k8__fold__val__drop30.parquet results/final/predictions/B__nearest_k8__fold__val__loso.parquet results/final/predictions/B__nearest_k8__fold__val__drop30.parquet
   python -m final.alerts results/final/predictions/*__val__matched.parquet
python -m final.alerts results/final/predictions/D__nearest_k8_windgraph__fold__val__matched.parquet results/final/predictions/B__nearest_k8__fold__val__matched.parquet --lead-compare --tune-on results/final/predictions/D__nearest_k8_windgraph__fold__val__matched.parquet results/final/predictions/B__nearest_k8__fold__val__matched.parquet   # 2023 안에서 맞추고 보는 값이라 참고용; 판정은 2024(final) 파일로
python -m final.experiments --model C --setting nearest_k8 --scheme fold --phase val --scenario drop30
python -m final.experiments --model B --setting nearest_k8 --scheme fold --phase val --scenario drop30
   ```

3. 가설별 판정표를 만들고(`docs/hypotheses-results.md`), 서비스 설계에 반영할 결정을 적습니다.
4. 2024 테스트: 같은 명령을 `--phase final`로 한 번 실행해 판정이 유지되는지 확인합니다.

원안 작성 당시에는 C·D 코드를 작성한 뒤 실제 자료 학습을 먼저 확인하도록 계획했습니다. 이후의 과거 진단은 [수정 기록](fix-list.md)에 보존되어 있습니다. 이 기록은 현재 코드로 전국 재학습을 마쳤거나 C-1·C-2·D-1·D-2를 새로 판정했다는 뜻이 아닙니다. 현재 수정 검증 범위는 [검증 기록](../final/VALIDATION_20261206.json)을 확인합니다.
