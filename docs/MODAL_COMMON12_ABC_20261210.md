# A·B·C 12곳 공통 방식 결과 (Modal, 2026-12-10)

D 공통 실험(`6f5660b`)과 같은 프로토콜로 A·B·C를 돌린 결과다.

- 평가 지점: 12곳 (`final/common_protocol.py` DEFAULT_TARGETS). 학습 라벨과 PM 이웃에서는 12곳을 모두 빼고, 평가할 때는 현재 목표만 뺀다.
- 설정: full, nearest_k32·k64, wind_k32·k64. seed 11, h = 0/3/6/12.
- 기간: 2021–22 학습 → 2023 val, 2021–23 재학습 → 2024 final.
- 12곳은 목적 표집이므로 전국 성능으로 일반화하지 않는다.

## 코드 변경
- `final/experiments.py`: `scheme="common"`을 D만이 아니라 모든 모델에 허용한다(`scenario="loso"` 조건은 유지). 학습과 평가 내용은 바뀌지 않는다.
- `scripts/modal_c.py`: Modal 실행 스크립트.
  - 진입점: `common`(C, GPU), `common_ab`(A·B, CPU), `a_extended`(크리깅·SARIMA), `common_c_opt`(C Optimized, 지평마다 GPU 1대), `d_opt`(D Optimized 측정용).
  - 결과는 볼륨의 `results_common12/`에 저장한다.
- `scripts/summarize_common12.py`: 점수표와 짝비교 비율(관측소 블록 부트스트랩 95% CI)을 만든다.

## 2024 final, 관측소 동일 가중 MAE (µg/m³)
| 모델 | 설정 | h0 | h3 | h6 | h12 |
|---|---|---|---|---|---|
| A IDW / persistence | full | 3.78 | 4.78 | 5.79 | 7.07 |
| A 크리깅 / SARIMA+IDW | wind_k64 | 3.64 | 4.67 | 5.51 | 6.47 |
| B LightGBM | full | 3.67 | 4.31 | 5.19 | 6.29 |
| B LightGBM | nearest_k32 | 3.65 | 4.34 | 5.28 | 6.33 |
| B LightGBM | nearest_k64 | 3.63 | 4.29 | 5.24 | 6.29 |
| B LightGBM | wind_k32 | 3.64 | 4.33 | 5.26 | 6.31 |
| **B LightGBM** | **wind_k64** | **3.61** | **4.31** | **5.18** | **6.24** |
| C GCN-GRU | full | 3.93 | 4.66 | 5.37 | 6.28 |
| C GCN-GRU | nearest_k32 | 3.91 | 4.67 | 5.39 | 6.29 |
| C GCN-GRU | nearest_k64 | 3.87 | 4.64 | 5.40 | 6.29 |
| C GCN-GRU | wind_k32 | 3.95 | 4.70 | 5.42 | 6.32 |
| **C GCN-GRU** | **wind_k64** | **3.85** | **4.63** | **5.33** | **6.23** |

A 크리깅과 SARIMA는 이웃을 고른 4개 설정에서만 돌렸고, 4개 설정의 차이는 ±0.01 이내다.

## 짝비교 MAE 비율, 2024 final, wind_k64 (95% CI)
| 비교 | h0 | h3 | h6 | h12 |
|---|---|---|---|---|
| B / A 단순 (IDW·persistence) | 0.95 (0.87–1.03) | **0.90 (0.85–0.95)** | **0.89 (0.84–0.95)** | **0.88 (0.84–0.93)** |
| B / A 최선 (크리깅·SARIMA) | 0.99 (0.91–1.07) | **0.92 (0.87–0.97)** | **0.94 (0.89–0.99)** | 0.97 (0.91–1.02) |
| C / A 단순 | 1.02 (0.94–1.11) | 0.97 (0.91–1.04) | **0.92 (0.87–0.98)** | **0.88 (0.83–0.94)** |
| C / A 최선 | 1.06 (0.97–1.17) | 0.99 (0.93–1.07) | 0.97 (0.91–1.04) | 0.97 (0.90–1.05) |
| C / B | 1.07 (1.01–1.14) | 1.08 (1.03–1.13) | 1.03 (0.99–1.08) | 1.00 (0.96–1.05) |

굵은 글씨는 CI 전체가 1보다 작은 경우다. 다른 설정의 비율도 거의 같다(`results/modal_common12/summary/ratios.csv`).

## 해석
- **B가 h0–h6에서 가장 좋다.**
  - 단순 기준선보다 h3–h12에서 10–12% 낫다.
  - 크리깅·SARIMA보다는 h3과 h6에서만 유의하게 낫다.
- **C는 B를 이기지 못한다.** h0와 h3에서는 유의하게 나쁘고, h12에서는 B와 같다.
- **설정 차이는 작다.** 두 모델 모두 wind_k64가 가장 좋지만 다른 설정과의 차이는 1–2% 수준이다. 이웃 선택 정책 사이의 짝비교는 아직 하지 않았다.
- **고농도 탐지:** SARIMA는 평균으로 돌아가는 성질 때문에 h12 CSI(≥36)가 0.01로 경보에 쓸 수 없다. B와 C의 wind_k64 h12 CSI는 0.26과 0.24다.

## Optimized-K (2026-12-10 추가)
Jeannaa의 s08 규칙(`handoff/lightgbm_20261210/s08/`)을 그대로 썼다.
- 12곳은 s08 학습·검증에 들어가지 않았다(평가 120곳 전체가 제외 목록에 있음).
- s08 내부 분할(학습 307 / 2023 검증 77)이 12곳 공통 방식의 내부 분할과 같다.
- B는 원래 지평별 학습이다. C는 팀 규칙대로 지평별 단일 출력 모델을 따로 학습했다(`focus_horizon`).
- A Optimized는 IDW·persistence만 있다(크리깅·SARIMA 없음).

### 관측소 동일 가중 MAE (µg/m³)
| 모델 / 설정 | 2023 val h0 | h3 | h6 | h12 | 2024 final h0 | h3 | h6 | h12 |
|---|---|---|---|---|---|---|---|---|
| B wind_k64 | 3.90 | 4.70 | 5.66 | 6.80 | **3.61** | **4.30** | **5.18** | **6.24** |
| B optimized_k64 | 4.07 | 5.00 | 5.96 | 7.13 | 3.83 | 4.64 | 5.47 | 6.65 |
| B optimized_k32 | 4.04 | 5.00 | 6.01 | 7.12 | 3.81 | 4.65 | 5.52 | 6.70 |
| C wind_k64 | 4.20 | 5.16 | 6.05 | 7.15 | 3.85 | 4.63 | 5.33 | 6.23 |
| C optimized_k64 | 4.37 | 5.26 | 6.32 | 8.30 | 3.98 | 4.72 | 5.56 | 7.01 |
| C optimized_k32 | 4.32 | 5.25 | 6.43 | 8.35 | 4.02 | 4.72 | 5.47 | 6.93 |

### 짝비교 MAE 비율, 2024 final, Optimized / Wind-K64 (95% CI)
| 비교 | h0 | h3 | h6 | h12 |
|---|---|---|---|---|
| B opt_k64 | 1.06 (1.03–1.10) | 1.08 (1.05–1.11) | 1.06 (1.03–1.08) | 1.07 (1.04–1.10) |
| B opt_k32 | 1.06 (1.03–1.09) | 1.08 (1.05–1.12) | 1.07 (1.04–1.09) | 1.07 (1.05–1.10) |
| C opt_k64 | 1.04 (0.98–1.09) | 1.02 (0.95–1.10) | 1.04 (0.98–1.11) | 1.13 (1.07–1.19) |
| C opt_k32 | 1.04 (0.98–1.13) | 1.02 (0.95–1.10) | 1.03 (0.97–1.08) | 1.11 (1.06–1.17) |

- 2023 val에서도 Optimized가 Wind-K64보다 나쁘므로, 2023 기준으로 골라도 Optimized는 선택되지 않는다.
- B는 학습 방식이 같으므로 차이는 선택 규칙 자체다. s08의 칸 제한(대리 모델과 드롭아웃 근사로 고름)이 실제 재학습에서는 정보를 잃게 만든 것으로 보인다.
- C는 학습 방식(지평별 단일 출력)도 함께 바뀌었으므로 방법 조합 전체의 비교다. h12에서만 유의하게 나쁘다.
- 실행: A·B는 jdi030128 CPU(B는 설정당 val 76–83분, final 23–24분), C는 jeondain77 L40S 8대(지평당 val 45–76분, final 4–18분).
- D Optimized는 Modal에서 측정해 보니(L40S, epoch당 8–11분) 8단위 약 $43–85로 예산을 넘어 RunPod(RTX 4090 2장)에서 돌리는 중이다.

## 실행 시간과 비용 (Modal, 추정)
| 모델 | 자원 | 시간 |
|---|---|---|
| C | L40S 4대 + L4 1대, 설정마다 1대 | val 43–91분, final 4–27분 |
| B | CPU 8코어·32 GB, 설정마다 1대 | 설정당 약 1–1.5시간. 첫 특징 캐시 생성에 30–56분, 이후 지평당 4–12분. 강제 교체 3회 |
| A | CPU | 설정당 1분 이하. SARIMA는 2코어 174개 묶음, 묶음당 약 5분 |

- Modal 이번 달 사용(청구서 기준): jdi030128 $31.21(무료 크레딧 $30 초과분 $1.21 청구), jeondain77 $26.91. Optimized와 D 측정이 포함된 금액이다.

## 재현
```
modal run --detach scripts/modal_c.py::common       # C
modal run --detach scripts/modal_c.py::common_ab    # A, B
modal run --detach scripts/modal_c.py::a_extended   # 크리깅, SARIMA
modal run --detach scripts/modal_c.py::common_ab --settings optimized_k64,optimized_k32   # A, B Optimized (s08 파일을 results_common12/에 먼저 올림)
modal run --detach scripts/modal_c.py::common_c_opt # C Optimized
modal volume get tsa-c results_common12/predictions results/modal_common12/jdi
TSA_WORK=work/asos_final_v3 python scripts/summarize_common12.py
```

## 남은 것
- D Optimized(RunPod) 결과가 나오면 A·B·C·D 비교표에 넣는다.
- 이웃 선택 정책끼리의 짝비교, 조건별 분석, 경보 평가(`alerts.py`).
