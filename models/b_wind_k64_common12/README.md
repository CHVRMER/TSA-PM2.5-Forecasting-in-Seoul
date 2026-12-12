# B (LightGBM) Wind-K64 — 12곳 공통 LOSO 모델

팀원 누구나 재학습 없이 같은 예측을 얻도록 저장한 모델입니다.

## 설정
- 모델 B (`final/model_b.py`의 `PARAMS`), 설정 `wind_k64`, scheme `common`, scenario `loso`, seed 11, h = 0, 3, 6, 12 (지평마다 모델 1개)
- 대상: 12곳 공통 평가 측정소 (`final/common_protocol.DEFAULT_TARGETS`)
- `val/`: 2021–22 학습 → 2023 예측. 내부 검증으로 정한 rounds를 사용합니다 (h0 1329, h3 1188, h6 874, h12 214).
- `final/`: 2021–23 재학습 → 2024 예측. rounds ×1.1을 사용합니다 (h0 1461, h3 1306, h6 961, h12 235).

## 파일 (`val/`, `final/` 공통)
| 파일 | 내용 |
|---|---|
| `booster_h{h}.txt` | LightGBM 모델 |
| `meta.json` | 피처 열 순서, 범주 수준, rounds, 학습 행 수, 파라미터, LightGBM 버전 |
| `inputs.parquet` | 예측에 쓴 입력 행(피처 287개)과 실측 `y_h{h}` |
| `predictions.parquet` | 이 모델의 예측 (`station_key, time_kst, h, y_hat`) |
| `reference_predictions.parquet` | 원래 Modal 실행의 예측 (모델이 저장되지 않았던 실행) |
| `check.json` | 원래 실행과의 차이 요약 |

## 사용법
```
pip install lightgbm==4.7.0 pandas pyarrow
python scripts/predict_b_wind_k64.py --phase final
python scripts/predict_b_wind_k64.py --phase val
```
실행하면 `predictions.parquet`와 완전히 같은지(차이 0) 검사하고, 지평별 측정소 평균 MAE를 출력합니다.
다른 입력을 쓰려면 `--inputs my.parquet --out my_pred.parquet`를 지정합니다. 입력 열은 `final.data.eval_table`에 `FeatureStore("wind", 64)`를 적용해 만듭니다.

## 원래 실행과의 차이
원래 Modal 실행은 모델 파일을 저장하지 않았습니다. 그래서 같은 데이터·rounds·seed로 RunPod(16코어)에서 다시 학습했습니다(`scripts/export_b_wind_k64.py`).
멀티스레드 LightGBM은 코어 수가 다르면 결과가 조금 달라집니다. 행 단위 차이는 평균 0.48(final)·0.55(val) µg/m³입니다.
측정소 평균 MAE 차이는 지평마다 0.04 이하입니다.

| 지평 | final 이 모델 | final 원래 | val 이 모델 | val 원래 |
|---|---|---|---|---|
| h0 | 3.601 | 3.605 | 3.920 | 3.904 |
| h3 | 4.301 | 4.305 | 4.732 | 4.701 |
| h6 | 5.170 | 5.177 | 5.652 | 5.655 |
| h12 | 6.281 | 6.243 | 6.802 | 6.798 |

보고서의 수치는 원래 실행 기준입니다. 이 모델로 새로 분석할 때는 `predictions.parquet`를 기준으로 쓰면 팀원 모두 같은 값을 얻습니다.
