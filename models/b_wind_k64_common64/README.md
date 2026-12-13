# B (LightGBM) Wind-K64 — 64곳 공통 LOSO 모델

팀원 누구나 재학습 없이 같은 예측을 얻도록 저장한 모델입니다.

## 설정
- 모델 B(`final/model_b.py`의 `PARAMS`)를 씁니다. 설정은 `wind_k64`, scheme `common`, scenario `loso`, seed 11이고, h = 0, 3, 6, 12마다 모델이 1개씩 있습니다.
- 평가 대상은 64곳입니다(`final/common_protocol.TARGETS64`, 명부 `cohorts/targets64_v3/`). v2 명부에서 속초 금호동(KR:632461)을 빼고 강릉 옥천동(KR:632132)을 넣었습니다.
- 64곳 모두 학습과 내부 검증에서 뺐습니다. 학습에는 측정소 440곳을 씁니다.
- `final/`은 2021–23년으로 학습하고 2024년을 예측합니다.
  - rounds는 2023 val 단계에서 내부 검증으로 정한 값에 ×1.1을 곱한 것입니다. h0 1226, h3 1277, h6 607, h12 364입니다.
- val 단계는 모델 파일을 저장하지 않았습니다.

## 파일
| 파일 | 내용 |
|---|---|
| `booster_h{h}.txt` | LightGBM 모델 |
| `meta.json` | 피처 열 순서, 범주 수준, rounds, 학습 행 수, 파라미터, LightGBM 버전, 대상 64곳 |
| `inputs.parquet` | 예측에 쓴 입력 행(64곳 × 2024년 3시간 간격)과 실측값 `y_h{h}` |
| `predictions.parquet` | 이 모델의 예측(`station_key, time_kst, h, y_hat`) |

## 사용법
```
pip install lightgbm==4.7.0 pandas pyarrow
python scripts/predict_b_wind_k64.py --targets 64
```
- 실행하면 `predictions.parquet`와 완전히 같은지 검사하고(차이 0), 지평별 측정소 평균 MAE를 출력합니다.
  - 출력값은 h0 4.049, h3 4.660, h6 5.499, h12 6.541입니다.
- 이 모델 파일은 학습 실행이 끝날 때 함께 저장한 것입니다(`scripts/run_b_save.py`). 그래서 12곳 모델과 달리 원래 실행과의 차이가 없습니다.
- 결과 분석은 `docs/RESULTS_COMMON64_20261213.md`에 있습니다.
