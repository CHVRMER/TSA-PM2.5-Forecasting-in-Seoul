# Final: 미관측 지점 PM₂.₅ 시공간 추정 파이프라인

기상 조건 기반 관측소 선택을 이용해, 측정소가 없거나 고장 난 지점의 PM₂.₅를 주변 관측망·기상·지형으로 추정합니다(h=0). 3·6·12시간 뒤 농도도 예측합니다.
중간 발표(서울 중구 예측) 코드는 `intermediate` 브랜치에 그대로 있습니다.

> 상태: 설계대로 구현한 1차 코드입니다. 실제 데이터로 확인한 것과 아직 확인하지 않은 것은 맨 아래에 따로 적었습니다.

## 실행 순서

```bash
export TSA_DATA=/path/to/data_v5            # Dataset/, Model/ 이 있는 폴더
python -m final.s01_data                    # ① PM2.5 패널 + 측정소 마스터(입력 후보·평가 대상 120곳·폴드)
python -m final.s04_terrain                 # ⑤-3 지형(선택). 해안 정보가 있으면 평가 대상을 다시 층화 추출
python -m final.s03_met --inventory FILE    # GDAS1 변수 이름·강수 누적 구간 확인
python -m final.s03_met                     # ④ GDAS1 + ASOS 잔차 보정 → met_at_station.parquet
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
| `s03_met.py` | ④ | GDAS1 ARL 직접 해독, 측정소 좌표 쌍선형 보간, ASOS 잔차 IDW 보정(목표 1 km 이내 ASOS 제외), ASOS-LOSO 검증 |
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
| SARIMA+IDW, s08 최적화, 지형, 기상 | 아직 실행하지 않음. GDAS1·전국 ASOS·DEM·WorldCover가 아직 없음 |
