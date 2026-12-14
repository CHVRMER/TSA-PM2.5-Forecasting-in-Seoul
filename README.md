**Common12 최종 발표용 성능표:** [2024 test 공통 사례의 전체 비교표·MAE·RMSE·MBE·각주와 검증 기록](analysis/common12_model_comparison_20261214/README.md)을 확인해 주세요. 이전 자체 유효 표본 기반 게시표를 교체했으며, 현재 Common64 로컬 R1 심층 분석과 구분합니다.

**SHAP 계절 대비 보정 완료:** [공통 지점 기준 비교·신뢰구간과 재현](analysis/targets64_shap_20261213/local_R1/common_sites/README.md)을 확인해 주세요. 기존 모델·예측·SHAP 원표는 보존하고, 각 계절쌍의 공통 지점을 고정했습니다. 수정 전 표·보고서도 별도 이력으로 제공합니다.

**로컬 R1 세 실험 완료 결과:** [지역·계절·지평 / 피처 제거 / 국내외 불균형 종합](analysis/local_r1_common64/README.md)을 확인해 주세요. 현재 R1의 원표·그림·검산·재현 코드를 함께 제공합니다. 과거 팀원 모델의 결과는 별도 이력으로 보존합니다.

**공동 실험의 필수 통제:** [검증 분할·체크포인트·입력·학습·평가 통제 규칙](docs/EXPERIMENT_CONTROLS_COMMON64_R1_20261213.md)을 팀원과 AI가 실행 전에 확인해 주세요.

**2026-12-13 Common64 기준 모델 교체:** 이후 64곳 LightGBM Wind-K64 성능·SHAP·피처 제거·불균형 분석은 **피처 제거 실험과 내부 검증 분할이 동일한 로컬 R1**을 사용합니다. 기존 팀원 64곳 모델 파일을 교체했으며 최종 모델 4개, 검증 선택·체크포인트, 실제 입력·예측·분할을 함께 제공합니다. [모델과 재현 명령](models/b_wind_k64_common64/README.md), [실행 계약·성과·과거 결과 구분](docs/LIGHTGBM_COMMON64_LOCAL_R1_20261213.md)을 우선 확인해 주세요. 기본 추론은 `python scripts/predict_b_wind_k64.py --targets 64 --verify-only`입니다. 기존 12곳 모델과 팀원 실행의 분석 결과는 과거 기록으로 보존하며 현재 R1 결과와 혼용하지 않습니다.

# 센서가 없는 지점의 PM₂.₅ 추정·예측

**LightGBM 완료 기록과 서버 재개:** [2026-12-10 인수인계](handoff/lightgbm_20261210/README.md). s08·A 검증 완료, B Local-Full 부분 완료 기록과 입력 복원 방법을 제공합니다.

현재 DCRNN 주 실험은 **강동구 포함 12개 미학습 지점에 대한 공통 모델 평가**입니다. Full·Nearest-K·Wind-K의 K64·K32 validation/2024 재평가를 완료했습니다. [원본 결과·비교표·극단 예측 진단](results/dcrnn_common12_20261210/README.md)과 [Optimized-K 팀원 실행 안내](docs/DCRNN_OPTIMIZED_HANDOFF_20261210.md)를 제공합니다. Optimized는 지평별 독립 모델이며 기존 공동 4출력 모델과 구분합니다. 기존 전국 LOSO 전체 실행은 미완료입니다. [세 가지 확정 변경](docs/EXPERIMENT_CHANGES_20261208.md)에서 **12곳 선정·내부 검증 효율화·공통 모델 전환**의 근거와 코드를 확인하십시오. 새 실행은 `scripts/run_dcrnn_common_sequence.py`이며 기존 LOSO/A·B·C 기본 진입점과 구분합니다.



**Team 06 · 시계열데이터분석및실습**

목표 지점에 **PM₂.₅·기상 센서가 모두 없는 상황**에서, 주변 관측망과 ASOS로 같은 시각 농도와 3·6·12시간 후 농도를 추정·예측합니다. 저장소 이름은 이전 서울 예측 프로젝트에서 이어졌습니다.

**현재 실행 기준은 이 README → [팀·AI 인수인계](docs/EXPERIMENT_HANDOFF.md) → [상세 실험 계획](final/PIPELINE.md) 순서로 확인합니다.** [Git Bash 실행 방법](final/README.md), [고정 관측소 명부](cohorts/pre2024-station-cohort-v1/README.md), [검증 기록](final/VALIDATION_20261206.json)을 함께 제공합니다.

## 연구 질문과 기준선

1. 새로운 위치의 농도를 단순 공간 보간·지속 기준선보다 유용하게 추정·예측할 수 있는가?
2. 어느 방향·거리의 관측소가 어떤 바람·계절·예측 지평에서 도움이 되는가?
3. 관측소 선택·압축으로 오차와 계산량이 어떻게 달라지는가?

Optimized-K의 우월성이나 국내 자료의 충분성을 미리 전제하지 않습니다.

| 과제 | 정답 | 허용 입력 | 주 기준선 |
|---|---|---|---|
| 같은 시각 추정 h=0 | 목표 y(t) | 다른 PM 관측소·ASOS의 t 이하 자료 | 거리 IDW(t) |
| 미래 예측 h=3·6·12 | 목표 y(t+h) | 다른 관측소·ASOS의 t 이하 자료 | IDW(t)를 미래에도 유지하는 공간 지속 |

목표 자신의 현재·과거 PM₂.₅와 현지 기상 관측은 사용하지 않습니다. 미래 기상도 넣지 않습니다. 원점은 계산량을 고려해 3시간 간격이며 PM·ASOS 원자료는 시간별입니다. 원점과 정답 모두 해당 연도 안에 있어야 하므로 2025년 정답을 요구하지 않습니다.

## 현재 데이터와 고정 평가 대상

| 항목 | 현재 기준 |
|---|---|
| 국내 원자료 | 에어코리아 도시대기·교외대기·국가배경 573곳의 2021–2024 시간별 PM₂.₅, 원본 보존. 저장소의 [`datasets/pm25_2021_2024/`](datasets/pm25_2021_2024/README.md)에 포함 |
| 국내 입력 후보 | **504곳**. 2021–2022년 품질 80% 이상 + 2021–2023년 가용률 75% 이상 + 과거 좌표 기록 안정성 |
| 고정 평가 후보 명부 | **120곳**, 2021–2023년 정보로 권역×관측망 밀도 층화 추출 후 고정 |
| 현재 DCRNN 평가 지점 | 위 명부의 **12곳**: [선정 기준·목록](docs/EVALUATION_TARGETS_12_20261208.md). 입력 후보 504곳은 유지 |
| 기상 | 저장소에 포함한 [전국 ASOS 96곳 전처리 데이터](datasets/asos_national_2021_2024/README.md). 목표 1km 이내 ASOS 제외, 주변 유효 ASOS 보간 |
| 국외 보완 입력 | 중국 21곳(랴오닝 14·산둥 5·지린 2), 3권역 평균과 0·6·12·24시간 이력 |
| 보류 | GDAS1·HYSPLIT 신규 계산, ERA5 전환. 기존 서울 궤적은 보존 |
| 정적 지형 | 해안선·DEM·토지피복으로 계산한 측정소별 고도·기복·경사·도시/녹지 비율·해안 거리, [`datasets/station_static/`](datasets/station_static/README.md) |
| 선택적 확장 | 지도 서비스·예측구간·지속 사건 경보 |

**ASOS는 저장소를 복제하면 바로 사용할 수 있습니다.** 기본 경로는 `datasets/asos_national_2021_2024/`이며 별도 다운로드나 `TSA_ASOS` 설정이 필요하지 않습니다. `stations/ASOS_*.parquet` 96개와 `metadata_snapshot/stations.csv` 등을 포함합니다. 지점별 35,064행, 총 3,366,144행으로 2021-01-01 00시부터 2024-12-31 23시까지의 KST 시간별 자료이며 Parquet 용량은 약 148MB입니다. [데이터 설명](datasets/asos_national_2021_2024/README.md), [변수 사전](datasets/asos_national_2021_2024/DATA_DICTIONARY.md), [파일·해시 명세](datasets/asos_national_2021_2024/dataset_manifest.json)를 함께 제공합니다. **PM 원자료(국내 573곳·중국 원천 3종)도 `datasets/pm25_2021_2024/`에 포함되어 있어 `TSA_DATA` 없이 실행됩니다.** 다른 사본을 쓸 때만 `TSA_DATA`로 바꿉니다.

품질 플래그는 실제로 2021–2022년만 사용했음을 재현했습니다. 이전 좌표 플래그는 2024년까지 비교했으므로 교체했습니다. 새 좌표 비교는 2021–2023년과 고정 1m 허용오차를 사용합니다. **513 − 7 − 2 = 504곳**입니다. 연말 좌표 기록 차이는 실제 이전의 증거와 구분합니다.

고정 대상 120곳 중 산청읍·두암동·고산리·파도리는 2024년 좌표 기록에 차이가 있습니다. 사후 QC로 표시하며 이 정보로 평가 대상을 다시 뽑지 않습니다. [목록·해시·제외 사유](cohorts/pre2024-station-cohort-v1/README.md)를 공유합니다.

## 학습과 평가

- **현재 DCRNN 주 평가: 공통 모델.** 12곳을 학습 라벨·PM 이웃에서 모두 제외하고 나머지 국내 492곳으로 설정별 모델을 학습합니다. 평가에서는 현재 목표만 제외합니다. [계약과 근거](docs/DCRNN_COMMON_MODEL_20261208.md)를 따릅니다.
- **기존 LOSO/A·B·C 기본 실행:** 목표 s를 평가할 때 s의 전 기간 농도를 학습 라벨·이웃에서 제외합니다. 다른 국내 최대 503곳은 학습 지점 풀이 될 수 있으며 각 추정의 이웃은 별도로 선택합니다. 120곳을 동시에 가리는 방식은 아닙니다.
- **설정 선택:** 최종 평가 120곳과 별개인 개발 지점 안에 내부 공간 홀드아웃을 둡니다. 2021–2022년 학습, 내부 지점의 2023년 검증으로 설정·학습 횟수를 선택합니다.
- **최종 재학습:** 선택한 설정으로 2021–2023년을 학습하고 2024년을 평가합니다. 이미 검토한 연도이므로 고정 프로토콜의 재평가로 표현합니다.
- 외부 목표의 2023년 예측은 진단용입니다. 그 지점의 과거 정답으로 맞춤 설정을 고르지 않습니다.
- 공간 블록 5폴드는 주 실험에서 사용하지 않습니다. 기존 6묶음과 buffer/matched 시나리오는 다른 조건의 보완 실험입니다.

## 관측소 선택과 모델

| 선택 정책 | 동작 |
|---|---|
| Local-Full(50km), 코드 `full` | 국내 후보 반경 50km 내 허용 관측소 전체 |
| Nearest-K | 현재 유효한 관측소 중 가까운 최대 K곳 |
| Wind-K | 현재 ASOS 바람과 거리로 최대 K곳 선택, 약풍·바람 결측이면 거리순 |
| Optimized-K | 지평·계절·바람 조건별로 검증한 허용 방향×거리 칸에서 최대 K곳 |

주 LightGBM 비교는 모든 정책에 **같은 32칸 표현**을 사용합니다. 선택한 관측소만으로 농도 특징을 계산합니다. 개별 관측소 슬롯은 별도 표현 실험입니다. B의 K=8·반경 50km·약풍 1.5m/s·λ=1은 기존 설정이며 내부 2023년 검증에서 고정합니다. 현재 DCRNN 공통 모델 주 실험은 **K=64 → K=32** 순서로 비교하고 Local-Full(50km)은 한 번만 실행합니다.

| 모델 | 적용 |
|---|---|
| A | IDW·공간 지속 기준선. 선택적으로 크리깅·이웃 SARIMA+IDW |
| B | LightGBM 지평별 직접 추정·예측, 주 모델 |
| C | 목표 PM을 가린 GCN-GRU, 보완 비교 |
| D | 목표 PM을 가린 DCRNN, 보완 비교 |

현재 A의 SARIMA에는 기상 외생항이 없어 SARIMAX라고 부르지 않습니다. 계절별 전용 모델을 강제하지 않습니다. SHAP은 예측값의 기여를 설명하고, 실제 정확도 유지는 재학습·평가로 확인합니다.

## 국내외 관측망 규모 보완 실험

`final/network.py`는 같은 고정 평가 대상에서 국내만 / 국내+중국을 비교합니다.

| 국내 후보망 | 질문 |
|---|---|
| `--network full` | 국내 504곳의 후보망을 유지했을 때 국외 입력의 추가 가치 |
| `subset:21:r` | 공간 균형을 고려한 전국 21곳으로 희소화했을 때 국외 가치 변화 |
| `group:D` | 근거리 지점을 가상 관측소로 압축했을 때 가치·비용 변화 |

`--network full`과 `--setting full`은 다릅니다. 후보망이 504곳이어도 개별 추정에 504곳을 전부 넣지는 않습니다. K 설정은 반경 안에서 선택합니다. 21곳 부분집합도 관측 가능률과 지리적 범위를 함께 바꾸므로 관측소 개수만 통제한 실험으로 해석하지 않습니다. 이전 469곳 기반 그룹 수는 현재 수치로 사용하지 않습니다.

국내 8곳과 중국 3권역으로 집계했다고 정보량 균형이 입증되는 것은 아닙니다. 현재 s08 드롭아웃은 **국내 칸만** 대상으로 하며 중국은 고정 입력입니다.

## 판정과 검증 상태

- 주 지표는 **관측소 동일 가중 MAE**입니다. 오차·편향·사용 관측소 수·처리시간·추정 가능률을 함께 보고합니다.
- 불확실성은 **측정소와 7일 날짜 블록을 함께 다시 뽑는 2중 부트스트랩**으로 계산합니다. 날짜 블록은 뽑힌 모든 측정소에 공통으로 적용합니다. 그래서 신뢰구간이 "어느 날짜였는가"뿐 아니라 "다른 지점을 평가했다면"까지 반영합니다(`ci_scope`; 날짜만 다시 뽑는 기존 방식은 `stations=False`). 표본이 부족하면 판정을 보류합니다.
- 지도는 등급으로 보이므로 다음을 보조 주 지표로 함께 보고합니다.
  - 에어코리아 4등급(좋음 <16 ≤ 보통 <36 ≤ 나쁨 <76 ≤ 매우나쁨) **일치율**(관측소 동일 가중)
  - 나쁨 이상(≥36)의 **CSI·FAR·POD**
  - 계절·지점 사이 비교용 **정규화 MAE**(지점 MAE ÷ 지점 평균 농도)
- 국내 전용 MAE / 국내+중국 MAE의 95% 신뢰구간 상한이 1.05 이하인지는 해당 비교의 5% 허용 비열등성 기준입니다. 국내 정보의 보편적 충분성을 뜻하지 않습니다.
- 코드 회귀·소형 실제 학습·전국 ASOS 소구간·실제 명부 생성과 2024년 교란 검사를 확인했습니다. [검증 JSON](final/VALIDATION_20261206.json)을 기준으로 확인합니다.
- **새 명부·프로토콜의 전국 재학습과 성능 수치는 아직 없습니다.** 과거 C/D 단일 폴드 개선율을 새 결과로 옮겨 쓰지 않습니다.

## 빠른 시작 — Git Bash

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements-local.txt

unset TSA_DATA TSA_ASOS TSA_ASOS_META TSA_COHORT TSA_DEM TSA_LC TSA_COAST
export TSA_WORK="$(pwd -W)/work/asos_final_terrain_v1"
export TSA_RESULTS="$(pwd -W)/results/asos_final_terrain_v1"
export TSA_HORIZONS="0,3,6,12"

python -m final.cohort
python -m final.s01_data
python -m final.s04_terrain
python -m final.s03_met
python -m final.features --pairs
python -m final.checks
python -m final.experiments --model A --setting full --scheme loso --phase val --quick
python -m final.experiments --model B --setting nearest_k8 --scheme loso --phase val --seeds 11 --quick
```

현재 팀 공통 실험은 **저장소 지형·토지피복·해안 거리와 `coastal`을 포함**합니다. 과거 중랑구 지형 미포함 캐시·결과는 보존하고 새 `asos_final_terrain_v1` 경로와 섞지 않습니다.

입력 준비 후 `python scripts/run_s08_seed11.py`로 공통 선택기를 실행합니다. 모델 seed 11 하나·h=0/3/6/12·800회이며, 시간 절감을 위해 선택 안정성 재표집만 0회로 둡니다. 기본 규칙 선별과 SHAP은 유지합니다. 이 선택적 진단은 최종 성능 신뢰구간의 부트스트랩과 다릅니다. 기존 B 실험 완료를 기다리지 않고 s08을 한 번 실행해 A–D에 규칙을 공유할 수 있습니다. 상세 설명과 재개·팀원 전달 파일은 [실행 README](final/README.md)를 따릅니다.

위 명령은 저장소에 포함한 ASOS 전처리 데이터를 기본으로 읽습니다. 외부 ASOS 복사본이나 별도 메타데이터가 필요한 경우에만 `TSA_ASOS`·`TSA_ASOS_META`로 기본 경로를 재정의할 수 있습니다. PM·ASOS 가공 자료와 측정소별 지형 표는 저장소에 포함하고, 원시 다운로드 파일(DEM·WorldCover 타일 등)은 포함하지 않습니다. 상세 자료 경로·선택적 경로 재정의·validation/final·자동 재개·보완 실험은 [실행 README](final/README.md)를 따릅니다. quick·수동 대상 부분 실행은 전체 실행 결과와 파일명을 분리합니다. C/D와 추가 진단 도구에는 `requirements.txt`의 선택 의존성이 필요합니다.

DCRNN/GCN-GRU는 매 epoch 모델·optimizer·스케일러·난수·조기 종료 상태를 저장해 마지막 완료 epoch부터 이어갑니다. Vast 본 실행은 `python scripts/run_dcrnn_vast.py`를 사용하며, 기본적으로 CUDA와 `TSA_DRIVE_REMOTE`를 요구합니다. Google Drive 백업은 첫 epoch·5 epoch마다·종료 시 복사/검증하고 실패하면 로컬 저장본을 보존한 채 중단합니다. 설정과 새 서버 복구는 [DCRNN Drive 저장·복구 안내](final/DCRNN_DRIVE_RESUME_20261207.md)를 따릅니다.

## 문서와 기록

| 경로 | 용도 |
|---|---|
| [팀·AI 인수인계](docs/EXPERIMENT_HANDOFF.md) | 실행 계약, 단계별 파일, 확정/미확정 사항, 모델·통계·해석 제약 |
| [AGENTS.md](AGENTS.md) | AI가 작업하기 전에 읽을 저장소 지침 |
| [상세 실험 계획](final/PIPELINE.md) | 현재 주 실험의 연구 설계 |
| [A–D 저장·자동 재개](final/ALL_MODEL_DISK_SAFETY_20261207.md) | 지평 공유 캐시, 3GB 보호, 기존 결과 호환과 검증 범위 |
| [고정 명부](cohorts/pre2024-station-cohort-v1/README.md) | 504곳·120곳, 감사·선정 기준·해시 |
| [ASOS 전처리 데이터](datasets/asos_national_2021_2024/README.md) | 기본 기상 입력, 변수 사전·파일·해시 명세 |
| [가설 목록](docs/hypotheses.md) | 이전 가설·확장 분석 제안, 현재 실행 계약과 구분 |
| [지도 서비스](docs/map-service/design.md) | 보존된 향후 확장 설계 |
| [EDA](EDA/README.md), [legacy](legacy/README.md) | 이전 서울·국외 관측·역궤적 연구와 결과 |

원시 다운로드 파일·전체 학습 산출물은 외부 경로와 `work/`, `results/`에 보관합니다. **가공된 PM·ASOS·정적 지형 데이터(`datasets/`)는 버전관리 예외로 포함**하며 설명·변수 사전·manifest와 함께 공유합니다. 고정 명부와 감사·검증 기록도 코드와 함께 보존하고 런타임 캐시와 모델 산출물은 커밋하지 않습니다.

## 데이터 내역

저장소만 clone하면 주 파이프라인(s01 → s04 → s03 → features → experiments)에 필요한 입력이 모두 있습니다. 외부 경로는 다른 사본을 쓸 때만 환경변수로 바꿉니다.

| 데이터 | 위치 | 기간·규모 | 출처 | 상태 |
|---|---|---|---|---|
| 국내 PM₂.₅ | [`datasets/pm25_2021_2024/`](datasets/pm25_2021_2024/README.md) | 573곳, 2021–2024 시간별 19.4M행 | 에어코리아 확정자료 | ✅ 포함 |
| 중국 PM₂.₅ | 같은 폴더 `Dataset/China*` | 후보 91곳 → 사용 21곳(3권역) | CNEMC 공개자료(quotsoft.net 아카이브) | ✅ 포함, 재배포 조건 확인 필요 |
| 고정 명부 | [`cohorts/pre2024-station-cohort-v1/`](cohorts/pre2024-station-cohort-v1/README.md) | 국내 입력 504곳 · 평가 120곳 | 2024 이전 정보로 고정 | ✅ 포함 |
| 전국 ASOS | [`datasets/asos_national_2021_2024/`](datasets/asos_national_2021_2024/README.md) | 96곳, 3,366,144행, 183열 | 기상청 ASOS 시간자료 | ✅ 포함 |
| 해안선 | [`datasets/station_static/`](datasets/station_static/README.md) | 한반도 주변 점 목록 | Natural Earth 10m(퍼블릭 도메인) | ✅ 포함 |
| 지형·토지피복 | 같은 폴더 `terrain_station_kr.parquet` | 국내 568곳 고도·기복·경사·도시/녹지·해안 거리 | Copernicus DEM GLO-30, ESA WorldCover 2021 | ✅ 측정소별 표 포함 (원시 타일은 외부) |
| 서울 역궤적·GDAS1 | `legacy/`, `EDA/` | 서울 중심 과거 연구 | NOAA HYSPLIT | 보존만, 주 실험 미사용 |
| ERA5·전국 역궤적 | — | — | — | 보류 |

**결측과 이상치 처리 요약**
- PM₂.₅: 결측 대체 없음. 품질 플래그 0만 사용. 0은 정상값, 큰 값은 삭제하지 않고 검토 표시만 합니다.
- ASOS: QC 거절값만 NaN. 강수는 조건부 0만 인정하므로 3시간 원점에서 `prcp` 결측이 약 17.5%(겨울 11%, 여름 22%)입니다. 목표 위치 기상은 주변 ASOS(최대 5곳, 100 km)를 보간합니다.
- 지형: 원시 타일 없이 실행하면 `s04_terrain`이 저장소의 측정소별 표를 사용합니다.

## 앞으로의 계획

| 순서 | 할 일 | 산출물 | 상태 |
|---|---|---|---|
| 1 | 저장소 데이터만으로 캐시 재생성(이전 실행 기록): `cohort → s01 → s03 → s04 → features --pairs → checks` | `work/asos_final_v3/` | ✅ 완료, 누수 검사 통과 (pairs 약 13분) |
| 1a | 현재 지형 포함 주 실험의 새 경로 준비: `cohort → s01 → s04 → s03 → features --pairs → checks` | `work/asos_final_terrain_v1/` | 새 실행에서 준비 필요. 이전 경로를 덮어쓰지 않음 |
| 2 | 한 목표·한 seed quick 실행으로 시간 측정, LOSO 전체 비용 추정 | 실행 시간표 | ✅ A·B·C·D 실측 ([Modal 결과](docs/MODAL_COMMON12_ABC_20261210.md)) |
| 3 | 내부 2023 holdout으로 A 기준선·Full·Nearest·Wind의 설정(K·반경·λ·약풍) 확정 | `validation_*.json` | ✅ 12곳 공통 방식에서 2023 val로 모델별 설정 선택 ([분석 1](docs/ANALYSIS_COMMON12_20261211.md)) |
| 4 | s08 조건별 칸 선별 → Optimized-K 재학습·비교 | `optimal_groups.parquet` | ✅ A·B·C·D Optimized 완료. 네 모델 모두 Wind-K64보다 나쁨 ([분석 2](docs/ANALYSIS_COMMON12_S3_S6_20261211.md)) |
| 5 | B(LightGBM) LOSO 120곳 × seed 1(11), C·D 보완 비교 — Kaggle GPU에서 실행 | 예측 parquet, 관측소 동일 가중 MAE | 12곳 공통 방식으로 A·B·C·D 완료. 전국 120곳 LOSO는 비용 때문에 하지 않음 |
| 6 | 국내만 vs 국내+중국 비열등성(95% CI 상한 ≤ 1.05), 희소망·압축 실험 | `network.py` 결과 | ✅ B 제거 재학습: h0·h3 국내만으로 비열등, h6·h12는 아님(서풍에서 중국 입력 7–9% 도움). 희소망·압축은 하지 않음 ([분석 2](docs/ANALYSIS_COMMON12_S3_S6_20261211.md)) |
| 7 | 지형·토지피복·해안 피처의 기여 확인(제거 재학습, SHAP) | 피처 기여 표 | ✅ B 제거 재학습: 지형 피처가 h0에서 7%(해안 9%) 도움, 긴 지평에서는 효과 없음 ([분석 2](docs/ANALYSIS_COMMON12_S3_S6_20261211.md)) |
| 8 | 2021–2023 재학습 → 2024 한 번 평가 | 최종 성능표 | ✅ [분석 1](docs/ANALYSIS_COMMON12_20261211.md) |
| 9 | 고농도(≥36·≥76) 경보 평가: PR-AUC·F1·FAR, 2023에서 임계 조정 | `alerts` 결과 | ✅ [분석 1](docs/ANALYSIS_COMMON12_20261211.md) |
| 10 | **외부 기준선: O, Yoon & Park (2025, [AMT 18:1471](https://amt.copernicus.org/articles/18/1471/2025/))** 재현. GEMS L2 AOD + 기상 RF를 같은 LOSO 120곳·같은 낮 시간·공통 사례에서 비교(관측소 가스 입력 제외). IDW / AOD 모델 / B / B+AOD를 MAE 비율(2중 부트스트랩)·r·등급 일치율로 비교하고, 최근접 거리 구간별로 AOD의 추가 가치를 확인. 논문 수치(r 0.70)는 무작위 5-fold라 직접 비교하지 않음 | 외부 기준선 비교표 | 보류 (GEMS 대량 자료는 SFTP 신청 필요) |
| 11 | 지도 서비스(미측정 지점 추정 + 3·6·12시간 예측) | `docs/map-service/`, [`service/`](service/README.md) | 1단계 데모 구현 (저장 자료, 10 km 격자, 2024-12 후반) |

전체 120지점 DCRNN 실행은 `scripts/run_dcrnn_pipeline.py`를 사용합니다. 입력 준비·학습 오류는 `reports/errors/`에 기록하고 Drive `error_reports/`로 별도 검증 업로드합니다. 자세한 사용법은 [오류 보고·전체 실행 안내](final/DCRNN_DRIVE_RESUME_20261207.md)를 확인합니다.
