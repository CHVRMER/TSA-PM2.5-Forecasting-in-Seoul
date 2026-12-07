# ASOS 기반 미관측 지점 추정·예측

전체 설계와 판단 기준은 [PIPELINE.md](PIPELINE.md)를 기준으로 합니다. GDAS1·HYSPLIT·ERA5는 주 실험의 필수 입력에서 보류했습니다. 원자료와 기존 결과는 보존합니다.

## Git Bash: 자료 연결

저장소 루트에서 실행합니다. PM 원자료(`datasets/pm25_2021_2024/`)·ASOS·측정소별 지형 표는 저장소에 포함되어 별도 다운로드나 외부 경로 설정이 필요하지 않습니다. 기존 Python 환경이 있으면 `PY`만 그 실행 파일로 지정해 재사용할 수 있습니다.

```bash
cd "/c/path/to/TSA-PM2.5-Forecasting-in-Seoul"
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements-local.txt
PY="./.venv/Scripts/python.exe"

# export TSA_DATA="C:/path/to/Revised_Project"   # 저장소 밖 PM 사본을 쓸 때만
export TSA_WORK="$(pwd -W)/work/asos_final_v3"
export TSA_RESULTS="$(pwd -W)/results/asos_final_v3"
```

Windows Python이 환경변수를 읽으므로 외부 자료 경로는 `C:/...` 형식으로 지정합니다. Git Bash의 `$PWD` 대신 `pwd -W`로 Windows 작업 경로를 얻습니다. `TSA_DATA`는 다른 PM 사본을 쓸 때만 지정합니다.

ASOS 기본 경로는 저장소의 `datasets/asos_national_2021_2024/`입니다. `stations/ASOS_*.parquet` 96개와 `metadata_snapshot/stations.csv` 등을 그대로 읽으므로 저장소 복제 후 `TSA_ASOS`를 설정하지 않아도 됩니다. 데이터는 지점별 35,064행·총 3,366,144행, KST 2021-01-01 00시–2024-12-31 23시이며 Parquet 용량은 약 148MB입니다. 과거 좌표·QC·강수 가정 0 표시를 보존합니다. [데이터 설명](../datasets/asos_national_2021_2024/README.md), [변수 사전](../datasets/asos_national_2021_2024/DATA_DICTIONARY.md), [파일·해시 명세](../datasets/asos_national_2021_2024/dataset_manifest.json)를 확인합니다.

외부 ASOS 복사본이 필요한 경우에만 `TSA_ASOS`를 해당 전처리 루트로 지정합니다. `TSA_ASOS_META`는 기본 메타데이터 대신 사용할 CSV 경로이며 역시 선택 사항입니다. 설정한 환경변수는 저장소 기본 경로보다 우선합니다. 기본 제공 데이터를 쓰려면 이전 세션의 재정의 값을 해제합니다.

```bash
# 기본 제공 ASOS 사용: 기존 외부 경로 설정이 있을 때만 해제
unset TSA_ASOS TSA_ASOS_META

# 선택 사항: 외부 전처리 데이터/메타데이터를 사용할 때만 주석 해제
# export TSA_ASOS="C:/path/to/asos_national_2021_2024"
# export TSA_ASOS_META="C:/path/to/stations.csv"
```

기존 97개 CSV 자료용 분기는 호환용으로 남아 있지만 기본 주 실험은 저장소에 포함한 감사된 96지점 전처리 데이터를 사용합니다.

## 1. 입력 재생성

국내 후보 **504곳**, 평가 대상 **120곳**은 [고정 명부](../cohorts/pre2024-station-cohort-v1/README.md)에 있습니다. 품질·좌표 플래그는 원본 생성 코드와 실제 관측으로 감사했고, 기존 명부 플래그를 복사하지 않고 2021–2023년 정보로 다시 만듭니다. 기본 `TSA_COHORT` 위치는 `$PWD/cohorts/pre2024-station-cohort-v1`이며 팀원도 이 명부를 공유합니다.

```bash
"$PY" -X utf8 -m final.cohort                # 고정 명부와 현재 2021-2023년 원천 일치 확인
"$PY" -X utf8 -m final.s01_data
"$PY" -X utf8 -m final.s04_terrain          # 저장소의 측정소별 지형·해안 표 사용(래스터 불필요)
"$PY" -X utf8 -m final.s03_met
"$PY" -X utf8 -m final.features --pairs
"$PY" -X utf8 -m final.checks
```

- 기존 오류 버전의 명부·기상·특징 캐시와 분리하도록 새 `TSA_WORK`를 사용합니다.
- 품질은 2021–2022년 80% 이상, 개발기간 가용률은 2021–2023년 75% 이상, 좌표 기록 비교는 2021–2023년의 고정 1m 허용오차입니다. 2024년 관측 비율·좌표는 선정에 사용하지 않습니다. 감사 완료 여부는 `cohort_protocol.json`에 기록됩니다.
- 고정 명부는 원천의 2021–2023년 정보나 선정 기준이 달라지면 자동 재추출하지 않고 중단합니다. 검토 후 `final.cohort --rebuild`로만 새로 만들 수 있습니다. 평가 대상 CSV를 수동 수정한 경우에도 해시 검증으로 차단합니다.
- `s04_terrain`은 마스터 다음, 기상·특징 생성 전에 실행합니다. 원시 DEM·WorldCover 없이도 [`datasets/station_static/`](../datasets/station_static/README.md)의 측정소별 표와 해안선으로 지형 열과 `coastal`을 채웁니다.
- 버전관리하는 ASOS 전처리 데이터를 그대로 읽으며 런타임 단계에서 덮어쓰지 않습니다. ASOS·DEM 원시 다운로드 파일·기상 보간 캐시·전체 모델 결과는 버전관리 대상이 아닙니다. `prcp`는 직전 3시간 완전 누적입니다. ASOS에 없는 경계층 높이를 만들지 않습니다.

## 2. 한 목표·한 seed 실행으로 시간·메모리 확인

```bash
"$PY" -X utf8 -m final.experiments --model A --setting full --scheme loso --phase val --quick
"$PY" -X utf8 -m final.experiments --model B --setting nearest_k8 --scheme loso --phase val --seeds 11 --quick
"$PY" -X utf8 -m final.experiments --model B --setting nearest_k8 --scheme loso --phase final --seeds 11 --quick
```

`--quick`는 학습 지점 15곳·외부 목표 1곳·최대 학습 횟수를 제한하는 실행 검사입니다. 최종 발표 결과로 사용하지 않습니다. 파일명에는 `__quick`을 붙입니다. 수동 `--targets` 실행은 고정 평가 대상의 부분집합만 허용하고 `__targets-<목록 해시>`를 붙여 전체 결과를 덮어쓰지 않습니다. final은 일치하는 val의 학습 횟수가 있어야 실행됩니다.

## 3. 주 비교: 기준선과 선택 정책

```bash
# h=0 IDW / h>0 IDW(t)를 유지하는 공간 지속 기준선
"$PY" -X utf8 -m final.experiments --model A --setting full --scheme loso --phase val

# 같은 LightGBM, 같은 칸형 입력에서 관측소 선택만 비교
for SETTING in full nearest_k8 wind_k8; do
  "$PY" -X utf8 -m final.experiments --model B --setting "$SETTING" --scheme loso --phase val --seeds 11 22 33
done
```

`h=0,3,6,12`는 기본 설정입니다. K=8·반경 50km·λ=1·약풍 1.5m/s는 확정 성능이 입증된 값이 아닌 제안값입니다. 후보 비교와 설정 선택에는 체크포인트의 `internal_validation` / `selection_scores`를 사용합니다. 외부 목표의 2023년 농도로 그 목표에 맞춘 규칙을 고르지 않습니다.

표·발표에서 `--setting full`의 표시명은 **`Local-Full(50km)`**로 사용합니다. 현 단계 실험은 반경 50km를 유지합니다. 실행 옵션과 기존 결과 파일명의 `full`은 그대로 두어 자동 재개 기록을 보존합니다. Full은 국내 후보 50km 내 전체라는 뜻입니다. 중국 블록을 포함하는 기본 `experiments B`와 국내 전용 `network` 결과를 혼동하지 마십시오. 주 비교의 모든 선택 정책에서는 국외 입력 포함 여부를 동일하게 고정합니다. 국내만/국내+중국 비교는 아래 보완 실험으로 명시적으로 나눕니다.

## 4. Optimized-K 후보 생성과 실제 재학습

```bash
"$PY" -X utf8 -m final.s08_optimize
"$PY" -X utf8 -m final.experiments --model B --setting optimized_k8 --scheme loso --phase val --seeds 11 22 33
```

s08은 최종 평가 대상과 별개인 내부 지점의 2023년으로 h별 허용 칸을 고릅니다. 계절별 모델을 따로 학습하지 않습니다. SHAP은 설명용이고, 고정 모델의 칸 가리기는 후보 선별입니다. 실제 Optimized-K 특징을 만들어 재학습한 결과로 성능을 확인해야 합니다.

중단 후 s08을 같은 명령으로 다시 실행하면 완료된 지평은 재사용합니다. 한 지평 안에서 중단되면 그 지평의 선별을 다시 시작합니다. 기본 실험도 목표 회차×지평×seed×단계의 완료 단위를 재사용합니다. 데이터·설정·코드·규칙이 달라졌거나 파일이 손상되면 이전 완료로 취급하지 않습니다.

## 5. 설정을 고정한 뒤 2024년 재평가

```bash
"$PY" -X utf8 -m final.experiments --model A --setting full --scheme loso --phase final
for SETTING in full nearest_k8 wind_k8 optimized_k8; do
  "$PY" -X utf8 -m final.experiments --model B --setting "$SETTING" --scheme loso --phase final --seeds 11 22 33
done

"$PY" -X utf8 -m final.evaluate "$TSA_RESULTS/predictions/B__nearest_k8__loso__final__loso_h0-3-6-12.parquet" --by season wind_sector
```

동일 명령 재실행은 자동 재개입니다. 완료 여부는 시간·서명·SHA를 검증합니다. `--no-resume`는 모델 완료 예측 재사용만 끕니다. 특징 캐시는 여전히 설정 서명으로 안전하게 재사용합니다. 검증 학습 횟수가 없는 final은 임의 기본값으로 실행하지 않습니다.

2026-12-06의 실제 중랑구 실행에서 발생한 표 조립 메모리 오류는 [메모리 수정·재개 기록](MEMORY_FIX_20261206.md)을 참고합니다. 입력 준비는 최초 한 번 수행하고, 모델 재개 때 다시 생성하지 않습니다.

### 공유 특징 캐시와 디스크 부족 중단

2026-12-07부터 **A·B·C·D의 공통 특징 저장소**에서 Full·Nearest-K·Wind-K는 같은 입력·설정·제외 관측소 조합에 대해 `features/<method>_k<K>_hshared_<서명>/`의 한 특징 표를 모든 지평에서 공유합니다. 이 표에는 원래부터 모든 `C.HORIZONS`의 정답이 함께 들어 있으므로 저장 방식만 바뀌며, 농도·기상 수치·피처·표본·모델 예측의 수학적 정의는 바뀌지 않습니다. **Optimized-K는 지평별 선택 규칙이 달라질 수 있어 기존처럼 h별 캐시를 유지합니다.**

기존 캐시를 무조건 정상으로 간주하거나 서명 검사를 끄지 않습니다. 입력 파일·설정·코드·규칙·제외 관측소가 달라지면 캐시가 분리됩니다. 기존 지평 중복 정리는 [공유 캐시 수정 기록](CACHE_DISK_FIX_20261207.md), 이번 A–D 확장과 검토된 기존 코드의 자동 호환은 [전체 모델 저장·재개 기록](ALL_MODEL_DISK_SAFETY_20261207.md)을 따릅니다. 승인 코드·입력·설정이 일치하는 경우에만 기존 캐시를 참조하고 완료 예측을 검증해 연결합니다. 원자료와 예측 결과를 지우지 마십시오.

모델 실행은 대상 드라이브에 **3,000,000,000바이트 + 64MiB 여유 + 예정 쓰기량**이 남는지 검사합니다. 캐시·체크포인트의 실제 쓰기 청크 전후, LightGBM 반복, A의 작업·SARIMA 최적화 반복, C/D의 epoch·학습/예측 batch 경계에서도 검사하며, 부족하면 `STOPPED:` 메시지와 함께 중단합니다. 다른 프로그램의 디스크 사용량을 예약하거나 막는 기능은 아닙니다.

공간 확보 후에는 동일한 `TSA_WORK`·`TSA_RESULTS`·지평·코드·설정으로 같은 실험 명령을 다시 실행합니다. 완료된 유효 단위는 재사용하고, 중단된 학습 단위는 다시 시작합니다. 임의로 `.tmp`·캐시·체크포인트를 지우거나 준비 명령을 다시 실행하지 않습니다. 진행 중인 Wind-K16/32 실행이 끝난 뒤 코드를 업데이트하십시오. 기존 경로·입력·설정을 유지하면 검토된 이전 코드의 완료 단위와 hshared 캐시도 재사용합니다. 코드 지문이나 입력이 승인 범위와 다르면 안전하게 새 실행으로 분리합니다.

위 평가 예시는 기본 지평의 전체 Nearest-K 결과 한 파일을 읽습니다. quick/부분 실행/여러 단계를 와일드카드로 한꺼번에 섞지 마십시오. 비교 함수에는 seed 하나씩 또는 명시적으로 seed 평균 예측을 전달합니다. 여러 seed를 그대로 조인하면 중복 오류로 차단됩니다. 관측소 동일 가중 MAE, 측정소×날짜 블록 2중 부트스트랩 신뢰구간, 추정 가능률, 등급 일치율·≥36 CSI/FAR/POD·정규화 MAE를 함께 보고합니다.

## 보완 실험

```bash
# 국내만 / 국내+중국 (두 조건 모두 실행)
"$PY" -X utf8 -m final.network run --network full --setting nearest_k8 --scheme loso --phase val

# 원자료를 지우지 않고 가상 관측소 구성으로 압축
"$PY" -X utf8 -m final.network groups --diameter 20
"$PY" -X utf8 -m final.network run --network group:20 --setting full --scheme loso --phase val

# 관측소별 SHAP 연결은 별도 슬롯 표현 실험
"$PY" -X utf8 -m final.importance --setting nearest_k8_slots --scheme loso --h 0 --quick
```

A의 추가 SARIMA·크리깅은 `--a-extended`를 붙입니다. C/D는 PyTorch가 설치된 환경에서 같은 `experiments` 인터페이스로 실행하며 B의 주 프로토콜 확인 뒤 진행합니다. 기존 LightGBM 환경에 PyTorch·statsmodels가 없다면 이 보완 단계에만 별도 설치가 필요합니다. 가상 관측소는 B에 검증한 기능이며 C/D에 검증 없이 사용하지 않습니다.

기존 `unmonitored`의 격자·예측구간 및 `alerts`의 지속 사건 판정은 주 실험에 포함하지 않습니다. 3시간 출력으로 2시간 연속 사건을 판정하지 않고 목표 시각 농도를 평가합니다. 선택 정책·입력 표현을 바꾼 다른 보완 모듈은 별도 검증 없이 주 결과에 합치지 않습니다.

## 코드 확인과 실험 결과의 구분

이번 수정은 합성 회귀·실제 소형 LightGBM·C/D CPU 학습·96지점 ASOS 소기간 읽기로 확인합니다. 전국 전체 재학습, 새 2024년 성능 수치, 최종 K·반경·λ 선정은 실행하지 않았습니다. 검증 기록은 `VALIDATION_20261206.json`에 남깁니다.
