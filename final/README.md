# ASOS 기반 미관측 지점 추정·예측

**DCRNN K64·K32 완료 결과:** [원본 ZIP·비교·이상 예측 분석](../results/dcrnn_common12_20261210/README.md). **Optimized-K 전용 실행:** [팀원 인수인계](../docs/DCRNN_OPTIMIZED_HANDOFF_20261210.md)의 `scripts/run_dcrnn_optimized.py`를 사용합니다. 이미 검증한 준비 입력과 공통 s08을 사용하며 이전 Vast 경로·완료 ZIP·수치 동등성 재검사를 요구하지 않습니다.

**LightGBM 완료 기록과 서버 재개:** [2026-12-10 인수인계](../handoff/lightgbm_20261210/README.md). s08·A 검증 완료, B Local-Full 부분 완료 기록과 입력 복원 방법을 제공합니다.

## 현재 DCRNN 주 실행 — 12곳 공통 모델

[세 가지 변경 요약](../docs/EXPERIMENT_CHANGES_20261208.md), [평가 12곳](../docs/EVALUATION_TARGETS_12_20261208.md), [효율화](../docs/DCRNN_EFFICIENCY_20261208.md), [공통 모델 전환 이유](../docs/DCRNN_COMMON_MODEL_20261208.md)를 먼저 확인합니다. 기존 전국 LOSO 전체 실행은 미완료이며 정확도 우열은 아직 판단하지 않습니다.

아래는 PyTorch/CUDA와 rclone `gdrive:` 인증을 준비한 **Vast/Linux Bash** 예시입니다. 원자료·ASOS·지형·고정 명부는 저장소에 포함됩니다. `requirements-local.txt` 외에 CUDA를 사용할 수 있는 PyTorch가 필요합니다.

```bash
python -m pip install -r requirements-local.txt
export TSA_WORK="$PWD/work/asos_final_terrain_v1"
export TSA_RESULTS="$PWD/results/asos_common12_gangdong_v1"
export TSA_DRIVE_REMOTE="gdrive:Colab_Notebooks/TSA/Result/DCRNN/ASOS_Terrain_v1/Common12_Gangdong_v1"
export TSA_HORIZONS="0,3,6,12"
export TSA_DRIVE_EVERY_EPOCHS=5
export PYTHONDONTWRITEBYTECODE=1

# 새 서버에서 입력 준비와 전체 순차 실험
python -u -X utf8 scripts/run_dcrnn_common_sequence.py --ks 64 32 --prepare

# 같은 서버에서 입력 준비 완료 후 중단 재개 (백그라운드)
bash scripts/run_common12_gangdong.sh
```

두 실행을 동시에 돌리지 않습니다. 공통 모델은 12곳을 학습에서 제외하고 평가 시 목표 한 곳만 제외합니다. 완료 epoch/optimizer/Drive 재개는 같은 공통 프로토콜 안에서 사용합니다. 기존 LOSO 가중치를 공통 모델에 이어 쓰지 않습니다. 결과 폴더가 사라졌다면 공통 모델 전용 Drive snapshot을 새 빈 결과 경로로 복원한 뒤 입력을 준비합니다. 자세한 저장/복구는 [공통 계약](COMMON_DCRNN_20261208.md)과 [Drive 안내](DCRNN_DRIVE_RESUME_20261207.md)를 따릅니다.

이하의 A/B/C 및 기존 LOSO 예시는 해당 진입점의 동작을 보존한 참고입니다. 다른 모델과 직접 비교할 때에는 12곳 학습 제외/평가 입력 규칙을 동일하게 맞추어야 합니다.

C/D의 PyTorch 장치는 CUDA → Apple MPS → CPU 순서로 자동 선택합니다.
Apple Silicon Mac에서는 PyTorch가 설치된 환경에서 `export TSA_TORCH_DEVICE=mps`로
GPU 사용을 명시할 수 있고, `export TSA_TORCH_DEVICE=cpu`로 CPU를 강제할 수 있습니다.
명시한 GPU를 사용할 수 없으면 오류로 중단합니다. C/D의 완료 체크포인트는 장치별로
구분하므로 CPU·MPS·CUDA 결과를 서로의 실행으로 재사용하지 않습니다.
원시 DEM 타일이 없는 복제본에서는 지점별 동봉 지형 정보와 고도차를 유지하고,
지점 사이 경로의 지형 장벽(`barrier_m`)은 계산하지 못한 결측으로 남깁니다.

전체 설계와 판단 기준은 [PIPELINE.md](PIPELINE.md)를 기준으로 합니다. GDAS1·HYSPLIT·ERA5는 주 실험의 필수 입력에서 보류했습니다. 원자료와 기존 결과는 보존합니다.

## Git Bash: 자료 연결

저장소 루트에서 실행합니다. PM 원자료(`datasets/pm25_2021_2024/`)·ASOS·측정소별 지형 표는 저장소에 포함되어 별도 다운로드나 외부 경로 설정이 필요하지 않습니다. 기존 Python 환경이 있으면 `PY`만 그 실행 파일로 지정해 재사용할 수 있습니다.

```bash
cd "/c/path/to/TSA-PM2.5-Forecasting-in-Seoul"
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements-local.txt
PY="./.venv/Scripts/python.exe"

# 팀 공통 주 실험은 저장소에 포함한 데이터·지형 표를 사용합니다.
unset TSA_DATA TSA_ASOS TSA_ASOS_META TSA_COHORT TSA_DEM TSA_LC TSA_COAST
export TSA_WORK="$(pwd -W)/work/asos_final_terrain_v1"
export TSA_RESULTS="$(pwd -W)/results/asos_final_terrain_v1"
export TSA_HORIZONS="0,3,6,12"
```

Windows Python이 환경변수를 읽으므로 외부 자료 경로는 `C:/...` 형식으로 지정합니다. Git Bash의 `$PWD` 대신 `pwd -W`로 Windows 작업 경로를 얻습니다. 현재 팀 공통 실행은 위의 지형 포함 경로를 사용합니다. 외부 자료 재정의는 별도 진단에만 사용하고 설정·출처를 기록합니다.

**기존 `asos_one_site_20261206`의 중랑구 결과는 지형 미포함 실험입니다.** 새 지형 포함 입력과 같은 실험으로 합치지 않습니다. 기존 `work/asos_final_v3_20261206`·결과·체크포인트를 그대로 보존하고, 새 경로에 입력과 결과를 생성합니다. 같은 반경 50km·고정 명부를 유지하더라도 지형 입력이 바뀌었으므로 새 비교 실험입니다.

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
- 관측소 사이 고도차는 저장소의 고도 표로 계산할 수 있습니다. 두 관측소 사이의 산·능선 장벽(`barrier_m`)은 경로의 원시 DEM이 있어야 계산하며, 래스터가 없으면 결측으로 둡니다. 이를 장벽이 없다는 0으로 바꾸지 않습니다.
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
  "$PY" -X utf8 -m final.experiments --model B --setting "$SETTING" --scheme loso --phase val --seeds 11
done
```

`h=0,3,6,12`는 기본 설정입니다. K=8·반경 50km·λ=1·약풍 1.5m/s는 확정 성능이 입증된 값이 아닌 제안값입니다. 후보 비교와 설정 선택에는 체크포인트의 `internal_validation` / `selection_scores`를 사용합니다. 외부 목표의 2023년 농도로 그 목표에 맞춘 규칙을 고르지 않습니다.

표·발표에서 `--setting full`의 표시명은 **`Local-Full(50km)`**로 사용합니다. 현 단계 실험은 반경 50km를 유지합니다. 실행 옵션과 기존 결과 파일명의 `full`은 그대로 두어 자동 재개 기록을 보존합니다. Full은 국내 후보 50km 내 전체라는 뜻입니다. 중국 블록을 포함하는 기본 `experiments B`와 국내 전용 `network` 결과를 혼동하지 마십시오. 주 비교의 모든 선택 정책에서는 국외 입력 포함 여부를 동일하게 고정합니다. 국내만/국내+중국 비교는 아래 보완 실험으로 명시적으로 나눕니다.

## 4. Optimized-K 후보 생성과 실제 재학습

```bash
# 입력 재생성(cohort → s01 → s04 → s03 → pairs → checks)을 먼저 완료합니다.
# 지형 포함·모델 seed 11 하나·h=0/3/6/12·800회·선택 안정성 재표집 0회
"$PY" -u -X utf8 scripts/run_s08_seed11.py

# 동일한 설정을 직접 지정하는 방법
# "$PY" -u -X utf8 -m final.s08_optimize --seed 11 --n-boot 0 --rounds 800 --horizons 0 3 6 12 --require-terrain

# 생성된 공통 규칙을 각각의 모델에 적용합니다.
"$PY" -X utf8 -m final.experiments --model A --setting optimized_k8 --scheme loso --phase val
"$PY" -X utf8 -m final.experiments --model B --setting optimized_k8 --scheme loso --phase val --seeds 11
```

s08은 2021–2022년 내부 학습 자료로 별도의 LightGBM 선택기를 학습하고, 최종 평가 대상과 별개인 내부 지점의 2023년으로 h별 허용 칸을 고릅니다. **B의 Full·Nearest·Wind 실험이 먼저 완료될 필요는 없습니다.** 한 담당자가 공통 규칙을 만들고 A–D에 전달하면 됩니다. A Optimized-K는 이 공통 규칙을 A에 적용한 결과이며 A 전용 최적화가 아닙니다. A의 `--a-extended`는 크리깅·SARIMA+IDW 추가 비교이며 기본 A는 IDW·공간 지속입니다. 계절별 모델을 따로 학습하지 않습니다. SHAP은 설명용이고 고정 모델의 칸 가리기는 후보 선별입니다. 실제 선택 관측소로 재구성한 입력에서 모델을 재학습·평가해야 성능을 확인할 수 있습니다.

공용 실행 파일은 저장소 안에 있어 개인 `.codex` 경로나 특정 사용자의 가상환경을 요구하지 않습니다. 저장소 기본 지형 9개 열과 국내 입력·평가 지점의 `coastal`이 준비되지 않으면 학습 전에 중단합니다. 이전 세션의 `TSA_WORK`를 자동으로 덮어쓰지 않으므로 위의 새 경로를 명시하십시오. 고도·주변 기복·경사·도시/녹지 비율·해안 거리와 `coastal`을 포함하며, 목표 PM·기상 실측을 새로 입력하는 것은 아닙니다.

중단 후 s08을 같은 명령으로 다시 실행하면 완료된 지평은 재사용합니다. 한 지평 안에서 중단되면 그 지평의 선별을 다시 시작합니다. `seed=11`은 선택기 모델·드롭아웃 시드이며 관측소 분할용 `C.SEED`는 변경하지 않습니다.

선택 안정성 재표집은 **필수 학습 단계가 아닌 추가 진단**입니다. 학습된 선택기 모델을 고정하고 2023년의 7일 날짜 블록을 모든 관측소에 공통으로 다시 뽑아 칸 선택을 반복합니다. 매번 어떤 칸이 남는지 `keep_freq`로 기록해 날짜 구성이 바뀌어도 선택이 비슷한지 봅니다. 현재 기본값 0회에서도 원래의 후진 제거·규칙 선별·SHAP 계산은 수행하며 `keep_freq`는 결측입니다. 최종 성능 차이의 신뢰구간을 계산하는 `evaluate.py`의 측정소×날짜 재표집과는 다른 절차이므로, 이 옵션으로 최종 평가 신뢰구간을 끄지 않습니다. 필요할 때 별도 결과 경로에서 10회 진단을 추가할 수 있습니다.

```bash
TSA_RESULTS="${TSA_RESULTS}_stability10" "$PY" -u -X utf8 -m final.s08_optimize \
  --seed 11 --n-boot 10 --rounds 800 --horizons 0 3 6 12 --require-terrain
```

완료 후 `$TSA_RESULTS`의 `optimal_groups.parquet`·`optimization_manifest.json`·`shap_groups.parquet` 세 파일을 함께 공유합니다. 팀원은 같은 버전·명부·지형 포함 입력·지평을 준비하고 공통 규칙을 사용합니다. 캐시와 모델 전체를 Git에 올릴 필요는 없습니다. 기본 실험도 목표 회차×지평×seed×단계의 완료 단위를 재사용합니다. 데이터·설정·코드·규칙이 달라졌거나 파일이 손상되면 이전 완료로 취급하지 않습니다.

## 5. 설정을 고정한 뒤 2024년 재평가

```bash
"$PY" -X utf8 -m final.experiments --model A --setting full --scheme loso --phase final
for SETTING in full nearest_k8 wind_k8 optimized_k8; do
  "$PY" -X utf8 -m final.experiments --model B --setting "$SETTING" --scheme loso --phase final --seeds 11
done

"$PY" -X utf8 -m final.evaluate "$TSA_RESULTS/predictions/B__nearest_k8__loso__final__loso_h0-3-6-12.parquet" --by season wind_sector
```

동일 명령 재실행은 자동 재개입니다. 완료 여부는 시간·서명·SHA를 검증합니다. C/D의 실험 실행은 완료 예측과 별도로 매 epoch의 학습 상태도 저장하고, 유효한 마지막 완료 epoch 다음부터 이어갑니다. `--no-resume`는 완료 예측과 C/D 학습 상태 재사용을 끕니다. 특징 캐시는 여전히 설정 서명으로 안전하게 재사용합니다. 검증 학습 횟수가 없는 final은 임의 기본값으로 실행하지 않습니다. DCRNN의 학습 저장·Drive 백업·다른 서버 복구는 [운영 안내](DCRNN_DRIVE_RESUME_20261207.md)를 따릅니다.

2026-12-06의 실제 중랑구 실행에서 발생한 표 조립 메모리 오류는 [메모리 수정·재개 기록](MEMORY_FIX_20261206.md)을 참고합니다. 입력 준비는 최초 한 번 수행하고, 모델 재개 때 다시 생성하지 않습니다.

### 공유 특징 캐시와 디스크 부족 중단

2026-12-07부터 **A·B·C·D의 공통 특징 저장소**에서 Full·Nearest-K·Wind-K는 같은 입력·설정·제외 관측소 조합에 대해 `features/<method>_k<K>_hshared_<서명>/`의 한 특징 표를 모든 지평에서 공유합니다. 이 표에는 원래부터 모든 `C.HORIZONS`의 정답이 함께 들어 있으므로 저장 방식만 바뀌며, 농도·기상 수치·피처·표본·모델 예측의 수학적 정의는 바뀌지 않습니다. **Optimized-K는 지평별 선택 규칙이 달라질 수 있어 기존처럼 h별 캐시를 유지합니다.**

기존 캐시를 무조건 정상으로 간주하거나 서명 검사를 끄지 않습니다. 입력 파일·설정·코드·규칙·제외 관측소가 달라지면 캐시가 분리됩니다. 기존 지평 중복 정리는 [공유 캐시 수정 기록](CACHE_DISK_FIX_20261207.md), 이번 A–D 확장과 검토된 기존 코드의 자동 호환은 [전체 모델 저장·재개 기록](ALL_MODEL_DISK_SAFETY_20261207.md)을 따릅니다. 승인 코드·입력·설정이 일치하는 경우에만 기존 캐시를 참조하고 완료 예측을 검증해 연결합니다. 원자료와 예측 결과를 지우지 마십시오.

모델 실행은 대상 드라이브에 **3,000,000,000바이트 + 64MiB 여유 + 예정 쓰기량**이 남는지 검사합니다. 캐시·체크포인트의 실제 쓰기 청크 전후, LightGBM 반복, A의 작업·SARIMA 최적화 반복, C/D의 epoch·학습/예측 batch 경계에서도 검사하며, 부족하면 `STOPPED:` 메시지와 함께 중단합니다. 다른 프로그램의 디스크 사용량을 예약하거나 막는 기능은 아닙니다.

공간 확보 후에는 동일한 `TSA_WORK`·`TSA_RESULTS`·지평·코드·설정으로 같은 실험 명령을 다시 실행합니다. 완료된 유효 단위는 재사용합니다. A/B와 s08의 미완료 학습 단위는 다시 시작하지만, 새 C/D 학습 체크포인트가 있으면 마지막 완료 epoch 다음부터 이어갑니다. batch 도중의 상태는 저장하지 않으므로 진행 중이던 epoch는 다시 수행합니다. 임의로 `.tmp`·캐시·체크포인트를 지우거나 완료된 준비 명령을 다시 실행하지 않습니다. 새 지형 포함 주 실험은 새 `asos_final_terrain_v1` 경로에 입력을 준비합니다. 과거 지형 미포함 경로에서 `s04_terrain`을 실행해 원래 입력을 덮어쓰지 마십시오. 기존 경로·입력·설정을 그대로 사용하는 별도 과거 실험에서는 검토된 이전 코드의 완료 단위와 hshared 캐시를 재사용할 수 있습니다. 코드 지문이나 입력이 승인 범위와 다르면 안전하게 새 실행으로 분리합니다.

위 평가 예시는 기본 지평의 전체 Nearest-K 결과 한 파일을 읽습니다. quick/부분 실행/여러 단계를 와일드카드로 한꺼번에 섞지 마십시오. 비교 함수에는 seed 하나씩 또는 명시적으로 seed 평균 예측을 전달합니다. 여러 seed를 그대로 조인하면 중복 오류로 차단됩니다. 관측소 동일 가중 MAE, 측정소×날짜 블록 2중 부트스트랩 신뢰구간, 추정 가능률, 등급 일치율·≥36 CSI/FAR/POD·정규화 MAE를 함께 보고합니다.

## Vast DCRNN 학습 저장과 Google Drive 백업

C/D의 학습 상태는 `$TSA_RESULTS/graph_training/`에 저장합니다. 모델·optimizer·현재/최적 상태·조기 종료 상태·스케일러·난수 상태를 포함하며, 내부 학습 횟수 선택과 외부 재학습을 서로 다른 문맥으로 구분합니다. 학습을 마친 모델도 이 저장본에 남기며, 완료 예측 JSON의 `details.training_checkpoint`에서 외부 재학습 모델의 상대경로를 확인합니다. 추론 재사용은 `Runner.load_checkpoint(path, device=...)`로 최적 모델과 스케일러를 읽는 방식입니다. 데이터와 모델 설정이 같을 때만 복구하며, 변경된 조건의 저장본을 강제로 읽지 않습니다.

Drive 백업은 기본적으로 꺼져 있습니다. Vast 장시간 실행에서는 외부 rclone 인증을 준비한 뒤 새 실험 전용 목적지를 지정합니다. 아래 명령은 **Vast 서버 Bash** 기준이며, Windows 경로와 `pwd -W`를 사용하지 않습니다.

```bash
export TSA_WORK="$PWD/work/asos_final_terrain_v1"
export TSA_RESULTS="$PWD/results/asos_final_terrain_v1"
export TSA_HORIZONS="0,3,6,12"
export RCLONE_CONFIG="$HOME/.config/rclone/tsa-vast.conf"
export TSA_DRIVE_REMOTE="gdrive:Colab_Notebooks/TSA/Result/DCRNN/ASOS_Terrain_v1"
export TSA_DRIVE_EVERY_EPOCHS=5

python -u -X utf8 scripts/run_dcrnn_vast.py --quick
```

코드는 백업 연결을 검증하고, 첫 epoch·5의 배수 epoch·학습 종료와 완료 실험 결과를 Drive에 복사·검증합니다. 백업이 실패하면 학습을 중단하고 로컬 저장본을 보존합니다. 직접 `final.experiments`를 실행할 때 `TSA_DRIVE_REMOTE`가 없으면 로컬 저장만 합니다. 위 공용 Vast 실행 파일은 `--local-only`를 명시한 경우 외에는 Drive 목적지가 없으면 시작을 거부합니다. Drive 인증 파일이나 토큰은 Git·업로드 ZIP·결과 폴더에 넣지 않습니다.

Drive에 마지막으로 업로드·검증된 저장본이 외부 복구 지점입니다. 인스턴스가 사라지면 그 이후 로컬에서 수행한 epoch는 되살릴 수 없습니다. 복구는 [운영 안내](DCRNN_DRIVE_RESUME_20261207.md)의 새 빈 결과 폴더 절차를 사용합니다. 백업이 있다고 작업용 디스크가 불필요해지는 것은 아닙니다. 실제 Drive 인증·전송과 Vast GPU 실행은 사용자 환경에서 별도 확인해야 합니다.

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

이번 수정은 합성 회귀·실제 소형 LightGBM·C/D CPU 학습·96지점 ASOS 소기간 읽기로 확인합니다. 전국 전체 재학습, 새 2024년 성능 수치, 최종 K·반경·λ 선정은 실행하지 않았습니다. 기존 검증 기록은 `VALIDATION_20261206.json`, 지형 포함 공용 s08 설정의 회귀·준비 검증은 [VALIDATION_S08_TERRAIN_20261207.json](VALIDATION_S08_TERRAIN_20261207.json)에 남깁니다.


## 전체 실행과 오류 보고서

전체 평가 대상 120곳을 각각 가리는 LOSO 실행에는 다음 진입점을 사용합니다. 기본은
Full·Nearest-K8·Wind-K8·Optimized-K8 순서, seed 11, h=0/3/6/12, 2023 validation입니다.

```bash
# Drive 연결과 환경변수 설정 후 최초 입력 준비까지 포함
python -u -X utf8 scripts/run_dcrnn_pipeline.py --prepare

# 입력 준비 완료 후 같은 전체 validation 재개 (완료 단위와 epoch 자동 재사용)
python -u -X utf8 scripts/run_dcrnn_pipeline.py

# 아직 s08 결과가 없으면 앞 세 정책만 먼저 수행
python -u -X utf8 scripts/run_dcrnn_pipeline.py --settings full nearest_k8 wind_k8

# validation 완료와 설정 확정 후 같은 전체 대상의 2024 재평가
python -u -X utf8 scripts/run_dcrnn_pipeline.py --phase final
```

입력 준비 단계는 별도 Python 프로세스로 실행하여 누수 검사 등에서 사용한 메모리 객체가
실제 모델 학습 입력에 남지 않게 합니다. 준비 단계 오류도 마지막 40줄의 정제된 출력과 함께
기록합니다. Optimized-K에 필요한 세 s08 파일이 없으면 해당 정책에서 중단하며 이전 결과는 보존합니다.

Python 예외가 발생하면 `$TSA_RESULTS/reports/errors/<UTC시각_UUID>.json`에 다음을 저장합니다.
모델·정책·단계·평가 지점·지평·seed·epoch·batch·마지막 완료 epoch/체크포인트, 예외 종류·메시지·
발생 파일/함수/줄 번호를 기록합니다. CUDA가 초기화된 경우 할당·예약 메모리도 기록합니다.
변수 전체·소스 코드 줄·환경변수 전체·외부 명령 원문/출력은 담지 않습니다. 메시지의 URL과 알려진
인증 정보 패턴을 제거합니다. 원래 오류는 보고서 저장이나 전송 실패로 덮어쓰지 않습니다.

Drive가 설정되어 있으면 정기 5epoch 백업을 기다리지 않고 `<TSA_DRIVE_REMOTE>/error_reports/`에
소형 오류 JSON을 즉시 복사하고 다운로드 SHA-256로 확인합니다. 각 전송 호출은 최대 30초이며
업로드와 검증이 따로 수행됩니다. 보고서 옆 `.upload.json`에 verified/failed/not_configured를 남깁니다.
보고서는 다음 정상 전체 결과 백업의 snapshots에도 포함됩니다.

학습 중단의 원인이 3GB 디스크 보호인 경우에도 진단을 남길 수 있도록, **64KiB 이하 오류 보고서만**
최소 실제 여유를 확인한 후 비상 저장·전송합니다. 학습 캐시와 모델 저장의 3GB 보호는 그대로입니다.
디스크가 완전히 찼거나 Drive 인증/네트워크가 끊겼으면 원격 기록을 보장할 수 없습니다.
로컬 보고서가 남았다면 연결을 고친 후 다음으로 미전송분을 재시도합니다.

```bash
python -u -X utf8 -m final.failure_report upload-pending
```

SIGKILL, OS OOM-killer, 서버 소멸·정전처럼 Python이 처리할 기회가 없는 종료는 즉시 오류 JSON을
생성/전송할 수 없습니다. 이런 경우 마지막으로 게시 검증된 학습 백업을 복구합니다. Ctrl+C처럼
Python이 받을 수 있는 중단은 보고서를 남기고 원래 중단을 전파합니다.


## DCRNN 관측소별 기상 특징 열 오류와 K64·K32 연속 실행

2026-12-07 Vast 실행에서 확인한 `d3_t2m`·`d3_psfc`·`d3_mslp` 누락 KeyError는 관측소별 전역 특징 열을 정렬하여 처리합니다. 누락은 NaN으로 유지하고, validation/test는 해당 학습 자료의 열 순서를 사용합니다. 원시 자료와 `features.py`의 생성 규칙을 바꾸거나 기존 대형 캐시를 삭제하지 않습니다. 기존 서버에서 수정 적용 후 `--prepare` 없이 다시 진행합니다. 원인·적용 범위·검증 한계는 [수정 안내](DCRNN_SCHEMA_FIX_20261207.md)를 따릅니다.

```bash
# 전체 120곳, seed 11; K64 validation/test → K32 validation/test
# Full은 한 번, Optimized 보류; 기존 서버에서는 --prepare 없이 재개
python -u -X utf8 scripts/run_dcrnn_sequence.py --ks 64 32
```

반경 50km에서 최대 64곳을 선택합니다. 유효 후보가 부족하면 있는 관측소만 사용하며 반경을 자동으로 넓히지 않습니다. Local-Full(50km)은 K 상한 없이 해당 후보 전체를 유지합니다. K8과 K64 결과는 설정명으로 분리합니다.

각 K의 validation/test 완료 후 분석용 ZIP을 Drive의 `exports/k64/`·`exports/k32/`에 직접 게시하고 다운로드 검증을 마친 뒤 다음 K를 시작합니다. ZIP에는 예측 결과·metrics.csv·manifest가 들어 있으므로 K32 진행 중에도 K64 결과만 내려받아 공유할 수 있습니다.
