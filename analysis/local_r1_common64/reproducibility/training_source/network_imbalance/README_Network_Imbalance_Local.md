# 국내외 입력 관측망 여섯 조건: 로컬 실행 안내

이 도구는 완료된 64곳 피처 제거 실험의 실제 계약·분할·입력을 바탕으로 국내외 관측소 불균형 실험을 실행합니다. 원래 checkout의 코드를 덮어쓰거나 기존 G5·원자료를 변경하지 않습니다. 이 안내 작성 과정에서 전국 학습은 실행하지 않았습니다.

검증 범위: 새 회귀 테스트47개 통과, 작은 실제 LightGBM 중단/재개·Sequence 동등성 확인, 실제 준비 자료의 한 지점·16개 원점에서 S/P 보호 입력·정답 동일성 확인, 실제 G5 네 지평의 예측 재사용과 원본 SHA 보존 확인을 완료했습니다. 전체64곳 S/P 학습과 성능 결과를 이미 확인했다는 뜻은 아닙니다.

## 1. 실행할 조건과 학습 수

| 국내 입력 정책 | 중국 없음 | 중국 포함 |
|---|---|---|
| R64: 원래 Wind-K64 | R0: 완료 G5 재사용 | R1: 호환 참조 또는 같은 분할의 자체 전체 피처 모델 |
| S32: 원래 Wind-K64 순위의 앞 최대32곳 | S0: 신규 | S1: 신규 |
| P20: 같은 R64 source를 군집 평균으로 집계 | P0: 신규 | P1: 신규 |

S32는 관측소 부분표집이며 기존 `wind_k32`와 다릅니다. P20은 같은 원관측소의 공간 집계입니다. 둘 다 기존 32셀 표현과 source 규칙을 유지합니다. S는 관련 선택 의존 특징을 재계산하고, P는 PM 셀만 바꿉니다.

- h=0·3·6·12, 모델 seed 11입니다.
- 2021–2022 내부 학습 → 내부 개발 지점의2023 검증 → 2021–2023 최종 학습 → 2024 평가입니다.
- 외부 평가64곳의2023년 성능표를 만드는 별도 validation 재학습은 하지 않습니다.
- S0/S1/P0/P1은 각8회(튜닝4+최종4), 신규 총32회입니다.
- 현재처럼 호환되는 팀원 R1이 없으면 기본 `--r1-mode auto`는 같은 G5 분할의 전체 피처 R1을8회 추가하여 **신규 총40회**로 비교까지 마칩니다.
- R0를 만들기 위한 추가 학습은 하지 않고 완료 G5를 가져옵니다.
- 기존 호환 R1이 있으면 재사용합니다. 학습 횟수와 부스팅 반복 수를 혼동하지 마세요.

## 2. 기본 폴더

기준 실험과 새 실험 경로를 구분해주세요.

| 항목 | 기본 위치 |
|---|---|
| 원래 코드 checkout | `C:/Users/kimjy/.codex/worktrees/targets64-ablation/TSA` |
| `--base-work` | 원래 checkout의 `work/targets64_ablation_v1` |
| `--base-results` | 원래 checkout의 `results/asos_lightgbm_targets64_ablation_v1` |
| 새 `--work` | 원래 checkout의 `work/targets64_network_imbalance_v1` |
| 새 `--results` | 원래 checkout의 `results/targets64_network_imbalance_v1` |
| 별도 실행기 | 이 패키지의 `run_network_imbalance.py` |

기준 폴더는 완료 G5의 실제 경로를 사용합니다. 이미 받은 PM·ASOS·지형을 사용하므로 다시 다운로드하지 않습니다. 기준 표가 다른 폴더에 있다면 그 실제 경로를 지정해야 하며 원래 계약을 수동으로 고치지 마세요.

실험 중 원래 checkout을 pull하거나 원래 학습 파일을 수정하면 고정 코드 검사에서 중단될 수 있습니다. 새 실행 코드는 이 별도 폴더에 둔 채 사용해주세요.

## 3. Git Bash 공통 설정

아래는 사용자 PC의 기본 경로입니다. 기존 G5를 다른 경로에서 실행했다면 `BW`와 `BR`만 실제 기준 경로에 맞춰주세요. `W`와 `R`은 새 실험용입니다.

```bash
cd "/c/Users/kimjy/.codex/worktrees/targets64-ablation/TSA"

PY="/c/Users/kimjy/Desktop/Time Series Analysis/Project/Revised_Project/Model/LightGBM/Sensorless_Local_20261204/.venv/Scripts/python.exe"
RUNNER="/c/Users/kimjy/.codex/.chatgpt-projects/g-p-6ac1f926d2208191acea97fababe2a07/output/Targets64_Network_Imbalance_Code_20261213/run_network_imbalance.py"

PROJECT="$(pwd -W)"
BW="$PROJECT/work/targets64_ablation_v1"
BR="$PROJECT/results/asos_lightgbm_targets64_ablation_v1"
W="$PROJECT/work/targets64_network_imbalance_v1"
R="$PROJECT/results/targets64_network_imbalance_v1"

unset TSA_DATA TSA_ASOS TSA_ASOS_META TSA_COHORT

COMMON=(
  --project "$PROJECT"
  --base-work "$BW"
  --base-results "$BR"
  --work "$W"
  --results "$R"
  --threads 4
)
```

이 변수들은 현재 Git Bash 창에만 설정됩니다. 새 터미널에서는 다시 설정해주세요. 실험에 필요한 패키지는 기존 LightGBM 가상환경을 사용합니다.

## 4. 검사 → 작은 입력 파일럿 → 여섯 조건 전체 실행

원래 G5 실험이 종료된 뒤 아래 명령을 실행해주세요. 기존 실험이 여전히 실행 중이면 동일 잠금을 획득할 수 없어 새 실행이 거부됩니다. 다른 프로세스를 자동 종료하거나 잠금 파일을 삭제하지 않습니다.

```bash
"$PY" -B -u -X utf8 "$RUNNER" check "${COMMON[@]}" &&

"$PY" -B -u -X utf8 "$RUNNER" pilot "${COMMON[@]}" \
  --pilot-origins 16 &&

time "$PY" -B -u -X utf8 "$RUNNER" run "${COMMON[@]}" \
  --r1-mode auto \
  --checkpoint-every 25 \
  --n-boot 1000
```

`check`는 계약·경로·버전 등을 검사합니다. `pilot`은 기본 파일럿 목표 `KR:111274`의2024년 원점16개에 대해 S/P 특징과 보호된 입력·정답의 동일성을 검사하며 **모델 학습을 하지 않습니다.** 파일럿 결과는 새 결과 폴더의 `pilot/`에 저장합니다.

기본 `run`은 R0/R1/S0/S1/P0/P1 전체와 네 지평을 대상으로 합니다. S0→S1→P0→P1을 진행한 뒤, 필요한 R1을 같은 분할로 학습하고 최종 분석까지 실행합니다. 내부 튜닝은 생략하지 않습니다.

특징 생성 시간도 있으므로 신규 fit 수만으로 전체 시간을 정확히 계산할 수는 없습니다. 이번 새 경로의 첫 실행 로그와 실제 단계 시간을 기준으로 판단해주세요.

## 5. 팀원 R1을 계속 기다리고 싶은 경우

전체 피처 모델을 직접 추가 학습하지 않고 S/P만 먼저 완료하려면 `run`에서 `--r1-mode wait`를 사용합니다.

```bash
time "$PY" -B -u -X utf8 "$RUNNER" run "${COMMON[@]}" \
  --r1-mode wait \
  --checkpoint-every 25 \
  --n-boot 1000
```

이 모드에서는 S/P 학습은 진행하지만 R1이 없으면 기준 대기를 남깁니다. 중국 유·무 S/P 비교는 가능해도 R1이 필요한 전체 상호작용은 대기할 수 있습니다. 이후 같은 결과 경로에서 `--r1-mode auto`로 재실행하면 완료한 S/P를 재사용하고 필요한 R1만 추가할 수 있습니다.

호환 외부 R1을 받았다면 `--reference`에 지평별 예측 Parquet들을, `--reference-manifest`에 실제 호환 실행 계약을 지정할 수 있습니다. 명부·seed·파일명만 같은 것은 충분하지 않습니다. 내부 split·입력·열/범주·선택·학습 규칙 검사를 유지합니다. 기존 모델을 자동 중단하거나 덮어쓰지 않습니다.

## 6. 중간 종료 후 자동 재개

컴퓨터가 꺼지거나 중단되면 공통 변수를 다시 설정하고 **동일한 `run` 명령**을 실행하세요. 처음부터 다시 학습하도록 결과 폴더를 지우지 마세요.

- 완료된 G5·R1 참조는 체크섬 검증 후 가져옵니다.
- 완료된 S/P 입력 관측소 patch는 그대로 사용하고 미완료 관측소 다음부터 이어 만듭니다.
- 내부 튜닝·최종 모델은 마지막 유효 부스팅 체크포인트에서 재개합니다.
- 완료된 모델은 다시 학습하지 않으며, 모델만 완료되고 예측이 없으면 필요한 예측을 생성합니다.
- 완료된 최종 예측은 다음 실행에서 건너뜁니다.
- 선택한 학습 횟수·모델·라벨·입력·스키마·버전이 다르면 조용히 강행하지 않고 거부합니다.

기본 체크포인트는25회 간격입니다. 정상 인터럽트에서는 가능한 마지막 완료 반복을 저장하며 강제 종료 시에는 마지막으로 안전하게 저장된 체크포인트부터 재개합니다. 새 데이터 관측소는 하나의 입력 저장 단위이므로 저장 전 중단된 관측소의 일부 작업은 다시 계산할 수 있습니다.

기본 `warm` continuation은 트리와 조기 종료 상태를 이어받습니다. LightGBM 텍스트 모델은 모든 내부 난수 상태를 저장하지 않으므로 한 번도 중단하지 않은 확률적 학습과 비트 단위로 같다고 보장하지 않습니다. 기존 피처 제거 실행과 같은 제한이며 재개 이력으로 남습니다. `--resume-policy replay`는 중단 fit만 처음부터 다시 학습하는 선택지이므로 시간 절약 목적의 기본 실행에서는 사용하지 않습니다.

## 7. 로그 해석

| 로그 문구 | 의미 |
|---|---|
| `Imported completed G5 as R0 ...; no training` | 완료 G5를 참조 조건으로 가져왔으며 R0 재학습 없음 |
| `Verifying/reusing frozen R table ...` | 기준 공유 표의 무결성을 확인하고 읽음 |
| `Building/resuming S32 station patches: 100/305 already committed` | 이미 저장한100곳을 유지하고 나머지를 생성 |
| `Reused complete P20 patch table ...` | 완성된 P 입력 patch를 다시 만들지 않음 |
| `Committed S32 patch ...; changed columns=...` | 한 관측소의 변경 입력을 정상 저장 |
| `Reused validated rounds ...` | 완료된 내부 튜닝의 선택 횟수 재사용 |
| `Resuming LightGBM tuning/final from iteration ...` | 부스팅 체크포인트부터 이어 학습 |
| `Reused completed ... final prediction` | 완료 최종 예측을 재사용하고 다음으로 이동 |
| `No compatible R1 ... fitting same-split full-feature BASE` | auto 모드에서 R1을 같은 분할로 추가 학습 |

`Preparing/reusing ...` 또는 `Fitting/reusing ...`은 단계 시작 안내이므로 그 한 줄만으로 새 학습인지 재사용인지 단정하지 마세요. 이후 구체적인 reuse/resume 로그를 함께 확인합니다.

## 8. 디스크와 메모리

기준 R 입력은 기존 mmap을 읽고, S/P는 **바뀐 열만 관측소별 float64 압축 Parquet patch**로 저장합니다. 변경되지 않은 열과 라벨을 정책·중국 유/무·지평마다 복제하지 않습니다. 학습 입력을 읽을 때는 최대2개 관측소 patch를 캐시해 메모리 사용을 제한합니다.

여유 공간3GB에64MiB와 다음 쓰기 예상량을 더한 안전 검사를 유지합니다. 부족하면 완료 결과를 보존하고 중단합니다. 압축 저장도 디스크가 전혀 필요하지 않은 것은 아닙니다.

**원래 mmap·준비 입력·G5 모델을 지우면 안 됩니다.** 새 patch는 기준 입력 위에 적용되는 변경분이므로 기준 표도 계속 필요합니다. 공간이 부족하면 임의 삭제 대신 어떤 경로가 부족한지 먼저 확인해주세요.

## 9. 상태·분석만 다시 실행

아래 명령은 학습이 실행 중이지 않을 때 사용하세요. 기준 실험과 새 실행이 같은 보호 잠금을 사용하므로 실행 중에는 거부될 수 있습니다. 잠금을 직접 지우지 마세요.

```bash
"$PY" -B -u -X utf8 "$RUNNER" status "${COMMON[@]}"

"$PY" -B -u -X utf8 "$RUNNER" analyze "${COMMON[@]}" \
  --n-boot 1000
```

`analyze`는 저장된 예측·진단·시간별 정답을 이용한 분석이며 새로운 모델 학습을 하지 않습니다. 분석만 중단됐다면 이 명령으로 다시 실행할 수 있습니다.

## 10. 결과 위치와 완료 판정

새 결과 폴더 아래에 다음을 확인합니다.

- `experiment_contract.json`: 새 여섯 조건 계약.
- `fits/`: 조건·지평별 모델, 선택 횟수, 체크포인트와 재개 기록.
- `predictions/`: `R0__final__h0.parquet` 등 전체24개 최종 예측과 완료 marker.
- `diagnostics/`: source 감소·P 압축·바람·시간별 정답의 실제 일평균/유효 시간 등.
- `analysis/analysis_manifest.json`: 전체 완료와 누락/대기 상태.
- `analysis/NETWORK_IMBALANCE_RESULTS.md`, `analysis/index.html`, 연간 SVG, 전체 CSV.
- `R1_reference_contract.json`: R1을 기존 피처 제거 비교에도 연결할 수 있는 기준 계약.

`all_six_conditions_complete: true`, `final_prediction_units: 24`, 누락0이면 필수 최종 예측이 모두 준비된 것입니다. 외부2023년 validation 결과가 없다는 이유로 미완료 처리하지 않습니다. wait 모드의 기준 대기와 학습 실패는 구분하세요.

ΔCN은 중국 없음 MAE−중국 포함 MAE이며 양수는 중국 입력의 추가 이득입니다. I_source/I_pool은 관련 네 방법 공통 사례에서 계산한 이득 차이입니다. 중국 이득이 커졌다고 최종 시스템 정확도가 반드시 좋아진 것은 아니므로 정책 비용과 절대 MAE도 함께 확인해주세요.

평가는 지점 동일 가중 MAE·RMSE·MBE, 두 계절·사계절·서풍·고농도 조건을 포함합니다. CI는 실제 정답 날짜7일 블록을1,000회 대응 재표집한 점별 구간이며 모델 학습 변동·다중비교 보정을 포함하지 않습니다. 부족한 블록이나 유효 반복은 구간 미제공 사유로 남습니다.

## 11. 새 R1을 기존 피처 제거 비교에 연결

여섯 조건이 끝나 R1 예측4개와 `R1_reference_contract.json`이 준비되면, 기존 피처 제거 모델을 다시 학습하지 않고 비교만 이어갈 수 있습니다. 기준 실험과 새 실험이 종료된 뒤 실행하세요.

```bash
ABLATION48="/c/Users/kimjy/.codex/.chatgpt-projects/g-p-6ac1f926d2208191acea97fababe2a07/output/Targets64_Ablation48_20261213/run_targets64_ablation48.py"

"$PY" -B -u -X utf8 "$ABLATION48" compare \
  --project "$PROJECT" \
  --work "$BW" \
  --results "$BR" \
  --threads 4 \
  --reference \
    "$R/predictions/R1__final__h0.parquet" \
    "$R/predictions/R1__final__h3.parquet" \
    "$R/predictions/R1__final__h6.parquet" \
    "$R/predictions/R1__final__h12.parquet" \
  --reference-manifest "$R/R1_reference_contract.json" \
  --n-boot 1000
```

피처 제거 효과는 `MAE(제거 모델)−MAE(전체 피처 R1)`이므로 양수가 악화입니다. 이번 중국 추가 이득의 양수 방향과 혼동하지 마세요. 기존 피처 제거 비교는 원래 `analysis48/`에, 이번 관측망 비교는 새 결과의 `analysis/`에 저장됩니다.

## 12. 보조 A 기준선

A 대비 보조 비교를 추가할 때는 원래 물리망의 **Local-Full(50km) 일반 IDW(h=0)**와 **원점 IDW 추정치를 유지하는 공간 지속(h=3·6·12)**을 사용합니다. 실제 목표값을 유지하는 시간 지속·SARIMA+IDW로 바꾸지 않습니다.

해당 파일은 `--baseline`으로 지정할 수 있습니다. 중국의 추가 이득과 I 계산에 A가 필수는 아니므로 A 파일이 없다는 이유로 여섯 조건 학습을 멈출 필요는 없습니다.
