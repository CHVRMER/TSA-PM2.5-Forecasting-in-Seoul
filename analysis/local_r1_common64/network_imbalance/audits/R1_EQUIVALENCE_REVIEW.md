# 완료된 R1과 계획한 전체 피처 BASE의 동일성 확인

검토일: 2026-12-13 KST. 기존 코드·모델·예측·체크포인트를 변경하지 않았고 새로운 학습을 실행하지 않았습니다.

## 결론

**관측소 불균형 실험에서 이미 자체 전체 피처 R1을 학습했습니다. 이 R1은 방금 계획한 피처 제거 실험의 BASE와 같은 과학적 조건의 전체 피처 대조 모델입니다. 추가 BASE 재학습은 필요하지 않습니다.**

현재 피처 제거 결과 폴더의 `fits/`에는 G1–G6만 있고 `BASE`는 없습니다. `analysis48/comparison_manifest.json`도 `pending_reference`, `local_reference_units: 0`입니다. 따라서 피처 제거 폴더에 BASE가 이미 생긴 것은 아니며, 불균형 실행기가 동일 분할의 R1을 별도로 학습한 상태입니다. 이 예측을 제거 실험의 참조로 연결하면 됩니다.

## 실제 기록으로 확인한 일치

네트워크 계약은 `d8588e72c2bfa0cf4f85e7a86dd170ec9fc1e7c81d42ad3431b90ef3c033cbd0`이며 원래 제거 실험 계약 `a676bfd201008119199fc90f7d30be89b45e76983758df96c9df7564a9668273`을 참조합니다.

- 대상 64곳, 내부 학습 305곳, 내부 검증 77곳, 최종 학습 440곳의 **관측소 코드 목록 전체**가 일치합니다.
- 피처 287개와 열 순서·범주 수준·원시 준비 입력 SHA-256·Wind-K64 선택 규칙이 같습니다.
- seed 11, LightGBM 4.7.0, 4스레드, 모델 하이퍼파라미터가 같습니다.
- 내부 튜닝의 최대 2,000회·patience 100, 선택 횟수의 1.1배 최종 재학습 규칙이 같습니다.
- 실제 R1의 튜닝 fit 계약에 들어 있는 학습·검증 표 metadata와 최종 fit 계약에 들어 있는 outer 표 metadata가 원래 제거 실험 mmap의 metadata와 **전체 사전 단위로 정확히 같습니다.** 실행 기록 자체로 확인했으며 현재 코드에서 분할을 재계산한 추정만으로 판단한 것이 아닙니다.
- `R1_reference_contract.json`은 원래 제거 실험 계약과 완전히 같습니다. 기존 비교 실행기의 명시적 참조 계약으로 사용할 수 있습니다.
- 각 튜닝 선택 JSON의 체크섬, 모델 파일 체크섬, fit 계약 식별자, 선택 횟수와 최종 모델 횟수 연결 검사를 통과했습니다.

## 실제 R1 학습 결과

| 지평 | 내부 선택 횟수 | 최종 학습 횟수 | 최종 학습 행 수 | 튜닝+최종 학습 시간 |
|---|---:|---:|---:|---:|
| h=0 | 1,463 | 1,609 | 3,676,502 | 약 17.1분 |
| h=3 | 887 | 975 | 3,675,231 | 약 14.8분 |
| h=6 | 535 | 588 | 3,673,948 | 약 10.9분 |
| h=12 | 152 | 167 | 3,671,386 | 약 5.0분 |

8회 학습 기록의 합계는 약 47.8분입니다. 데이터 처리·전체 불균형 실험 소요 시간과는 구분합니다. 네 지평 모두 `reused_model: false`, `resumed: false`인 자체 학습 결과입니다. 서로 다른 실행의 동일 조건 모델과 비트 단위 동일하다는 뜻이 아니라, 지금 필요한 동일 조건 대조 실험이 이미 완료됐다는 뜻입니다.

원래 평가 mmap에서 전체 64곳을 포함하는 지평별 192–256개 표본을 추출해 저장된 R1 Booster를 재예측했습니다. 모든 지평에서 저장 예측과 차이가 0이었습니다. h>0에서는 2025년으로 넘어가는 연말 표본이 저장 예측에서 제외돼 192개가 매칭됐습니다. 전체 SHAP이나 전체 모델 재학습을 수행한 것은 아닙니다.

## 원래 G5의 재사용 확인

R0는 네 지평 모두 완료된 G5에서 가져온 기록이며 `new_fit: false`입니다. 저장 marker에 기록된 원래 G5 파일 SHA가 현재 파일과 같고, R0와 G5의 관측소·시각·지평별 정답과 예측을 전량 대조해 완전히 일치함을 확인했습니다.

따라서 원래 제거 결과가 유지됐고, 중국을 제거한 G5/R0와 중국을 포함한 전체 피처 R1을 같은 입력·분할에서 비교할 수 있습니다.

## 피처 제거 비교에 연결하는 방법

다음은 모델 학습이 없는 비교 명령입니다. 다른 관련 실행이 종료된 상태에서 사용합니다. 기존 학습 가중치나 체크포인트를 BASE라는 이름으로 복사하거나 바꿀 필요가 없습니다.

```bash
cd "/c/Users/kimjy/.codex/worktrees/targets64-ablation/TSA"

PY="/c/Users/kimjy/Desktop/Time Series Analysis/Project/Revised_Project/Model/LightGBM/Sensorless_Local_20261204/.venv/Scripts/python.exe"
RUNNER="/c/Users/kimjy/.codex/.chatgpt-projects/g-p-6ac1f926d2208191acea97fababe2a07/output/Targets64_Ablation48_20261213/run_targets64_ablation48.py"
PROJECT="$(pwd -W)"
W="$PROJECT/work/targets64_ablation_v1"
R="$PROJECT/results/asos_lightgbm_targets64_ablation_v1"
NR="$PROJECT/results/targets64_network_imbalance_v1"

"$PY" -B -u -X utf8 "$RUNNER" compare \
  --project "$PROJECT" \
  --work "$W" \
  --results "$R" \
  --threads 4 \
  --reference \
    "$NR/predictions/R1__final__h0.parquet" \
    "$NR/predictions/R1__final__h3.parquet" \
    "$NR/predictions/R1__final__h6.parquet" \
    "$NR/predictions/R1__final__h12.parquet" \
  --reference-manifest "$NR/R1_reference_contract.json" \
  --n-boot 1000
```

외부 참조로 연결하므로 성공 후에도 `local_reference_units`는 0으로 유지됩니다. 성공 조건은 `status: complete_comparison`, 네 개 참조 파일 기록, 전체 24개 제거 예측 완료입니다. `local_reference_units: 4`가 필요한 경우는 제거 결과 폴더 안에 BASE 예측을 직접 만든 경우입니다.

정확한 검산 기록과 재현 코드는 `r1_equivalence_audit.json`, `audit_r1_equivalence.py`입니다.
