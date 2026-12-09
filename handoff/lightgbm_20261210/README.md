# LightGBM 완료 기록과 서버 재개

이 묶음은 **2026-12-10 00:37:30 KST에 고정한 실행 상태**입니다. 정확한 기준 시각은 [snapshot.json](snapshot.json)의 `snapshot_started_at`입니다. 완료된 s08과 A 검증, B Local-Full의 완료 단위만 공유합니다. 로컬 작업은 스냅샷 이후에도 계속 실행될 수 있습니다.

## 완료 범위

| 작업 | 공유하는 완료 범위 |
|---|---|
| 입력 준비 | 국내 후보 504곳·평가 120곳의 PM/ASOS/지형 준비 및 누수 검사 통과 |
| s08 | h=0/3/6/12 모두 완료, seed 11, 800 rounds, 선택 안정성 재표집 0 |
| A 기본 기준선 | 120곳의 2023년 validation 예측 기록 완료 |
| B Local-Full(50km) | 7곳의 네 지평과 8번째 지점의 h=0 = 29/480 완료 단위, 전국 집계 미완료 |
| B Nearest/Wind/Optimized K64/32/16 | 본 실험 미진행 |
| 본 실험 2024년 final | 미진행. 포함된 `__quick` 파일은 실행 검사이며 본 성능 결과가 아님 |

A의 유효 정답 사례 수는 [검증 지표](A_full_validation_metrics.csv)에 따릅니다. B [부분 예측](B_full_validation_partial.parquet)과 [부분 지표](B_full_validation_partial_metrics.csv)는 7곳의 네 지평과 8번째 지점의 h=0만 포함합니다. 서로 다른 평가 범위의 A 전체 점수와 B 부분 점수를 직접 우열 비교하지 않고, 같은 관측소·시각·지평의 공통 사례에서 비교합니다.

## 자료 구성

- [s08/](s08/): 원본 `optimal_groups.parquet`, `optimization_manifest.json`, `shap_groups.parquet`.
- [lightgbm_completed_state.zip](lightgbm_completed_state.zip): SHA-256·행 수·단위 설정을 확인한 완료 체크포인트, 검증 학습 횟수, A 집계 예측 및 별도 quick 예측. B의 미완료 트리 상태나 그래프 가중치는 포함하지 않습니다.
- [snapshot.json](snapshot.json): 소스·입력·환경·아카이브 해시와 완료 단위 명부.
- [requirements-handoff.txt](requirements-handoff.txt): 실제 실행의 core 패키지 버전.
- [로그](run_log_redacted.txt): 개인 경로를 `<REPO>` 등으로 치환한 실행 기록.
- [benchmarks/](benchmarks/): 맥의 제한된 벤치마크 기록. 전국 모델 완주 시간 또는 C/D 본 실험 성능으로 해석하지 않습니다.
- 준비 입력 ZIP: [GitHub 릴리스](https://github.com/CHVRMER/TSA-PM2.5-Forecasting-in-Seoul/releases/tag/lightgbm-handoff-20261210)의 `lightgbm_prepared_inputs_20261210.zip`.

약 0.84GB의 준비 입력은 릴리스 첨부로 제공하고 Git 커밋에는 넣지 않습니다. PM 패널·관측소 명부·관계표·보간 기상·지형의 실제 입력 바이트를 유지하며, 부가 기상 provenance의 개인 절대 경로만 저장소 상대 경로로 정리했습니다. 수십 GB의 `features/` 캐시는 포함하지 않습니다.

## 새 Linux 서버에서 복원

기존 C/D 결과와 학습 코드를 보존하려면 **별도 checkout·가상환경·새 work/results 경로**를 사용합니다. 새 경로는 비어 있어야 합니다. Python 3.12 이상에서 core 패키지를 설치합니다. 이 B 실행에는 PyTorch가 필요하지 않습니다.

```bash
git clone https://github.com/CHVRMER/TSA-PM2.5-Forecasting-in-Seoul.git TSA-LightGBM-handoff
cd TSA-LightGBM-handoff
git checkout lightgbm-handoff-20261210
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r handoff/lightgbm_20261210/requirements-handoff.txt

mkdir -p handoff-downloads
curl -fL --retry 3 \
  'https://github.com/CHVRMER/TSA-PM2.5-Forecasting-in-Seoul/releases/download/lightgbm-handoff-20261210/lightgbm_prepared_inputs_20261210.zip' \
  -o handoff-downloads/lightgbm_prepared_inputs_20261210.zip

python scripts/restore_lightgbm_handoff.py \
  --prepared-inputs handoff-downloads/lightgbm_prepared_inputs_20261210.zip
```

복원기는 소스와 패키지 버전, ZIP 해시, 준비 입력의 내용 해시, 완료 예측의 설정·행 수·SHA-256을 확인합니다. **이 검사를 통과한 동일 입력·동일 코드에서만**, 경로에 의존하는 특징 서명을 새 경로 기준으로 계산해 완료 단위를 연결하고 원본 `RunCache.load()`로 재검증합니다. 서명 검사를 끄거나 손상된 기록을 완료로 강제하지 않습니다. 결과에 복원 receipt를 남깁니다. 미완료 단위는 처음부터 학습합니다.

서버에서 입력을 다시 생성하면 파일 바이트나 시각 서명이 달라질 수 있으므로 복원 뒤 `s01/s04/s03/pairs`를 재실행하지 않습니다. 원본 입력 ZIP을 사용하지 않을 경우 완료 단위의 자동 재사용을 보장하지 않습니다. C/D epoch 체크포인트에는 이 복원기를 사용하지 않습니다.

## 남은 검증 실행

```bash
export TSA_WORK="$PWD/work/asos_lightgbm_handoff_20261210"
export TSA_RESULTS="$PWD/results/asos_lightgbm_handoff_20261210"
export TSA_HORIZONS="0,3,6,12"

# 서버: 필요하면 tmux 안에서 실행
bash scripts/run_lightgbm_sequence.sh val

# Mac: 같은 실행기를 쓸 경우 유휴 잠자기 방지
# caffeinate -i bash scripts/run_lightgbm_sequence.sh val
```

공유 s08 3개 파일은 확인 후 재사용합니다. A와 완료된 B 단위도 재사용하고, Local-Full 나머지 → K64 → K32 → K16 순서로 각 K의 Nearest/Wind/Optimized validation을 수행합니다. 입력 준비는 최초 복원으로 대체하므로 `prepare`를 실행하지 않습니다.

전체 validation 완료 후 내부 2023년 `selection_scores`로 설정을 고정하고, 다음 명령으로 2021–2023년 재학습 및 2024년 평가를 수행합니다.

```bash
bash scripts/run_lightgbm_sequence.sh final
```

원본 B의 120곳 LOSO·seed 11·32칸 표현·네 지평·학습 및 조기 종료 설정을 유지합니다. 현재 B 설정은 **CPU**입니다. GPU가 달린 서버에 옮기는 것만으로 B의 CUDA 사용이 켜지지는 않습니다. CUDA 전환이나 평가 범위 변경은 별도 코드·결과 문맥에서 검증하며 원본 체크포인트의 동일성 검사를 우회하지 않습니다.

## 진행 화면과 저장 공간

```bash
python scripts/monitor_lightgbm.py --repo "$PWD" \
  --work "$TSA_WORK" --results "$TSA_RESULTS" --port 8765
```

모니터는 `127.0.0.1:8765`의 읽기 전용 화면입니다. 원격 접속에는 SSH 포트 전달을 사용합니다. 전체 특징 캐시가 계속 커지므로 충분한 서버 디스크가 필요하며 원본 3GB+여유 공간 보호를 유지합니다.

이 자료의 120곳 LOSO와 새 DCRNN의 12곳 공통 모델은 학습 제외 규칙이 다릅니다. C/D·SARIMAX와 직접 성능 비교할 때 평가 위치·학습 제외·기상 입력·국외 입력·기간·공통 사례를 먼저 일치시킵니다. 최종 성능의 관측소×공유 7일 블록 신뢰구간은 별도 비교 평가에서 계산합니다. s08의 재표집 0은 이 최종 신뢰구간을 끄는 설정이 아닙니다.
