# DCRNN 학습 저장·Google Drive 백업·복구

2026-12-08 현재 DCRNN 주 실행은 [12곳 공통 모델](COMMON_DCRNN_20261208.md)입니다. 새 공통 결과/Drive 폴더와 `scripts/run_dcrnn_common_sequence.py`를 사용합니다. 아래 단일/120곳 LOSO 명령은 기존 진입점의 운영 기록이며 새 공통 실행과 구분합니다. 저장·복구의 안전 계약 자체는 유지합니다.

작성일: 2026-12-07. 현재 `final/`의 ASOS·지형 포함 미관측 지점 파이프라인에 적용합니다. 이전 `legacy/D/`의 서울 M1–M4T 코드를 실행하는 안내가 아닙니다.

## 저장하는 상태와 재개 범위

`final.experiments --model D`는 학습 중 매 완료 epoch의 상태를 `$TSA_RESULTS/graph_training/`에 저장합니다. 공통 학습 구현을 사용하는 C에도 같은 기능을 적용합니다.

| 저장 항목 | 복원 목적 |
|---|---|
| 현재 모델·optimizer 상태 | 마지막 완료 epoch 다음부터 학습 계속 |
| 최적 모델·최적 점수·선택 epoch | 조기 종료 후 원래 최적 모델 복원 |
| 종료 대기 횟수·완료 epoch | 중단 전과 같은 종료 판단 유지 |
| 스케일러·변수 순서 | 같은 정규화로 예측 |
| NumPy·Python·Torch CPU/CUDA 난수 상태 | 셔플·드롭아웃 등의 난수 흐름 복원 |
| 코드·입력 내용·학습 조건 서명 | 다른 목표나 설정의 상태를 잘못 읽는 것 방지 |

내부 검증의 epoch 선택, 외부 validation 재학습, 2024년 final 재학습은 별도 학습 문맥입니다. 목표·선택 정책·지평·seed·자료·학습 조건이 다르면 같은 저장본으로 재개하지 않습니다. 학습 완료 상태도 보존하므로 완료한 적합을 다시 호출할 때 불필요한 학습 update를 수행하지 않습니다.

이 기능은 **완료 epoch 경계 재개**입니다. 예를 들어 7 epoch를 저장한 뒤 8 epoch의 batch 도중 종료되면, 재실행 시 8 epoch를 처음부터 수행합니다. 첫 epoch가 끝나기 전에 중단되면 재개할 완료 학습 상태가 없습니다. 기존 완료 예측 체크포인트도 계속 사용합니다. `--no-resume`는 완료 예측과 graph 학습 상태의 재사용을 끄며 원자료나 기존 출력 파일을 삭제하는 명령은 아닙니다.

저장 도중 실패한 임시 파일은 완료 상태로 인정하지 않습니다. 체크섬과 metadata가 맞는 커밋된 저장본만 읽으며, 최신 파일이 손상된 경우에는 남아 있는 이전의 유효한 세대가 있는지 확인합니다. 체크포인트의 원본을 직접 편집하거나 불일치를 무시하지 마십시오.

## 학습한 모델을 추론용으로 다시 읽기

완료된 외부 재학습 모델의 체크포인트 경로는 완료 예측 체크포인트 JSON의 `details.training_checkpoint`에 `$TSA_RESULTS` 기준 상대경로로 기록합니다. 내부 epoch 선택용 모델과 외부 `val`/`final` 재학습 모델은 다른 저장본입니다. 최종 평가에 사용한 모델을 다시 읽을 때에는 해당 외부 재학습 결과의 경로를 사용합니다.

아래 `checkpoint_path`는 결과 루트와 이 상대경로를 합친 경로입니다. `samples`는 같은 선택 정책·입력 표현으로 만든 그래프 입력이며 `gcols` 변수 순서도 같아야 합니다. 같은 코드와 준비된 PM panel·master 좌표·시간축·지평을 먼저 설정한 뒤 사용합니다.

```python
from final.model_cd import Runner
runner = Runner.load_checkpoint(checkpoint_path, device="cuda")
prediction = runner.predict(samples)
```

`load_checkpoint`는 저장본의 **최적 모델과 스케일러**를 읽어 평가 모드로 전환합니다. 진행 중 저장본이면 그때까지의 최적 모델을 읽습니다. optimizer를 이어서 갱신하는 학습 재개는 원래 데이터·인수로 `fit()`을 호출하는 별도 경로입니다. 잘못된 코드·모델 구조·panel/master·시간축·변수 순서의 조합은 거절합니다.

## Google Drive 백업 켜기

코드에 Google 인증 정보를 넣지 않습니다. 기존 서버의 rclone `gdrive:` 연결이 유효하면 재사용할 수 있습니다. 새 서버에서는 외부 rclone 설정 파일을 준비하거나 [rclone 원격 인증 안내](https://rclone.org/remote_setup/)에 따라 사용자가 로그인해야 합니다. 설정 파일 내용·OAuth token·client secret을 채팅이나 학습 로그에 붙이지 않습니다.

Vast 서버 Bash에서 저장소 루트에 들어간 뒤 실행합니다.

```bash
unset TSA_DATA TSA_ASOS TSA_ASOS_META TSA_COHORT TSA_DEM TSA_LC TSA_COAST
export TSA_WORK="$PWD/work/asos_final_terrain_v1"
export TSA_RESULTS="$PWD/results/asos_final_terrain_v1"
export TSA_HORIZONS="0,3,6,12"
export RCLONE_CONFIG="$HOME/.config/rclone/tsa-vast.conf"
export TSA_DRIVE_REMOTE="gdrive:Colab_Notebooks/TSA/Result/DCRNN/ASOS_Terrain_v1"
export TSA_DRIVE_EVERY_EPOCHS=5

rclone version
rclone listremotes
```

`gdrive`는 rclone에 등록한 연결 이름입니다. 다른 이름이면 `TSA_DRIVE_REMOTE`도 맞춥니다. 이전 H48 결과 폴더 대신 이번 ASOS 실험 전용 경로를 사용합니다. rclone 설정 파일은 프로젝트와 `$TSA_RESULTS` 밖에 두고 업로드 ZIP에 넣지 않습니다. 이 설정은 새 터미널에서도 다시 적용해야 합니다.

명시한 Drive 백업은 학습 시작 전 원격 `probes/` 아래에서 실제 쓰기와 검증 연결을 확인합니다. 이 사전 검사는 빈 실험 snapshot을 게시하지 않으며, 초기 쓰기 성공만으로 학습 상태가 Drive에 백업되었다고 간주하지 않습니다. 그 후 첫 epoch, 기본 5·10·15… epoch, 조기·정상 학습 종료 및 완료 실험 결과를 복사·검증합니다. 간격은 `TSA_DRIVE_EVERY_EPOCHS`의 양의 정수로 바꿀 수 있습니다. `TSA_DRIVE_REMOTE`가 없으면 **Drive 업로드는 꺼져 있고 로컬 학습 저장만 수행**합니다.

```bash
# 입력 준비를 한 번 완료한 뒤, 먼저 작은 GPU 실행을 확인합니다.
python -u -X utf8 scripts/run_dcrnn_vast.py --quick

# quick 통과 후 같은 목표의 정상 validation
python -u -X utf8 scripts/run_dcrnn_vast.py
```

공용 `scripts/run_dcrnn_vast.py`는 기본적으로 Drive 목적지와 CUDA, 준비된 지형을 확인하고 미설정이면 학습 전에 중단합니다. 기본은 중랑구 한 곳·Nearest-K8·validation·seed 11·h=0/3/6/12입니다. `--setting full`, `--setting wind_k8`, `--setting optimized_k8`, `--phase final`로 조건을 바꿀 수 있습니다. `--all-targets`는 작은 정상 실행의 시간·용량을 확인한 뒤에만 사용합니다. 의도적인 로컬 진단에는 `--local-only`가 있지만, Drive가 필요한 본 실행에서 백업 오류를 우회하는 옵션으로 사용하지 않습니다. 직접 `final.experiments`를 실행하는 경우에는 Drive 환경변수 미설정이 허용되므로 공용 Vast 실행 파일을 우선 사용합니다.

SSH 연결이 끊겨도 작업을 유지하려면 서버에서 `tmux new -s dcrnn` 같은 세션 안에서 실행할 수 있습니다. 터미널 세션 유지와 체크포인트·Drive 백업은 다른 기능입니다. GPU 사용 가능 여부와 RAM·디스크 사용량은 작은 실행에서 확인합니다. quick 결과는 발표 성능으로 사용하지 않습니다.

## 백업 성공과 실패

로컬에서 저장을 마친 뒤 Drive 복사와 검증을 동기적으로 수행합니다. 업로드·체크섬 확인·게시 완료 확인이 끝난 세대만 원격 복구 지점으로 인정합니다. 동기화 중 원본이 바뀌거나 업로드가 불완전하면 성공으로 기록하지 않습니다. `rclone sync`나 원격 삭제로 원본을 맞추는 방식은 사용하지 않습니다. 관련 동작은 [rclone copy](https://rclone.org/commands/rclone_copy/)와 [rclone check](https://rclone.org/commands/rclone_check/)를 따릅니다.

인증 만료·네트워크·할당량 등으로 활성화된 백업이 실패하면 학습을 계속 진행하지 않고 중단합니다. 이미 저장한 로컬 체크포인트와 이전 원격 게시 세대는 보존합니다. 연결을 고친 뒤 같은 명령으로 재실행합니다. 실패 메시지가 있었는데 결과가 모두 Drive에 있다고 간주하지 마십시오.

학습 상태·검증 기록·예측·공통 s08 규칙은 결과 백업 대상으로 보존하지만, 큰 특징 캐시와 원자료 전체를 매 epoch Drive에 다시 전송하지 않습니다. 입력 ZIP과 기준 코드 버전을 별도로 보관해야 새 서버에서 같은 입력을 준비할 수 있습니다. rclone 인증파일·임시 저장 파일은 결과 백업 대상이 아닙니다.

인스턴스가 강제로 사라진 뒤에는 추가 업로드를 할 수 없습니다. Drive에 마지막으로 **복사와 검증까지 성공한 epoch**가 복구 가능한 지점입니다. 로컬 마지막 저장 epoch와 다를 수 있습니다. 더 짧은 손실 범위가 필요하면 백업 간격을 줄일 수 있으나 전송 시간과 Drive 사용량이 증가합니다.

## 새 서버로 복구

1. 같은 코드 버전과 업로드 입력을 새 서버에 준비합니다.
2. Google Drive rclone 연결을 설정합니다.
3. 기존 파일이 없는 **새 결과 경로**로 검증된 게시 세대를 복구합니다.
4. 같은 고정 명부·지형 포함 입력·지평·seed·선택 정책을 사용합니다. 입력 준비가 이미 완료된 기존 작업 폴더를 덮어쓰지 않습니다.
5. 동일한 실험 명령을 실행하고 복원된 완료 epoch를 확인합니다.

```bash
# 기존 결과 경로를 덮어쓰지 않는 새 빈 경로를 지정합니다.
python -u -X utf8 -m final.drive_backup restore \
  --results "$PWD/results/asos_final_terrain_restored" \
  --remote "$TSA_DRIVE_REMOTE"

export TSA_RESULTS="$PWD/results/asos_final_terrain_restored"
python -u -X utf8 scripts/run_dcrnn_vast.py
```

새 서버 경로에서 곧바로 `--phase final`만 실행하면 검증 epoch 기록의 기존 경로 기반 서명이 맞지 않아 중단될 수 있습니다. 먼저 같은 설정·목표·seed의 `val`을 위 명령으로 재실행해 새 경로의 검증 metadata를 생성한 뒤 `--phase final`을 실행합니다. 입력 내용과 학습 조건이 일치하면 이 val 적합은 복구한 graph 저장본을 활용하므로 학습을 무조건 처음부터 반복하는 것은 아닙니다.

graph 학습 저장본은 파일 경로·mtime 대신 입력 내용과 학습 문맥을 대조하므로 새 서버 경로에서도 일치하는 학습 상태를 찾도록 구성합니다. 기존 완료 예측 `RunCache`는 별도의 경로 기반 서명을 사용하므로, 복사한 모든 완료 예측이 새 서버에서 즉시 재사용된다고 보장하지 않습니다. 이 경우 일치하는 graph 적합 저장본을 복구해 예측을 다시 생성할 수 있습니다. 코드·자료·표본·변수 순서·학습 조건이 달라지면 임의로 같은 상태로 취급하지 않습니다.

학습 재개 identity에는 PyTorch 공개 버전(`+cpu`/`+cu...` 접미사 제외)과 NumPy·pandas의 정확한 버전도 포함합니다. 새 서버에서는 이 버전을 맞추어야 일치하는 학습 상태로 재개할 수 있습니다. GPU 종류·운영체제·스레드·CUDA/backend 설정이 달라지면 감사 경고를 남기고 복원할 수 있지만 bit 단위로 같은 연산 결과를 보장하지는 않습니다. 모델과 난수 상태를 복원하는 것과 하드웨어의 결정론은 구분합니다.

## Volume과 작업 디스크

Drive 백업이 있으면 별도 Vast Volume을 필수로 빌릴 필요는 없습니다. 다만 코드·입력·캐시·학습 중 저장을 위한 인스턴스 디스크는 필요합니다. 기존 3GB+안전 여유+예정 쓰기량 중단 장치를 유지합니다. Google Drive 백업을 작업용 디스크 대신 매 batch 직접 읽고 쓰는 방식으로 사용하지 않습니다.

Vast Stop은 인스턴스 디스크를 보존하지만 Destroy는 해당 디스크를 삭제합니다. Volume도 같은 물리 서버에 묶인 저장공간이며 Drive와 같은 외부 복사본은 아닙니다. 인스턴스를 폐기하기 전에 마지막 백업 성공과 복구 가능한 게시 세대를 확인합니다. [Vast 저장공간 안내](https://docs.vast.ai/guides/instances/storage/types)

## 검증 범위

학습 수학·시간 분할·관측소 선택·피처·정규화 정의·시드는 바꾸지 않습니다. 저장·복원·백업이 실험 프로토콜의 새 튜닝 단계가 되지 않도록 내부/외부 적합을 구분합니다. 원자료·고정 명부·이전 결과는 수정하지 않습니다.

구현 검증은 작은 실제 CPU 학습의 연속/재개 비교와 가짜 rclone 백엔드의 업로드 실패·손상·복구 회귀로 수행합니다. 실제 Google Drive 인증·외부 업로드·Vast GPU 실행을 수행한 증거와 구분합니다. 실제 계정 연결과 작은 쓰기/복구 검사는 사용자의 Vast 환경에서 완료해야 합니다. 과거 검증 JSON이나 서울 실험 수치를 새 코드의 성능 증거로 바꾸지 않습니다.

236개 회귀 검사의 환경·범위·제한은 [VALIDATION_DCRNN_DRIVE_20261207.json](VALIDATION_DCRNN_DRIVE_20261207.json)에 기록했습니다.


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
