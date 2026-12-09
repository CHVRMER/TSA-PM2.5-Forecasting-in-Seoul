# DCRNN Optimized-K64·K32: 팀원 실행 안내

2026-12-10 확정한 전달용 실행입니다. 완료된 [K64·K32 결과와 진단](../results/dcrnn_common12_20261210/README.md)은 보존하고, **Optimized-K만 지평별 독립 모델로** 학습합니다. 합집합 선택이나 공유 가중치 공동 학습으로 변경하지 않습니다. 공통 [s08 원본](../handoff/lightgbm_20261210/s08/)도 다시 학습하거나 수정하지 않습니다.

## 무엇을 실행하는가

- 고정 평가 12곳·seed 11·국내 후보 반경 50km·ASOS·지형·중국 3권역 글로벌 입력을 유지합니다.
- 학습에서 12곳의 정답과 PM 이웃을 모두 제외하고, 평가에서는 현재 목표 한 곳만 제외합니다.
- K64의 h=0 → 3 → 6 → 12, 이후 K32의 같은 순서입니다. 각 h는 `val → final`입니다.
- `val`: 2021–2022 학습·내부 미학습 지점의 2023년 성능으로 epoch 선택 → 외부 학습 지점으로 재학습 → 평가 12곳의 2023년 예측.
- `final`: 저장된 epoch 수를 사용해 2021–2023년으로 재학습 → 평가 12곳의 2024년 추론·점수 계산. 2025년 정답은 사용하지 않습니다.
- 처음부터 모두 수행하면 2K × 4h × 3적합 = **24회 적합**입니다. 원본 Full/Nearest/Wind 가중치로 초기화하지 않습니다.

기존 Full·Nearest·Wind는 공동 4출력 모델입니다. 이 Optimized와의 차이를 **선택 정책과 학습 방식을 합친 전체 방법 비교**로 보고합니다. 순수 관측소 선택 효과라고 단정하지 않습니다.

## 준비 입력

이미 생성된 준비 입력 폴더를 `--inputs`로 지정합니다. 필요 파일은 `panel.npz`, `stations_master.parquet`, `pairs_kr.parquet`, `met_at_station.parquet`, `terrain_station.parquet`입니다. `cohort_protocol.json`·`met_asos_provenance.json` 2개도 같은 폴더에 필요합니다. 관측소·기상 전처리, s08, 값 동등성 검사, 이전 Vast의 완료 K32 ZIP 검사는 실행하지 않습니다.

저장소를 clone한 뒤 프로젝트 루트에서 진행합니다. 팀원이 이 폴더를 갖고 있지 않은 경우에만 [공유 준비 입력 ZIP](https://github.com/CHVRMER/TSA-PM2.5-Forecasting-in-Seoul/releases/download/lightgbm-handoff-20261210/lightgbm_prepared_inputs_20261210.zip)을 별도로 내려받아 풉니다. 약0.84GB 파일을 Git 코드에 포함하거나 매 실행 다시 받지 않습니다.

```bash
# 선택 사항: 이미 준비 입력이 있으면 생략합니다.
mkdir -p handoff-downloads work/shared_prepared_inputs
curl -fL --retry 3 \
  'https://github.com/CHVRMER/TSA-PM2.5-Forecasting-in-Seoul/releases/download/lightgbm-handoff-20261210/lightgbm_prepared_inputs_20261210.zip' \
  -o handoff-downloads/lightgbm_prepared_inputs_20261210.zip
python -m zipfile -e handoff-downloads/lightgbm_prepared_inputs_20261210.zip work/shared_prepared_inputs
```

## Linux / Vast / 서버 실행

기존에 실행 중인 checkout에 pull하지 말고, 팀원 작업용 별도 clone에서 시작합니다. CUDA PyTorch가 제공되는 GPU 환경에서는 기존 환경을 사용하고 나머지 의존성만 설치합니다. 코드에는 인증키를 넣지 않습니다.

```bash
git clone https://github.com/CHVRMER/TSA-PM2.5-Forecasting-in-Seoul.git TSA-DCRNN-Optimized
cd TSA-DCRNN-Optimized
python -m pip install -r requirements-dcrnn.txt

# 이미 준비된 폴더의 실제 경로로 지정합니다.
INPUTS="$PWD/work/shared_prepared_inputs"

# Drive 백업을 사용하는 경우에만, 본인의 기존 rclone 연결을 지정합니다.
# export RCLONE_CONFIG="$HOME/.config/rclone/tsa-vast.conf"
# export TSA_DRIVE_REMOTE="gdrive:TSA/DCRNN/Team_Optimized_Common12"
export TSA_DRIVE_EVERY_EPOCHS=5

LOG="dcrnn_optimized_$(date +%Y%m%d_%H%M%S).log"
nohup python -B -u -X utf8 scripts/run_dcrnn_optimized.py \
  --inputs "$INPUTS" \
  --work "$PWD/work/dcrnn_optimized_common12" \
  --results "$PWD/results/dcrnn_optimized_common12" \
  --ks 64 32 --device cuda \
  > "$LOG" 2>&1 < /dev/null &
echo "PID=$! LOG=$LOG"
tail -f "$LOG"
```

`tail -f`는 로그만 보여 줍니다. 여기서 Ctrl+C를 눌러도 nohup 학습은 계속됩니다. 같은 work/results를 동시에 두 프로세스로 실행하지 않습니다. Drive가 설정되지 않으면 로컬 체크포인트만 저장합니다. 연결된 Drive가 실패하면 조용히 무시하지 않고 중단합니다.

## Windows Git Bash 실행

동일한 준비 입력을 사용합니다. `pwd -W`로 Windows 경로를 전달합니다. 기존 Python 가상환경을 사용할 때에는 `PY`만 바꾸면 됩니다.

```bash
PY="./.venv/Scripts/python.exe"
ROOT="$(pwd -W)"
"$PY" -B -u -X utf8 scripts/run_dcrnn_optimized.py \
  --inputs "$ROOT/work/shared_prepared_inputs" \
  --work "$ROOT/work/dcrnn_optimized_common12" \
  --results "$ROOT/results/dcrnn_optimized_common12" \
  --ks 64 32 --device cuda
```

## 재개·추론·저장 공간

같은 명령을 다시 실행하면 완료 예측 단위는 재사용하고, 미완료 학습은 마지막 완료 epoch의 모델·optimizer·scaler·난수 상태에서 재개합니다. 첫 epoch 도중의 중단이면 그 epoch부터 다시 시작합니다. 다른 코드/입력/환경/규칙의 체크포인트를 강제로 연결하지 않습니다.

새 전용 work는 원본 준비 입력을 연결하고, 별도의 Optimized 캐시를 사용합니다. 지평별 val/final 완료가 확인된 뒤 해당 파생 캐시만 정리하며 준비 입력·예측·규칙·모델 저장본은 보존합니다. 기존 3GB+안전 여유+예정 쓰기량 보호가 유지됩니다. 32GB 저장공간은 빠듯할 수 있으므로 기존 대형 특징 캐시가 없는 전용 디스크에서 실행합니다.

최종 모델은 `results/dcrnn_optimized_common12/graph_training/`에 남습니다. 완료 예측 단위의 JSON `details.training_checkpoint`가 해당 저장본의 상대경로를 가리킵니다. 같은 준비 입력과 학습 피처 순서로 `final.model_cd.Runner.load_checkpoint(...).predict(...)`를 사용할 수 있습니다. [저장·복구 계약](../final/DCRNN_DRIVE_RESUME_20261207.md)을 따릅니다.

## 결과를 해석할 때

중국 권역 요약 피처는 이 실행에도 유지됩니다. 기존 K32에서 확인된 중국 지연 농도의 극단 입력과 과대예측 가능성을 숨기지 않습니다. 공식 지표에서 큰 오차를 임의로 제외하거나 상한으로 잘라내지 않았습니다. [확인된 사실·유력 가설·미확인 항목](../results/dcrnn_common12_20261210/README.md)을 함께 읽습니다.

이번 전달은 학습 경로와 소형 CPU 회귀 검증입니다. 새 Optimized 본 학습·Vast GPU·실제 Drive 업로드를 여기서 수행했다는 뜻은 아닙니다. 실제 결과는 팀원이 실행한 뒤 별도로 추가합니다.
