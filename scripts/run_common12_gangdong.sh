#!/usr/bin/env bash
# Existing prepared Vast project only. New COMMON results/Drive scope; old LOSO stays untouched.
set -euo pipefail
[[ -f scripts/run_dcrnn_common_sequence.py ]] || { echo 'ERROR: apply the common-model patch, then cd to the existing project.' >&2; exit 1; }
export TSA_WORK="${TSA_WORK:-$PWD/work/asos_final_terrain_v1}"
for file in panel.npz stations_master.parquet pairs_kr.parquet met_at_station.parquet terrain_station.parquet; do
  [[ -f "$TSA_WORK/$file" ]] || { echo "ERROR: prepared input missing: $TSA_WORK/$file" >&2; exit 1; }
done
export TSA_RESULTS="${TSA_COMMON_RESULTS:-$PWD/results/asos_common12_gangdong_v1}"
if [[ -n "${TSA_COMMON_DRIVE_REMOTE:-}" ]]; then
  export TSA_DRIVE_REMOTE="$TSA_COMMON_DRIVE_REMOTE"
else
  drive_base="${TSA_DRIVE_REMOTE:-gdrive:Colab_Notebooks/TSA/Result/DCRNN/ASOS_Terrain_v1}"
  if [[ "$drive_base" == */Common12_Gangdong_v1 ]]; then
    export TSA_DRIVE_REMOTE="$drive_base"
  else
    export TSA_DRIVE_REMOTE="${drive_base%/}/Common12_Gangdong_v1"
  fi
fi
if [[ -z "${RCLONE_CONFIG:-}" && -f "$HOME/.config/rclone/tsa-vast.conf" ]]; then
  export RCLONE_CONFIG="$HOME/.config/rclone/tsa-vast.conf"
fi
export TSA_HORIZONS="0,3,6,12"
export TSA_DRIVE_EVERY_EPOCHS="${TSA_DRIVE_EVERY_EPOCHS:-5}"
export PYTHONDONTWRITEBYTECODE=1
command -v rclone >/dev/null || { echo 'ERROR: rclone is missing on this instance.' >&2; exit 1; }
if command -v pgrep >/dev/null; then
  if pgrep -f 'python.*(run_dcrnn_sequence|run_dcrnn_common_sequence|run_dcrnn_pipeline|run_dcrnn_vast)[.]py' >/dev/null; then
    echo 'ERROR: a DCRNN launcher is already running. Do not start a second writer/GPU job.' >&2
    exit 1
  fi
fi
printf 'Prepared work: %s\nNEW common results: %s\nNEW common Drive: %s\n' "$TSA_WORK" "$TSA_RESULTS" "$TSA_DRIVE_REMOTE"
rclone listremotes
python -u -X utf8 - <<'PY_CHECK'
from final import config as C
from final.common_protocol import DEFAULT_TARGETS
from scripts.run_dcrnn_common_sequence import ensure_namespace
from final.drive_backup import DriveBackup
ensure_namespace(DEFAULT_TARGETS)
backup=DriveBackup.from_env(C.RESULTS)
assert backup is not None, 'Drive backup is required.'
backup.preflight()
print('Common namespace and Drive preflight verified.', flush=True)
PY_CHECK
LOG="dcrnn_common12_gangdong_$(date +%Y%m%d_%H%M%S).log"
nohup python -u -X utf8 scripts/run_dcrnn_common_sequence.py \
  --ks 64 32 \
  > "$LOG" 2>&1 < /dev/null &
PID=$!
printf 'PID=%s LOG=%s\n' "$PID" "$PWD/$LOG"
printf 'View progress: tail -f %q\n' "$PWD/$LOG"
