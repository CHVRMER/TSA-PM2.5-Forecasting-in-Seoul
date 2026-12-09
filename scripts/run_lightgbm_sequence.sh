#!/usr/bin/env bash
# Run from the repository root. All model/data work uses existing repository modules.
# Usage: bash /path/to/run_lightgbm_sequence.sh val|final|prepare [--dry-run]
set -euo pipefail

PHASE="${1:-val}"
DRY_RUN=0
case "$PHASE" in prepare|val|final) ;; *) echo 'Usage: run_lightgbm_sequence.sh prepare|val|final [--dry-run]' >&2; exit 2 ;; esac
if [[ "${2:-}" == '--dry-run' ]]; then DRY_RUN=1; elif [[ $# -gt 1 ]]; then echo 'Unknown argument' >&2; exit 2; fi
if [[ $# -gt 2 ]]; then echo 'Too many arguments' >&2; exit 2; fi
[[ -f final/model_b.py && -f scripts/run_s08_seed11.py ]] || { echo 'Run from the TSA-PM2.5-Forecasting-in-Seoul repository root.' >&2; exit 2; }
PY="$PWD/.venv/bin/python"
[[ -x "$PY" ]] || { echo 'Missing .venv/bin/python. Create .venv and install requirements-local.txt first.' >&2; exit 2; }

# Match the original README's bundled-data configuration, using macOS paths.
unset TSA_DATA TSA_ASOS TSA_ASOS_META TSA_COHORT TSA_DEM TSA_LC TSA_COAST
export TSA_WORK="${TSA_WORK:-$PWD/work/asos_lightgbm_handoff_20261210}"
export TSA_RESULTS="${TSA_RESULTS:-$PWD/results/asos_lightgbm_handoff_20261210}"
export TSA_HORIZONS='0,3,6,12'
export PYTHONUNBUFFERED=1

if [[ "$DRY_RUN" == 0 ]]; then
  mkdir -p "$TSA_RESULTS/logs"
  LOG="$TSA_RESULTS/logs/lightgbm_${PHASE}_$(date '+%Y%m%d_%H%M%S').log"
  exec > >(tee -a "$LOG") 2>&1
  echo "Log: $LOG"
fi
run() {
  printf '\nCOMMAND:'
  printf ' %q' "$@"
  printf '\n'
  if [[ "$DRY_RUN" == 0 ]]; then "$@"; fi
}
B() {
  run "$PY" -u -X utf8 -m final.experiments --model B --setting "$1" --scheme loso --phase "$2" --seeds 11
}
A() {
  run "$PY" -u -X utf8 -m final.experiments --model A --setting full --scheme loso --phase "$1" --seeds 11
}
echo "Stage=$PHASE; seed=11; horizons=0,3,6,12; K order=64,32,16; LOSO=120 sites"
echo "WORK=$TSA_WORK"
echo "RESULTS=$TSA_RESULTS"

if [[ "$PHASE" == prepare ]]; then
  # Initial preparation only. Never rerun this stage over an existing experiment.
  if [[ "$DRY_RUN" == 0 && -d "$TSA_WORK" ]] && [[ -n "$(ls -A "$TSA_WORK")" ]]; then
    echo 'Prepared work already exists. Reuse it; do not rerun initial preparation.' >&2
    exit 2
  fi
  for MODULE in cohort s01_data s04_terrain s03_met; do
    run "$PY" -u -X utf8 -m "final.$MODULE"
  done
  run "$PY" -u -X utf8 -m final.features --pairs
  run "$PY" -u -X utf8 -m final.checks
  exit 0
fi
if [[ "$DRY_RUN" == 0 ]]; then
  for FILE in cohort_protocol.json panel.npz stations_master.parquet terrain_station.parquet met_at_station.parquet pairs_kr.parquet; do
    [[ -f "$TSA_WORK/$FILE" ]] || { echo "Missing prepared input: $TSA_WORK/$FILE. Complete input preparation first." >&2; exit 2; }
  done
fi
run "$PY" -c 'import numpy, pandas, pyarrow, scipy, lightgbm; print("LightGBM", lightgbm.__version__)'
run "$PY" -u -X utf8 -m final.cohort
run "$PY" -c 'from final.s08_optimize import require_terrain_inputs; require_terrain_inputs(); print("Terrain inputs verified")'

if [[ "$PHASE" == val ]]; then
  run "$PY" -u -X utf8 -m final.checks
  # Original shared selector: seed 11, 800 rounds, n_boot=0, all four horizons.
  if [[ -f "$TSA_RESULTS/optimal_groups.parquet" && -f "$TSA_RESULTS/optimization_manifest.json" && -f "$TSA_RESULTS/shap_groups.parquet" ]]; then
    run "$PY" -c 'import json,os,pandas as pd; from pathlib import Path; from final.s08_optimize import allowed_fn_from; p=Path(os.environ["TSA_RESULTS"]); m=json.loads((p/"optimization_manifest.json").read_text()); o=pd.read_parquet(p/"optimal_groups.parquet"); s=pd.read_parquet(p/"shap_groups.parquet"); assert m["seed"]==11 and m["horizons"]==[0,3,6,12] and m["rounds"]==800 and m["n_boot"]==0; assert sorted(o.h.unique())==[0,3,6,12] and sorted(s.h.unique())==[0,3,6,12]; [allowed_fn_from(o,h) for h in [0,3,6,12]]; print("Reusing completed shared s08 artifacts")'
  else
    run "$PY" -u -X utf8 scripts/run_s08_seed11.py
  fi
  # Original smoke-check scope. K64 replaces the README's K8 example.
  run "$PY" -u -X utf8 -m final.experiments --model A --setting full --scheme loso --phase val --seeds 11 --quick
  for QUICK_PHASE in val final; do
    run "$PY" -u -X utf8 -m final.experiments --model B --setting nearest_k64 --scheme loso --phase "$QUICK_PHASE" --seeds 11 --quick
  done
fi

# Local-Full and the simple IDW/spatial-persistence baseline run once per phase.
A "$PHASE"
B full "$PHASE"
for K in 64 32 16; do
  for POLICY in nearest wind optimized; do
    B "${POLICY}_k${K}" "$PHASE"
  done
done

if [[ "$PHASE" == val ]]; then
  echo 'Validation complete. Review internal_validation / selection_scores, freeze settings, then run this script with final.'
else
  FILES=("$TSA_RESULTS/predictions/A__full__loso__final__loso_h0-3-6-12.parquet"
         "$TSA_RESULTS/predictions/B__full__loso__final__loso_h0-3-6-12.parquet")
  for K in 64 32 16; do
    for POLICY in nearest wind optimized; do
      FILES+=("$TSA_RESULTS/predictions/B__${POLICY}_k${K}__loso__final__loso_h0-3-6-12.parquet")
    done
  done
  run "$PY" -u -X utf8 -m final.evaluate "${FILES[@]}" --by season wind_sector
fi
