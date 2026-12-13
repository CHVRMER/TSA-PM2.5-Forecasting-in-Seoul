#!/usr/bin/env bash
# Deterministic main baselines for the 64-target analysis: A_idw (h0) / A_persist (h3-12), setting=full, scheme=common.
# Run from anywhere; uses the repository code. Prepared inputs are read from TSA_WORK; nothing is trained.
set -e
cd "$(dirname "$0")/../.."          # repository root
PY="${PY:?set PY to the python with requirements-local.txt}"
unset TSA_DATA TSA_ASOS TSA_ASOS_META TSA_COHORT TSA_DEM TSA_LC TSA_COAST
export TSA_WORK="${TSA_WORK:?set TSA_WORK to the prepared inputs folder (README section 1)}"
export TSA_RESULTS="$(pwd -W)/results/asos_common64_A_v1"
export TSA_HORIZONS="0,3,6,12"
TARGETS=$("$PY" -c "from final.common_protocol import TARGETS64; print(' '.join(TARGETS64))")
echo "code: $(git log -1 --format='%h %s')"
for PHASE in final val; do
  echo "=== A full $PHASE  $(date '+%m-%d %H:%M:%S')"
  "$PY" -u -X utf8 -m final.experiments --model A --setting full --scheme common --scenario loso --phase $PHASE --seeds 11 --targets $TARGETS
done
echo "=== all done  $(date '+%m-%d %H:%M:%S')"
