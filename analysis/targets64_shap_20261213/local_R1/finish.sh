set -eu
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$(dirname "$0")"
PY=../../../.venv/bin/python
for h in 12 6 3 0; do
 while [ "$(find shap_parts -name "${h}_*.json" | wc -l | tr -d ' ')" -lt 64 ]; do
  if grep -q Traceback compute.log; then exit 1; fi
  sleep 15
 done
 "$PY" -B summary.py "$h"
 python3 -B figures.py "$h"
 echo "h=$h complete"
done
"$PY" -B compute.py
"$PY" -B checks.py
