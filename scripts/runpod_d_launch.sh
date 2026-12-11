set -e
cd /workspace/TSA
export TSA_WORK=/workspace/TSA/work/shared_prepared_inputs TSA_RESULTS=/workspace/TSA/results/common12 \
       TSA_HORIZONS=0,3,6,12 PYTHONUTF8=1 OMP_NUM_THREADS=7 MKL_NUM_THREADS=7
mkdir -p $TSA_RESULTS logs && cp handoff/lightgbm_20261210/s08/{optimal_groups.parquet,optimization_manifest.json,shap_groups.parquet} $TSA_RESULTS/
i=0
for u in "64 0" "64 3" "64 6" "64 12" "32 0" "32 3" "32 6" "32 12"; do
  set -- $u
  CUDA_VISIBLE_DEVICES=$((i % 2)) nohup python -B -u -X utf8 /workspace/TSA/scripts/runpod_d_unit.py $1 $2 > logs/d_k$1_h$2.log 2>&1 < /dev/null &
  echo "k$1 h$2 gpu$((i % 2)) pid $!"; i=$((i+1)); sleep 20
done
