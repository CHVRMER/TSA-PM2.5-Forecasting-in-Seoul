#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
TSA_ANALYSIS_PY="${TSA_ANALYSIS_PY:-/c/Users/kimjy/Desktop/Time Series Analysis/Project/Revised_Project/Model/LightGBM/Sensorless_Local_20261204/.venv/Scripts/python.exe}"
exec "$TSA_ANALYSIS_PY" -B -u wind_distance_shap.py "$@"
