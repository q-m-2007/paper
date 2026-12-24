#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

export SAMWISE_MULTI_GPUS="${SAMWISE_MULTI_GPUS:-$SAMWISE_GPU_INDEX}"
export SAMWISE_P2_SINGLE_GPU="${SAMWISE_P2_SINGLE_GPU:-$SAMWISE_GPU_INDEX}"
export SAMWISE_K8_GPUS="${SAMWISE_K8_GPUS:-$SAMWISE_GPU_INDEX}"
export SAMWISE_EXPORT_GPUS="${SAMWISE_EXPORT_GPUS:-$SAMWISE_GPU_INDEX}"

bash "$SCRIPT_DIR/run_shared_raw_multi.sh"
bash "$SCRIPT_DIR/run_p1_main_multi.sh"
bash "$SCRIPT_DIR/run_p2_features.sh" main
bash "$SCRIPT_DIR/run_export.sh" main

mkdir -p "$OFFICIAL_ROOT/main/evaluation"
"$PY" -u "$CODE_ROOT/export/evaluate_cross_dataset.py" \
  --dataset "$SAMWISE_DATASET" \
  --doc-root "$DOC_ROOT" \
  --data-root "$DATA_ROOT" \
  --pred-root "$OFFICIAL_ROOT/main/submission/pngs" \
  --out-dir "$OFFICIAL_ROOT/main/evaluation"

echo "CROSS_DATASET_${SAMWISE_DATASET}_MAIN_OK"
