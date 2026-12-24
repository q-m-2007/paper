#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

bash "$SCRIPT_DIR/run_shared_raw_multi.sh"
bash "$SCRIPT_DIR/run_p1_main_multi.sh"
SAMWISE_GPU_INDEX="${SAMWISE_P2_SINGLE_GPU:-2}" \
  SAMWISE_K8_GPUS="${SAMWISE_MULTI_GPUS:-2}" \
  bash "$SCRIPT_DIR/run_p2_features.sh" main
SAMWISE_EXPORT_GPUS="${SAMWISE_MULTI_GPUS:-2}" \
  bash "$SCRIPT_DIR/run_export.sh" main

SAMWISE_GPU_INDEX="${SAMWISE_QF_SINGLE_GPU:-2}" \
  bash "$SCRIPT_DIR/run_p1_queryfree.sh"
SAMWISE_GPU_INDEX="${SAMWISE_QF_SINGLE_GPU:-2}" \
  SAMWISE_K8_GPUS="${SAMWISE_MULTI_GPUS:-2}" \
  bash "$SCRIPT_DIR/run_p2_features.sh" queryfree
SAMWISE_EXPORT_GPUS="${SAMWISE_MULTI_GPUS:-2}" \
  bash "$SCRIPT_DIR/run_export.sh" queryfree

echo "OFFICIAL_VALID_P1P2_MULTI_BOTH_OK"
