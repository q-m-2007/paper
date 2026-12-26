#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 4 ]]; then
  echo "usage: $0 <davis|ytvos> <view-root> <out-root> <gpu0,gpu1,...>" >&2
  exit 2
fi

DATASET="$1"
VIEW_ROOT="$2"
OUT_ROOT="$3"
GPU_LIST="$4"
DOC_ROOT=/mnt/data0/qiaomai/Documents
CROSS_ROOT="$DOC_ROOT/reports/p1p2_zero_empty_cross_dataset_v1"
LOCAL_CODE="$DOC_ROOT/reports/p1_candidate_selector_v1/code"

export SAMWISE_DATASET="$DATASET"
source "$CROSS_ROOT/code/scripts/env.sh"
export OFFICIAL_VALID_ROOT="$OUT_ROOT"
export SAMWISE_WORK_ROOT="$OUT_ROOT"
export SAMWISE_DATA_ROOT="$VIEW_ROOT"
export SAMWISE_WEIGHTS="$DOC_ROOT/weights/samwise_ytvos.pth"
export PYTHONPATH="$LOCAL_CODE:$PYTHONPATH"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

IFS=',' read -r -a GPUS <<< "$GPU_LIST"
NUM="${#GPUS[@]}"
mkdir -p \
  "$OUT_ROOT/shared/boxes" \
  "$OUT_ROOT/shared/full" \
  "$OUT_ROOT/logs"

wait_all() {
  local label="$1"
  shift
  local failed=0
  for pid in "$@"; do
    if ! wait "$pid"; then
      failed=1
    fi
  done
  if [[ "$failed" != "0" ]]; then
    echo "$label shard failure" >&2
    exit 1
  fi
}

if [[ ! -f "$OUT_ROOT/detector.done" ]]; then
  pids=()
  for shard in "${!GPUS[@]}"; do
    gpu="${GPUS[$shard]}"
    log="$OUT_ROOT/logs/detector_shard${shard}_gpu${gpu}.log"
    (
      export CUDA_VISIBLE_DEVICES="$gpu"
      "$PY" -u "$LOCAL_CODE/detect_external_v1.py" \
        --data-root "$VIEW_ROOT" \
        --tasks "$VIEW_ROOT/tasks.json" \
        --out "$OUT_ROOT/shared/boxes" \
        --shard-index "$shard" \
        --num-shards "$NUM" \
        --resume
    ) >"$log" 2>&1 &
    pids+=("$!")
  done
  wait_all detector "${pids[@]}"
  touch "$OUT_ROOT/detector.done"
fi

if [[ ! -f "$OUT_ROOT/collect.done" ]]; then
  pids=()
  for shard in "${!GPUS[@]}"; do
    gpu="${GPUS[$shard]}"
    log="$OUT_ROOT/logs/collect_shard${shard}_gpu${gpu}.log"
    (
      export CUDA_VISIBLE_DEVICES="$gpu"
      "$PY" -u "$LOCAL_CODE/collect_external_v1.py" \
        --data-root "$VIEW_ROOT" \
        --tasks "$VIEW_ROOT/tasks.json" \
        --boxes "$OUT_ROOT/shared/boxes" \
        --ckpt "$SAMWISE_WEIGHTS" \
        --out "$OUT_ROOT/shared/full" \
        --shard-index "$shard" \
        --num-shards "$NUM" \
        --resume
    ) >"$log" 2>&1 &
    pids+=("$!")
  done
  wait_all collect "${pids[@]}"
  touch "$OUT_ROOT/collect.done"
fi

echo "EXTERNAL_BRANCH_POOL_SHARDED_OK $DATASET gpus=$GPU_LIST"
