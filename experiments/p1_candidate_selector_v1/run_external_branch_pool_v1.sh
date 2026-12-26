#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "usage: $0 <davis|ytvos> <view-root> <out-root> [limit]" >&2
  exit 2
fi

DATASET="$1"
VIEW_ROOT="$2"
OUT_ROOT="$3"
LIMIT="${4:-0}"
DOC_ROOT=/mnt/data0/qiaomai/Documents
CROSS_ROOT="$DOC_ROOT/reports/p1p2_zero_empty_cross_dataset_v1"

export SAMWISE_DATASET="$DATASET"
source "$CROSS_ROOT/code/scripts/env.sh"
export OFFICIAL_VALID_ROOT="$OUT_ROOT"
export SAMWISE_WORK_ROOT="$OUT_ROOT"
export SAMWISE_DATA_ROOT="$VIEW_ROOT"
export SAMWISE_WEIGHTS="$DOC_ROOT/weights/samwise_ytvos.pth"
export PYTHONPATH="$DOC_ROOT/reports/p1_candidate_selector_v1/code:$PYTHONPATH"
export SAMWISE_GPU_INDEX="${SAMWISE_GPU_INDEX:-2}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

mkdir -p "$OUT_ROOT/shared/boxes" "$OUT_ROOT/shared/full" "$OUT_ROOT/logs"
gpu2_index

if [[ ! -f "$OUT_ROOT/detector.done" ]]; then
  "$PY" -u "$CROSS_ROOT/code/p1/detect_valid.py" \
    --data-root "$VIEW_ROOT" \
    --tasks "$VIEW_ROOT/tasks.json" \
    --out "$OUT_ROOT/shared/boxes" \
    --limit "$LIMIT" \
    --resume \
    >"$OUT_ROOT/logs/detector.log" 2>&1
  if [[ "$LIMIT" == "0" ]]; then
    touch "$OUT_ROOT/detector.done"
  fi
fi

if [[ ! -f "$OUT_ROOT/collect.done" ]]; then
  "$PY" -u "$CROSS_ROOT/code/p1/collect_valid.py" \
    --data-root "$VIEW_ROOT" \
    --tasks "$VIEW_ROOT/tasks.json" \
    --boxes "$OUT_ROOT/shared/boxes" \
    --ckpt "$SAMWISE_WEIGHTS" \
    --out "$OUT_ROOT/shared/full" \
    --limit "$LIMIT" \
    --resume \
    >"$OUT_ROOT/logs/collect.log" 2>&1
  if [[ "$LIMIT" == "0" ]]; then
    touch "$OUT_ROOT/collect.done"
  fi
fi

echo "EXTERNAL_BRANCH_POOL_OK $DATASET limit=$LIMIT"
