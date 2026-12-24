#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"
source "$SCRIPT_DIR/multi_gpu_common.sh"

SWINB="$OFFICIAL_ROOT/shared/swinb"
BOXES="$SWINB/boxes"
FULL="$SWINB/full"
LOGDIR="$OFFICIAL_ROOT/logs/multi"
mkdir -p "$BOXES" "$FULL" "$LOGDIR"

if [[ ! -f "$SWINB/detect.done" ]]; then
  echo "[$(log_ts)] Swin-B detection sharded across GPUs: $MULTI_GPUS_STR"
  pids=()
  for shard_idx in "${!MULTI_GPUS[@]}"; do
    gpu="${MULTI_GPUS[$shard_idx]}"
    log="$LOGDIR/swinb_detect_shard${shard_idx}_gpu${gpu}.log"
    (
      export SAMWISE_GPU_INDEX="$gpu"
      select_gpu "$gpu"
      "$PY" -u "$CODE_ROOT/p1/detect_swinb_valid.py" \
        --tasks "$OFFICIAL_ROOT/main/p1/tasks.json" \
        --root "$DATA_ROOT" \
        --out "$BOXES" \
        --batch "${SAMWISE_SWINB_DETECT_BATCH:-2}" \
        --shard-index "$shard_idx" \
        --num-shards "$MULTI_NUM_GPUS"
    ) >"$log" 2>&1 &
    pids+=("$!")
    echo "[$(log_ts)] swinb detect shard=$shard_idx gpu=$gpu pid=$! log=$log"
  done
  wait_pids "swinb_detect" "${pids[@]}"
  n_boxes=$(find "$BOXES" -maxdepth 1 -type f -name "*.json" | wc -l)
  expected_tasks=$("$PY" -c 'import json,sys; print(len(json.load(open(sys.argv[1]))))' "$OFFICIAL_ROOT/main/p1/tasks.json")
  if [[ "$n_boxes" -ne "$expected_tasks" ]]; then
    echo "Swin-B box count mismatch: $n_boxes != $expected_tasks" >&2
    exit 1
  fi
  touch "$SWINB/detect.done"
fi

if [[ "${SAMWISE_SWINB_DETECT_ONLY:-0}" == "1" ]]; then
  echo "[$(log_ts)] SWINB_DETECT_ONLY_OK"
  exit 0
fi

if [[ ! -f "$SWINB/collect.done" ]]; then
  echo "[$(log_ts)] Swin-B four-branch collection on GPUs: $MULTI_GPUS_STR"
  pids=()
  for shard_idx in "${!MULTI_GPUS[@]}"; do
    gpu="${MULTI_GPUS[$shard_idx]}"
    log="$LOGDIR/swinb_collect_shard${shard_idx}_gpu${gpu}.log"
    (
      export SAMWISE_GPU_INDEX="$gpu"
      select_gpu "$gpu"
      "$PY" -u "$CODE_ROOT/p1/collect_valid.py" \
        --data-root "$DATA_ROOT" \
        --tasks "$OFFICIAL_ROOT/main/p1/tasks.json" \
        --boxes "$BOXES" \
        --ckpt "$WEIGHTS" \
        --out "$FULL" \
        --shard-index "$shard_idx" \
        --num-shards "$MULTI_NUM_GPUS" \
        --resume
    ) >"$log" 2>&1 &
    pids+=("$!")
    echo "[$(log_ts)] swinb collect shard=$shard_idx gpu=$gpu pid=$! log=$log"
  done
  wait_pids "swinb_collect" "${pids[@]}"
  n_full=$(find "$FULL" -maxdepth 1 -type f -name "*.npz" | wc -l)
  if [[ "$n_full" -ne "$expected_tasks" ]]; then
    echo "Swin-B full count mismatch: $n_full != $expected_tasks" >&2
    exit 1
  fi
  touch "$SWINB/collect.done"
fi

echo "[$(log_ts)] SWINB_BRANCHES_MULTI_OK"
