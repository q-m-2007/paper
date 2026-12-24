#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"
source "$SCRIPT_DIR/multi_gpu_common.sh"

SHARED="$OFFICIAL_ROOT/shared/raw"
MAIN_P1="$OFFICIAL_ROOT/main/p1"
QF_P1="$OFFICIAL_ROOT/queryfree/p1"
LOGDIR="$OFFICIAL_ROOT/logs/multi"
mkdir -p "$SHARED/full" "$SHARED/boxes" "$MAIN_P1" "$QF_P1" "$LOGDIR"

"$PY" -u "$CODE_ROOT/scripts/setup_workdirs.py" --root "$OFFICIAL_ROOT"
if [[ ! -f "$MAIN_P1/tasks.json" ]]; then
  "$PY" -u "$CODE_ROOT/p1/build_tasks.py" \
    --data-root "$DATA_ROOT" --out "$MAIN_P1/tasks.json"
fi
if [[ ! -f "$QF_P1/tasks.json" ]]; then
  cp "$MAIN_P1/tasks.json" "$QF_P1/tasks.json"
fi

if [[ ! -f "$MAIN_P1/detector.done" ]]; then
  echo "[$(log_ts)] detector sharded across ${MULTI_NUM_GPUS} GPUs: $MULTI_GPUS_STR"
  pids=()
  for shard_idx in "${!MULTI_GPUS[@]}"; do
    gpu="${MULTI_GPUS[$shard_idx]}"
    log="$LOGDIR/detector_shard${shard_idx}_gpu${gpu}.log"
    (
      export SAMWISE_GPU_INDEX="$gpu"
      select_gpu "$gpu"
      "$PY" -u "$CODE_ROOT/p1/detect_valid.py" \
        --data-root "$DATA_ROOT" \
        --tasks "$MAIN_P1/tasks.json" \
        --out "$SHARED/boxes" \
        --shard-index "$shard_idx" \
        --num-shards "$MULTI_NUM_GPUS" \
        --resume
    ) >"$log" 2>&1 &
    pids+=("$!")
    echo "[$(log_ts)] detector shard=$shard_idx gpu=$gpu pid=$! log=$log"
  done
  wait_pids "detector" "${pids[@]}"
  touch "$MAIN_P1/detector.done"
fi

if [[ ! -f "$MAIN_P1/collect.done" ]]; then
  echo "[$(log_ts)] collect_valid sharded across ${MULTI_NUM_GPUS} GPUs: $MULTI_GPUS_STR"
  pids=()
  for shard_idx in "${!MULTI_GPUS[@]}"; do
    gpu="${MULTI_GPUS[$shard_idx]}"
    log="$LOGDIR/collect_valid_shard${shard_idx}_gpu${gpu}.log"
    (
      export SAMWISE_GPU_INDEX="$gpu"
      select_gpu "$gpu"
      "$PY" -u "$CODE_ROOT/p1/collect_valid.py" \
        --data-root "$DATA_ROOT" \
        --tasks "$MAIN_P1/tasks.json" \
        --boxes "$SHARED/boxes" \
        --ckpt "$WEIGHTS" \
        --out "$SHARED/full" \
        --shard-index "$shard_idx" \
        --num-shards "$MULTI_NUM_GPUS" \
        --resume
    ) >"$log" 2>&1 &
    pids+=("$!")
    echo "[$(log_ts)] collect shard=$shard_idx gpu=$gpu pid=$! log=$log"
  done
  wait_pids "collect_valid" "${pids[@]}"
  touch "$MAIN_P1/collect.done"
fi

echo "[$(log_ts)] SHARED_RAW_MULTI_OK"
