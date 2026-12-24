#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"
source "$SCRIPT_DIR/multi_gpu_common.sh"

W="$OFFICIAL_ROOT/main/p1"
LOGDIR="$OFFICIAL_ROOT/logs/multi"
mkdir -p "$W/anchors" "$W/vlm" "$LOGDIR"

if [[ ! -f "$W/anchors.done" ]]; then
  echo "[$(log_ts)] anchors_valid sharded across ${MULTI_NUM_GPUS} GPUs: $MULTI_GPUS_STR"
  pids=()
  for shard_idx in "${!MULTI_GPUS[@]}"; do
    gpu="${MULTI_GPUS[$shard_idx]}"
    log="$LOGDIR/main_anchors_shard${shard_idx}_gpu${gpu}.log"
    (
      export SAMWISE_GPU_INDEX="$gpu"
      select_gpu "$gpu"
      "$PY" -u "$CODE_ROOT/p1/anchors_valid.py" \
        --data-root "$DATA_ROOT" \
        --work-dir "$W" \
        --shard-index "$shard_idx" \
        --num-shards "$MULTI_NUM_GPUS" \
        --resume
    ) >"$log" 2>&1 &
    pids+=("$!")
    echo "[$(log_ts)] anchors shard=$shard_idx gpu=$gpu pid=$! log=$log"
  done
  wait_pids "main_anchors" "${pids[@]}"
  touch "$W/anchors.done"
fi

if [[ ! -f "$W/verify.done" ]]; then
  echo "[$(log_ts)] verify_valid sharded across ${MULTI_NUM_GPUS} GPUs: $MULTI_GPUS_STR"
  pids=()
  for shard_idx in "${!MULTI_GPUS[@]}"; do
    gpu="${MULTI_GPUS[$shard_idx]}"
    log="$LOGDIR/main_verify_shard${shard_idx}_gpu${gpu}.log"
    (
      export SAMWISE_GPU_INDEX="$gpu"
      select_gpu "$gpu"
      "$PY" -u "$CODE_ROOT/p1/verify_valid.py" \
        --data-root "$DATA_ROOT" \
        --tasks "$W/tasks.json" \
        --pairs "$W/full" \
        --out "$W/vlm" \
        --shard-index "$shard_idx" \
        --num-shards "$MULTI_NUM_GPUS" \
        --resume
    ) >"$log" 2>&1 &
    pids+=("$!")
    echo "[$(log_ts)] verify shard=$shard_idx gpu=$gpu pid=$! log=$log"
  done
  wait_pids "main_verify" "${pids[@]}"
  touch "$W/verify.done"
fi

echo "[$(log_ts)] prepare_main"
"$PY" -u "$CODE_ROOT/p1/prepare_valid.py" \
  --work-dir "$W" --data-root "$DATA_ROOT" \
  >"$LOGDIR/main_prepare.log" 2>&1
echo "[$(log_ts)] edges_main"
"$PY" -u "$CODE_ROOT/p1/edges_valid.py" \
  --work-dir "$W" --data-root "$DATA_ROOT" \
  >"$LOGDIR/main_edges.log" 2>&1

if [[ "$MULTI_NUM_GPUS" -eq 1 ]]; then
  gpu="${MULTI_GPUS[0]}"
  for turn in 0 1; do
    if [[ -f "$W/mark${turn}.done" ]]; then
      continue
    fi
    log="$LOGDIR/main_mark${turn}_gpu${gpu}.log"
    echo "[$(log_ts)] mark turn=$turn gpu=$gpu sequential"
    (
      export SAMWISE_GPU_INDEX="$gpu"
      select_gpu "$gpu"
      "$PY" -u "$CODE_ROOT/p1/mark_valid.py" \
        --work-dir "$W" \
        --data-root "$DATA_ROOT" \
        --turn "$turn" \
        --resume
    ) >"$log" 2>&1
    touch "$W/mark${turn}.done"
  done
else
  mark_pids=()
  mark_turns=()
  for turn in 0 1; do
    if [[ -f "$W/mark${turn}.done" ]]; then
      continue
    fi
    gpu="${MULTI_GPUS[$turn]}"
    log="$LOGDIR/main_mark${turn}_gpu${gpu}.log"
    (
      export SAMWISE_GPU_INDEX="$gpu"
      select_gpu "$gpu"
      "$PY" -u "$CODE_ROOT/p1/mark_valid.py" \
        --work-dir "$W" \
        --data-root "$DATA_ROOT" \
        --turn "$turn" \
        --resume
    ) >"$log" 2>&1 &
    mark_pids+=("$!")
    mark_turns+=("$turn")
    echo "[$(log_ts)] mark turn=$turn gpu=$gpu pid=$! log=$log"
  done
  if [[ "${#mark_pids[@]}" -gt 0 ]]; then
    wait_pids "main_mark" "${mark_pids[@]}"
    for turn in "${mark_turns[@]}"; do
      touch "$W/mark${turn}.done"
    done
  fi
fi

echo "[$(log_ts)] flow_main"
"$PY" -u "$CODE_ROOT/p1/flow_valid.py" \
  --packed "$W/packed.npz" \
  --tasks "$W/tasks.json" \
  --data-root "$DATA_ROOT" \
  --out "$W/flow.npz" \
  --workers "${FLOW_WORKERS:-8}" \
  >"$LOGDIR/main_flow.log" 2>&1

echo "[$(log_ts)] predict_main"
"$PY" -u "$CODE_ROOT/p1/predict_main_valid.py" \
  --work-dir "$W" \
  --data-root "$DATA_ROOT" \
  --models "$W/models.joblib" \
  --motion "$W/flow.npz" \
  --out "$W/decisions.npz" \
  >"$LOGDIR/main_predict.log" 2>&1

echo "[$(log_ts)] P1_MAIN_MULTI_OK"
