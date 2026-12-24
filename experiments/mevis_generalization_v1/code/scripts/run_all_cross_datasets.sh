#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DOC_ROOT=/mnt/data0/qiaomai/Documents
CROSS_ROOT="$DOC_ROOT/reports/p1p2_zero_empty_cross_dataset_v1"
CODE_ROOT="$CROSS_ROOT/code"
LOGDIR="$CROSS_ROOT/logs"
mkdir -p "$LOGDIR"

"$DOC_ROOT/envs/samwise/bin/python" -u "$CODE_ROOT/scripts/prepare_cross_dataset_view.py" \
  --dataset davis --doc-root "$DOC_ROOT" >"$LOGDIR/prepare_davis_view.log" 2>&1
"$DOC_ROOT/envs/samwise/bin/python" -u "$CODE_ROOT/scripts/prepare_cross_dataset_view.py" \
  --dataset ytvos --doc-root "$DOC_ROOT" >"$LOGDIR/prepare_ytvos_view.log" 2>&1

launch() {
  local dataset="$1"
  local gpu="$2"
  local log="$LOGDIR/${dataset}_main.log"
  local pidfile="$LOGDIR/${dataset}_main.pid"
  if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "[$(date '+%F %T')] $dataset already running pid=$(cat "$pidfile")"
    return 0
  fi
  nohup env SAMWISE_DATASET="$dataset" SAMWISE_GPU_INDEX="$gpu" \
    bash "$CODE_ROOT/scripts/run_main.sh" >"$log" 2>&1 < /dev/null &
  echo "$!" >"$pidfile"
  echo "[$(date '+%F %T')] $dataset started pid=$! gpu=$gpu log=$log"
}

launch davis 2
launch ytvos 3

wait "$(cat "$LOGDIR/davis_main.pid")"
wait "$(cat "$LOGDIR/ytvos_main.pid")"
echo "ALL_CROSS_DATASETS_DONE"
