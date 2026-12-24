#!/usr/bin/env bash

MULTI_GPUS_STR="${SAMWISE_MULTI_GPUS:-${SAMWISE_GPU_INDEX:-2}}"
read -ra MULTI_GPUS <<< "$MULTI_GPUS_STR"
MULTI_NUM_GPUS="${#MULTI_GPUS[@]}"

log_ts() {
  date "+%Y-%m-%d %H:%M:%S %Z"
}

wait_pids() {
  local label="$1"
  shift
  local pid code failed=0
  for pid in "$@"; do
    if wait "$pid"; then
      echo "[$(log_ts)] $label worker pid=$pid OK"
    else
      code=$?
      echo "[$(log_ts)] $label worker pid=$pid FAILED rc=$code" >&2
      failed=1
    fi
  done
  if [[ "$failed" -ne 0 ]]; then
    echo "[$(log_ts)] $label FAILED; see $OFFICIAL_ROOT/logs/multi" >&2
    return 1
  fi
}
