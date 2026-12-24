#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

VERSION="${1:?usage: run_export.sh main|queryfree}"
W="$OFFICIAL_ROOT/$VERSION"
P1="$W/p1"
P2="$W/p2"
SUB="$W/submission"
LOGDIR="$OFFICIAL_ROOT/logs/multi"
mkdir -p "$SUB/pngs" "$LOGDIR"

read -ra EXPORT_GPUS <<< "${SAMWISE_EXPORT_GPUS:-${SAMWISE_GPU_INDEX:-2}}"
NUM_SHARDS="${#EXPORT_GPUS[@]}"
SWINB_FULL="$OFFICIAL_ROOT/shared/swinb/full"
RESCUE_ARGS=()
SUMMARY_ARGS=()
if [[ "$VERSION" == "main" && "${SAMWISE_DISABLE_ZERO_EMPTY_RESCUE:-0}" != "1" ]]; then
  if [[ ! -f "$OFFICIAL_ROOT/shared/swinb/collect.done" ]]; then
    echo "[export-main] Swin-B branches missing; running detector + collection first"
    bash "$SCRIPT_DIR/run_swinb_branches_multi.sh"
  fi
  [[ -f "$OFFICIAL_ROOT/shared/swinb/collect.done" ]] || {
    echo "main export requires completed Swin-B branches: $SWINB_FULL" >&2
    exit 1
  }
  RESCUE_ARGS=(--rescue-swinb-full-dir "$SWINB_FULL")
  SUMMARY_ARGS=(--expect-rescue)
  echo "[export-main] SAMWISE-P1P2-Zero-Empty-Rescue-v1 ENABLED"
else
  echo "[export-$VERSION] P1+P2 only (frozen rescue rule not enabled)"
fi
echo "[export-$VERSION] original-resolution replay across GPUs: ${EXPORT_GPUS[*]}"
pids=()
for shard_idx in "${!EXPORT_GPUS[@]}"; do
  gpu="${EXPORT_GPUS[$shard_idx]}"
  log="$LOGDIR/export_${VERSION}_shard${shard_idx}_gpu${gpu}.log"
  (
    export SAMWISE_GPU_INDEX="$gpu"
    select_gpu "$gpu"
    "$PY" -u "$CODE_ROOT/export/export_masks_valid.py" \
      --tasks "$P1/tasks.json" \
      --full-dir "$OFFICIAL_ROOT/shared/raw/full" \
      --data-root "$DATA_ROOT" \
      --p1-decisions "$P1/decisions.npz" \
      --p2-actions "$P2/p2_actions.npz" \
      "${RESCUE_ARGS[@]}" \
      --ckpt "$WEIGHTS" \
      --out-dir "$SUB/pngs" \
      --shard-index "$shard_idx" \
      --num-shards "$NUM_SHARDS" \
      --resume
  ) >"$log" 2>&1 &
  pids+=("$!")
  echo "[export-$VERSION] shard=$shard_idx gpu=$gpu pid=$! log=$log"
done
failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done
if [[ "$failed" -ne 0 ]]; then
  echo "sharded export failed for $VERSION" >&2
  exit 1
fi

"$PY" -u "$CODE_ROOT/export/summarize_export_valid.py" \
  --tasks "$P1/tasks.json" \
  --done-dir "$SUB/pngs/_done" \
  "${SUMMARY_ARGS[@]}" \
  --out "$SUB/export_summary.json"

"$PY" -u "$CODE_ROOT/export/validate_submission_valid.py" \
  --data-root "$DATA_ROOT" \
  --png-root "$SUB/pngs" \
  --sample-every "${VALIDATE_EVERY:-100}"

"$PY" -u "$CODE_ROOT/export/make_zip_valid.py" \
  --png-root "$SUB/pngs" \
  --data-root "$DATA_ROOT" \
  --out-zip "$SUB/${VERSION}_${SAMWISE_DATASET}_valid.zip"

"$PY" -u "$CODE_ROOT/export/validate_submission_valid.py" \
  --data-root "$DATA_ROOT" \
  --zip "$SUB/${VERSION}_${SAMWISE_DATASET}_valid.zip" \
  --sample-every "${VALIDATE_EVERY:-100}"

echo "EXPORT_${VERSION}_MULTI_OK"
