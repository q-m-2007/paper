#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SAMWISE_DATASET=davis
export SAMWISE_GPU_INDEX=2
export SAMWISE_WORK_ROOT="${SAMWISE_WORK_ROOT:-/mnt/data0/qiaomai/Documents/reports/p1p2_zero_empty_cross_dataset_v1/smoke_davis}"
source "$SCRIPT_DIR/env.sh"

export SAMWISE_MULTI_GPUS=2
export SAMWISE_P2_SINGLE_GPU=2
export SAMWISE_K8_GPUS=2
export SAMWISE_EXPORT_GPUS=2

mkdir -p "$OFFICIAL_ROOT/main/p1"
if [[ ! -f "$OFFICIAL_ROOT/main/p1/tasks.json" ]]; then
  "$PY" -u "$CODE_ROOT/p1/build_tasks.py" \
    --data-root "$DATA_ROOT" \
    --out "$OFFICIAL_ROOT/main/p1/tasks.json" \
    --allow-limit --limit 8
fi

bash "$SCRIPT_DIR/run_shared_raw_multi.sh"
bash "$SCRIPT_DIR/run_p1_main_multi.sh"
bash "$SCRIPT_DIR/run_p2_features.sh" main
bash "$SCRIPT_DIR/run_swinb_branches_multi.sh"

EXPORT_DIR="$OFFICIAL_ROOT/main/smoke_export"
mkdir -p "$EXPORT_DIR"
select_gpu 2
"$PY" -u "$CODE_ROOT/export/export_masks_valid.py" \
  --tasks "$OFFICIAL_ROOT/main/p1/tasks.json" \
  --full-dir "$OFFICIAL_ROOT/shared/raw/full" \
  --data-root "$DATA_ROOT" \
  --p1-decisions "$OFFICIAL_ROOT/main/p1/decisions.npz" \
  --p2-actions "$OFFICIAL_ROOT/main/p2/p2_actions.npz" \
  --rescue-swinb-full-dir "$OFFICIAL_ROOT/shared/swinb/full" \
  --ckpt "$WEIGHTS" \
  --out-dir "$EXPORT_DIR" \
  --shard-index 0 --num-shards 1 --resume

"$PY" -u "$CODE_ROOT/export/summarize_export_valid.py" \
  --tasks "$OFFICIAL_ROOT/main/p1/tasks.json" \
  --done-dir "$EXPORT_DIR/_done" \
  --expect-rescue \
  --out "$EXPORT_DIR/summary.json"

echo "SMOKE_DAVIS_OK"
