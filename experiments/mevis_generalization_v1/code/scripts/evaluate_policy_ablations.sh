#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

OUT="$OFFICIAL_ROOT/transfer_ablations"
JOBS="${EVAL_JOBS:-4}"
VARIANTS=(
  adapter_base
  p1_only
  p1_rescue
  p2_full_no_rescue
  p2_full_rescue
  p2_a_only
  p2_a_only_rescue
  p2_b_only
  p2_b_only_rescue
  p2_b_top50_rescue
  p2_a_b_top50_rescue
)

run_one() {
  local variant="$1"
  local pred_root="$OUT/$variant/pngs"
  local eval_dir="$OUT/$variant/evaluation"
  mkdir -p "$eval_dir"
  "$PY" -u "$CODE_ROOT/export/evaluate_cross_dataset.py" \
    --dataset "$SAMWISE_DATASET" \
    --doc-root "$DOC_ROOT" \
    --data-root "$DATA_ROOT" \
    --pred-root "$pred_root" \
    --out-dir "$eval_dir" \
    >"$eval_dir/driver.log" 2>&1
}

export -f run_one
export PY CODE_ROOT DOC_ROOT DATA_ROOT SAMWISE_DATASET OUT
printf '%s\n' "${VARIANTS[@]}" | xargs -P "$JOBS" -I{} bash -c 'run_one "$1"' _ {}

echo "POLICY_ABLATION_EVAL_OK dataset=$SAMWISE_DATASET out=$OUT"
