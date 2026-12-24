#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

OUT="$OFFICIAL_ROOT/transfer_refinements"
JOBS="${EVAL_JOBS:-4}"
VARIANTS=(
  p1_code2_only
  p1_box_only
  p1_window_ge2
  p1_window_ge3
  p1_window_ge4
  p1_box_window_ge2
  p1_code2_window_ge2
  p1_code2_window_ge3
  p1_code2_window_ge4
)
if [[ -n "${ONLY_VARIANTS:-}" ]]; then
  read -ra VARIANTS <<< "$ONLY_VARIANTS"
fi

run_one() {
  local variant="$1"
  local eval_dir="$OUT/$variant/evaluation"
  mkdir -p "$eval_dir"
  "$PY" -u "$CODE_ROOT/export/evaluate_cross_dataset.py" \
    --dataset "$SAMWISE_DATASET" \
    --doc-root "$DOC_ROOT" \
    --data-root "$DATA_ROOT" \
    --pred-root "$OUT/$variant/pngs" \
    --out-dir "$eval_dir" \
    >"$eval_dir/driver.log" 2>&1
}

export -f run_one
export PY CODE_ROOT DOC_ROOT DATA_ROOT SAMWISE_DATASET OUT
printf '%s\n' "${VARIANTS[@]}" | xargs -P "$JOBS" -I{} bash -c 'run_one "$1"' _ {}

echo "P1_REFINEMENT_EVAL_OK dataset=$SAMWISE_DATASET out=$OUT"
