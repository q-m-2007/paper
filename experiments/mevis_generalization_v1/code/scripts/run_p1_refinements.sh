#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

MAIN="$OFFICIAL_ROOT/main"
OUT="$OFFICIAL_ROOT/transfer_refinements"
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

"$PY" -u "$CODE_ROOT/export/export_policy_ablations_cpu.py" \
  --tasks "$MAIN/p1/tasks.json" \
  --full-dir "$OFFICIAL_ROOT/shared/raw/full" \
  --data-root "$DATA_ROOT" \
  --p1-decisions "$MAIN/p1/decisions.npz" \
  --p2-actions "$MAIN/p2/p2_actions.npz" \
  --original-final-root "$MAIN/submission/pngs" \
  --rescue-swinb-full-dir "$OFFICIAL_ROOT/shared/swinb/full" \
  --out-root "$OUT" \
  --variants "${VARIANTS[@]}" \
  --resume

echo "P1_REFINEMENT_EXPORT_OK dataset=$SAMWISE_DATASET out=$OUT"
