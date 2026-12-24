#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

MAIN="$OFFICIAL_ROOT/main"
OUT="$OFFICIAL_ROOT/transfer_ablations"
SWINB_FULL="$OFFICIAL_ROOT/shared/swinb/full"

[[ -d "$SWINB_FULL" ]] || {
  echo "missing frozen Swin-B branches: $SWINB_FULL" >&2
  exit 1
}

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

"$PY" -u "$CODE_ROOT/export/export_policy_ablations_cpu.py" \
  --tasks "$MAIN/p1/tasks.json" \
  --full-dir "$OFFICIAL_ROOT/shared/raw/full" \
  --data-root "$DATA_ROOT" \
  --p1-decisions "$MAIN/p1/decisions.npz" \
  --p2-actions "$MAIN/p2/p2_actions.npz" \
  --original-final-root "$MAIN/submission/pngs" \
  --rescue-swinb-full-dir "$SWINB_FULL" \
  --out-root "$OUT" \
  --variants "${VARIANTS[@]}" \
  --resume

echo "POLICY_ABLATION_EXPORT_OK dataset=$SAMWISE_DATASET out=$OUT"
