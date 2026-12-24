#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

MAIN_P1="$OFFICIAL_ROOT/main/p1"
W="$OFFICIAL_ROOT/queryfree/p1"
DIST="$W/distill"
FEAT="$DIST/features"
PROPS="$DIST/props"
DENSE="$DIST/dense_det"
SIM="$DIST/sims"
mkdir -p "$FEAT" "$PROPS" "$DENSE" "$SIM" "$OFFICIAL_ROOT/logs"

if [[ ! -f "$MAIN_P1/packed.npz" || ! -f "$MAIN_P1/edge.npz" ]]; then
  echo "main P1 packed/edge missing; run run_p1_main.sh first" >&2
  exit 1
fi
cp "$MAIN_P1/tasks.json" "$W/tasks.json"

gpu2_uuid

if [[ ! -f "$FEAT/meta_valid.npz" ]]; then
  "$PY" -u "$CODE_ROOT/p1/qwen_distill_extract_valid.py" \
    --data-root "$DATA_ROOT" \
    --dataset "$W" \
    --name valid \
    --split valid \
    --out-dir "$FEAT" \
    --batch-size "${CLIP_BATCH:-128}" \
    --workers "${CLIP_WORKERS:-8}"
fi

if [[ ! -f "$DENSE/valid.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p1_qwen_distill_v1/qwen_distill_detector_extract.py" \
    --features-dir "$FEAT" \
    --name valid \
    --data-root "$DATA_ROOT" \
    --detector "$DOC_ROOT/reports/p1_d16_full793_v1/detector" \
    --out "$DENSE/valid.npz" \
    --topk 5 \
    --batch-size "${DENSE_BATCH:-16}" \
    --resume
fi

if [[ ! -f "$PROPS/props_valid.npz" ]]; then
  "$PY" -u "$CODE_ROOT/p1/qwen_distill_proposals_valid.py" \
    --data-root "$DATA_ROOT" \
    --dataset "$W" \
    --name valid \
    --features-dir "$FEAT" \
    --dense "$DENSE/valid.npz" \
    --out-dir "$PROPS" \
    --out-name valid \
    --split valid_u \
    --det-topk 5
fi

if [[ ! -f "$DIST/pred_valid.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p1_qwen_distill_v1/qwen_distill_gbdt_v2_predict.py" \
    --features-dir "$FEAT" \
    --props-dir "$PROPS" \
    --sim-cache "$SIM" \
    --name valid \
    --models "$DOC_ROOT/reports/p1_qwen_distill_v1/student_densek5_qwen_extra_v1.joblib" \
    --out "$DIST/pred_valid.npz" \
    --presence-threshold 0.5 \
    --coverage-threshold 0.5
fi

if [[ ! -f "$W/packed.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p1_qwen_distill_v1/qwen_distill_apply.py" \
    --packed "$MAIN_P1/packed.npz" \
    --pred "$DIST/pred_valid.npz" \
    --source "$DOC_ROOT/reports/p1_k8_multi_v3" \
    --out "$W/packed.npz"
fi

"$PY" -u "$CODE_ROOT/p1/queryfree_predict_valid.py" \
  --work-dir "$W" \
  --data-root "$DATA_ROOT" \
  --models "$MAIN_P1/models.joblib" \
  --motion "$MAIN_P1/flow.npz" \
  --out "$W/decisions.npz"

echo "P1_QUERYFREE_OK"

