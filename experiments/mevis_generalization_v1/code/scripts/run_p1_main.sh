#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

W="$OFFICIAL_ROOT/main/p1"
mkdir -p "$W/anchors" "$W/vlm" "$OFFICIAL_ROOT/logs"
gpu2_index

if [[ ! -f "$W/anchors.done" ]]; then
  "$PY" -u "$CODE_ROOT/p1/anchors_valid.py" \
    --data-root "$DATA_ROOT" \
    --work-dir "$W" \
    --resume
  touch "$W/anchors.done"
fi

if [[ ! -f "$W/verify.done" ]]; then
  "$PY" -u "$CODE_ROOT/p1/verify_valid.py" \
    --data-root "$DATA_ROOT" \
    --tasks "$W/tasks.json" \
    --pairs "$W/full" \
    --out "$W/vlm" \
    --resume
  touch "$W/verify.done"
fi

"$PY" -u "$CODE_ROOT/p1/prepare_valid.py" \
  --work-dir "$W" \
  --data-root "$DATA_ROOT"

"$PY" -u "$CODE_ROOT/p1/edges_valid.py" \
  --work-dir "$W" \
  --data-root "$DATA_ROOT"

if [[ ! -f "$W/mark0.done" ]]; then
  "$PY" -u "$CODE_ROOT/p1/mark_valid.py" \
    --work-dir "$W" \
    --data-root "$DATA_ROOT" \
    --turn 0 \
    --resume
  touch "$W/mark0.done"
fi

if [[ ! -f "$W/mark1.done" ]]; then
  "$PY" -u "$CODE_ROOT/p1/mark_valid.py" \
    --work-dir "$W" \
    --data-root "$DATA_ROOT" \
    --turn 1 \
    --resume
  touch "$W/mark1.done"
fi

"$PY" -u "$CODE_ROOT/p1/flow_valid.py" \
  --packed "$W/packed.npz" \
  --tasks "$W/tasks.json" \
  --data-root "$DATA_ROOT" \
  --out "$W/flow.npz" \
  --workers "${FLOW_WORKERS:-8}"

"$PY" -u "$CODE_ROOT/p1/predict_main_valid.py" \
  --work-dir "$W" \
  --data-root "$DATA_ROOT" \
  --models "$W/models.joblib" \
  --motion "$W/flow.npz" \
  --out "$W/decisions.npz"

echo "P1_MAIN_OK"

