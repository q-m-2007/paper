#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

SHARED="$OFFICIAL_ROOT/shared/raw"
MAIN_P1="$OFFICIAL_ROOT/main/p1"
QF_P1="$OFFICIAL_ROOT/queryfree/p1"
mkdir -p "$SHARED/full" "$SHARED/boxes" "$OFFICIAL_ROOT/logs"

"$PY" -u "$CODE_ROOT/scripts/setup_workdirs.py" \
  --root "$OFFICIAL_ROOT"
"$PY" -u "$CODE_ROOT/p1/build_tasks.py" \
  --data-root "$DATA_ROOT" \
  --out "$MAIN_P1/tasks.json"
cp "$MAIN_P1/tasks.json" "$QF_P1/tasks.json"

gpu2_index

if [[ ! -f "$MAIN_P1/detector.done" ]]; then
  "$PY" -u "$CODE_ROOT/p1/detect_valid.py" \
    --data-root "$DATA_ROOT" \
    --tasks "$MAIN_P1/tasks.json" \
    --out "$SHARED/boxes" \
    --resume
  touch "$MAIN_P1/detector.done"
fi

if [[ ! -f "$MAIN_P1/collect.done" ]]; then
  "$PY" -u "$CODE_ROOT/p1/collect_valid.py" \
    --data-root "$DATA_ROOT" \
    --tasks "$MAIN_P1/tasks.json" \
    --boxes "$SHARED/boxes" \
    --ckpt "$WEIGHTS" \
    --out "$SHARED/full" \
    --resume
  touch "$MAIN_P1/collect.done"
fi

echo "SHARED_RAW_OK"

