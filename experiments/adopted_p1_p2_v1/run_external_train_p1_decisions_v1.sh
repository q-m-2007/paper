#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <davis|ytvos> <work-root>" >&2
  exit 2
fi

NAME="$1"
WORK_ROOT="$2"
DOC_ROOT=/mnt/data0/qiaomai/Documents
CROSS_ROOT="$DOC_ROOT/reports/p1p2_zero_empty_cross_dataset_v1"
CODE_ROOT="$CROSS_ROOT/code"
PY="$DOC_ROOT/envs/samwise/bin/python"
VIEW_ROOT="$DOC_ROOT/reports/p1_candidate_selector_v1/external_train_views_v1/${NAME}_train_view"
W="$WORK_ROOT/$NAME"
LOG="$W/logs"
mkdir -p "$LOG"

export SAMWISE_DATASET="$NAME"
source "$CROSS_ROOT/code/scripts/env.sh"
export SAMWISE_DOC_ROOT="$DOC_ROOT"
export SAMWISE_DATA_ROOT="$VIEW_ROOT"
export OFFICIAL_VALID_ROOT="$WORK_ROOT"
export OFFICIAL_WORK_DIR="$W"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTORCH_FAIRSEQ_CACHE="$DOC_ROOT/cache/fairseq_offline"
export PYTHONPATH="$CODE_ROOT:$PYTHONPATH"

read -ra GPUS <<< "${P1_GPUS:-2 3}"
NUM_GPUS="${#GPUS[@]}"
if [[ "$NUM_GPUS" -lt 1 ]]; then
  echo "P1_GPUS must contain at least one GPU index" >&2
  exit 2
fi

if [[ ! -f "$W/anchors.done" ]]; then
  pids=()
  for shard in "${!GPUS[@]}"; do
    gpu="${GPUS[$shard]}"
    (
      export SAMWISE_GPU_INDEX="$gpu"
      export CUDA_VISIBLE_DEVICES="$gpu"
      "$PY" -u "$CODE_ROOT/p1/anchors_valid.py" \
        --data-root "$VIEW_ROOT" \
        --work-dir "$W" \
        --shard-index "$shard" \
        --num-shards "$NUM_GPUS" \
        --resume
    ) >"$LOG/anchors_s${shard}_gpu${gpu}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  touch "$W/anchors.done"
fi

if [[ ! -f "$W/verify.done" ]]; then
  pids=()
  for shard in "${!GPUS[@]}"; do
    gpu="${GPUS[$shard]}"
    (
      export SAMWISE_GPU_INDEX="$gpu"
      export CUDA_VISIBLE_DEVICES="$gpu"
      "$PY" -u "$CODE_ROOT/p1/verify_valid.py" \
        --data-root "$VIEW_ROOT" \
        --tasks "$W/tasks.json" \
        --pairs "$W/full" \
        --out "$W/vlm" \
        --shard-index "$shard" \
        --num-shards "$NUM_GPUS" \
        --resume
    ) >"$LOG/verify_s${shard}_gpu${gpu}.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
  touch "$W/verify.done"
fi

"$PY" -u "$CODE_ROOT/p1/prepare_valid.py" \
  --work-dir "$W" --data-root "$VIEW_ROOT" \
  >"$LOG/prepare.log" 2>&1
"$PY" -u "$CODE_ROOT/p1/edges_valid.py" \
  --work-dir "$W" --data-root "$VIEW_ROOT" \
  >"$LOG/edges.log" 2>&1

if [[ ! -f "$W/mark0.done" || ! -f "$W/mark1.done" ]]; then
  if [[ "$NUM_GPUS" -gt 1 ]]; then
    pids=()
    for turn in 0 1; do
      if [[ -f "$W/mark${turn}.done" ]]; then
        continue
      fi
      gpu="${GPUS[$turn]}"
      (
        export SAMWISE_GPU_INDEX="$gpu"
        export CUDA_VISIBLE_DEVICES="$gpu"
        "$PY" -u "$CODE_ROOT/p1/mark_valid.py" \
          --work-dir "$W" \
          --data-root "$VIEW_ROOT" \
          --turn "$turn" \
          --resume
      ) >"$LOG/mark${turn}_gpu${gpu}.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
  else
    gpu="${GPUS[0]}"
    for turn in 0 1; do
      if [[ -f "$W/mark${turn}.done" ]]; then
        continue
      fi
      export SAMWISE_GPU_INDEX="$gpu"
      export CUDA_VISIBLE_DEVICES="$gpu"
      "$PY" -u "$CODE_ROOT/p1/mark_valid.py" \
        --work-dir "$W" \
        --data-root "$VIEW_ROOT" \
        --turn "$turn" \
        --resume \
        >"$LOG/mark${turn}_gpu${gpu}.log" 2>&1
    done
  fi
  for turn in 0 1; do
    if [[ -f "$W/logits${turn}.npy" ]]; then
      touch "$W/mark${turn}.done"
    fi
  done
fi

# The frozen flow extractor expects data/MeViS_v1/<split_view>. Keep the
# external view untouched and expose it through a read-only layout symlink.
FLOW_LAYOUT="$W/flow_layout/data/MeViS_v1"
mkdir -p "$FLOW_LAYOUT"
ln -sfn "$VIEW_ROOT" "$FLOW_LAYOUT/${NAME}_train_view"
FLOW_DATA_ROOT="$FLOW_LAYOUT/${NAME}_train_view"

"$PY" -u "$CODE_ROOT/p1/flow_valid.py" \
  --packed "$W/packed.npz" \
  --tasks "$W/tasks.json" \
  --data-root "$FLOW_DATA_ROOT" \
  --out "$W/flow.npz" \
  --workers "${FLOW_WORKERS:-8}" \
  >"$LOG/flow.log" 2>&1

"$PY" -u "$CODE_ROOT/p1/predict_main_valid.py" \
  --work-dir "$W" \
  --data-root "$VIEW_ROOT" \
  --models "$W/models.joblib" \
  --motion "$W/flow.npz" \
  --out "$W/decisions.npz" \
  >"$LOG/predict.log" 2>&1

echo "EXTERNAL_TRAIN_P1_DECISIONS_OK $NAME $W/decisions.npz"
