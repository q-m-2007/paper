#!/usr/bin/env bash
set -euo pipefail

DOC_ROOT=/mnt/data0/qiaomai/Documents
CROSS_ROOT="$DOC_ROOT/reports/p1p2_zero_empty_cross_dataset_v1"
EXP_ROOT="$DOC_ROOT/reports/P2_SHADOW_CME_EVAL_V1"
PY="$DOC_ROOT/envs/samwise/bin/python"
CODE="$EXP_ROOT/code/eval_shadow_cme_a_only_v1.py"
EVAL="$CROSS_ROOT/code/export/evaluate_cross_dataset.py"
WEIGHTS="$DOC_ROOT/weights/samwise_ytvos.pth"
LOG="$EXP_ROOT/run.log"

mkdir -p "$EXP_ROOT"
rm -rf "$EXP_ROOT/davis" "$EXP_ROOT/ytvos"
: > "$LOG"
exec >>"$LOG" 2>&1

cd "$DOC_ROOT"
export CUDA_VISIBLE_DEVICES=3
export HF_HOME="$DOC_ROOT/cache/hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GPT2_BPE_DIR="$DOC_ROOT/assets/gpt2_bpe"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

for dataset in davis ytvos; do
  if [[ "$dataset" == "davis" ]]; then
    DATA_ROOT="$DOC_ROOT/data/MeViS_v1/cross_davis17_valid"
  else
    DATA_ROOT="$DOC_ROOT/data/MeViS_v1/cross_ytvos_1fps_valid"
  fi
  echo "[$(date '+%F %T')] START $dataset"
  for spec in baseline:-999.0 cme:0.0; do
    tag="${spec%%:*}"
    bias="${spec#*:}"
    out="$EXP_ROOT/$dataset/gate_$tag"
    echo "[$(date '+%F %T')] RUN $dataset $tag gate_bias=$bias"
    "$PY" -u "$CODE" \
      --dataset "$dataset" \
      --gate-bias "$bias" \
      --ckpt "$WEIGHTS" \
      --out-dir "$out/pngs"
    "$PY" -u "$EVAL" \
      --dataset "$dataset" \
      --doc-root "$DOC_ROOT" \
      --data-root "$DATA_ROOT" \
      --pred-root "$out/pngs" \
      --out-dir "$out/evaluation"
    echo "[$(date '+%F %T')] DONE $dataset $tag"
  done
done

echo "ALL_P2_SHADOW_CME_REPLAY_DONE"
