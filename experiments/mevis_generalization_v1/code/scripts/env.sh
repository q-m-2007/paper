#!/usr/bin/env bash
set -euo pipefail

DOC_ROOT=/mnt/data0/qiaomai/Documents
DATASET="${SAMWISE_DATASET:-fresh70}"
CROSS_ROOT="$DOC_ROOT/reports/mevis_generalization_v1"
OFFICIAL_ROOT="${SAMWISE_WORK_ROOT:-$CROSS_ROOT/work}"
CODE_ROOT="${SAMWISE_CODE_ROOT:-$CROSS_ROOT/code}"
case "$DATASET" in
  fresh70)
    DATA_ROOT="$DOC_ROOT/data/MeViS_v1/fresh70"
    WEIGHTS="$DOC_ROOT/weights/samwise_mevis.pth"
    ;;
  davis) DATA_ROOT="$DOC_ROOT/data/MeViS_v1/cross_davis17_valid" ;;
  ytvos) DATA_ROOT="$DOC_ROOT/data/MeViS_v1/cross_ytvos_1fps_valid" ;;
  *)
    echo "Unsupported SAMWISE_DATASET: $DATASET" >&2
    return 72 2>/dev/null || exit 72
    ;;
esac
PY="$DOC_ROOT/envs/samwise/bin/python"
if [[ "$DATASET" != "fresh70" ]]; then
  WEIGHTS="$DOC_ROOT/weights/samwise_ytvos.pth"
fi
DINO_WEIGHTS="$DOC_ROOT/weights/dinov2_vits14_pretrain.pth"
QWEN_TRANSFORMERS_ROOT="$DOC_ROOT/qwen_pkgs"

cd "$DOC_ROOT"

export OFFICIAL_VALID_ROOT="$OFFICIAL_ROOT"
export SAMWISE_DOC_ROOT="$DOC_ROOT"
export SAMWISE_DATASET="$DATASET"
export SAMWISE_DATA_ROOT="$DATA_ROOT"
export SAMWISE_WEIGHTS="$WEIGHTS"
export CUDA_VISIBLE_DEVICES=""
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONNOUSERSITE=1
export HF_HOME="$DOC_ROOT/cache/hf"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TORCH_HOME="$DOC_ROOT/cache/torch"
export GPT2_BPE_DIR="$DOC_ROOT/assets/gpt2_bpe"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONPATH="$QWEN_TRANSFORMERS_ROOT:$CODE_ROOT:$OFFICIAL_ROOT:$DOC_ROOT/reports/p1_d16_full793_v1:$DOC_ROOT/reports/p1_d17_final_v1:$DOC_ROOT/reports/p1_lite_v2_review:$DOC_ROOT/reports/p1_k8_multi_v3:$DOC_ROOT/reports/p1_k8_joint_v1:$DOC_ROOT/reports/p1_qwen_distill_v1:$DOC_ROOT/reports/p2_identity_metric_v1:$DOC_ROOT/reports/p2_identity_metric_v1/code:$DOC_ROOT/code/SAMWISE:$DOC_ROOT"

gpu_uuid_for() {
  case "$1" in
    2) echo "GPU-86cd7695-4b23-a223-3c35-81fd86531995" ;;
    3) echo "GPU-9d3f20e4-686e-2b1b-399e-6277903fee92" ;;
    *) return 72 ;;
  esac
}

# Legacy function names are retained so the frozen stage scripts stay intact.
require_gpu2() {
  local idx="${SAMWISE_GPU_INDEX:-2}"
  local expected uuid
  expected="$(gpu_uuid_for "$idx")" || {
    echo "Unsupported GPU index: $idx" >&2
    return 72
  }
  uuid=$(nvidia-smi -i "$idx" --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')
  if [[ "$uuid" != "$expected" ]]; then
    echo "GPU${idx} UUID mismatch: $uuid != $expected" >&2
    return 71
  fi
  export SAMWISE_GPU_INDEX="$idx"
  export SAMWISE_GPU_UUID="$expected"
}

select_gpu() {
  local idx="${1:?usage: select_gpu 2|3}"
  export SAMWISE_GPU_INDEX="$idx"
  require_gpu2
  export CUDA_VISIBLE_DEVICES="$idx"
}

gpu2_index() {
  select_gpu "${SAMWISE_GPU_INDEX:-2}"
}

gpu2_uuid() {
  select_gpu "${SAMWISE_GPU_INDEX:-2}"
  export CUDA_VISIBLE_DEVICES="$SAMWISE_GPU_UUID"
}

