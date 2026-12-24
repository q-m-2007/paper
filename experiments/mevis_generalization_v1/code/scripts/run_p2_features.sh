#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

VERSION="${1:?usage: run_p2_features.sh main|queryfree}"
W="$OFFICIAL_ROOT/$VERSION"
P1="$W/p1"
P2="$W/p2"
BASE="$P2/base_pool"
MEMBASE="$P2/state_v1"
FEATPOOL="$P2/features_v1"
K8="$P2/k8_always"
K8FEAT="$K8/features"

mkdir -p "$P2" "$K8FEAT" "$K8/task_masks" "$K8/records_by_task"

reuse_from_main() {
  local rel="$1"
  if [[ "$VERSION" == "main" ]]; then
    return 0
  fi
  local src="$OFFICIAL_ROOT/main/p2/$rel"
  local dst="$P2/$rel"
  if [[ -e "$src" && ! -e "$dst" ]]; then
    mkdir -p "$(dirname "$dst")"
    ln -s "$src" "$dst"
    echo "[reuse-main] $rel"
  fi
}

if [[ ! -f "$BASE/pool.npz" ]]; then
  "$PY" -u "$CODE_ROOT/p2/build_base_pool_valid.py" \
    --tasks "$P1/tasks.json" \
    --decisions "$P1/decisions.npz" \
    --full-dir "$OFFICIAL_ROOT/shared/raw/full" \
    --data-root "$DATA_ROOT" \
    --out-dir "$BASE"
fi

reuse_from_main identity_memory.npz
if [[ ! -f "$P2/identity_memory.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/extract_causal_identity_memory_features.py" \
    --feature-pool "$BASE/pool.npz" \
    --identity-pool "$BASE/pool.npz" \
    --out "$P2/identity_memory.npz"
fi

gpu2_index

reuse_from_main dino_raw.npz
if [[ ! -f "$P2/dino_raw.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/extract_branch_dino_features.py" \
    --pool-dir "$BASE" \
    --data-root "$DATA_ROOT" \
    --weights "$DINO_WEIGHTS" \
    --out "$P2/dino_raw.npz" \
    --batch-frames 16 --workers "${P2_WORKERS:-4}"
fi

reuse_from_main dino_evidence.npz
if [[ ! -f "$P2/dino_evidence.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/extract_dino_evidence_features.py" \
    --pool-dir "$BASE" \
    --dino "$P2/dino_raw.npz" \
    --out "$P2/dino_evidence.npz"
fi

reuse_from_main state_v1/state.npz
if [[ ! -f "$MEMBASE/state.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/build_counterfactual_state_features.py" \
    --pool-dir "$BASE" \
    --dino "$P2/dino_raw.npz" \
    --full-dir "$OFFICIAL_ROOT/shared/raw/full" \
    --out-dir "$MEMBASE"
fi

"$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/merge_pool_state.py" \
  --base-pool "$BASE/pool.npz" \
  --state "$MEMBASE/state.npz" \
  --out-dir "$FEATPOOL"

reuse_from_main old_predictions.npz
if [[ ! -f "$P2/old_predictions.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/predict_old_models_on_pool.py" \
    --root "$DOC_ROOT/reports/p2_identity_metric_v1" \
    --pool-dir "$FEATPOOL" \
    --memory "$P2/identity_memory.npz" \
    --dino-evidence "$P2/dino_evidence.npz" \
    --out "$P2/old_predictions.npz"
fi

reuse_from_main expanded_predictions.npz
if [[ ! -f "$P2/expanded_predictions.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/predict_expanded_base_models_on_pool.py" \
    --root "$DOC_ROOT/reports/p2_identity_metric_v1" \
    --pool-dir "$FEATPOOL" \
    --memory "$P2/identity_memory.npz" \
    --dino-evidence "$P2/dino_evidence.npz" \
    --out "$P2/expanded_predictions.npz"
fi

reuse_from_main clear_correct_v16.npz
if [[ ! -f "$P2/clear_correct_v16.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/predict_clear_correct_head_on_pool.py" \
    --root "$DOC_ROOT/reports/p2_identity_metric_v1" \
    --pool-dir "$FEATPOOL" \
    --memory "$P2/identity_memory.npz" \
    --dino-evidence "$P2/dino_evidence.npz" \
    --old-predictions "$P2/old_predictions.npz" \
    --expanded-predictions "$P2/expanded_predictions.npz" \
    --models "$DOC_ROOT/reports/p2_identity_metric_v1/clear_correct_head_v16_1531/models.joblib" \
    --out "$P2/clear_correct_v16.npz"
fi

read -ra K8_GPUS <<< "${SAMWISE_K8_GPUS:-${SAMWISE_GPU_INDEX:-2}}"
K8_NUM_SHARDS="${#K8_GPUS[@]}"
mkdir -p "$OFFICIAL_ROOT/logs/multi"
echo "[p2-$VERSION] K8 always sharded across GPUs: ${K8_GPUS[*]}"
k8_pids=()
for shard_idx in "${!K8_GPUS[@]}"; do
  gpu="${K8_GPUS[$shard_idx]}"
  log="$OFFICIAL_ROOT/logs/multi/p2_${VERSION}_k8_shard${shard_idx}_gpu${gpu}.log"
  (
    export SAMWISE_GPU_INDEX="$gpu"
    select_gpu "$gpu"
    "$PY" -u "$CODE_ROOT/p2/build_k8_always_valid.py" \
      --tasks-dir "$FEATPOOL" \
      --data-root "$DATA_ROOT" \
      --full-dir "$OFFICIAL_ROOT/shared/raw/full" \
      --ckpt "$WEIGHTS" \
      --out-dir "$K8" \
      --shard-index "$shard_idx" \
      --num-shards "$K8_NUM_SHARDS" \
      --resume
  ) >"$log" 2>&1 &
  k8_pids+=("$!")
  echo "[p2-$VERSION] k8 shard=$shard_idx gpu=$gpu pid=$! log=$log"
done
k8_failed=0
for pid in "${k8_pids[@]}"; do
  if ! wait "$pid"; then
    k8_failed=1
  fi
done
if [[ "$k8_failed" -ne 0 ]]; then
  echo "K8 sharded inference failed for $VERSION" >&2
  exit 1
fi

"$PY" -u "$CODE_ROOT/p2/merge_k8_always_records.py" \
  --tasks-dir "$FEATPOOL" \
  --k8-dir "$K8" \
  --out "$K8/records.json"

if [[ ! -f "$K8FEAT/mask_motion.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/code/extract_k8_always_mask_motion_features_v1.py" \
    --tasks-dir "$FEATPOOL" --data-root "$DATA_ROOT" \
    --masks-dir "$K8/task_masks" --out "$K8FEAT/mask_motion.npz"
fi

gpu2_index
if [[ ! -f "$K8FEAT/dino_raw.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/code/extract_k8_always_dino_raw_v1.py" \
    --tasks-dir "$FEATPOOL" --data-root "$DATA_ROOT" \
    --masks-dir "$K8/task_masks" --weights "$DINO_WEIGHTS" \
    --out "$K8FEAT/dino_raw.npz" \
    --batch-size 64 --workers "${P2_WORKERS:-4}"
fi
if [[ ! -f "$K8FEAT/dino_evidence.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/code/extract_k8_always_dino_evidence_v1.py" \
    --tasks-dir "$FEATPOOL" --records "$K8/records.json" \
    --dino-raw "$K8FEAT/dino_raw.npz" --out "$K8FEAT/dino_evidence.npz"
fi
if [[ ! -f "$K8FEAT/patch_memory_v1.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/code/extract_k8_always_patch_memory_v1.py" \
    --tasks-dir "$FEATPOOL" --data-root "$DATA_ROOT" \
    --masks-dir "$K8/task_masks" --weights "$DINO_WEIGHTS" \
    --out "$K8FEAT/patch_memory_v1.npz" --batch-size 64
fi
if [[ ! -f "$K8FEAT/region_quality_v1.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/code/extract_k8_always_region_quality_v1.py" \
    --tasks-dir "$FEATPOOL" --data-root "$DATA_ROOT" \
    --masks-dir "$K8/task_masks" --weights "$DINO_WEIGHTS" \
    --out "$K8FEAT/region_quality_v1.npz" --batch-size 64
fi
if [[ ! -f "$K8FEAT/nomem_support_v1.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/code/extract_k8_always_nomem_support_v1.py" \
    --tasks-dir "$FEATPOOL" --masks-dir "$K8/task_masks" \
    --full-root "$DOC_ROOT" --out "$K8FEAT/nomem_support_v1.npz"
fi
if [[ ! -f "$K8FEAT/clip_patch_v3.npz" ]]; then
  "$PY" -u "$DOC_ROOT/reports/p2_identity_metric_v1/code/extract_k8_always_clip_patch_features_v3.py" \
    --tasks-dir "$FEATPOOL" --data-root "$DATA_ROOT" \
    --masks-dir "$K8/task_masks" --out "$K8FEAT/clip_patch_v3.npz" \
    --batch-size 128
fi

"$PY" -u "$CODE_ROOT/p2/build_feature_views_valid.py" \
  --pool-dir "$FEATPOOL" \
  --records "$K8/records.json" \
  --motion "$K8FEAT/mask_motion.npz" \
  --dino-evidence "$K8FEAT/dino_evidence.npz" \
  --patch-memory "$K8FEAT/patch_memory_v1.npz" \
  --region-quality "$K8FEAT/region_quality_v1.npz" \
  --nomem-support "$K8FEAT/nomem_support_v1.npz" \
  --clip-patch "$K8FEAT/clip_patch_v3.npz" \
  --clear-correct "$P2/clear_correct_v16.npz" \
  --out-dir "$P2/feature_views_b"

"$PY" -u "$CODE_ROOT/p2/predict_supported_always_valid.py" \
  --feature-views "$P2/feature_views_b/feature_views.npz" \
  --b-model "$DOC_ROOT/reports/p2_identity_metric_v1/k8_always_b_expected_gain_v4/models.joblib" \
  --out "$P2/p2_supported_always.npz"

# No v8 branch/clear, CCMF, or Track-Bank actions: final scope is P1+P2 only.
"$PY" -u "$CODE_ROOT/p2/merge_p2_actions_valid.py" \
  --p2-actions "$P2/p2_supported_always.npz" \
  --feature-views "$P2/feature_views_b/feature_views.npz" \
  --out "$P2/p2_actions.npz"

echo "P2_${VERSION}_P1P2_ONLY_OK"
