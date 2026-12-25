# Phase-1 Single-Frame Object-Query Run

Command used on the remote GPU2:

```bash
CUDA_VISIBLE_DEVICES=2 python -u train_caqt.py \
  --epochs 5 --steps 300 --batch-size 2 --eval-limit 40
```

Protocol:

- 18,382 train expressions from MeViS full train excluding `video_fold == 0`;
- held-out train529 fold-0 anchors: 40 target and 40 non-target;
- DINOv2-S and CLIP text transformer fully trainable;
- 32 learned object queries, 128x128 mask head;
- Hungarian per-instance matching with no-object classification.

Results in `phase1_history.json`:

| epoch | train loss | target top1 R50 | non-target top1 R50 |
|---:|---:|---:|---:|
| 1 | 1.605 | 0.00 | 0.00 |
| 2 | 1.193 | 0.00 | 0.05 |
| 3 | 1.134 | 0.00 | 0.075 |
| 4 | 1.083 | 0.00 | 0.25 |
| 5 | 1.027 | 0.00 | 0.15 |

The full training path is functional and begins learning masks on non-target
anchors, but the target bucket has not yet learned a reliable referent query.
This is only the Phase-1 baseline for the causal temporal K8 query-memory
extension, not a claim of P1 improvement.

## Long Phase-1 run

Launched on remote GPU2 with mixed sampling (50% uniform / 35% target area
below 1% / 15% empty frames):

```bash
python -u train_caqt.py \
  --epochs 30 --steps 800 --batch-size 2 --eval-limit 80 \
  --save-dir .../causal_object_query_tracker_v1/phase1_long_v1
```

The long run saves `caqt_phase1_last.pt`, `caqt_phase1_best.pt`, and
`history.json` under `phase1_long_v1/`.

Completed 30-epoch result (`phase1_long_history.json`):

- best checkpoint: epoch 25
- target Top-1 R50: 0.05
- target mean IoU: 0.0777
- non-target Top-1 R50: 0.275
- non-target mean IoU: 0.2904
- final epoch 30: target Top-1 0.05, non-target Top-1 0.225

Query-level audit of the best checkpoint on 80 held-out fold-0 target
anchors found `oracle_union = top1_union = 4/80 = 5%` (no hidden correct
query rejected by the classification head), so the next step is spatial
resolution rather than query ranking or temporal memory.

## Phase-1b high-resolution continuation

Added a separately named `CausalObjectQuerySegmenterHighRes` subclass so the
original Phase-1/P2 interface remains unchanged:

- input resolution 448;
- trainable stride-8 CNN pixel stem fused with DINOv2 multi-scale tokens;
- 256x256 mask head;
- query-agnostic auxiliary mask loss (Dice + BCE);
- same full unfreezing, fold-0 exclusion, and balanced sampling.

Launched on GPU2:

```bash
python -u train_caqt.py --highres --resolution 448 \
  --epochs 30 --steps 800 --batch-size 2 --eval-limit 80 \
  --save-dir .../causal_object_query_tracker_v1/phase1b_highres_v1
```
