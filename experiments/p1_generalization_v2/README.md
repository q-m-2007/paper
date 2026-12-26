# P1 Generalization v2: Multi-Domain Candidate-Identity Verifier

This experiment tests whether a lightweight candidate-trajectory identity
verifier can generalize across RVOS datasets without changing the frozen
SAMWISE backbone or old P1/P2/P3 code.

## Protocol

- Clip-level online: `K=8`, frames inside the current clip may interact;
  no future clip and no retroactive history rewrite.
- Model selection: video-isolated nested folds inside training domains.
- Outer splits are held out before training and are not used for thresholds.
- The verifier predicts candidate-to-expression identity only. Action safety
  (`KEEP` / `REPLACE` / union) is a separate downstream decision.
- `valid793`, `Ref-DAVIS17 valid`, `Ref-YouTube-VOS valid`, `v4`, and
  `extra223` are not used for training or model selection.

## Training domains

1. MeViS train, clean video split excluding all historical development pools:
   300 train windows and 95 untouched outer windows from the existing
   `t1_visual_pilot_v2` cache.
2. Ref-DAVIS17 train:
   - local path: `/mnt/data0/qiaomai/Documents/data/ref-davis/train`
   - 60 videos, 572 expressions; 40 multi-instance videos are eligible.
   - source metadata:
     `meta_expressions/train/meta_expressions.json`
   - video-isolated split: 48 train / 16 inner-val / 16 outer windows.
   - license/terms: verify the Ref-DAVIS17 terms before publication
     (non-commercial research use; some original clips may have additional
     source-video terms).
3. YouTube-VOS 2019 train:
   - local path: `/mnt/data0/qiaomai/Documents/data/youtube-vos-2019/train`
   - public mirror:
     `https://hf-mirror.com/datasets/yinloonga/YouTube_VOS_2019/
     resolve/main/train.tar`
   - downloaded archive:
     `/mnt/data0/qiaomai/Documents/data/_download/
     ytvos2019-train-20261225/train.tar`
   - SHA-256:
     `5a81246005cfc2245bcd1f7e8fff41868963dfc3873e92bb810ea5f35a7cf8c0`
   - 3,471 videos, 8.3GB JPEG, 647MB annotations.
   - 400 multi-category isolated windows selected:
     300 train / 50 inner-val / 50 outer.
   - category text is the weak referring expression
     (`the <category>`); this is external training data, not MeViS text.
   - terms: annotations are released for research use; source videos are
     restricted to non-commercial research. Cite YouTube-VOS/Ref-YTVOS and
     disclose this external training use in the paper.

Ref-YouTube-VOS official train metadata was not available locally and the
public `qwdaxc/rvos` mirror is gated. It is not used; Ref-YouTube-VOS valid is
kept untouched as a later external check.

## Frozen features

- `SAMWISE` MeViS checkpoint:
  `/mnt/data0/qiaomai/Documents/weights/samwise_mevis.pth`
- CMT pre-adapter visual map: `[T,896,32,32]`.
- Candidate pooling: area-weighted mean and standard deviation over K8.
- Text feature: mean pooled SAMWISE text tokens `[768]`.
- Optional kinematics: 24 causal mask/centroid/area/motion descriptors.
- Legal-branch features use the same frozen model and branch masks.

## Commands

```bash
python build_external_identity_manifest_v1.py --out-dir ../data

python extract_external_identity_features_v1.py \
  --manifest ../data/ref_davis17_manifest.json \
  --out-dir ../features/ref_davis17 \
  --ckpt /mnt/data0/qiaomai/Documents/weights/samwise_mevis.pth

python extract_external_identity_features_v1.py \
  --manifest ../data/youtube_vos_manifest.json \
  --out-dir ../features/youtube_vos \
  --ckpt /mnt/data0/qiaomai/Documents/weights/samwise_mevis.pth

python train_identity_verifier_v1.py \
  --external ref_davis17 ../features/ref_davis17/features.npz \
  --external youtube_vos ../features/youtube_vos/features.npz \
  --out-dir ../results/identity_verifier_v1 \
  --grid

python eval_identity_on_legal_candidates_v1.py \
  --checkpoint ../results/identity_verifier_v1/identity_scorer.pt \
  --out ../results/identity_verifier_v1/legal_branch_eval.json
```

## Acceptance gates

Representation stage (GT trajectories):

- overall outer row accuracy `>= 0.70`;
- worst outer domain row accuracy `>= 0.60`;
- text-shuffle drop `>= 0.10`, worst-domain drop `>= 0.05`;
- pair accuracy `>= 0.45`;
- train-outer gap `<= 0.20`;
- candidate-swap equivariance error `<= 1e-5`.

Deployment stage (legal P1 branch masks):

- top-1 identity must beat both the quality baseline and the positive-branch
  base rate on a video-held-out mixed-candidate set;
- text shuffle must materially reduce accuracy;
- if these fail, the identity verifier is not allowed into P1.

## ReferDINO external temporal evidence (rejected v1)

The clean external checkpoint is `ckpt/ryt_swinb.pth` trained on COCO and
Ref-YouTube-VOS; the MeViS-trained checkpoint is never used. The checkpoint
loads with zero missing keys (one unused BERT `position_ids` key), and one
8-frame forward costs about `0.2-0.5s` and `3.3GB` peak CUDA memory.

### Ranking result

On 1,269 legal hard-conflict windows, selecting among the existing P1
branches by ReferDINO mask similarity gives:

- Top-1 positive branch: `66.90%` versus `58.23%` for the quality baseline;
- held-out test: `69.85%` versus `61.76%`;
- pairwise branch AUROC: `0.676`.

This is a useful representation result, but not a deployable J&F gain.

### J&F replay results

`replay_referdino_on_p1_jf_v1.py` shows why whole-window replacement fails:

- all 2,363 covered train529 windows, whole-window replacement:
  `+0.0177` macro, but val `-0.0218` and test `-0.0073`;
- per-frame `Base -> Fresh` on low-overlap conflicts (`IoU < 0.1`) is much
  stronger, but still does not survive an unseen MeViS validation split:

| Policy | MeViS train529 train | val | test | DAVIS | YTVOS | valid793 |
|---|---:|---:|---:|---:|---:|---:|
| branch margin >= 0.1 | +0.630 | +0.019 | +0.056 | -0.111 | +0.065 | not promoted |
| branch margin + Fresh-Q + Fresh-stab, train q75 | +0.457 | +0.028 | +0.065 | +0.017 | +0.188 | **-0.123** |

The q75 threshold is computed only from the MeViS train feature distribution
(`1.8800453`), uses no labels and no outer-domain thresholds. All five train
folds are positive, but the frozen valid793 replay has `88 Win / 179 Lose`
(`-0.1232 J&F`) and every threshold from 1.0 to 2.4 is negative. Therefore
the ReferDINO route is **rejected for production P1**. Do not enable it or
add another post-hoc gate on top of it.

Reproduction scripts:

- `probe_referdino_external_v1.py`
- `analyze_referdino_conflicts_v1.py`
- `replay_referdino_on_p1_jf_v1.py`
- `run_referdino_cross_dataset_perframe_v1.py`
- `analyze_referdino_cross_dataset_v1.py`
- `build_referdino_frame_evidence_v1.py`
