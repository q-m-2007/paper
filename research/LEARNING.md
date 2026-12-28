# Research Learning Log

## 2026-12-28: coverage headroom is not deployable gain

Per-frame candidate Oracle reached `+27` J&F points, but a stable single track
selected with full-video GT was still below P1. The first useful diagnosis was
therefore not "add a stronger selector"; it was to separate coverage,
trajectory stability, and frame-level keep/replace decisions.

Candidate coverage was only `66.33%`, with late-birth and frame0 seed misses
accounting for most unmatched instance-frames. Reseeding AMG at each causal
8-frame clip start raised pilot coverage from `32.10%` to `58.74%` at the same
per-frame 48-slot budget. This is a real candidate-generation improvement,
but it increases compute because AMG and a tracker session run once per clip.

The selectability audit supplied the second lesson: even when a better
candidate exists, existing geometry/logit features cannot reliably tell when
to replace P1 (best frame AUROC about `0.58`). Future work must satisfy both
candidate coverage and a learned/validated causal replacement gate; neither
one alone is sufficient.

## 2026-12-28: a large clip-level oracle still does not imply a deployable selector

Across full529, strict-K8 sorted-union audit reached `59.83933` exact96
GT-present task-macro for P1 and `83.12230` for the new-pool per-frame
oracle. A 212,625-row, five-fold tracklet table then showed that candidate
ranking is real (OOF AUROC `0.75961`, all folds `>0.749`), but five-fold
selection remained at best `+0.05891` J&F (listwise MLP, two negative
folds), while geometry+motion HGB was `+0.0055` and raw-token cross-attention
was `-1.90291`.

The useful lesson is that "which candidate is better than P1 on a frame"
and "which current-clip tracklet should replace the whole committed P1 mask"
are different statistical problems. The first has signal; the second still
lacks a reliable cross-video decision boundary, especially under multi-target
sets and absent/occluded targets. CLIP crop/patch similarity failed to solve
the second problem, and top-k union made it worse. Any next route must first
demonstrate a new *decision* signal under nested video-grouped validation,
not merely another candidate-ranking feature.

