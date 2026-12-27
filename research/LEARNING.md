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

