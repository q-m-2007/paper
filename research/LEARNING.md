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

## 2026-12-28: a clean set selector is still dominated by the wrong objective

The full529 causal clip-set oracle was large (`+14.43` all-frame after
P1-empty isolation), so the set action space itself was not the bottleneck.
Yet a small DeepSets set selector trained on GT-derived SET/KEEP labels
failed every arm: replace k=1 `-1.458`, replace k<=4 `-1.579`, safe
replacement fallback `-1.517`, and union-with-P1 `-0.711` exact96 J&F.
The error is not solved by increasing set size or adding a threshold; the
model learned a useful-looking SET classifier but its selected identities
were wrong, and high-quality/small-target slices degraded.  This is
consistent with the earlier lesson: learning "where gain exists" is not
the same as learning "which instance the text identifies".

## 2026-12-28: text counterfactuals locate the missing identity signal

Using 100 same-video, different-target real-expression pairs with fixed
candidate masks, the current clip gave a significant text-order effect
(counterbalanced margin shift `+0.539`, CI `[0.378,0.699]`; `77%` pairs
changed preference in the expected direction), while four-frame full-video
context did not improve correct-text accuracy (`64%` vs `64%`).  Therefore
the current-clip limitation is not absence of semantic evidence; it is the
representation and decision rule that fail to turn that evidence into a
stable identity choice.  The offline Qwen diagnostic also showed strong
A/B color/position bias (`role-swap consistency` about `70%`), which must
be explicitly controlled in the next causal lightweight model.

## 2026-12-28: enough candidate headroom does not imply usable top-1 identity

On the natural 529 distribution, a frozen HGB-L1 Top16 shortlist has
perfect oracle headroom `+3.5611` J&F, so candidate availability is not the
remaining bottleneck.  Yet a frozen VLM tournament over the same 16
tracklets, even with an oracle keep/apply gate, reaches only `+0.7126`
J&F.  The real text beats no-text and swapped text on raw decisions
(pairwise actual differences `+1.52` and `+1.53` J&F with positive
bootstrap intervals), but the identity selection precision is still far
below what is needed to release the oracle space.  Per the predeclared
gate, this route is stopped rather than turning a weak semantic signal
into another threshold-tuning cycle.

## 2026-12-28: the model was selecting via mask ease, not text identity

The old gain label was not an identity label.  Tolerance boundary F can
mark a tiny mask with zero GT overlap as beneficial: 14.3% of hybrid and
29.2% of pure beneficial rows occur where no candidate has IoU>=0.5.
Direct identity supervision on raw SAM3 `obj_ptr/maskmem + mean RoBERTa`
still failed: real text and random text both gave 21.4% clip Top-1.
The representation learns visual tracking priors but no phrase-to-region
binding.  The next test must use mask-region dense visual tokens and full
text tokens with identity contrastive supervision; further threshold or
gate tuning cannot solve this representation gap.

## 2026-12-28: phrase binding on generic visual tokens also fails the gate

With caption-independent pre-CMT dense mask-region features and full
RoBERTa tokens, token-to-track phrase binding reached only `0.4983`
hard80 AUROC; shuffled text was `0.5187`, and the gain over a matched
mean-pool ablation was `+0.0061` AUROC / `+6.43pp` Top-1.  The
predeclared early gates all failed, so the route stops before swap,
Oracle, or full529 evaluation.  The missing ingredient is not merely
more epochs on generic pixel features; it is a genuinely pretrained
cross-modal region representation.

## 2026-12-28: the literature says to stop post-hoc reranking, not stop the problem

SOLA, SAMWISE, ReferDINO and DeRVOS all show the same structural point:
language identity is learned from sequential instance tokens or dense
cross-modal masks with identity/mask supervision.  None of them relies on
J&F-gain labels or a mean-pooled frozen tracker vector followed by a small
reranker.  Our negative results therefore close the post-hoc shortcut,
not the broader RVOS problem.  The next test should be a SOLA-style
causal sequential selector with per-frame tokens, full text tokens and
hard same-video negatives; if that fails the small gate, move to an
end-to-end dense text-mask branch rather than tuning thresholds.

## 2026-12-28: high identity AUROC can still be a visual-quality shortcut

The matched SOLA-style probe reached `0.92298` clip-macro AUROC, and
temporal attention genuinely improved that metric by `+0.07450` over a
matched mean-pool control. However, replacing each caption with another
held-out caption changed AUROC by `-0.00599`, and Top-1 over all 72 clips
was only `27.78%`. The high AUROC mostly separates complete tracks from
broken tracks, not the named target from same-scene distractors.

The lesson is to pair identity supervision with a caption-swap
sensitivity gate and a hard-negative, text-controllable decision metric.
If a model scores `> 0.9` AUROC but ignores the caption, it has learned
visual track quality rather than referring identity. The valid stop means
we should not scan epochs or thresholds on these raw tokens; a new route
must provide a genuinely text-conditioned dense visual representation.

## 2026-12-28: multiple decoder prompts need an interface trained for them

SAMWISE already performs full-token vision-language interaction inside CMT
(HSA/VTA/TVA), but the default decoder receives only the post-CMT CLS.
Adding four untrained prompt tokens did not help: on 20 fixed
counterfactual pairs, frozen CLS and repeated CLS both achieved `60%`
paired both-correct, while rule-based entity/action/relation and permuted
role prompts both fell to `55%` with essentially identical margins.

Training a 397,056-parameter role-query adapter through the frozen K8
decoder was numerically unstable: repeat_cls4 loss stayed near `1.5`, but
the semantic branch spiked to `41.63` before recovering. The corrected
held-out fold0 evaluation showed no gain (baseline/repeat/semantic paired
both `65/65/55%`; target IoU `0.603/0.577/0.519`). This is an engineering
failure, not proof that role prompts cannot work: the next test needs exact
K8 clips, the verified 464 moment labels, and a bounded/stabilized decoder
interface before any full529 claim.

## 2026-12-28: pixel-correction objective lesson

Replacing a single gain regression with four pixel-ratio targets is not
automatically more general. In the fixed R1 source test the ratio score
ranked positive candidates worse than the matched old head (AUROC
`0.5088/0.4815` versus `0.6045/0.5716`), and its fixed `value > 0`
policy had negative r1-train and fresh deltas. The failure is mechanism
evidence for this objective, not a reason to scan new thresholds.

Two measurement lessons were also verified:

1. J/F in the candidate cache are fractions `[0,1]`, while J&F is
   percentage points `[0,100]`; CLEAR must use `J&F = 0.5*(J+F)` after
   converting J/F to percentage points. The raw run2 report mixed these
   units and was invalid for metrics; only the independent replay is
   authoritative.
2. A high-level oracle or full-slice gain is not a result unless the
   candidate denominator, fold isolation, action path, and unit
   assertions all hold. Here the audited corrected gate rejected R1
   even though an earlier uncorrected report showed misleading large
   positive numbers.

## 2026-12-28: waiting is not evidence if the identity model is blind

The delayed-commit diagnostic tested whether temporal patience could
turn the frozen CCMF score into a better target selector. It cannot:
`wait8`, same-branch `roll8`, and same-branch `persist2` all lost
all529 J&F relative to immediate m0 (`-0.019`, `-0.044`, `-0.096`).
The timing oracle found only `+0.390` all529 headroom from stopping
before the first positive action, while `+0.724` came from removing
negative actions generally.

The decisive statistic is not the oracle: 117 tasks had a good candidate
already present before the first correct commitment, with median
recognition lag 15 frames, and 352 tasks never connected a present good
candidate to a positive action. Waiting keeps P1 low during those
frames. The missing thing is a causal identity/ranking signal, not more
time.

## 2026-12-28: SAMWISE's no-memory branch is an underused identity signal

On 100 fixed same-video counterfactual pairs, SAMWISE's raw no-memory
branch ranked the true target better than the final P1 output
(paired-both `0.72` vs `0.61`, AUROC `0.8741` vs `0.8428`). The
memory branch and final P1 were almost indistinguishable
(`0.8451 / 0.61`), while simple dual averaging diluted the no-memory
evidence. In 200 real queries, no-memory was exclusively correct in 15
and memory exclusively correct in only 2; both were wrong in 28.

This is the first internal-branch audit showing that the final output
does not use all available text-instance evidence. It is still a
fixed GT-enriched mechanism result, not natural J&F; the next step is
to test a light identity head on the no-memory internal features and
measure natural five-fold deployment plus risk slices before claiming
generalization.

## 2026-12-28: feature alignment is not implied by shared tensor width

Both SAMWISE decoder pixel features and projected prompt embeddings are
256-d at the finest CMT stage, but their mask-region cosine has no
identity-ordering signal on a fixed unseen-video sample: hard-negative
AUROC `0.466`, swap reversal `2/20`, bidirectional top-1 `0/20`.
Meanwhile final mask support on the same candidates reaches AUROC
`0.852`, showing the candidate/label construction and harness are
working. Matching dimensionality is not semantic alignment; direct
pooled cosine cannot substitute for the learned attention/decoder
interaction or identity supervision. Keep the frozen gate and close
this pooling implementation instead of scanning cosine variants.

## 2026-12-29: oracle headroom is not a gate

On the 32-video full793 development slice, the native memory/no-memory
branches have `+4.04` expression-oracle J&F headroom, but every frozen
output glue gate tested loses `1.87–3.15` J&F. L is better on 527 frames
and worse on 1,493; simple confidence and mask/pointer consistency are
too weak to avoid costly false switches. The target `57.1 -> 61.5`
therefore requires changing/training the baseline's internal
text-instance decision representation, not merely attaching a small
classifier to frozen branch summaries. Stop before full793 until such an
internal trained mechanism shows positive held-out development J&F.

The dev32 `J>=0.5` decomposition separates identity from pixel quality:
M-only correct `390` frames, L-only `104`, both correct `1264`, both
wrong `481`. A perfect P1 identity-only oracle yields only `+3.016`
expression-macro, while same-identity/both-wrong branch quality
contributes the rest. This means a P1-only lightweight gate cannot be
claimed to reach `57.1 -> 61.5`; internal representation training must
be paired with P2/local pixel correction, and both must be judged by
final J&F rather than intermediate ranking metrics.

The subsequent pooled-feature bilinear head and CMC test reinforce the
same boundary: richer frozen features gave inconsistent signs across
dev32/dev64, and skipping memory writes on M/L conflict lost `1.065`
J&F. The next attempt must change what the learned baseline represents
or how it predicts, not add another readout threshold.

