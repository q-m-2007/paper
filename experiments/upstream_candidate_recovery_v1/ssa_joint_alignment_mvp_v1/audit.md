# Independent Pre-Experiment Audit

- Verdict: **BLOCKED**. No SSA experiment may be launched from this
  contract version yet.
- The official SSA repository was verified at commit
  `02f404674bae3a88099cae9509b1b7826e8f86b1`.
- `ClipStageAdapterV2` must run sequentially at all four stages
  (`res2/res3/res4/res5`, channels `192/384/768/1536`, hidden 256,
  8 heads); a vanilla res4 feature plus one adapter is not the official
  path.
- The contract now fixes the ordered four-stage topology, exact
  preprocessing/padding, mask coordinate mapping, short-clip/no-fill
  rules, branch masking with matched compute, raw query scoring,
  S0/S1 leakage controls, fixed S1 action policy and quantitative gates.
- Hard blockers:
  1. `open_clip_torch` is absent and no exact
     `convnext_large_d_320` LAION soup weights are present on the server.
     `hf-mirror.com` HEAD is reachable (`Content-Length=1407305235`,
     `ETag=1fb0b06f...`), but no download/install/hash verification has
     been performed.
  2. LAION weights do not provide trained SSA adapter weights. A
     randomly initialized frozen adapter is not admissible as evidence
     for the published SSA mechanism. We must choose one of:
     - an audited official SSA adapter checkpoint with known train/test
       lineage;
     - a separately predeclared fixed four-stage adapter training recipe
       using folds 2-4 only;
     - an explicitly labeled lightweight-head alternative, which cannot
       be called official SSA.

No GPU was launched, no new features were extracted, no sealed labels
were read, and GPU0 was untouched.
