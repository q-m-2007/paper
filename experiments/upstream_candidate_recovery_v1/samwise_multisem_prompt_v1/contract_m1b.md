# M1b Contract: Stabilized Role-Query Prompt Interface

This is the engineering-stability revision of `contract.md` after the first
M1 run. The first run is retained separately and is not used to reject the
hypothesis if its learned-slot loss diverges.

Only two implementation changes are allowed: zero-initialize the adapter's
768-dim slot output projection and add a final 128-dim LayerNorm before that
projection. No data, split, epochs (4), learning rate (`1e-3`), seed
(`20261228`), parameter budget, loss, or gate changes.

The same matched control (`repeat_cls4`) and semantic arm (`semantic`) run
on the same frozen backbone, current K8 clip inputs, fold-0 held-out split,
and video-disjoint folds 1-4 training pairs. The same development-only
warnings and gate in `contract.md` apply.
