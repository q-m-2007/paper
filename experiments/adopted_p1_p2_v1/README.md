# Adopted P1 + P2 valid793 replay

Date: 2026-12-26

## Scope

Adopted P1 is the frozen P1-D17 output plus the setwise candidate Shadow
(`t_empty=0.375`, `t_nonempty=0.825`, only `raw_code=0 -> 1/2/3`).
This experiment replays the existing K8-always P2 mask actions on the
adopted P1 decisions and adds a training-free union rule where P1 changed.

All K8 always masks are frozen causal models. No GT is used at inference.
Native scoring uses the same expression macro protocol as
`p3_r12_native_j5_valid793/per_frame_native_exact96_v1.npz`.

## Native valid793

| Policy | Native J&F | Δ vs old P1+P2 |
|---|---:|---:|
| Old P1 | 59.1964 | — |
| Old P1 + P2 A_always+B_union | 60.7059 | 0 |
| Adopted P1 | 59.9778 | — |
| Adopted P1 + conservative P2 | 60.6594 | -0.0465 |
| Adopted P1 + P2 union on old-A changed | 60.8164 | +0.1105 |
| Adopted P1 + P2 union on all changed | **60.8654** | **+0.1596** |

The new policy keeps:

- `A_always`: new P1 empty and K8 always nonempty;
- old B-selected union actions where adopted P1 is unchanged;
- `new P1 ∪ K8 always` on all 2,229 Shadow-changed frames.

`union on all changed` vs old P1+P2:

- mean Δ: `+0.1596`
- video bootstrap 95% CI: `[-0.0433, +0.3793]`
- expression Win/Lose (`±0.5`): `91 Win / 83 Lose`
- worst expression: `-16.67`

Against adopted P1 alone, the same P2 union adds `+0.8877`
(95% CI `[+0.4639, +1.3072]`).

At exact96, the same union-on-all-changed policy is `63.0617`, above
old P1+P2 `62.8249` and adopted P1 `62.2948`.

## Status

Valid793 native gate is passed for this P2 candidate, but the gain over old
P1+P2 is not yet decisive (CI crosses zero). Before any official-valid
package is generated, the same rule must be checked on an external domain
(DAVIS/YTVOS) using frozen thresholds and no target-domain tuning.
