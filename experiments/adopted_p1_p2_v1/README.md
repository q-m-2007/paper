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

## External validation

Exact96 proxy on frozen Ref-DAVIS17 and Ref-YTVOS validation views:

| Dataset | Old P1 | Adopted P1 | Old P1+P2 | Adopted P1+conservative P2 | Adopted P1+union-all-changed |
|---|---:|---:|---:|---:|---:|
| Ref-DAVIS17 valid | 77.0574 | 77.2046 | 77.1741 | **77.2305** | 77.2009 |
| Ref-YTVOS 1fps valid | 71.9987 | **72.3922** | 71.6601 | 71.9582 | 71.7844 |

Key findings:

- Adopted P1 transfers positively on both external domains
  (`+0.1472` DAVIS, `+0.3935` YTVOS).
- Every P2 group is negative on YTVOS: `new_A_always -0.3224`,
  `old_B_kept -0.1116`, `old_A_filled union -0.0476`,
  `changed_other union -0.1262`.
- The union-all-changed rule that helped valid793 is therefore
  **rejected for release**: it hurts YTVOS by `-0.6078` relative to
  adopted P1 alone and adds no gain on DAVIS.

## Status

**P1 adopted; P2 frozen.** Do not generate a P2 official-valid submission
from this replay. The next P2 attempt must be retrained/re-derived on
cross-domain training data with LODO gates, or P2 must be disabled.

## Train529 OOF P2 gate attempts

Two compact P2 union gates were trained only on train529 OOF and then frozen:

| Gate | Train529 OOF Δ | valid793 Δ | DAVIS Δ | YTVOS Δ |
|---|---:|---:|---:|---:|
| 24-feature HGB reg | `+0.5473` | `+0.4662` | `+0.0385` | **`-0.1988`** |
| mask-only HGB clf | `+0.4871` | `+0.2160` | `-0.0830` | **`-0.4568`** |

Even stricter branch-consensus masks do not fix the external failure:
YTVOS `new_A supported3` is `-0.0977`, `changed_other supported3` is
`-0.0125`, and supported4 has no positive contribution.

Conclusion: the problem is not a missing threshold or a single gate feature;
the current K8-always P2 mask source itself has negative value on YTVOS after
P1 changes. P2 cannot be safely released from train529-only supervision.
The next P2 attempt requires generating real cross-domain P2 training data
(Ref-DAVIS17 train + YouTube-VOS train) and training with LODO, rather than
another train529-only gate.

## Final P2 disposition

Stricter mask-consensus variants were also tested without any target tuning:

- K8-always `supported3` on YTVOS: `new_A -0.0977`,
  `changed_other -0.0125`; `supported4` gives no positive gain.
- P1-only branch consensus on DAVIS/YTVOS:
  DAVIS `sup2 -1.2513 / sup3 -0.1629`,
  YTVOS `sup2 -2.5609 / sup3 -0.4806`.

No P2 mechanism using the current mask sources has cross-domain positive
value. P2 is therefore **disabled** on adopted P1. The next valid path is a
new cross-domain P2 training set with Ref-DAVIS17 train and YouTube-VOS train
supervision plus LODO evaluation; until then, the official mainline remains
adopted P1 only (`50.1415` official valid).
