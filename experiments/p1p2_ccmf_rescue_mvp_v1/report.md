# P1/P2 CCMF Rescue MVP: R0 Source Replay

Status: source R0 complete; external R0 blocked by exact-schema feature absence and one DAVIS cross-cache parity failure.

## Frozen Check

- 7/7 model SHA256 checks: **PASS**
- Source coverage: **529 tasks / 28,247 unique frames**
- `full`: **1.827289625** (expected `1.827289625`)
- `full_no_b`: **1.553683433** (expected `1.553683433`)

## Policy Decomposition

| Policy | Delta J&F | Cleared | CCMF actions | Positive / Negative tasks |
|---|---:|---:|---:|---:|
| p1 | 0.000000 | 0 | 0 | 0 / 0 |
| clear_only | 0.446874 | 546 | 0 | 53 / 48 |
| a_only | 1.107328 | 0 | 808 | 35 / 8 |
| b_only | 0.257517 | 0 | 1682 | 101 / 93 |
| ccmf_only | 1.364845 | 0 | 2490 | 122 / 98 |
| full_no_b | 1.553683 | 546 | 843 | 84 / 65 |
| full | 1.827290 | 546 | 2482 | 155 / 123 |

## Fixed Subsets

| Slice | Tasks | P1 J&F | Delta J&F | Bootstrap 95% CI |
|---|---:|---:|---:|---:|
| all529 | 529 | 61.2677 | 1.8273 | [1.1116, 2.6214] |
| natural32 | 32 | 66.8748 | 0.4926 | [-0.2242, 1.3732] |
| error24 | 24 | 12.2063 | 28.4623 | [19.6040, 37.5825] |
| high_p1_ge80 | 210 | 91.8472 | -0.5964 | [-1.0155, -0.2456] |

## External Train Blocker

- DAVIS train selection: 24 videos / 123 tasks.
- YTVOS train selection: 30 videos / 66 tasks.
- Exact frozen P2 features are absent; only P1 decisions, K8 masks, and DINO evidence exist. The different-schema `p2_cross_domain_train_v3` cache is explicitly not substituted.
- Independent P1 caches also fail parity on DAVIS `boxing-fisheye`: 3 frames differ in raw-code buckets 2/3. YTVOS two-video cache parity passes.
- No external score is claimed.
