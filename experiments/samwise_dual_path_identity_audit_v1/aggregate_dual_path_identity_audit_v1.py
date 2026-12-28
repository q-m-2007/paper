#!/usr/bin/env python3
"""Aggregate SAMWISE memory/no-memory identity audit shards."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = ROOT / "reports/upstream_candidate_recovery_v1"
M0_SCORES = (
    REPORTS
    / "samwise_multisem_prompt_v1/m0_probe20_clipfiltered_v2/scores.jsonl"
)
M0_REPORT = (
    REPORTS
    / "samwise_multisem_prompt_v1/m0_probe20_clipfiltered_v2/report.json"
)


VARIANTS = {
    "memory_support": ("mem_support_a", "mem_support_b"),
    "no_memory_support": ("nomem_support_a", "nomem_support_b"),
    "dual_mean_support": ("dual_mean_a", "dual_mean_b"),
    "dual_min_support": ("dual_min_a", "dual_min_b"),
    "dual_max_support": ("dual_max_a", "dual_max_b"),
    "cme_weighted_support": ("cme_weighted_a", "cme_weighted_b"),
    "memory_binary_iou": ("mem_iou_a", "mem_iou_b"),
    "no_memory_binary_iou": ("nomem_iou_a", "nomem_iou_b"),
    "dual_binary_iou": ("dual_iou_a", "dual_iou_b"),
    "p1_final_support": ("p1_support_a", "p1_support_b"),
}


def _bootstrap_ci(values: np.ndarray, seed: int) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(2000, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _real_queries(rows_by_pair: dict[str, dict[str, dict]], a: str, b: str):
    target = []
    other = []
    primary_margins = []
    alternate_oriented = []
    primary_correct = []
    alternate_correct = []
    by_fold = defaultdict(list)
    for pair_id, roles in sorted(rows_by_pair.items()):
        primary = roles["primary"]
        alternate = roles["alternate"]
        pa, pb = float(primary[a]), float(primary[b])
        aa, ab = float(alternate[a]), float(alternate[b])
        primary_margins.append(pa - pb)
        alternate_oriented.append(ab - aa)
        primary_correct.append(pa > pb)
        alternate_correct.append(ab > aa)
        target.extend([pa, ab])
        other.extend([pb, aa])
        fold = int(primary["fold"])
        by_fold[str(fold)].append(
            (pa > pb, ab > aa, pa - pb, ab - aa)
        )
    orient = np.asarray(primary_margins + alternate_oriented, dtype=np.float64)
    auc = (
        float(roc_auc_score([1] * len(target) + [0] * len(other), target + other))
        if len(set(target + other)) > 1
        else 0.5
    )
    result = {
        "pairs": len(rows_by_pair),
        "real_queries": 2 * len(rows_by_pair),
        "primary_correct_A": float(np.mean(primary_correct)),
        "alternate_correct_B": float(np.mean(alternate_correct)),
        "paired_both_correct": float(
            np.mean(np.asarray(primary_correct) & np.asarray(alternate_correct))
        ),
        "auroc_target_vs_other": auc,
        "oriented_margin_mean": float(orient.mean()),
        "oriented_margin_median": float(np.median(orient)),
        "oriented_margin_ci95": _bootstrap_ci(orient, 20261228),
        "caption_swap_preference_change": float(
            np.mean(
                np.asarray(primary_margins)
                * np.asarray(alternate_oriented)
                < 0
            )
        ),
        "by_fold": {
            fold: {
                "primary_correct_A": float(
                    np.mean([x[0] for x in vals])
                ),
                "alternate_correct_B": float(
                    np.mean([x[1] for x in vals])
                ),
                "paired_both_correct": float(
                    np.mean([x[0] and x[1] for x in vals])
                ),
                "oriented_margin_mean": float(
                    np.mean(
                        [x[2] for x in vals] + [x[3] for x in vals]
                    )
                ),
            }
            for fold, vals in sorted(by_fold.items())
        },
    }
    return result, target, other


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.input_dir.glob("rows_shard*.jsonl"))
    rows = []
    for path in paths:
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    keys = [(row["pair_id"], row["caption_role"]) for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate row keys")
    rows_by_pair = defaultdict(dict)
    for row in rows:
        rows_by_pair[row["pair_id"]][row["caption_role"]] = row
    expected_roles = {"primary", "alternate", "neutral", "shuffled"}
    for pair_id, roles in rows_by_pair.items():
        if set(roles) != expected_roles:
            raise RuntimeError(("missing roles", pair_id, set(roles)))

    report = {
        "version": "samwise_dual_path_identity_audit_v1",
        "shards": [str(path) for path in paths],
        "rows": len(rows),
        "pairs": len(rows_by_pair),
        "role_counts": {
            role: sum(row["caption_role"] == role for row in rows)
            for role in sorted(expected_roles)
        },
        "valid_frames_total": int(
            sum(int(row["valid_frames"]) for row in rows)
        ),
        "variants": {},
        "branch_complementarity": {},
        "controls": {},
        "harness_parity": {},
    }

    for name, (a, b) in VARIANTS.items():
        real, target, other = _real_queries(rows_by_pair, a, b)
        real_margin_abs = []
        neutral_abs = []
        shuffled_abs = []
        neutral_a_pref = []
        shuffled_a_pref = []
        for roles in rows_by_pair.values():
            primary = roles["primary"]
            alternate = roles["alternate"]
            neutral = roles["neutral"]
            shuffled = roles["shuffled"]
            real_margin_abs.extend(
                [
                    abs(float(primary[a]) - float(primary[b])),
                    abs(float(alternate[a]) - float(alternate[b])),
                ]
            )
            nm = float(neutral[a]) - float(neutral[b])
            sm = float(shuffled[a]) - float(shuffled[b])
            neutral_abs.append(abs(nm))
            shuffled_abs.append(abs(sm))
            neutral_a_pref.append(nm > 0)
            shuffled_a_pref.append(sm > 0)
        report["variants"][name] = {
            "real": real,
            "controls": {
                "real_abs_margin_mean": float(np.mean(real_margin_abs)),
                "neutral_abs_margin_mean": float(np.mean(neutral_abs)),
                "shuffled_abs_margin_mean": float(np.mean(shuffled_abs)),
                "neutral_A_preference_rate": float(np.mean(neutral_a_pref)),
                "shuffled_A_preference_rate": float(np.mean(shuffled_a_pref)),
            },
        }

    # Branch complementarity on the real (primary + alternate) queries.
    comp_counts = defaultdict(int)
    comp_cme_p = defaultdict(list)
    comp_branch_iou = defaultdict(list)
    comp_obj_cos = defaultdict(list)
    mem_correct_all = []
    nomem_correct_all = []
    dual_correct_all = []
    for roles in rows_by_pair.values():
        for role in ("primary", "alternate"):
            row = roles[role]
            if role == "primary":
                mc = row["mem_support_a"] > row["mem_support_b"]
                nc = row["nomem_support_a"] > row["nomem_support_b"]
                dc = row["dual_mean_a"] > row["dual_mean_b"]
            else:
                mc = row["mem_support_b"] > row["mem_support_a"]
                nc = row["nomem_support_b"] > row["nomem_support_a"]
                dc = row["dual_mean_b"] > row["dual_mean_a"]
            mem_correct_all.append(mc)
            nomem_correct_all.append(nc)
            dual_correct_all.append(dc)
            if mc and nc:
                bucket = "both_correct"
            elif mc:
                bucket = "memory_only_correct"
            elif nc:
                bucket = "no_memory_only_correct"
            else:
                bucket = "both_wrong"
            comp_counts[bucket] += 1
            comp_cme_p[bucket].append(float(row["cme_p_nomem"]))
            comp_branch_iou[bucket].append(float(row["branch_mask_iou"]))
            comp_obj_cos[bucket].append(float(row["branch_obj_cos"]))
    report["branch_complementarity"] = {
        "counts": dict(comp_counts),
        "fractions": {
            key: float(value / (2 * len(rows_by_pair)))
            for key, value in comp_counts.items()
        },
        "by_bucket": {
            bucket: {
                "cme_p_nomem_mean": float(np.mean(values))
                if values
                else None,
                "branch_mask_iou_mean": float(
                    np.mean(comp_branch_iou[bucket])
                )
                if comp_branch_iou[bucket]
                else None,
                "branch_obj_cos_mean": float(
                    np.mean(comp_obj_cos[bucket])
                )
                if comp_obj_cos[bucket]
                else None,
            }
            for bucket, values in (
                ("both_correct", comp_cme_p["both_correct"]),
                ("memory_only_correct", comp_cme_p["memory_only_correct"]),
                ("no_memory_only_correct", comp_cme_p["no_memory_only_correct"]),
                ("both_wrong", comp_cme_p["both_wrong"]),
            )
        },
        "memory_correct_rate": float(np.mean(mem_correct_all)),
        "no_memory_correct_rate": float(np.mean(nomem_correct_all)),
        "dual_mean_correct_rate": float(np.mean(dual_correct_all)),
    }

    # Branch agreement and CME summary across all real rows.
    real_rows = [
        roles[role]
        for roles in rows_by_pair.values()
        for role in ("primary", "alternate")
    ]
    report["controls"] = {
        "branch_mask_iou_mean": float(
            np.mean([row["branch_mask_iou"] for row in real_rows])
        ),
        "branch_mask_iou_p50": float(
            np.median([row["branch_mask_iou"] for row in real_rows])
        ),
        "branch_obj_cos_mean": float(
            np.mean([row["branch_obj_cos"] for row in real_rows])
        ),
        "branch_pix_cos_mean": float(
            np.mean([row["branch_pix_cos"] for row in real_rows])
        ),
        "cme_p_nomem_mean": float(
            np.mean([row["cme_p_nomem"] for row in real_rows])
        ),
        "cme_p_nomem_p50": float(
            np.median([row["cme_p_nomem"] for row in real_rows])
        ),
        "mem_obj_score_mean": float(
            np.mean([row["mem_obj_score"] for row in real_rows])
        ),
        "nomem_obj_score_mean": float(
            np.mean([row["nomem_obj_score"] for row in real_rows])
        ),
    }

    # Harness parity with the existing M0 baseline on overlapping rows.
    if M0_SCORES.exists():
        m0_rows = {}
        for line in M0_SCORES.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("mode") == "baseline":
                m0_rows[(row["pair_id"], row["caption_role"])] = row
        diffs = []
        matched = 0
        for (pair_id, role), m0_row in m0_rows.items():
            if role not in {"primary", "alternate"}:
                continue
            ours = rows_by_pair.get(pair_id, {}).get(role)
            if ours is None:
                continue
            matched += 1
            diffs.extend(
                [
                    abs(float(ours["p1_support_a"]) - float(m0_row["support_a"])),
                    abs(float(ours["p1_support_b"]) - float(m0_row["support_b"])),
                ]
            )
        report["harness_parity"] = {
            "m0_reference": str(M0_SCORES),
            "matched_rows": matched,
            "max_abs_support_diff": float(max(diffs)) if diffs else None,
            "parity_pass": bool(diffs and max(diffs) < 1e-4),
        }

    # Diagnostic verdict: compare best branch/dual variant with P1 reference.
    p1 = report["variants"]["p1_final_support"]["real"]
    candidates = {
        name: report["variants"][name]["real"]
        for name in (
            "memory_support",
            "no_memory_support",
            "dual_mean_support",
            "dual_min_support",
            "dual_max_support",
            "cme_weighted_support",
            "memory_binary_iou",
            "no_memory_binary_iou",
            "dual_binary_iou",
        )
    }
    best_name, best = max(
        candidates.items(),
        key=lambda item: (
            item[1]["auroc_target_vs_other"],
            item[1]["paired_both_correct"],
            item[1]["oriented_margin_mean"],
        ),
    )
    report["verdict"] = {
        "best_non_p1_variant": best_name,
        "best_non_p1_auroc": best["auroc_target_vs_other"],
        "p1_final_auroc": p1["auroc_target_vs_other"],
        "best_non_p1_paired_both": best["paired_both_correct"],
        "p1_final_paired_both": p1["paired_both_correct"],
        "best_non_p1_margin": best["oriented_margin_mean"],
        "p1_final_margin": p1["oriented_margin_mean"],
        "status": (
            "INTERNAL_DUAL_PATH_SIGNAL_EXISTS"
            if best["auroc_target_vs_other"]
            >= p1["auroc_target_vs_other"] - 1e-9
            and best["paired_both_correct"] > p1["paired_both_correct"]
            else "DUAL_PATH_NOT_BETTER_THAN_P1_REFERENCE"
        ),
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report["verdict"], indent=2), flush=True)


if __name__ == "__main__":
    main()
