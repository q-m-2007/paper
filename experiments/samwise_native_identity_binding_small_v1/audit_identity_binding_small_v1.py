#!/usr/bin/env python3
"""Independent deterministic audit for the identity-binding MVP."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path("/mnt/data0/qiaomai/Documents")
UP = ROOT / "reports/upstream_candidate_recovery_v1"
EXP_DIR = UP / "samwise_native_identity_binding_small_v1"
MANIFEST = EXP_DIR / "identity_binding_small20_manifest.json"
MANIFEST_SHA = "d0f10a14907dcf5ef23d135e1998a4dcd73488879744620cf04bed1463c6cd60"
FIXED100 = UP / "text_counterfactual_pair_mvp_v1/pair_manifest.json"
NATURAL32 = UP / "DOT_NATIVE_P1_NATURAL32_MANIFEST_2026-12-28.json"
CONFLICT17 = UP / "DOT_NATIVE_P1_CONFLICT17_MANIFEST_2026-12-28.json"


def auroc(pos, neg):
    pos = list(pos)
    neg = list(neg)
    if not pos or not neg:
        return float("nan")
    win = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                win += 1.0
            elif p == n:
                win += 0.5
    return win / (len(pos) * len(neg))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    input_dir = args.input_dir
    output_dir = args.output_dir or input_dir
    manifest = json.loads(MANIFEST.read_text())
    pairs = manifest["pairs"]
    pair_map = {p["pair_id"]: p for p in pairs}
    report = json.loads((output_dir / "report.json").read_text())
    parity = json.loads((output_dir / "parity.json").read_text())
    rows = [
        json.loads(line)
        for line in (output_dir / "perframe.jsonl").read_text().splitlines()
        if line.strip()
    ]

    fixed = json.loads(FIXED100.read_text())
    natural = json.loads(NATURAL32.read_text())
    conflict = json.loads(CONFLICT17.read_text())
    prohibited_videos = set()
    for source in (fixed["pairs"], natural["tasks"], conflict["queries"]):
        prohibited_videos |= {str(x["video"]) for x in source}
    tasks = json.loads(
        (
            ROOT
            / "reports/p2_identity_metric_v1/k8_always_train529_v1"
            / "tasks/cache249_plus_extra200_plus_v3/tasks.json"
        ).read_text()
    )
    prohibited_videos |= {
        str(tasks[int(i)]["video"]) for i in natural["excluded_tasks"]
    }
    selected_videos = {str(p["video"]) for p in pairs}
    overlap = sorted(selected_videos & prohibited_videos)
    fold_counts = {
        str(f): sum(int(p["fold"]) == f for p in pairs) for f in range(5)
    }

    parity_ok = (
        len(parity) == 80
        and all(bool(v["pass"]) for v in parity.values())
        and max(
            float(v["raw_max_abs_diff_all_frames"])
            for v in parity.values()
        )
        <= 1e-5
    )
    real_internal = [
        r
        for r in rows
        if r["mode"] == "real" and r["method"] == "internal"
    ]
    by_query = defaultdict(list)
    for row in real_internal:
        by_query[(row["pair_id"], row["query_role"])].append(row)
    pos, neg = [], []
    correct = {}
    for key, qrows in by_query.items():
        qrows = sorted(qrows, key=lambda r: r["candidate_id"])
        pos.extend(
            r["score"] for r in qrows if r["is_positive"]
        )
        neg.extend(
            r["score"] for r in qrows if r["is_hard_negative"]
        )
        best = max(qrows, key=lambda r: (r["score"], -r["candidate_id"]))
        correct[key] = bool(best["target_iou"] >= 0.5)
    recomputed_auroc = auroc(pos, neg)
    paired_count = 0
    swap_count = 0
    for pair_id, pair in pair_map.items():
        paired_count += int(
            correct[(pair_id, "primary")]
            and correct[(pair_id, "alternate")]
        )
        a_id = int(pair["clip"]["candidate_a_object_id"])
        b_id = int(pair["clip"]["candidate_b_object_id"])
        s_prim = {
            r["candidate_id"]: r["score"]
            for r in by_query[(pair_id, "primary")]
        }
        s_alt = {
            r["candidate_id"]: r["score"]
            for r in by_query[(pair_id, "alternate")]
        }
        swap_count += int(
            s_prim[a_id] > s_prim[b_id]
            and s_alt[b_id] > s_alt[a_id]
        )
    reported = report["evaluations"]["real"]["internal"]
    numeric_ok = (
        abs(recomputed_auroc - reported["hard_negative_auroc"]) < 1e-12
        and paired_count == reported["bidirectional_top1_count"]
        and swap_count == reported["swap_reversal_count"]
        and len(by_query) == 40
    )
    no_bad_numbers = all(
        math.isfinite(float(r["score"])) for r in real_internal
    )
    actual_manifest_sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    manifest_hash_match = (
        actual_manifest_sha == MANIFEST_SHA
        and report["manifest_sha256"] == actual_manifest_sha
    )
    audit = {
        "status": "PASS" if (
            not overlap
            and len(pairs) == 20
            and all(v == 4 for v in fold_counts.values())
            and parity_ok
            and numeric_ok
            and no_bad_numbers
            and manifest_hash_match
        ) else "FAIL",
        "manifest_sha256": report["manifest_sha256"],
        "expected_manifest_sha256": MANIFEST_SHA,
        "actual_manifest_file_sha256": actual_manifest_sha,
        "manifest_hash_match": manifest_hash_match,
        "pair_count": len(pairs),
        "unique_videos": len(selected_videos),
        "fold_counts": fold_counts,
        "prohibited_video_overlap": overlap,
        "parity_role_runs": len(parity),
        "parity_all_pass": parity_ok,
        "real_query_count": len(by_query),
        "real_positive_scores": len(pos),
        "real_hard_negative_scores": len(neg),
        "recomputed_hard_negative_auroc": recomputed_auroc,
        "reported_hard_negative_auroc": reported[
            "hard_negative_auroc"
        ],
        "recomputed_bidirectional_top1_count": paired_count,
        "reported_bidirectional_top1_count": reported[
            "bidirectional_top1_count"
        ],
        "recomputed_swap_reversal_count": swap_count,
        "reported_swap_reversal_count": reported[
            "swap_reversal_count"
        ],
        "numeric_consistency": bool(numeric_ok),
        "all_scores_finite": bool(no_bad_numbers),
        "gate_pass_reported": bool(report["gate"]["pass"]),
        "scope": (
            "Deterministic self-audit, not an independent agent review. "
            "Checks split exclusions, parity, finite values, and recomputes "
            "the primary small-sample metrics from perframe.jsonl."
        ),
    }
    (output_dir / "audit.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    (output_dir / "audit.md").write_text(
        "# Audit\n\n"
        f"- Status: **{audit['status']}**\n"
        f"- Manifest/video exclusions: {audit['prohibited_video_overlap'] or 'none'}\n"
        f"- Folds: `{fold_counts}`; unique videos: {len(selected_videos)}\n"
        f"- Parity: {len(parity)}/80 role-runs pass = {parity_ok}\n"
        f"- Recomputed hard-negative AUROC: "
        f"{recomputed_auroc:.6f} vs reported "
        f"{reported['hard_negative_auroc']:.6f}\n"
        f"- Recomputed bidirectional top-1: {paired_count}/20 vs "
        f"{reported['bidirectional_top1_count']}/20\n"
        f"- Recomputed swap reversal: {swap_count}/20 vs "
        f"{reported['swap_reversal_count']}/20\n"
        f"- Numeric consistency: {numeric_ok}; finite: {no_bad_numbers}\n"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
