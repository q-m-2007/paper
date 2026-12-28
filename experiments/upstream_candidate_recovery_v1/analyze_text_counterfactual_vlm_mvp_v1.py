#!/usr/bin/env python3
"""Analyze the offline Qwen3-VL text-counterfactual diagnostic."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def bootstrap_ci(
    values: np.ndarray,
    seed: int = 2026,
    draws: int = 5000,
) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    sampled = values[
        rng.integers(0, len(values), size=(draws, len(values)))
    ].mean(axis=1)
    return [
        float(np.quantile(sampled, 0.025)),
        float(np.quantile(sampled, 0.975)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.pair_manifest.read_text())
    pairs = {
        row["pair_id"]: row for row in manifest["pairs"]
    }
    rows = [
        json.loads(line)
        for line in (args.score_dir / "scores.jsonl")
        .read_text()
        .splitlines()
        if line.strip()
    ]
    lookup = {
        (
            row["pair_id"],
            row["scope"],
            row["control"],
            bool(row["role_swap"]),
        ): row
        for row in rows
    }

    report = {
        "protocol": {
            "offline_diagnostic_only": True,
            "not_for_online": True,
            "pairs": len(pairs),
            "controls": [
                "no_text",
                "correct_text",
                "swapped_text",
            ],
            "scopes": ["clip4", "fullvideo4"],
        },
        "scopes": {},
    }
    for scope in ("clip4", "fullvideo4"):
        scope_report = {}
        pair_values = defaultdict(list)
        by_fold = defaultdict(list)
        query_scores = []
        query_labels = []
        for pair_id, pair in pairs.items():
            no_text = lookup.get(
                (pair_id, scope, "no_text", False)
            )
            correct = lookup.get(
                (pair_id, scope, "correct_text", False)
            )
            swapped = lookup.get(
                (pair_id, scope, "swapped_text", False)
            )
            if not (no_text and correct and swapped):
                continue
            correct_ok = float(
                correct["forced_choice"] == "A"
            )
            swapped_ok = float(
                swapped["forced_choice"] == "B"
            )
            pair_values["correct_acc"].append(correct_ok)
            pair_values["swapped_acc"].append(swapped_ok)
            pair_values["both_correct"].append(
                float(correct_ok and swapped_ok)
            )
            pair_values["p_a_shift"].append(
                float(
                    correct["prob_a"] - swapped["prob_a"]
                )
            )
            pair_values["no_text_p_a_minus_half"].append(
                float(no_text["prob_a"] - 0.5)
            )
            pair_values["correct_refusal"].append(
                float(correct["three_choice"] == "C")
            )
            pair_values["swapped_refusal"].append(
                float(swapped["three_choice"] == "C")
            )
            by_fold[int(pair["fold"])].append(
                (correct_ok, swapped_ok)
            )
            query_scores.append(
                float(correct["ab_margin"])
            )
            query_labels.append(1)
            query_scores.append(
                float(swapped["ab_margin"])
            )
            query_labels.append(0)
        values = {
            key: np.asarray(items, dtype=np.float64)
            for key, items in pair_values.items()
        }
        if len(query_scores):
            identity_auroc = float(
                roc_auc_score(query_labels, query_scores)
            )
        else:
            identity_auroc = 0.0
        scope_report = {
            "n_pairs": int(len(values["correct_acc"])),
            "correct_forced_A_acc": float(
                values["correct_acc"].mean()
            ),
            "swapped_forced_B_acc": float(
                values["swapped_acc"].mean()
            ),
            "paired_both_correct": float(
                values["both_correct"].mean()
            ),
            "identity_auroc_200_queries": identity_auroc,
            "p_A_shift_correct_minus_swap": float(
                values["p_a_shift"].mean()
            ),
            "p_A_shift_ci95": bootstrap_ci(
                values["p_a_shift"], seed=2026
            ),
            "no_text_p_A_minus_half": float(
                values["no_text_p_a_minus_half"].mean()
            ),
            "correct_refusal_C": float(
                values["correct_refusal"].mean()
            ),
            "swapped_refusal_C": float(
                values["swapped_refusal"].mean()
            ),
            "by_fold": {
                str(fold): {
                    "pairs": len(items),
                    "correct_A": float(
                        np.mean([x[0] for x in items])
                    ),
                    "swapped_B": float(
                        np.mean([x[1] for x in items])
                    ),
                }
                for fold, items in sorted(by_fold.items())
            },
        }
        control_counts = {}
        for control in (
            "no_text",
            "correct_text",
            "swapped_text",
        ):
            control_rows = [
                row
                for row in rows
                if row["scope"] == scope
                and row["control"] == control
                and not row["role_swap"]
            ]
            control_counts[control] = {
                "forced": dict(
                    Counter(
                        row["forced_choice"]
                        for row in control_rows
                    )
                ),
                "three_way": dict(
                    Counter(
                        row["three_choice"]
                        for row in control_rows
                    )
                ),
                "mean_prob_a": float(
                    np.mean(
                        [row["prob_a"] for row in control_rows]
                    )
                )
                if control_rows
                else 0.0,
                "mean_prob_c": float(
                    np.mean(
                        [row["prob_c"] for row in control_rows]
                    )
                )
                if control_rows
                else 0.0,
            }
        scope_report["control_counts"] = control_counts

        role_consistency = []
        for pair_id in pairs:
            for control in (
                "no_text",
                "correct_text",
                "swapped_text",
            ):
                original = lookup.get(
                    (pair_id, scope, control, False)
                )
                swapped_roles = lookup.get(
                    (pair_id, scope, control, True)
                )
                if original and swapped_roles:
                    role_consistency.append(
                        float(
                            original["forced_choice"]
                            == swapped_roles["forced_choice"]
                        )
                    )
        scope_report["role_swap_consistency"] = (
            float(np.mean(role_consistency))
            if role_consistency
            else None
        )
        scope_report["role_swap_checks"] = len(role_consistency)

        cb_correct = []
        cb_swapped = []
        cb_shift = []
        cb_no_text_margin = []
        cb_sensitivity = []
        cb_by_fold = defaultdict(list)
        for pair_id in pairs:
            correct_o = lookup.get(
                (pair_id, scope, "correct_text", False)
            )
            correct_r = lookup.get(
                (pair_id, scope, "correct_text", True)
            )
            swapped_o = lookup.get(
                (pair_id, scope, "swapped_text", False)
            )
            swapped_r = lookup.get(
                (pair_id, scope, "swapped_text", True)
            )
            if not (
                correct_o
                and correct_r
                and swapped_o
                and swapped_r
            ):
                continue
            correct_margin = 0.5 * (
                correct_o["ab_margin"] + correct_r["ab_margin"]
            )
            swapped_margin = 0.5 * (
                swapped_o["ab_margin"] + swapped_r["ab_margin"]
            )
            cb_correct.append(float(correct_margin > 0))
            cb_swapped.append(float(swapped_margin < 0))
            cb_shift.append(
                float(correct_margin - swapped_margin)
            )
            cb_sensitivity.append(
                float(correct_margin > swapped_margin)
            )
            no_o = lookup.get(
                (pair_id, scope, "no_text", False)
            )
            no_r = lookup.get(
                (pair_id, scope, "no_text", True)
            )
            if no_o and no_r:
                cb_no_text_margin.append(
                    0.5
                    * (
                        float(no_o["ab_margin"])
                        + float(no_r["ab_margin"])
                    )
                )
            cb_by_fold[int(pairs[pair_id]["fold"])].append(
                (
                    float(correct_margin > 0),
                    float(swapped_margin < 0),
                )
            )
        if cb_shift:
            scope_report["counterbalanced_all_pairs"] = {
                "n_pairs": len(cb_shift),
                "correct_A_acc": float(np.mean(cb_correct)),
                "correct_A_acc_ci95": bootstrap_ci(
                    np.asarray(cb_correct), seed=2026
                ),
                "swapped_B_acc": float(np.mean(cb_swapped)),
                "swapped_B_acc_ci95": bootstrap_ci(
                    np.asarray(cb_swapped), seed=2027
                ),
                "paired_both_correct": float(
                    np.mean(
                        np.asarray(cb_correct)
                        * np.asarray(cb_swapped)
                    )
                ),
                "margin_shift_correct_minus_swap": float(
                    np.mean(cb_shift)
                ),
                "margin_shift_ci95": bootstrap_ci(
                    np.asarray(cb_shift), seed=2026
                ),
                "text_order_sensitivity_rate": float(
                    np.mean(cb_sensitivity)
                ),
                "no_text_counterbalanced_margin": (
                    float(np.mean(cb_no_text_margin))
                    if cb_no_text_margin
                    else 0.0
                ),
                "by_fold": {
                    str(fold): {
                        "pairs": len(items),
                        "correct_A": float(
                            np.mean([item[0] for item in items])
                        ),
                        "swapped_B": float(
                            np.mean([item[1] for item in items])
                        ),
                    }
                    for fold, items in sorted(cb_by_fold.items())
                },
            }
        report["scopes"][scope] = scope_report

    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
