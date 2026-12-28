#!/usr/bin/env python3
"""Evaluate the frozen dev32 proof-of-effect protocol from audit rows."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-4), 1.0 - 1e-4)
    return math.log(p / (1.0 - p))


def _utility(row: dict, branch: str) -> float:
    obj = row[f"{branch}_obj_score"]
    iou = row[f"{branch}_iou_pred"]
    if obj is None or iou is None:
        return float("-inf")
    return float(obj) + _logit(float(iou))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    expr_rows = {}
    for path in sorted(args.input_dir.glob("shard*_expressions.csv")):
        for row in csv.DictReader(path.open()):
            key = (row["video"], str(row["exp_id"]))
            expr_rows[key] = row
    frame_rows = []
    for path in sorted(args.input_dir.glob("shard*_perframe.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                frame_rows.append(json.loads(line))
    if len(expr_rows) != 32 or len(frame_rows) != 2239:
        raise RuntimeError(
            ("unexpected dev32 coverage", len(expr_rows), len(frame_rows))
        )

    by_expr = defaultdict(list)
    for row in frame_rows:
        by_expr[(row["video"], str(row["exp_id"]))].append(row)
    for rows in by_expr.values():
        rows.sort(key=lambda r: int(r["frame"]))

    native = {
        "J": float(np.mean([float(r["J_native"]) for r in expr_rows.values()])),
        "F": float(np.mean([float(r["F_native"]) for r in expr_rows.values()])),
        "JF": float(np.mean([float(r["JF_native"]) for r in expr_rows.values()])),
    }
    m_only = {
        "J": float(np.mean([float(r["J_m"]) for r in expr_rows.values()])),
        "F": float(np.mean([float(r["F_m"]) for r in expr_rows.values()])),
        "JF": float(np.mean([float(r["JF_m"]) for r in expr_rows.values()])),
    }
    l_only = {
        "J": float(np.mean([float(r["J_l"]) for r in expr_rows.values()])),
        "F": float(np.mean([float(r["F_l"]) for r in expr_rows.values()])),
        "JF": float(np.mean([float(r["JF_l"]) for r in expr_rows.values()])),
    }

    policy_expr = []
    policy_choices = {"M": 0, "L": 0}
    for key, rows in sorted(by_expr.items()):
        j_vals, f_vals, choose_l = [], [], []
        for row in rows:
            use_l = _utility(row, "l") > _utility(row, "m")
            policy_choices["L" if use_l else "M"] += 1
            choose_l.append(use_l)
            j_vals.append(
                float(row["l_J"] if use_l else row["m_J"])
            )
            f_vals.append(
                float(row["l_F"] if use_l else row["m_F"])
            )
        j = float(np.mean(j_vals))
        f = float(np.mean(f_vals))
        policy_expr.append(
            {
                "video": key[0],
                "exp_id": key[1],
                "n_frames": len(rows),
                "J_policy": j,
                "F_policy": f,
                "JF_policy": 0.5 * (j + f),
                "n_L_selected": int(sum(choose_l)),
                "native_JF": float(expr_rows[key]["JF_native"]),
                "delta_vs_native": 0.5 * (j + f)
                - float(expr_rows[key]["JF_native"]),
            }
        )
    policy = {
        "J": float(np.mean([r["J_policy"] for r in policy_expr])),
        "F": float(np.mean([r["F_policy"] for r in policy_expr])),
        "JF": float(np.mean([r["JF_policy"] for r in policy_expr])),
    }

    def mean_expr(field):
        return float(np.mean([float(r[field]) for r in expr_rows.values()]))

    deltas = np.asarray(
        [r["delta_vs_native"] for r in policy_expr], dtype=np.float64
    )
    rng = np.random.default_rng(20261229)
    boot = np.mean(
        rng.choice(deltas, size=(5000, len(deltas)), replace=True), axis=1
    )
    result = {
        "status": (
            "DEV32_ZERO_FIT_P1_POSITIVE"
            if policy["JF"] > native["JF"]
            else "DEV32_ZERO_FIT_P1_NOT_POSITIVE"
        ),
        "n_expressions": len(expr_rows),
        "n_frames": len(frame_rows),
        "n_videos": len({k[0] for k in expr_rows}),
        "native": native,
        "m_only": m_only,
        "l_only": l_only,
        "zero_fit_p1_utility": policy,
        "delta_vs_native": {
            "J": policy["J"] - native["J"],
            "F": policy["F"] - native["F"],
            "JF": policy["JF"] - native["JF"],
        },
        "policy_frame_choices": policy_choices,
        "policy_L_rate": policy_choices["L"] / len(frame_rows),
        "policy_expression_delta": {
            "wins": int((deltas > 1e-9).sum()),
            "losses": int((deltas < -1e-9).sum()),
            "ties": int((np.abs(deltas) <= 1e-9).sum()),
            "worst": float(deltas.min()),
            "best": float(deltas.max()),
            "bootstrap95_ci": [
                float(np.quantile(boot, 0.025)),
                float(np.quantile(boot, 0.975)),
            ],
        },
        "oracle_expression_jf": mean_expr("oracle_expression_jf"),
        "oracle_frame_jf": mean_expr("oracle_frame_jf"),
        "oracle_clip_jf": mean_expr("oracle_clip_jf"),
        "oracle_expression_gain": mean_expr("oracle_expression_jf")
        - native["JF"],
        "oracle_frame_gain": mean_expr("oracle_frame_jf") - native["JF"],
        "oracle_clip_gain": mean_expr("oracle_clip_jf") - native["JF"],
        "frame_coverage": {
            "m_correct_j05": sum(int(r["m_correct_j05"]) for r in expr_rows.values()),
            "l_correct_j05": sum(int(r["l_correct_j05"]) for r in expr_rows.values()),
            "both_correct_j05": sum(
                int(r["both_correct_j05"]) for r in expr_rows.values()
            ),
            "m_only_j05": sum(int(r["m_only_j05"]) for r in expr_rows.values()),
            "l_only_j05": sum(int(r["l_only_j05"]) for r in expr_rows.values()),
            "both_wrong_j05": sum(
                int(r["both_wrong_j05"]) for r in expr_rows.values()
            ),
            "gt_empty_fill_m": sum(
                int(r["gt_empty_fill_m"]) for r in expr_rows.values()
            ),
            "gt_empty_fill_l": sum(
                int(r["gt_empty_fill_l"]) for r in expr_rows.values()
            ),
            "gt_empty_fill_native": sum(
                int(r["gt_empty_fill_native"]) for r in expr_rows.values()
            ),
        },
    }
    (args.output_dir / "dev32_proof_report.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    with (args.output_dir / "dev32_policy_expressions.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(policy_expr[0].keys())
        )
        writer.writeheader()
        writer.writerows(policy_expr)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
