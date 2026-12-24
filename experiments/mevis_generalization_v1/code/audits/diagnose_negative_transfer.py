#!/usr/bin/env python3
"""Diagnose the frozen MeViS method's negative cross-dataset transfer.

This audit is read-only and uses only local result artifacts. It does not
attempt to recover paired baseline per-expression scores that were not saved.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path


SEED = 20261224
BOOTSTRAP_SAMPLES = 10000


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cross-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--workspace-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lo = int(math.floor(position))
    hi = int(math.ceil(position))
    if lo == hi:
        return ordered[lo]
    weight = position - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def clustered_bootstrap(
    rows: list[dict[str, str]],
) -> dict[str, float | int]:
    by_video: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_video[row["video"]].append(100.0 * float(row["JF"]))

    videos = sorted(by_video)
    expressions = [score for video in videos for score in by_video[video]]
    video_means = {
        video: statistics.fmean(by_video[video]) for video in videos
    }
    rng = random.Random(SEED)
    expression_macro_samples: list[float] = []
    video_macro_samples: list[float] = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sampled_videos = [
            videos[rng.randrange(len(videos))] for _ in videos
        ]
        sampled_values = [
            score
            for video in sampled_videos
            for score in by_video[video]
        ]
        sampled_video_means = [
            video_means[video] for video in sampled_videos
        ]
        expression_macro_samples.append(statistics.fmean(sampled_values))
        video_macro_samples.append(
            statistics.fmean(sampled_video_means)
        )

    expression_se = statistics.stdev(expression_macro_samples)
    video_se = statistics.stdev(video_macro_samples)
    return {
        "expressions": len(expressions),
        "videos": len(videos),
        "low_score_expressions_lt_20": sum(
            score < 20.0 for score in expressions
        ),
        "expression_mean": statistics.fmean(expressions),
        "expression_sd": statistics.stdev(expressions),
        "expression_cluster_se": expression_se,
        "expression_cluster_ci95": [
            percentile(expression_macro_samples, 0.025),
            percentile(expression_macro_samples, 0.975),
        ],
        "video_macro_mean": statistics.fmean(video_means.values()),
        "video_macro_sd": statistics.stdev(video_means.values()),
        "video_macro_cluster_se": video_se,
        "video_macro_cluster_ci95": [
            percentile(video_macro_samples, 0.025),
            percentile(video_macro_samples, 0.975),
        ],
    }


def paired_clustered_bootstrap(
    baseline_rows: list[dict[str, str]],
    final_rows: list[dict[str, str]],
) -> dict[str, float | int]:
    baseline = {
        (row["video"], row["exp_id"]): 100.0 * float(row["JF"])
        for row in baseline_rows
    }
    final = {
        (row["video"], row["exp_id"]): 100.0 * float(row["JF"])
        for row in final_rows
    }
    if set(baseline) != set(final):
        raise ValueError("YTVOS baseline/final expression keys differ")
    by_video: dict[str, list[float]] = defaultdict(list)
    for key in sorted(baseline):
        by_video[key[0]].append(final[key] - baseline[key])
    videos = sorted(by_video)
    values = [value for video in videos for value in by_video[video]]
    video_means = {
        video: statistics.fmean(by_video[video]) for video in videos
    }
    rng = random.Random(SEED)
    expression_samples: list[float] = []
    video_samples: list[float] = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sampled_videos = [
            videos[rng.randrange(len(videos))] for _ in videos
        ]
        expression_samples.append(
            statistics.fmean(
                value
                for video in sampled_videos
                for value in by_video[video]
            )
        )
        video_samples.append(
            statistics.fmean(
                video_means[video] for video in sampled_videos
            )
        )
    delta = statistics.fmean(values)
    se = statistics.stdev(expression_samples)
    return {
        "paired_expressions": len(values),
        "expressions_improved": sum(value > 0 for value in values),
        "expressions_regressed": sum(value < 0 for value in values),
        "expression_macro_delta": delta,
        "expression_cluster_se": se,
        "expression_cluster_ci95": [
            percentile(expression_samples, 0.025),
            percentile(expression_samples, 0.975),
        ],
        "delta_over_cluster_se": delta / se,
        "video_macro_delta": statistics.fmean(video_means.values()),
        "video_macro_cluster_se": statistics.stdev(video_samples),
        "video_macro_cluster_ci95": [
            percentile(video_samples, 0.025),
            percentile(video_samples, 0.975),
        ],
    }


def parse_davis_annotators(
    baseline_report: Path, final_log: Path
) -> list[dict[str, float | int | str]]:
    baseline_text = baseline_report.read_text(encoding="utf-8")
    final_text = final_log.read_text(encoding="utf-8")
    baseline = {
        int(index): (float(j), float(f_))
        for index, j, f_ in re.findall(
            r"^\|\s*anno_(\d)\s*\|\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*\|",
            baseline_text,
            flags=re.MULTILINE,
        )
    }
    final = {
        int(index): (float(j), float(f_))
        for index, j, f_ in re.findall(
            r"anno_(\d):\s*J=([0-9.]+)\s+F=([0-9.]+)",
            final_text,
        )
    }
    if sorted(baseline) != [0, 1, 2, 3] or sorted(final) != [0, 1, 2, 3]:
        raise ValueError(
            ("could not parse four DAVIS annotators", baseline, final)
        )
    output = []
    for index in range(4):
        base_j, base_f = baseline[index]
        final_j, final_f = final[index]
        output.append(
            {
                "annotator_group": index,
                "baseline_j": base_j,
                "baseline_f": base_f,
                "final_j": final_j,
                "final_f": final_f,
                "delta_j": final_j - base_j,
                "delta_f": final_f - base_f,
                "delta_jf": (
                    (final_j + final_f) - (base_j + base_f)
                )
                / 2.0,
            }
        )
    return output


def rate(count: int, total: int) -> float:
    return 100.0 * float(count) / float(total)


def main() -> None:
    args = parse_args()
    cross_root = args.cross_root.resolve()
    workspace = args.workspace_root.resolve()
    summary = read_csv(cross_root / "results/summary.csv")

    mevis_actions = json.loads(
        (
            workspace
            / "paper_release/p1_p2_zero_empty_v1_2026-12-23/"
            "manuscript/icme2027_submission/experiments/results/"
            "p2_action_ablation_v1.json"
        ).read_text(encoding="utf-8")
    )
    mevis_rescue = json.loads(
        (
            workspace
            / "p3_zero_empty_rescue_v1/valid793_frozen_result.json"
        ).read_text(encoding="utf-8")
    )
    mevis_frames = int(mevis_rescue["frames"])
    mevis_a = int(mevis_actions["action_a"]["frames"])
    mevis_b = int(mevis_actions["action_b"]["frames"])
    mevis_changed = int(mevis_rescue["changed_frames"])
    mevis_eligible = int(mevis_rescue["empty_frames_examined"])
    mevis_p2_delta = float(
        mevis_actions["action_a_plus_b"]["expression_macro_delta"]
    )
    mevis_rescue_delta = float(mevis_rescue["delta_jf"])

    dataset_rows: list[dict[str, object]] = []
    for row in summary:
        frames = int(row["p2_A"]) + int(row["p2_B"])
        # p2_A + p2_B omits the inactive frames, so recover total frames from
        # dataset-specific export summaries below.
        dataset_key = "davis" if "DAVIS" in row["dataset"] else "ytvos"
        export = json.loads(
            (
                cross_root / "results" / dataset_key / "export_summary.json"
            ).read_text(encoding="utf-8")
        )
        frames = int(export["expression_frames"])
        p2_a = int(row["p2_A"])
        p2_b = int(row["p2_B"])
        p2_total = int(row["p2_total"])
        rescue_eligible = int(row["rescue_eligible"])
        rescue_changed = int(row["rescue_frames"])
        p2_rate = rate(p2_total, frames)
        mevis_p2_rate = rate(mevis_a + mevis_b, mevis_frames)
        rescue_rate = rate(rescue_changed, frames)
        mevis_rescue_rate = rate(mevis_changed, mevis_frames)
        dataset_rows.append(
            {
                "dataset": row["dataset"],
                "frames": frames,
                "delta_j": float(row["dJ"]),
                "delta_f": float(row["dF"]),
                "delta_jf": float(row["dJF"]),
                "p2": {
                    "a": p2_a,
                    "b": p2_b,
                    "total": p2_total,
                    "rate_percent": p2_rate,
                    "rate_ratio_vs_mevis": p2_rate / mevis_p2_rate,
                    "same_density_gain_projection": (
                        mevis_p2_delta * p2_rate / mevis_p2_rate
                    ),
                },
                "rescue": {
                    "eligible": rescue_eligible,
                    "changed": rescue_changed,
                    "eligible_rate_percent": rate(
                        rescue_eligible, frames
                    ),
                    "changed_rate_percent": rescue_rate,
                    "changed_rate_ratio_vs_mevis": (
                        rescue_rate / mevis_rescue_rate
                    ),
                    "same_density_gain_projection": (
                        mevis_rescue_delta
                        * rescue_rate
                        / mevis_rescue_rate
                    ),
                },
            }
        )

    ytvos_rows = read_csv(
        cross_root / "results/ytvos/ytvos_per_expression.csv"
    )
    ytvos_baseline_rows = read_csv(
        cross_root
        / "results/ytvos/ytvos_baseline_per_expression.csv"
    )
    ytvos_bootstrap = clustered_bootstrap(ytvos_rows)
    ytvos_paired = paired_clustered_bootstrap(
        ytvos_baseline_rows, ytvos_rows
    )
    ytvos_delta = next(
        float(row["delta_jf"])
        for row in dataset_rows
        if str(row["dataset"]).startswith("Ref-YouTube")
    )
    ytvos_bootstrap["delta_over_cluster_se"] = (
        abs(ytvos_delta) / float(ytvos_bootstrap["expression_cluster_se"])
    )

    davis_annotators = parse_davis_annotators(
        workspace
        / "SAMWISE实验数据与结论/02_复现报告/"
        "复现报告-官方口径-2026-11-26.md",
        cross_root / "results/davis/davis_official_eval.log",
    )

    audit = {
        "scope": (
            "Local read-only diagnosis of frozen MeViS P1+P2+"
            "Zero-Empty-Rescue transfer to Ref-DAVIS17 and Ref-YTVOS"
        ),
        "no_retraining": True,
        "no_threshold_search": True,
        "mevis_reference": {
            "frames": mevis_frames,
            "p2_a": mevis_a,
            "p2_b": mevis_b,
            "p2_total": mevis_a + mevis_b,
            "p2_rate_percent": rate(
                mevis_a + mevis_b, mevis_frames
            ),
            "p2_delta_jf": mevis_p2_delta,
            "rescue_eligible": mevis_eligible,
            "rescue_changed": mevis_changed,
            "rescue_changed_rate_percent": rate(
                mevis_changed, mevis_frames
            ),
            "rescue_delta_jf": mevis_rescue_delta,
        },
        "cross_dataset": dataset_rows,
        "davis_annotator_groups": davis_annotators,
        "davis_annotator_summary": {
            "groups_improved": sum(
                float(row["delta_jf"]) > 0 for row in davis_annotators
            ),
            "groups_regressed": sum(
                float(row["delta_jf"]) < 0 for row in davis_annotators
            ),
            "best_group_delta_jf": max(
                float(row["delta_jf"]) for row in davis_annotators
            ),
            "worst_group_delta_jf": min(
                float(row["delta_jf"]) for row in davis_annotators
            ),
        },
        "ytvos_current_score_uncertainty": ytvos_bootstrap,
        "ytvos_paired_delta": ytvos_paired,
        "limitations": [
            (
                "YTVOS has paired per-expression baseline scores; Ref-DAVIS17 "
                "does not, so its uncertainty cannot be paired at expression "
                "level from the local evidence bundle."
            ),
            (
                "Same-density gain projections transfer MeViS average gain "
                "per changed frame; they are scale diagnostics, not causal "
                "counterfactual estimates."
            ),
            (
                "The historical native base and the new adapter are not "
                "linked by a saved zero-action rollback control."
            ),
        ],
    }

    output = args.out or (
        cross_root / "results/negative_transfer_diagnosis.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
