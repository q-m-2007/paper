#!/usr/bin/env python3
"""Find representative candidate-selection failures from frozen Top16 logs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


CONTROLS = ("no_text", "real_text", "swapped_text")


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shortlist-manifest", type=Path, required=True)
    parser.add_argument("--shortlist-rows", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.shortlist_manifest.read_text())
    clips = {
        int(clip["clip_index"]): clip
        for clip in manifest["clips"]
    }
    rows = load_jsonl(args.shortlist_rows)
    gain_lookup = {}
    row_lookup = {}
    for row in rows:
        key = (
            int(row["task"]),
            int(row["online_clip"]),
            int(row["object_id"]),
        )
        gain_lookup[key] = float(row["target_total_gain"])
        row_lookup[key] = row
    choices = {}
    calls = {}
    for path in sorted(args.run_dir.glob("choices_shard*.jsonl")):
        for row in load_jsonl(path):
            choices[
                (int(row["clip_index"]), str(row["control"]))
            ] = row
    for path in sorted(args.run_dir.glob("calls_shard*.jsonl")):
        for row in load_jsonl(path):
            calls[
                (
                    int(row["clip_index"]),
                    str(row["control"]),
                    str(row["stage"]),
                )
            ] = row

    categories = Counter()
    stage_outcomes = Counter()
    loss_sum = defaultdict(float)
    cases = []
    for clip_index, clip in clips.items():
        task = int(clip["task"])
        online_clip = int(clip["online_clip"])
        candidate_ids = [
            int(value)
            for value in clip["candidate_object_ids"]
        ]
        candidate_gains = [
            gain_lookup.get((task, online_clip, oid), 0.0)
            for oid in candidate_ids
        ]
        best_local = int(np.argmax(candidate_gains))
        best_oid = candidate_ids[best_local]
        best_rank = best_local + 1
        best_gain = max(float(candidate_gains[best_local]), 0.0)
        if best_gain <= 0.0:
            categories["no_positive_candidate"] += 1
            continue
        choice = choices[(clip_index, "real_text")]
        selected_oid = int(choice["selected_object_id"])
        selected_gain = (
            gain_lookup.get(
                (task, online_clip, selected_oid), 0.0
            )
            if selected_oid >= 0
            else 0.0
        )
        if selected_oid == best_oid:
            category = "selected_oracle_best"
            stage = "success"
        elif selected_oid < 0:
            category = "kept_p1_with_positive"
            stage = "unclassified"
        elif selected_gain <= 0.0:
            category = "selected_negative_candidate"
            stage = "unclassified"
        else:
            category = "selected_positive_suboptimal"
            stage = "unclassified"
        categories[category] += 1

        group_index = (best_rank - 1) // 4
        group_key = (
            clip_index,
            "real_text",
            f"group_{group_index}",
        )
        final_key = (clip_index, "real_text", "final")
        group_call = calls.get(group_key)
        final_call = calls.get(final_key)
        group_winner = (
            int(group_call["selected"]["object_id"])
            if group_call is not None
            else None
        )
        if stage != "success":
            if group_winner is not None and group_winner != best_oid:
                stage = "group_eliminated_best"
            elif final_call is not None:
                stage = "final_misselected_best"
            else:
                stage = "other_stage"
        stage_outcomes[stage] += 1
        lost = max(best_gain - max(selected_gain, 0.0), 0.0)
        loss_sum[stage] += lost
        if stage == "success":
            continue

        def describe_call(call: dict | None) -> dict | None:
            if call is None:
                return None
            probs = call.get("probabilities", [])
            return {
                "stage": call["stage"],
                "options": [
                    {
                        "rank": int(item.get("rank", 0)),
                        "object_id": int(item["object_id"]),
                        "kind": str(item["kind"]),
                        "target_gain": (
                            float(
                                gain_lookup.get(
                                    (
                                        task,
                                        online_clip,
                                        int(item["object_id"]),
                                    ),
                                    0.0,
                                )
                            )
                            if int(item["object_id"]) >= 0
                            else 0.0
                        ),
                        "prob": (
                            float(probs[index])
                            if index < len(probs)
                            else None
                        ),
                    }
                    for index, item in enumerate(call["options"])
                ],
                "selected_object_id": int(
                    call["selected"]["object_id"]
                ),
            }

        cases.append(
            {
                "clip_index": clip_index,
                "task": task,
                "fold": int(clip["fold"]),
                "video": str(clip["video"]),
                "online_clip": online_clip,
                "expression": str(
                    clip["primary"]["expression"]
                ),
                "best_object_id": best_oid,
                "best_rank": best_rank,
                "best_gain": best_gain,
                "selected_object_id": selected_oid,
                "selected_kind": str(choice["selected_kind"]),
                "selected_gain": float(selected_gain),
                "lost_gain": float(lost),
                "category": category,
                "stage": stage,
                "group_call": describe_call(group_call),
                "final_call": describe_call(final_call),
                "no_text_choice": {
                    "selected_object_id": int(
                        choices[
                            (clip_index, "no_text")
                        ]["selected_object_id"]
                    ),
                    "selected_kind": str(
                        choices[
                            (clip_index, "no_text")
                        ]["selected_kind"]
                    ),
                },
            }
        )

    summary = {
        "clips": len(clips),
        "categories": dict(categories),
        "stages": dict(stage_outcomes),
        "lost_gain_by_stage": {
            key: float(value)
            for key, value in sorted(loss_sum.items())
        },
    }
    selected_examples = {}
    for stage in (
        "group_eliminated_best",
        "final_misselected_best",
        "other_stage",
    ):
        pool = [
            row for row in cases if row["stage"] == stage
        ]
        pool.sort(key=lambda row: row["lost_gain"])
        if not pool:
            continue
        indices = sorted(
            {
                0,
                len(pool) // 2,
                max(len(pool) - 1, 0),
            }
        )
        selected_examples[stage] = [
            pool[index] for index in indices
        ]
    output = {
        "summary": summary,
        "representative_cases": selected_examples,
    }
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
