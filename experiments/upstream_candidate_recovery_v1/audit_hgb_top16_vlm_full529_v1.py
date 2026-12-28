#!/usr/bin/env python3
"""Protocol-only audit of the full529 Top16 VLM tournament outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


CONTROLS = ("no_text", "real_text", "swapped_text")
LETTERS = "ABCDE"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shortlist-manifest", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.shortlist_manifest.read_text())
    clips = {
        int(clip["clip_index"]): clip
        for clip in manifest["clips"]
    }
    if len(clips) != 3278:
        raise RuntimeError("clip count != 3278")
    if int(manifest["candidate_records"]) != 52441:
        raise RuntimeError("candidate count != 52441")

    choice_files = sorted(
        args.run_dir.glob("choices_shard*.jsonl")
    )
    call_files = sorted(
        args.run_dir.glob("calls_shard*.jsonl")
    )
    if len(choice_files) != 3 or len(call_files) != 3:
        raise RuntimeError("expected exactly 3 shard outputs")
    choices = {}
    for path in choice_files:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (int(row["clip_index"]), str(row["control"]))
            if key in choices:
                raise RuntimeError(f"duplicate choice {key}")
            choices[key] = row
    expected_keys = {
        (clip_index, control)
        for clip_index in clips
        for control in CONTROLS
    }
    if set(choices) != expected_keys:
        raise RuntimeError(
            "choice coverage mismatch: "
            f"missing={len(expected_keys-set(choices))} "
            f"extra={len(set(choices)-expected_keys)}"
        )

    calls = {}
    for path in call_files:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (
                int(row["clip_index"]),
                str(row["control"]),
                str(row["stage"]),
            )
            if key in calls:
                raise RuntimeError(f"duplicate call {key}")
            calls[key] = row

    selected_kind_counts = {
        control: Counter() for control in CONTROLS
    }
    selected_candidate_counts = {
        control: Counter() for control in CONTROLS
    }
    group_order_consistency = 0
    group_order_checks = 0
    checked_final = 0
    for (clip_index, control), choice in choices.items():
        clip = clips[clip_index]
        selected_id = int(choice["selected_object_id"])
        if selected_id >= 0 and selected_id not in [
            int(value)
            for value in clip["candidate_object_ids"]
        ]:
            raise RuntimeError(
                f"selected candidate outside shortlist: "
                f"{clip_index}/{control}/{selected_id}"
            )
        selected_kind_counts[control][
            str(choice["selected_kind"])
        ] += 1
        if selected_id >= 0:
            selected_candidate_counts[control][selected_id] += 1
        if (
            control == "swapped_text"
            and not choice["swap_available"]
        ):
            if selected_id != -1:
                raise RuntimeError(
                    "swap-unavailable clip did not keep P1"
                )
            continue

        final_key = (clip_index, control, "final")
        if final_key not in calls:
            raise RuntimeError(f"missing final call {final_key}")
        final_call = calls[final_key]
        options = final_call["options"]
        if sum(
            item["kind"] == "p1_keep" for item in options
        ) != 1:
            raise RuntimeError(
                f"final must contain exactly one P1 option {final_key}"
            )
        probabilities = np.asarray(
            final_call["probabilities"], dtype=np.float64
        )
        if not (
            len(probabilities) == len(options)
            and np.isfinite(probabilities).all()
            and abs(probabilities.sum() - 1.0) < 1e-5
        ):
            raise RuntimeError(
                f"bad final probabilities {final_key}"
            )
        letter_index = LETTERS.index(
            str(final_call["selected_letter"])
        )
        if (
            int(final_call["selected"]["object_id"])
            != selected_id
        ):
            raise RuntimeError(
                f"choice/call selected mismatch {final_key}"
            )
        if (
            int(np.argmax(probabilities)) != letter_index
        ):
            raise RuntimeError(
                f"selected letter is not argmax {final_key}"
            )
        checked_final += 1

        for group_index, start in enumerate(range(0, 16, 4)):
            expected_group = [
                int(value)
                for value in clip["candidate_object_ids"][
                    start : start + 4
                ]
            ]
            if len(expected_group) <= 1:
                continue
            group_key = (
                clip_index,
                control,
                f"group_{group_index}",
            )
            if group_key not in calls:
                raise RuntimeError(
                    f"missing group call {group_key}"
                )
            group_call = calls[group_key]
            got_group = [
                int(item["object_id"])
                for item in group_call["options"]
            ]
            if sorted(got_group) != sorted(expected_group):
                raise RuntimeError(
                    f"group changed candidates {group_key}"
                )
            if control == "real_text":
                for other_control in ("no_text", "swapped_text"):
                    other_key = (
                        clip_index,
                        other_control,
                        f"group_{group_index}",
                    )
                    if other_key not in calls:
                        continue
                    other_group = [
                        int(item["object_id"])
                        for item in calls[other_key]["options"]
                    ]
                    group_order_checks += 1
                    group_order_consistency += int(
                        got_group == other_group
                    )

    expected_calls = 0
    for clip in clips.values():
        n_groups = len(
            [
                index
                for index in range(0, len(
                    clip["candidate_object_ids"]
                ), 4)
                if len(
                    clip["candidate_object_ids"][
                        index : index + 4
                    ]
                ) > 1
            ]
        )
        expected_calls += 2 * (n_groups + 1)
        if clip["swapped"].get("available", False):
            expected_calls += n_groups + 1
    if len(calls) != expected_calls:
        raise RuntimeError(
            f"call count {len(calls)} != expected {expected_calls}"
        )
    if group_order_checks == 0:
        raise RuntimeError("no group permutation checks")
    if group_order_consistency != group_order_checks:
        raise RuntimeError(
            "visual candidate order differs across controls"
        )

    artifacts = {}
    for path in (
        [args.shortlist_manifest]
        + choice_files
        + call_files
        + sorted(args.run_dir.glob("run_meta_shard*.json"))
        + sorted(args.run_dir.glob("run_report_shard*.json"))
    ):
        artifacts[str(path)] = sha256(path)
    report = {
        "pass": True,
        "clip_count": len(clips),
        "shortlist_records": int(
            manifest["candidate_records"]
        ),
        "choice_rows": len(choices),
        "call_rows": len(calls),
        "expected_call_rows": expected_calls,
        "final_calls_checked": checked_final,
        "group_order_checks": group_order_checks,
        "group_order_consistency": group_order_consistency,
        "selected_kind_counts": {
            control: dict(counts)
            for control, counts in selected_kind_counts.items()
        },
        "selected_candidate_distinct": {
            control: int(len(counts))
            for control, counts in selected_candidate_counts.items()
        },
        "artifact_sha256": artifacts,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
