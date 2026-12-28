#!/usr/bin/env python3
"""Compute Oracle-gated exact96 J&F diagnostic for the text pair MVP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import audit_causal_clip_set_oracle_v1 as oracle


def load_track_sequences(
    track_dir: Path,
    task_index: int,
    n_frames: int,
) -> dict[int, np.ndarray]:
    path = track_dir / f"task_{task_index:04d}_sam3_points.npz"
    with np.load(path, allow_pickle=False) as archive:
        positions = archive["frame_pos"].astype(np.int64)
        object_ids = archive["obj_id"].astype(np.int64)
        packed = archive["packed_masks"]
    masks = oracle.unpack96(packed)
    result = {}
    for object_id in np.unique(object_ids).tolist():
        sequence = np.zeros(
            (n_frames, masks.shape[1], masks.shape[2]),
            dtype=bool,
        )
        for record_index in np.flatnonzero(
            object_ids == int(object_id)
        ).tolist():
            sequence[int(positions[record_index])] |= masks[
                record_index
            ]
        result[int(object_id)] = sequence
    return result


def clip_jf(
    gt: np.ndarray,
    present: np.ndarray,
    masks: np.ndarray,
    start: int,
    end: int,
) -> float:
    values = [
        oracle.frame_jf(
            bool(present[pos]),
            gt[pos],
            masks[pos],
        )
        for pos in range(start, end)
    ]
    return float(np.mean(values))


def counterbalanced_margin(
    lookup: dict,
    pair_id: str,
    scope: str,
    control: str,
) -> float | None:
    original = lookup.get(
        (pair_id, scope, control, False)
    )
    if original is None:
        return None
    margins = [float(original["ab_margin"])]
    role = lookup.get((pair_id, scope, control, True))
    if role is not None:
        margins.append(float(role["ab_margin"]))
    return float(np.mean(margins))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-manifest", type=Path, required=True)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.pair_manifest.read_text())
    pairs = manifest["pairs"]
    scores = [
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
        for row in scores
    }
    tasks = json.loads(oracle.TASKS.read_text())
    meta = json.loads(oracle.META.read_text())["videos"]
    mask_dict = json.loads(oracle.MASK_DICT.read_text())
    frozen_tasks = json.loads(
        (oracle.FROZEN / "tasks.json").read_text()
    )
    frozen_lookup = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(frozen_tasks)
    }

    report = {
        "protocol": {
            "diagnostic_only": True,
            "oracle_gate": (
                "candidate is applied only when its exact96 clip J&F "
                "is greater than P1 on that clip"
            ),
            "pairs": len(pairs),
            "note": (
                "The 100 clips already isolate successful fixed "
                "candidates; gain is not a deployable full529 estimate."
            ),
        },
        "scopes": {},
    }
    rows_out = []
    for scope in ("clip4", "fullvideo4"):
        gains_correct = []
        gains_swapped = []
        primary_perfect_gains = []
        alternate_perfect_gains = []
        correct_selected = []
        swapped_selected = []
        for pair in pairs:
            pair_id = pair["pair_id"]
            task_index = int(pair["task"])
            video = str(pair["video"])
            n_frames = int(tasks[task_index]["frames"])
            clip = pair["clip"]
            start, end = int(clip["start"]), int(clip["end"])
            _, _, gt_primary, present_primary = (
                oracle.audit.decode_gt(
                    mask_dict,
                    [str(pair["primary"]["anno_id"])],
                    n_frames,
                )
            )
            _, _, gt_alt, present_alt = oracle.audit.decode_gt(
                mask_dict,
                [str(pair["alternate"]["anno_id"])],
                n_frames,
            )
            frozen_index = frozen_lookup[
                (video, str(pair["primary"]["exp_id"]))
            ]
            with np.load(
                oracle.FROZEN
                / "task_masks"
                / f"{frozen_index:04d}.npz",
                allow_pickle=False,
            ) as frozen:
                p1_masks = oracle.unpack96(
                    frozen["p1_masks"]
                )[:n_frames]
            track_masks = load_track_sequences(
                args.track_dir, task_index, n_frames
            )
            a_masks = track_masks[
                int(clip["candidate_a_object_id"])
            ]
            b_masks = track_masks[
                int(clip["candidate_b_object_id"])
            ]
            p1_primary = clip_jf(
                gt_primary,
                present_primary,
                p1_masks,
                start,
                end,
            )
            p1_alt = clip_jf(
                gt_alt,
                present_alt,
                p1_masks,
                start,
                end,
            )
            a_primary = clip_jf(
                gt_primary,
                present_primary,
                a_masks,
                start,
                end,
            )
            b_primary = clip_jf(
                gt_primary,
                present_primary,
                b_masks,
                start,
                end,
            )
            a_alt = clip_jf(
                gt_alt,
                present_alt,
                a_masks,
                start,
                end,
            )
            b_alt = clip_jf(
                gt_alt,
                present_alt,
                b_masks,
                start,
                end,
            )
            gain_correct_a = max(a_primary - p1_primary, 0.0)
            gain_correct_b = max(b_primary - p1_primary, 0.0)
            gain_swap_a = max(a_alt - p1_alt, 0.0)
            gain_swap_b = max(b_alt - p1_alt, 0.0)
            margin_correct = counterbalanced_margin(
                lookup, pair_id, scope, "correct_text"
            )
            margin_swap = counterbalanced_margin(
                lookup, pair_id, scope, "swapped_text"
            )
            choose_a_correct = margin_correct > 0
            choose_b_swap = margin_swap < 0
            applied_correct = (
                gain_correct_a
                if choose_a_correct
                else gain_correct_b
            )
            applied_swap = (
                gain_swap_b if choose_b_swap else gain_swap_a
            )
            gains_correct.append(applied_correct)
            gains_swapped.append(applied_swap)
            primary_perfect_gains.append(gain_correct_a)
            alternate_perfect_gains.append(gain_swap_b)
            correct_selected.append(float(choose_a_correct))
            swapped_selected.append(float(choose_b_swap))
            rows_out.append(
                {
                    "pair_id": pair_id,
                    "scope": scope,
                    "p1_primary_clip_jf": p1_primary,
                    "a_primary_clip_jf": a_primary,
                    "b_primary_clip_jf": b_primary,
                    "p1_alt_clip_jf": p1_alt,
                    "a_alt_clip_jf": a_alt,
                    "b_alt_clip_jf": b_alt,
                    "margin_correct": margin_correct,
                    "margin_swap": margin_swap,
                    "choose_a_correct": int(choose_a_correct),
                    "choose_b_swap": int(choose_b_swap),
                    "oracle_gated_gain_correct": applied_correct,
                    "oracle_gated_gain_swap": applied_swap,
                    "primary_perfect_oracle_gain": gain_correct_a,
                    "alternate_perfect_oracle_gain": gain_swap_b,
                }
            )
        report["scopes"][scope] = {
            "n_pairs": len(pairs),
            "correct_choose_A_rate": float(
                np.mean(correct_selected)
            ),
            "swap_choose_B_rate": float(
                np.mean(swapped_selected)
            ),
            "oracle_gated_gain_correct_text_mean": float(
                np.mean(gains_correct)
            ),
            "oracle_gated_gain_swap_text_mean": float(
                np.mean(gains_swapped)
            ),
            "primary_perfect_oracle_gain_mean": float(
                np.mean(primary_perfect_gains)
            ),
            "alternate_perfect_oracle_gain_mean": float(
                np.mean(alternate_perfect_gains)
            ),
        }
    (args.output / "gain_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (args.output / "pair_gain_rows.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows_out) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
