#!/usr/bin/env python3
"""Build the frozen natural-distribution HGB-L1 Top-16 shortlist.

The shortlist uses only the existing video-grouped OOF HGB-L1 scores
and runtime-visible valid frame counts.  GT is used only after the
shortlist is frozen, to reproduce the predeclared oracle headroom and
to evaluate the downstream VLM reranker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import audit_causal_clip_set_oracle_v1 as oracle
import train_clip_tracklet_selector_oof_v1 as base


KS = (1, 2, 4, 8, 16, 32)
EXPECTED_ORACLE = {
    1: 0.6669,
    2: 0.8364,
    4: 1.1258,
    8: 1.8667,
    16: 3.5611,
    32: 6.7160,
}


def deterministic_rank(seed: int, value: str) -> str:
    return hashlib.sha256(
        f"{seed}:{value}".encode("utf-8")
    ).hexdigest()


def choose_swapped_expression(
    video_meta: dict,
    primary_exp_id: str,
    primary_annos: list[int],
    seed: int,
) -> dict:
    primary_text = str(
        video_meta["expressions"][primary_exp_id].get("exp", "")
    ).strip()
    primary_set = set(int(x) for x in primary_annos)
    options = []
    for exp_id, expr in video_meta["expressions"].items():
        exp_id = str(exp_id)
        if exp_id == primary_exp_id:
            continue
        text = str(expr.get("exp", "")).strip()
        annos = [int(x) for x in expr.get("anno_id", [])]
        if not text or text.lower() == primary_text.lower():
            continue
        disjoint = primary_set.isdisjoint(set(annos))
        same_target = bool(primary_set and primary_set == set(annos))
        if not disjoint:
            continue
        options.append(
            (
                0,
                1 if same_target else 0,
                deterministic_rank(
                    seed, f"{primary_exp_id}:{exp_id}"
                ),
                {
                    "exp_id": exp_id,
                    "expression": text,
                    "anno_id": annos,
                    "disjoint_target": bool(disjoint),
                    "same_target_set": bool(same_target),
                },
            )
        )
    if not options:
        return {
            "available": False,
            "exp_id": "",
            "expression": "",
            "anno_id": [],
            "disjoint_target": False,
            "same_target_set": False,
        }
    options.sort(key=lambda item: item[:3])
    chosen = options[0][3]
    chosen["available"] = True
    return chosen


def oracle_by_k(
    frames: dict[int, dict],
    metadata: list[dict],
    top_rows_by_clip: dict[tuple[int, int], list[int]],
    k_max: int,
) -> dict[int, dict]:
    by_task_frames: dict[int, list[int]] = defaultdict(list)
    for fid, row in frames.items():
        by_task_frames[int(row["task"])].append(fid)
    results = {}
    for k in KS:
        if k > k_max:
            continue
        delta_by_frame: dict[int, float] = {}
        for key, rows in top_rows_by_clip.items():
            shortlist_rows = rows[:k]
            best_row = max(
                shortlist_rows,
                key=lambda row_index: (
                    float(
                        metadata[row_index]["target_total_gain"]
                    ),
                    -int(
                        metadata[row_index]["object_id"]
                    ),
                ),
            )
            if (
                float(
                    metadata[best_row]["target_total_gain"]
                )
                <= 1e-12
            ):
                continue
            for fid, gain in metadata[best_row]["entries"]:
                delta_by_frame[int(fid)] = float(gain)
        task_values = []
        fold_values: dict[int, list[float]] = defaultdict(list)
        wins = losses = ties = 0
        for task, fids in sorted(by_task_frames.items()):
            values = [
                delta_by_frame.get(fid, 0.0) for fid in fids
            ]
            value = float(np.mean(values))
            task_values.append(value)
            fold_values[
                int(frames[fids[0]]["fold"])
            ].append(value)
            wins += int(value > 1e-9)
            losses += int(value < -1e-9)
            ties += int(abs(value) <= 1e-9)
        results[k] = {
            "delta_jf": float(np.mean(task_values)),
            "by_fold": {
                str(fold): float(np.mean(values))
                for fold, values in sorted(fold_values.items())
            },
            "wins": wins,
            "losses": losses,
            "ties": ties,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-features", type=Path, required=True)
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=base.ROOT / "referdino_train529_v1",
    )
    parser.add_argument("--scores-npz", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=oracle.TASKS)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    (
        stats,
        target,
        folds,
        tasks,
        feature_names,
        metadata,
    ) = base.build_tracklet_table(
        args.candidate_features,
        args.track_dir,
        args.audit_dir,
        args.ref_dir,
        None,
    )
    del stats, feature_names
    frames = base.load_frames(args.audit_dir / "per_frame.csv")

    with np.load(args.scores_npz, allow_pickle=False) as scores:
        hgb = scores["pred_hgb_l1"].astype(np.float64)
        score_task = scores["task"].astype(np.int64)
        score_fold = scores["fold"].astype(np.int64)
        score_target = scores["target"].astype(np.float32)
    if not np.array_equal(score_task, tasks):
        raise RuntimeError("score task order mismatch")
    if not np.array_equal(score_fold, folds):
        raise RuntimeError("score fold order mismatch")
    if not np.allclose(score_target, target, atol=1e-5, rtol=1e-5):
        raise RuntimeError("score target mismatch")

    rows_by_clip: dict[tuple[int, int], list[int]] = defaultdict(list)
    for row_index, row in enumerate(metadata):
        rows_by_clip[
            (int(row["task"]), int(row["online_clip"]))
        ].append(row_index)

    top_rows_by_clip: dict[tuple[int, int], list[int]] = {}
    flat_rows = []
    for key, rows in sorted(rows_by_clip.items()):
        ordered = sorted(
            rows,
            key=lambda row_index: (
                -float(hgb[row_index]),
                -len(metadata[row_index]["entries"]),
                int(metadata[row_index]["object_id"]),
            ),
        )
        shortlist = ordered[: args.top_k]
        top_rows_by_clip[key] = shortlist
        for rank, row_index in enumerate(shortlist, start=1):
            row = metadata[row_index]
            flat_rows.append(
                {
                    "row_index": int(row_index),
                    "task": int(row["task"]),
                    "fold": int(row["fold"]),
                    "online_clip": int(row["online_clip"]),
                    "object_id": int(row["object_id"]),
                    "rank": int(rank),
                    "hgb_score": float(hgb[row_index]),
                    "target_total_gain": float(
                        row["target_total_gain"]
                    ),
                    "entries": [
                        [int(fid), float(gain)]
                        for fid, gain in row["entries"]
                    ],
                }
            )

    oracle_results = oracle_by_k(
        frames,
        metadata,
        top_rows_by_clip,
        args.top_k,
    )
    # Confirm the CPU audit numbers that motivated this round.
    for k, expected in EXPECTED_ORACLE.items():
        if k not in oracle_results:
            continue
        actual = oracle_results[k]["delta_jf"]
        if abs(actual - expected) > 2e-3:
            raise RuntimeError(
                f"Top-{k} oracle mismatch: {actual} vs {expected}"
            )

    if len(top_rows_by_clip) != 3278:
        raise RuntimeError(
            f"unexpected clip count: {len(top_rows_by_clip)}"
        )
    if len(flat_rows) != 52441:
        raise RuntimeError(
            f"unexpected Top-16 row count: {len(flat_rows)}"
        )

    tasks_manifest = json.loads(args.tasks.read_text())
    meta = json.loads(oracle.META.read_text())["videos"]
    clip_records = []
    for clip_index, ((task_index, online_clip), rows) in enumerate(
        sorted(top_rows_by_clip.items())
    ):
        task = tasks_manifest[task_index]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        video_meta = meta[video]
        primary_expr = video_meta["expressions"][exp_id]
        primary_annos = [
            int(x) for x in primary_expr.get("anno_id", [])
        ]
        swap = choose_swapped_expression(
            video_meta,
            exp_id,
            primary_annos,
            args.seed,
        )
        clip_records.append(
            {
                "clip_index": clip_index,
                "task": int(task_index),
                "fold": int(task["fold"]),
                "video": video,
                "online_clip": int(online_clip),
                "start": int(online_clip * 8),
                "end": min(
                    int((online_clip + 1) * 8),
                    int(task["frames"]),
                ),
                "primary": {
                    "exp_id": exp_id,
                    "expression": str(
                        primary_expr.get("exp", "")
                    ),
                    "anno_id": primary_annos,
                },
                "swapped": swap,
                "candidate_count": int(len(rows)),
                "candidate_object_ids": [
                    int(metadata[row_index]["object_id"])
                    for row_index in rows
                ],
                "candidate_row_indices": [
                    int(row_index) for row_index in rows
                ],
                "candidate_hgb_scores": [
                    float(hgb[row_index]) for row_index in rows
                ],
            }
        )

    manifest = {
        "protocol": {
            "name": "hgb_l1_top16_shortlist_full529_v1",
            "split": "MeViS train529 video-grouped OOF",
            "source_scores": str(args.scores_npz),
            "top_k": int(args.top_k),
            "candidate_ranking": (
                "pred_hgb_l1 desc, valid entry count desc, "
                "object_id asc"
            ),
            "gt_used_for_shortlist": False,
            "p1_keep_action": True,
            "swap_selection": (
                "real different expression in the same video; prefer "
                "strictly disjoint target anno_id; if unavailable mark "
                "swap unavailable and keep P1 in that control; then "
                f"SHA-256 seed={args.seed}"
            ),
        },
        "clip_count": len(clip_records),
        "candidate_records": len(flat_rows),
        "oracle_by_k": oracle_results,
        "clips": clip_records,
    }
    (args.output_dir / "shortlist_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    with (args.output_dir / "shortlist_rows.jsonl").open("w") as handle:
        for row in flat_rows:
            handle.write(json.dumps(row) + "\n")
    np.savez_compressed(
        args.output_dir / "top16_candidates.npz",
        task=np.asarray([row["task"] for row in flat_rows], np.int64),
        fold=np.asarray([row["fold"] for row in flat_rows], np.int64),
        online_clip=np.asarray(
            [row["online_clip"] for row in flat_rows], np.int64
        ),
        object_id=np.asarray(
            [row["object_id"] for row in flat_rows], np.int64
        ),
        rank=np.asarray([row["rank"] for row in flat_rows], np.int16),
        hgb_score=np.asarray(
            [row["hgb_score"] for row in flat_rows], np.float64
        ),
        target_total_gain=np.asarray(
            [row["target_total_gain"] for row in flat_rows],
            np.float32,
        ),
        row_index=np.asarray(
            [row["row_index"] for row in flat_rows], np.int64
        ),
    )
    summary = {
        "protocol": manifest["protocol"],
        "clip_count": manifest["clip_count"],
        "candidate_records": manifest["candidate_records"],
        "oracle_by_k": oracle_results,
        "swap_available_clips": int(
            sum(
                bool(
                    row["swapped"].get("available", False)
                )
                for row in clip_records
            )
        ),
        "swap_disjoint_target_clips": int(
            sum(
                bool(
                    row["swapped"].get("disjoint_target", False)
                )
                for row in clip_records
            )
        ),
    }
    (args.output_dir / "shortlist_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
