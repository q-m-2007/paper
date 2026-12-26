#!/usr/bin/env python3
"""Write native-resolution validation decisions for a Shadow candidate policy."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np


def _policy(spec: str) -> tuple[str, float, float, bool]:
    fields = spec.split(":")
    if len(fields) != 4:
        raise ValueError(
            "policy must be name:threshold_empty:threshold_nonempty:empty_only"
        )
    name, empty, nonempty, empty_only = fields
    return name, float(empty), float(nonempty), bool(int(empty_only))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--eval-scores", type=Path, required=True)
    parser.add_argument("--old-p1", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--policy", action="append", required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tasks.json", "packed.npz"):
        link = args.out_dir / name
        if link.exists() or link.is_symlink():
            link.unlink()
        os.symlink(args.native_dir / name, link)
    full_link = args.out_dir / "full"
    if full_link.exists() or full_link.is_symlink():
        full_link.unlink()
    os.symlink(args.native_dir / "full", full_link)

    with np.load(args.dataset, allow_pickle=True) as z:
        frame_task = z["frame_task"].astype(np.int64)
        frame_pos = z["frame_pos"].astype(np.int64)
        base_empty = z["static"].astype(np.float32)[:, 0, 0] < 0.5
        task_video = z["task_video"].astype(str)
        task_exp = z["task_exp_id"].astype(str)
    with np.load(args.eval_scores, allow_pickle=True) as z:
        score_rows = z["rows"].astype(np.int64)
        fold_scores = z["fold_scores"].astype(np.float32)
    with np.load(args.old_p1, allow_pickle=True) as z:
        old_rows = z["rows"].astype(np.int64)
        old_raw_all = z["raw_code"].astype(np.int16)
    old_lookup = {
        int(row): index for index, row in enumerate(old_rows.tolist())
    }
    old_idx = np.asarray(
        [old_lookup[int(row)] for row in score_rows]
    )
    old_raw = old_raw_all[old_idx]
    relative = fold_scores[:, :, 1:] - fold_scores[:, :, 0:1]
    relative = relative.mean(axis=0)
    best = relative.argmax(axis=1)
    best_score = relative[np.arange(len(relative)), best]

    with np.load(args.native_dir / "packed.npz", allow_pickle=True) as z:
        pack_meta = z["meta"].astype(np.int64)
        pack_keys = z["keys"].astype(str)
        pack_order = z["order"].astype(np.int64)
    inverse_order = np.argsort(pack_order, axis=2)
    with np.load(args.native_dir / "decisions.npz", allow_pickle=True) as z:
        old_combined = z["combined"].astype(np.int64)
        old_meta = z["meta"].astype(np.int64)
        old_keys = z["keys"].astype(str)
    if not np.array_equal(pack_meta, old_meta):
        raise RuntimeError("native packed/decisions meta mismatch")
    if not np.array_equal(pack_keys, old_keys):
        raise RuntimeError("native packed/decisions keys mismatch")

    key_index = {
        (str(video), str(exp_id)): index
        for index, (video, exp_id) in enumerate(
            pack_keys.tolist()
        )
    }
    starts = {}
    for task_index in range(len(pack_keys)):
        rows = np.flatnonzero(pack_meta[:, 0] == task_index)
        starts[task_index] = int(rows[0])

    policies = [_policy(spec) for spec in args.policy]
    stage_names = ("BC", "D9", "D10", "frame", "G", "D15", "combined")
    if len(policies) > len(stage_names) - 1:
        raise RuntimeError("at most six Shadow policies")
    decisions = {
        name: old_combined.copy() for name in stage_names
    }
    decisions["BC"] = old_combined.copy()
    report = {"policies": {}}
    base_mask = old_raw == 0
    for policy_index, (name, te, tn, empty_only) in enumerate(policies):
        stage = stage_names[policy_index + 1]
        chosen = np.where(
            best_score > np.where(base_empty, te, tn),
            best + 1,
            0,
        )
        if empty_only:
            chosen = np.where(base_empty, chosen, 0)
        changed = base_mask & (chosen != 0)
        rows = score_rows[changed]
        choices = chosen[changed]
        tasks = frame_task[rows]
        positions = frame_pos[rows]
        target_stage = decisions[stage]
        for row, task, pos, choice in zip(
            rows.tolist(),
            tasks.tolist(),
            positions.tolist(),
            choices.tolist(),
        ):
            key = (str(task_video[task]), str(task_exp[task]))
            native_task = key_index[key]
            g_row = starts[native_task] + (pos // 8)
            h = pos % 8
            # Candidate-selector indices are raw branch codes; decisions.npz
            # stores the pre-order action code consumed by stage_eval.
            target_stage[g_row, h] = int(
                inverse_order[g_row, h, int(choice)]
            )
        report["policies"][name] = {
            "stage": stage,
            "threshold_empty": te,
            "threshold_nonempty": tn,
            "empty_only": empty_only,
            "changed_frames": int(changed.sum()),
        }
    payload = {
        **decisions,
        "keys": old_keys,
        "meta": old_meta,
    }
    np.savez_compressed(args.out_dir / "decisions.npz", **payload)
    (args.out_dir / "manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
