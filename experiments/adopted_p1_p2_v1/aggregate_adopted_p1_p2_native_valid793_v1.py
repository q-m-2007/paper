#!/usr/bin/env python3
"""Aggregate adopted-P1 native P2 scores with changed-frame K8 unions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
P2_ROOT = DOC_ROOT / "reports/p2_identity_metric_v1"


def _macro(
    values: np.ndarray,
    task: np.ndarray,
    task_frames: np.ndarray,
) -> float:
    per_task = (
        np.bincount(task, weights=values, minlength=len(task_frames))
        / np.maximum(task_frames, 1.0)
    )
    return float(per_task.mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native-score-dir", type=Path, required=True)
    parser.add_argument("--changed-k8-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    tasks = json.loads(
        (
            P2_ROOT
            / "valid793_counterfactual_base_v2/features_v1/tasks.json"
        ).read_text()
    )
    task_frames = np.asarray(
        [int(t["frames"]) for t in tasks], dtype=np.float64
    )
    base = np.load(
        args.native_score_dir / "native_frame_scores.npz",
        allow_pickle=True,
    )
    task = base["task"].astype(np.int64)
    pos = base["frame_pos"].astype(np.int64)
    changed = base["changed"].astype(bool)
    new_a = base["new_a"].astype(bool)
    b_keep_exact = base["b_keep_exact"].astype(bool)
    new_p1_native = base["new_p1_native"].astype(np.float64)
    new_p1_nonempty = base["new_p1_nonempty"].astype(bool)
    always_nonempty = base["always_nonempty"].astype(bool)
    new_b = new_p1_nonempty & always_nonempty

    old_fd = np.load(
        P2_ROOT / "supported_always_policy_v1/valid_frame_deltas.npz",
        allow_pickle=True,
    )
    if not (
        np.array_equal(task, old_fd["task_id"].astype(np.int64))
        and np.array_equal(pos, old_fd["frame_pos"].astype(np.int64))
    ):
        raise RuntimeError("old frame-delta ordering mismatch")
    old_p1_nonempty = old_fd["p1_nonempty"].astype(bool)
    old_always_nonempty = old_fd["always_nonempty"].astype(bool)
    old_b_selected = old_fd["b_selected"].astype(bool)
    old_a = (~old_p1_nonempty) & old_always_nonempty
    old_a_filled = old_a & changed
    old_b_changed = old_b_selected & changed
    changed_other = changed & ~old_a

    per_frame = np.load(
        DOC_ROOT
        / "reports/p3_r12_native_j5_valid793/per_frame_native_exact96_v1.npz",
        allow_pickle=True,
    )
    if not (
        np.array_equal(task, per_frame["task"].astype(np.int64))
        and np.array_equal(pos, per_frame["frame_pos"].astype(np.int64))
    ):
        raise RuntimeError("per-frame native ordering mismatch")
    native_jf = per_frame["native_JF"].astype(np.float64)
    old_p1_native = native_jf[:, 1]
    old_p2_native = native_jf[:, 2]
    old_p2_action = per_frame["p2_action"].astype(np.int8)

    union_native = np.full(len(task), np.nan, dtype=np.float64)
    files = sorted(args.changed_k8_dir.glob("*.npz"))
    for path in files:
        with np.load(path, allow_pickle=True) as z:
            t = z["task"].astype(np.int64)
            p = z["frame_pos"].astype(np.int64)
            union_jf = z["union_jf"].astype(np.float64)
        for ti, pi, value in zip(t.tolist(), p.tolist(), union_jf.tolist()):
            rows = np.flatnonzero((task == ti) & (pos == pi))
            if len(rows) != 1:
                raise RuntimeError(("frame lookup failed", ti, pi))
            union_native[int(rows[0])] = float(value)
    if not np.isfinite(union_native[changed]).all():
        raise RuntimeError(
            (
                "missing changed union scores",
                int(np.isnan(union_native[changed]).sum()),
            )
        )
    if np.any(union_native[~changed] == union_native[~changed]):
        # Unchanged rows may remain NaN; only changed coverage matters.
        pass

    conservative = new_p1_native.copy()
    conservative[b_keep_exact] = old_p2_native[b_keep_exact]
    conservative[new_a] = old_p2_native[new_a]

    union_all_changed = new_p1_native.copy()
    union_all_changed[changed] = union_native[changed]
    union_all_changed[b_keep_exact] = old_p2_native[b_keep_exact]
    union_all_changed[new_a] = old_p2_native[new_a]

    union_old_a_changed = new_p1_native.copy()
    union_old_a_changed[old_a_filled] = union_native[old_a_filled]
    union_old_a_changed[b_keep_exact] = old_p2_native[b_keep_exact]
    union_old_a_changed[new_a] = old_p2_native[new_a]

    # Verify that every conservative P2 action is an old cached P2 mask frame.
    if np.any((new_a | b_keep_exact) & (old_p2_action == 0)):
        raise RuntimeError("conservative P2 action outside cached P2 frames")

    report = {
        "version": "adopted_p1_valid793_p2_native_aggregate_v1",
        "changed_frames": int(changed.sum()),
        "changed_union_files": len(files),
        "native": {
            "old_p1": _macro(old_p1_native, task, task_frames),
            "old_p1_p2": _macro(old_p2_native, task, task_frames),
            "adopted_p1": _macro(new_p1_native, task, task_frames),
            "adopted_p1_plus_conservative_p2": _macro(
                conservative, task, task_frames
            ),
            "adopted_p1_plus_union_on_all_changed": _macro(
                union_all_changed, task, task_frames
            ),
            "adopted_p1_plus_union_on_old_A_changed": _macro(
                union_old_a_changed, task, task_frames
            ),
        },
        "group_counts": {
            "new_A": int(new_a.sum()),
            "old_B_kept_unchanged_p1": int(b_keep_exact.sum()),
            "old_A_filled": int(old_a_filled.sum()),
            "old_B_changed": int(old_b_changed.sum()),
            "changed_other": int(changed_other.sum()),
            "new_B_total": int(new_b.sum()),
        },
        "group_union_gain_native": {
            "old_A_filled": _macro(
                np.where(old_a_filled, union_native - new_p1_native, 0.0),
                task,
                task_frames,
            ),
            "old_B_changed": _macro(
                np.where(old_b_changed, union_native - new_p1_native, 0.0),
                task,
                task_frames,
            ),
            "changed_other": _macro(
                np.where(changed_other, union_native - new_p1_native, 0.0),
                task,
                task_frames,
            ),
            "all_changed": _macro(
                np.where(changed, union_native - new_p1_native, 0.0),
                task,
                task_frames,
            ),
        },
        "deltas": {
            "adopted_p1_vs_old_p1": float(
                _macro(new_p1_native, task, task_frames)
                - _macro(old_p1_native, task, task_frames)
            ),
            "adopted_p1_conservative_vs_old_p1_p2": float(
                _macro(conservative, task, task_frames)
                - _macro(old_p2_native, task, task_frames)
            ),
            "adopted_p1_union_all_changed_vs_old_p1_p2": float(
                _macro(union_all_changed, task, task_frames)
                - _macro(old_p2_native, task, task_frames)
            ),
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "native_aggregate_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    np.savez_compressed(
        args.out_dir / "native_final_scores.npz",
        task=task.astype(np.int32),
        frame_pos=pos.astype(np.int32),
        changed=changed,
        new_a=new_a,
        b_keep_exact=b_keep_exact,
        old_a_filled=old_a_filled,
        old_b_changed=old_b_changed,
        changed_other=changed_other,
        new_p1_native=new_p1_native.astype(np.float32),
        conservative=conservative.astype(np.float32),
        union_all_changed=union_all_changed.astype(np.float32),
        union_old_a_changed=union_old_a_changed.astype(np.float32),
        union_native=union_native.astype(np.float32),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
