#!/usr/bin/env python3
"""Build additive Shadow actions for official MeViS valid."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _flatten_windows(
    values: np.ndarray,
    meta: np.ndarray,
    task_frames: np.ndarray,
) -> np.ndarray:
    offsets = np.r_[0, np.cumsum(task_frames)]
    out = np.zeros((int(offsets[-1]),), dtype=values.dtype)
    for row, (task, window, count) in enumerate(meta.tolist()):
        start = int(offsets[int(task)]) + int(window) * 8
        out[start : start + int(count)] = values[row, : int(count)]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--threshold-empty", type=float, required=True)
    parser.add_argument("--threshold-nonempty", type=float, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.dataset, allow_pickle=True) as z:
        frame_task = z["frame_task"].astype(np.int64)
        frame_pos = z["frame_pos"].astype(np.int64)
        base_empty = z["static"].astype(np.float32)[:, 0, 0] < 0.5
        task_frames = z["task_frames"].astype(np.int64)
    with np.load(args.scores, allow_pickle=True) as z:
        rows = z["rows"].astype(np.int64)
        fold_scores = z["fold_scores"].astype(np.float32)
    with np.load(args.native_dir / "packed.npz", allow_pickle=True) as z:
        pack_meta = z["meta"].astype(np.int64)
        pack_order = z["order"].astype(np.int64)
        pack_keys = z["keys"].astype(str)
    with np.load(args.native_dir / "decisions.npz", allow_pickle=True) as z:
        decisions = {key: z[key] for key in z.files}

    if not np.array_equal(rows, np.arange(len(frame_task))):
        raise RuntimeError("score rows are not full canonical frame order")
    if len(pack_keys) != len(task_frames):
        raise RuntimeError("task count mismatch")
    relative = fold_scores[:, :, 1:] - fold_scores[:, :, 0:1]
    relative = relative.mean(axis=0)
    best = relative.argmax(axis=1)
    best_score = relative[np.arange(len(relative)), best]
    thresholds = np.where(
        base_empty,
        args.threshold_empty,
        args.threshold_nonempty,
    )
    proposed = np.where(best_score > thresholds, best + 1, 0).astype(
        np.int16
    )

    raw_windows = decisions["raw"].astype(np.int64)
    baseline_raw = _flatten_windows(
        raw_windows, pack_meta, task_frames
    ).astype(np.int16)
    if len(baseline_raw) != len(frame_task):
        raise RuntimeError("baseline raw frame mismatch")
    changed = (baseline_raw == 0) & (proposed != 0)
    final_raw = np.where(changed, proposed, baseline_raw).astype(np.int16)
    inverse_order = np.argsort(pack_order, axis=2)
    starts = {}
    for task_index in range(len(pack_keys)):
        starts[task_index] = int(
            np.flatnonzero(pack_meta[:, 0] == task_index)[0]
        )

    new_raw_windows = raw_windows.copy()
    new_combined = decisions["combined"].astype(np.int64).copy()
    changed_rows = np.flatnonzero(changed)
    for row in changed_rows.tolist():
        task = int(frame_task[row])
        pos = int(frame_pos[row])
        g_row = starts[task] + pos // 8
        h = pos % 8
        raw_choice = int(final_raw[row])
        new_raw_windows[g_row, h] = raw_choice
        new_combined[g_row, h] = int(
            inverse_order[g_row, h, raw_choice]
        )

    # Parity check: linked decisions must map back to the intended raw code.
    mapped = np.take_along_axis(
        pack_order,
        new_combined.clip(0, 3)[..., None],
        axis=2,
    )[..., 0]
    mapped = np.where(new_combined < 4, mapped, new_combined)
    valid = np.arange(8)[None, :] < pack_meta[:, 2, None]
    mapped_raw = _flatten_windows(mapped, pack_meta, task_frames)
    if not np.array_equal(mapped_raw, final_raw):
        raise RuntimeError("raw/linked decision parity failed")

    decisions["raw"] = new_raw_windows.astype(np.int16)
    decisions["combined"] = new_combined.astype(np.int16)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "decisions_shadow.npz",
        **decisions,
    )
    np.savez_compressed(
        args.out_dir / "actions_shadow.npz",
        raw_code=final_raw,
        base_empty=base_empty,
        changed=changed,
        changed_rows=changed_rows.astype(np.int64),
        changed_task=frame_task[changed_rows].astype(np.int32),
        changed_pos=frame_pos[changed_rows].astype(np.int32),
        changed_raw=final_raw[changed_rows].astype(np.int16),
    )
    report = {
        "tasks": int(len(task_frames)),
        "frames": int(len(frame_task)),
        "threshold_empty": float(args.threshold_empty),
        "threshold_nonempty": float(args.threshold_nonempty),
        "changed_frames": int(changed.sum()),
        "changed_rate": float(changed.mean()),
        "choice_counts": {
            str(code): int(np.sum(final_raw[changed] == code))
            for code in (1, 2, 3)
        },
        "baseline_raw_counts": {
            str(code): int(np.sum(baseline_raw == code))
            for code in np.unique(baseline_raw).tolist()
        },
    }
    (args.out_dir / "actions_manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
