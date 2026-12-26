#!/usr/bin/env python3
"""Build a drop-in deployed P1 workdir with setwise Shadow applied."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _make_link(target: Path, link: Path) -> None:
    if link.is_symlink():
        link.unlink()
    elif link.exists():
        raise RuntimeError(("refusing to overwrite regular path", str(link)))
    os.symlink(target, link)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-p1-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--eval-scores", type=Path, required=True)
    parser.add_argument("--threshold-empty", type=float, required=True)
    parser.add_argument("--threshold-nonempty", type=float, required=True)
    parser.add_argument("--empty-only", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.old_p1_dir / "decisions.npz", allow_pickle=True) as z:
        old_dec = {key: z[key] for key in z.files}
    with np.load(args.old_p1_dir / "packed.npz", allow_pickle=True) as z:
        order = z["order"].astype(np.int64)
        pack_meta = z["meta"].astype(np.int64)
        pack_keys = z["keys"].astype(str)
    if not np.array_equal(old_dec["meta"], pack_meta):
        raise RuntimeError("old decisions/packed meta mismatch")
    if not np.array_equal(old_dec["keys"].astype(str), pack_keys):
        raise RuntimeError("old decisions/packed keys mismatch")
    if "raw" not in old_dec or "combined" not in old_dec:
        raise RuntimeError("old decisions must contain raw and combined")

    with np.load(args.dataset, allow_pickle=True) as z:
        frame_task = z["frame_task"].astype(np.int64)
        frame_pos = z["frame_pos"].astype(np.int64)
        base_empty = z["static"].astype(np.float32)[:, 0, 0] < 0.5
        task_frames = z["task_frames"].astype(np.int64)
        task_video = z["task_video"].astype(str)
        task_exp_id = z["task_exp_id"].astype(str)

    with np.load(args.eval_scores, allow_pickle=True) as z:
        score_rows = z["rows"].astype(np.int64)
        fold_scores = z["fold_scores"].astype(np.float32)
    if fold_scores.ndim == 3:
        relative_rows = (
            fold_scores[:, :, 1:] - fold_scores[:, :, 0:1]
        ).mean(axis=0)
    elif fold_scores.ndim == 2:
        relative_rows = fold_scores[:, 1:] - fold_scores[:, 0:1]
    else:
        raise RuntimeError(("unexpected fold_scores shape", fold_scores.shape))
    relative = np.full((len(frame_task), 3), np.nan, dtype=np.float32)
    relative[score_rows] = relative_rows.astype(np.float32)
    if not np.isfinite(relative).all():
        raise RuntimeError("eval score rows do not cover canonical frames")

    best = relative.argmax(axis=1)
    best_score = relative[np.arange(len(relative)), best]
    thresholds = np.where(
        base_empty,
        float(args.threshold_empty),
        float(args.threshold_nonempty),
    )
    proposed = np.where(
        best_score > thresholds, best + 1, 0
    ).astype(np.int16)
    if args.empty_only:
        proposed = np.where(base_empty, proposed, 0).astype(np.int16)

    key_to_pack_task = {
        (str(video), str(exp)): index
        for index, (video, exp) in enumerate(pack_keys.tolist())
    }
    candidate_task_to_pack = np.full(len(task_video), -1, dtype=np.int64)
    pack_task_frames = np.zeros(len(pack_keys), dtype=np.int64)
    for index, (video, exp) in enumerate(zip(task_video, task_exp_id)):
        key = (str(video), str(exp))
        if key not in key_to_pack_task:
            raise RuntimeError(("unknown task key", key))
        pack_task = key_to_pack_task[key]
        candidate_task_to_pack[index] = pack_task
        pack_task_frames[pack_task] = int(task_frames[index])
    if (candidate_task_to_pack < 0).any() or (pack_task_frames <= 0).any():
        raise RuntimeError("candidate task alignment failed")

    offsets = np.r_[0, np.cumsum(pack_task_frames)]
    pack_flat = offsets[candidate_task_to_pack[frame_task]] + frame_pos
    if len(np.unique(pack_flat)) != len(frame_task):
        raise RuntimeError("candidate frames collide in packed order")
    proposed_pack = np.zeros((int(offsets[-1]),), dtype=np.int16)
    filled = np.zeros((int(offsets[-1]),), dtype=bool)
    proposed_pack[pack_flat] = proposed
    filled[pack_flat] = True
    if not filled.all():
        raise RuntimeError("packed frames are not fully covered")

    valid_slots = np.arange(8)[None, :] < pack_meta[:, 2, None]
    old_raw_w = old_dec["raw"].astype(np.int64)
    old_raw = _flatten_windows(
        np.where(valid_slots, old_raw_w, 0),
        pack_meta,
        pack_task_frames,
    ).astype(np.int16)
    changed = (old_raw == 0) & (proposed_pack != 0)
    final_raw = old_raw.copy()
    final_raw[changed] = proposed_pack[changed]

    # Map each flat frame to its (window row, slot) in the P1 decision matrix.
    flat_to_grow = np.full(len(final_raw), -1, dtype=np.int64)
    flat_to_h = np.full(len(final_raw), -1, dtype=np.int64)
    for row, (task, window, count) in enumerate(pack_meta.tolist()):
        start = int(offsets[int(task)]) + int(window) * 8
        flat_to_grow[start : start + int(count)] = row
        flat_to_h[start : start + int(count)] = np.arange(int(count))
    if (flat_to_grow < 0).any():
        raise RuntimeError("flat-to-window mapping incomplete")

    inverse_order = np.argsort(order, axis=2)
    new_raw_w = old_raw_w.copy()
    new_combined = old_dec["combined"].astype(np.int64).copy()
    changed_rows = np.flatnonzero(changed)
    for flat_row in changed_rows.tolist():
        g_row = int(flat_to_grow[flat_row])
        h = int(flat_to_h[flat_row])
        choice = int(final_raw[flat_row])
        new_raw_w[g_row, h] = choice
        new_combined[g_row, h] = int(inverse_order[g_row, h, choice])

    # Both the linked and raw traces must round-trip and match the old P1
    # wherever the Shadow did not act.
    mapped = np.take_along_axis(
        order,
        new_combined.clip(0, 3)[..., None],
        axis=2,
    )[..., 0]
    mapped = np.where(new_combined < 4, mapped, new_combined)
    mapped_raw = _flatten_windows(
        np.where(valid_slots, mapped, 0),
        pack_meta,
        pack_task_frames,
    ).astype(np.int16)
    if not np.array_equal(mapped_raw, final_raw):
        raise RuntimeError("linked/raw parity failed")
    raw_roundtrip = _flatten_windows(
        np.where(valid_slots, new_raw_w, 0),
        pack_meta,
        pack_task_frames,
    ).astype(np.int16)
    if not np.array_equal(raw_roundtrip, final_raw):
        raise RuntimeError("window/raw parity failed")
    if not np.array_equal(final_raw[~changed], old_raw[~changed]):
        raise RuntimeError("unchanged P1 frames were modified")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        key: value
        for key, value in old_dec.items()
        if key not in {"raw", "combined"}
    }
    payload["raw"] = new_raw_w.astype(old_dec["raw"].dtype)
    payload["combined"] = new_combined.astype(old_dec["combined"].dtype)
    out_decisions = args.out_dir / "decisions.npz"
    np.savez_compressed(out_decisions, **payload)
    for name in ("tasks.json", "packed.npz", "full"):
        _make_link(args.old_p1_dir / name, args.out_dir / name)

    report = {
        "version": "p1_adopted_setwise_shadow_v1",
        "old_p1_dir": str(args.old_p1_dir),
        "dataset": str(args.dataset),
        "eval_scores": str(args.eval_scores),
        "threshold_empty": float(args.threshold_empty),
        "threshold_nonempty": float(args.threshold_nonempty),
        "empty_only": bool(args.empty_only),
        "tasks": int(len(pack_keys)),
        "frames": int(len(final_raw)),
        "old_raw_zero_frames": int((old_raw == 0).sum()),
        "changed_frames": int(changed.sum()),
        "changed_rate": float(changed.mean()),
        "changed_action_counts": {
            str(code): int((final_raw[changed] == code).sum())
            for code in (1, 2, 3)
        },
        "out_decisions": str(out_decisions),
        "out_decisions_sha256": _sha256(out_decisions),
        "parity_ok": True,
    }
    (args.out_dir / "adoption_manifest.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
