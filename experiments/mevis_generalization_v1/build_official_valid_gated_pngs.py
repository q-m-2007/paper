"""Build official-valid PNGs for the P2-A gated action policy on CPU."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as coco


def _add_guard_path() -> None:
    candidates = [
        Path(__file__).resolve().parents[1] / "p1_generalization_guard_v1",
        Path(__file__).resolve().parents[1]
        / "output/reports/p1_generalization_guard_v1",
    ]
    for candidate in candidates:
        if candidate.exists():
            sys.path.insert(0, str(candidate))
            return
    raise FileNotFoundError("p1_generalization_guard_v1")


def decode(row, shape):
    return coco.decode(dict(size=shape, counts=bytes(row))).astype(bool)


def iou(a, b):
    union = int((a | b).sum())
    return 1.0 if union == 0 else float((a & b).sum()) / union


def box_pair(branches):
    a, b = branches[2], branches[3]
    if a.any() and b.any() and iou(a, b) >= 0.5:
        return a | b
    return None


def fresh_consensus(branches):
    fresh = branches[1]
    if not fresh.any():
        return None
    boxes = [
        branches[i]
        for i in (2, 3)
        if branches[i].any() and iou(fresh, branches[i]) >= 0.5
    ]
    if not boxes:
        return None
    out = fresh.copy()
    for box in boxes:
        out |= box
    return out


def union(first, second):
    if first is None:
        return None if second is None else second.copy()
    if second is None:
        return first.copy()
    return first | second


def rescue_mask(swint, swinb, shape):
    pair = union(box_pair(swint), box_pair(swinb))
    if pair is not None:
        return pair if pair.sum() / pair.size >= 0.001 else np.zeros(shape, bool)
    fresh = union(fresh_consensus(swint), fresh_consensus(swinb))
    if fresh is None or fresh.sum() / fresh.size < 0.001:
        return np.zeros(shape, bool)
    return fresh


def main() -> None:
    _add_guard_path()
    from generalization_guard import plan_raw_codes_from_decisions

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents")
    )
    ap.add_argument("--old-pngs", type=Path, required=True)
    ap.add_argument("--new-pngs", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--frame-deltas", type=Path, required=True)
    ap.add_argument("--actions", type=Path, required=True)
    ap.add_argument("--p1-decisions", type=Path, required=True)
    ap.add_argument("--swinb-full", type=Path, required=True)
    ap.add_argument("--disable-rescue", action="store_true")
    args = ap.parse_args()

    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(
        (args.data_root / "meta_expressions.json").read_text()
    )["videos"]
    actions = np.load(args.actions, allow_pickle=True)
    fd = np.load(args.frame_deltas, allow_pickle=True)
    original = actions["a_selected_original"].astype(bool)
    gated = actions["a_selected"].astype(bool)
    rejected = original & ~gated
    b_original = actions["b_selected_original"].astype(bool)
    b_gated = actions["b_selected"].astype(bool)
    rejected_b = b_original & ~b_gated
    # Current action archives are expanded to expression-frame rows
    # (e.g. 138,719), while frame_deltas keeps only original P2 rows
    # (49,836). Prefer the aligned coordinates already stored in actions.
    if (
        "task_id" in actions.files
        and "frame_pos" in actions.files
        and len(actions["task_id"]) == len(original)
        and len(actions["frame_pos"]) == len(original)
    ):
        task_id = actions["task_id"].astype(np.int64)
        frame_pos = actions["frame_pos"].astype(np.int64)
    else:
        task_id = fd["task_id"].astype(np.int64)
        frame_pos = fd["frame_pos"].astype(np.int64)
    rejected_set = {
        (int(task_id[i]), int(frame_pos[i]))
        for i in np.flatnonzero(rejected)
    }
    by_task: dict[int, set[int]] = {}
    for ti, pos in rejected_set:
        by_task.setdefault(ti, set()).add(pos)
    b_by_task: dict[int, set[int]] = {}
    for i in np.flatnonzero(rejected_b):
        b_by_task.setdefault(int(task_id[i]), set()).add(int(frame_pos[i]))

    raw_plan = plan_raw_codes_from_decisions(
        args.p1_decisions, tasks
    )
    guarded_raw_by_task = raw_plan["guarded_raw"]

    args.new_pngs.mkdir(parents=True, exist_ok=True)
    reused = 0
    for directory, _, files in os.walk(args.old_pngs):
        rel_dir = Path(directory).relative_to(args.old_pngs)
        target_dir = args.new_pngs / rel_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in files:
            src = Path(directory) / name
            dst = target_dir / name
            if dst.exists():
                dst.unlink()
            os.link(src, dst)
            reused += 1

    rescued = 0
    empty = 0
    def p1_selected(raw, code):
        base = raw[0]
        if code == 0 or not base.any():
            return base
        if 1 <= code <= 3:
            return raw[code]
        if code == 4:
            return raw[0] | raw[1]
        if code == 6:
            return raw.any(0)
        raise ValueError(code)

    b_rewritten = 0
    for ti in sorted(set(by_task) | set(b_by_task)):
        positions = by_task.get(ti, set())
        b_positions = b_by_task.get(ti, set())
        task = tasks[ti]
        video, exp_id = str(task["video"]), str(task["exp_id"])
        frames = meta[video]["frames"]
        full_path = Path(str(task["full_path"]))
        if not full_path.is_absolute():
            full_path = args.root / full_path
        with np.load(full_path, allow_pickle=True) as z:
            shape = tuple(int(v) for v in z["shape"].tolist())
            swint_rle = z["rle"]
        with np.load(
            args.swinb_full / f"{video}_{exp_id}.npz",
            allow_pickle=True,
        ) as z:
            swinb_rle = z["rle"]
        if b_positions:
            with np.load(full_path, allow_pickle=True) as z:
                shape_b = tuple(int(v) for v in z["shape"].tolist())
                swint_b_rle = z["rle"]
            for pos in sorted(b_positions):
                raw = np.stack(
                    [decode(swint_b_rle[pos, i], shape_b) for i in range(4)]
                )
                final = p1_selected(
                    raw, int(guarded_raw_by_task[ti][pos])
                )
                dst = args.new_pngs / video / exp_id / f"{frames[pos]}.png"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():
                    dst.unlink()
                Image.fromarray(final.astype(np.uint8) * 255).save(dst)
                b_rewritten += 1
        for pos in sorted(positions):
            swint = np.stack(
                [decode(swint_rle[pos, i], shape) for i in range(4)]
            )
            swinb = np.stack(
                [decode(swinb_rle[pos, i], shape) for i in range(4)]
            )
            final = (
                np.zeros(shape, dtype=bool)
                if args.disable_rescue
                else rescue_mask(swint, swinb, shape)
            )
            if final.any():
                rescued += 1
            else:
                empty += 1
            dst = args.new_pngs / video / exp_id / f"{frames[pos]}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst.unlink()
            Image.fromarray(final.astype(np.uint8) * 255).save(dst)
    report = {
        "reused_pngs": reused,
        "rejected_a_frames": len(rejected_set),
        "rescued_frames": rescued,
        "empty_frames": empty,
        "rejected_b_frames": len(np.flatnonzero(rejected_b)),
        "b_frames_reverted_to_p1": b_rewritten,
        "rescue_disabled": bool(args.disable_rescue),
    }
    args.new_pngs.with_suffix(".build.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
