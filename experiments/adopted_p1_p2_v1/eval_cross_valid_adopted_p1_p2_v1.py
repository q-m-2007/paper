#!/usr/bin/env python3
"""Evaluate adopted P1 + P2 union-on-changed on DAVIS/YTVOS exact96."""
from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
P2_ROOT = DOC_ROOT / "reports/p2_identity_metric_v1"
P2_CODE = P2_ROOT / "code"
if str(P2_CODE) not in sys.path:
    sys.path.insert(0, str(P2_CODE))
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402

CONFIGS = {
    "davis": {
        "report": DOC_ROOT
        / "reports/p1p2_zero_empty_cross_dataset_v1/davis/main/p2",
        "candidates": DOC_ROOT
        / "reports/p1_candidate_selector_v1/results/cross_valid_candidates_v1/davis",
        "meta": DOC_ROOT
        / "data/ref-davis/meta_expressions/valid/meta_expressions.json",
        "annotations": DOC_ROOT / "data/ref-davis/valid/Annotations",
    },
    "ytvos": {
        "report": DOC_ROOT
        / "reports/p1p2_zero_empty_cross_dataset_v1/ytvos/main/p2",
        "candidates": DOC_ROOT
        / "reports/p1_candidate_selector_v1/results/cross_valid_candidates_v1/ytvos",
        "meta": DOC_ROOT
        / "data/ref-youtube-vos-1fps/meta_expressions/valid/"
        "meta_expressions.json",
        "annotations": DOC_ROOT
        / "data/ref-youtube-vos-1fps/valid/Annotations",
    },
}


def _unpack(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed.astype(np.uint8), axis=-1)[..., :96].astype(bool)


def _selected(branches: np.ndarray, code: int) -> np.ndarray:
    if code == 0:
        return branches[0]
    if 1 <= code <= 3:
        return branches[code]
    if code == 4:
        return branches[0] | branches[1]
    if code == 6:
        return branches.any(axis=0)
    raise ValueError(("unexpected raw", code))


def _gt96(annotations: Path, video: str, frame: str, obj_ids: list[int]) -> np.ndarray:
    path = annotations / video / f"{frame}.png"
    with Image.open(path) as image:
        palette = np.asarray(image)
    mask = np.isin(palette, np.asarray(obj_ids, dtype=palette.dtype))
    return (
        cv2.resize(mask.astype(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST)
        > 0
    )


TASKS = None
TASK_FRAMES = None
FULL_PATHS = None
META = None
ANNOTATIONS = None
MASKS_DIR = None
OLD_RAW = None
NEW_RAW = None
OLD_A = None
OLD_B = None
CHANGED = None
OLD_P1_NONEMPTY = None
NEW_P1_NONEMPTY = None
ALWAYS_NONEMPTY = None
DATASET = None


def _eval_task(ti: int) -> dict:
    task = TASKS[ti]
    video = str(task["video"])
    exp_id = str(task["exp_id"])
    n = int(task["frames"])
    with np.load(FULL_PATHS[ti], allow_pickle=True) as z:
        branches = _unpack(z["masks"]).reshape(n, 4, 96, 96)
    with np.load(MASKS_DIR / f"{ti:04d}.npz", allow_pickle=True) as z:
        always = _unpack(z["always_masks"])
    if len(always) != n:
        raise RuntimeError(("always length", ti, len(always), n))
    obj = META[video]["expressions"][exp_id]["obj_id"]
    obj_ids = [int(obj)] if not isinstance(obj, list) else [int(x) for x in obj]
    frames = META[video]["frames"][:n]
    start = 1 if DATASET == "ytvos" else 0
    values = np.zeros((5, n - start), dtype=np.float64)
    for pos in range(start, n):
        br = branches[pos]
        old_p1 = _selected(br, int(OLD_RAW[ti][pos]))
        new_p1 = _selected(br, int(NEW_RAW[ti][pos]))
        al = always[pos]
        changed = bool(CHANGED[ti][pos])
        old_p2 = al if OLD_A[ti][pos] else (old_p1 | al if OLD_B[ti][pos] else old_p1)
        new_a = (not NEW_P1_NONEMPTY[ti][pos]) and ALWAYS_NONEMPTY[ti][pos]
        b_keep = OLD_B[ti][pos] and NEW_P1_NONEMPTY[ti][pos] and not changed
        conservative = al if new_a else (new_p1 | al if b_keep else new_p1)
        union_changed = new_p1 | al if changed else (al if new_a else (new_p1 | al if b_keep else new_p1))
        gt = _gt96(ANNOTATIONS, video, str(frames[pos]), obj_ids)
        masks = np.stack([old_p1, new_p1, old_p2, conservative, union_changed])
        _, _, jf = score_masks_fast(gt, masks)
        values[:, pos - start] = jf
    return {
        "task": ti,
        "values": values.mean(axis=1),
        "frames": n - start,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "ytvos"), required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--threshold-empty", type=float, default=0.375)
    parser.add_argument("--threshold-nonempty", type=float, default=0.825)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    cfg = CONFIGS[args.dataset]
    candidates = np.load(cfg["candidates"] / "candidates.npz", allow_pickle=True)
    eval_scores = np.load(cfg["candidates"] / "eval.npz", allow_pickle=True)
    old_p1 = np.load(cfg["candidates"] / "old_p1.npz", allow_pickle=True)
    actions = np.load(cfg["report"] / "p2_actions.npz", allow_pickle=True)
    if not (
        np.array_equal(candidates["frame_task"].astype(np.int64), actions["task_id"].astype(np.int64))
        and np.array_equal(candidates["frame_pos"].astype(np.int64), actions["frame_pos"].astype(np.int64))
    ):
        raise RuntimeError("candidate/P2 action ordering mismatch")
    rows = eval_scores["rows"].astype(np.int64)
    n = len(candidates["frame_task"])
    fold_scores = np.full((5, n, 4), np.nan, dtype=np.float32)
    fold_scores[:, rows] = eval_scores["fold_scores"].astype(np.float32)
    if not np.isfinite(fold_scores).all():
        raise RuntimeError("eval score missing frames")
    relative = (fold_scores[:, :, 1:] - fold_scores[:, :, 0:1]).mean(axis=0)
    best = relative.argmax(axis=1)
    best_score = relative[np.arange(n), best]
    base_empty = candidates["static"].astype(np.float32)[:, 0, 0] < 0.5
    thresholds = np.where(base_empty, args.threshold_empty, args.threshold_nonempty)
    proposed = np.where(best_score > thresholds, best + 1, 0).astype(np.int16)
    old_raw_flat = old_p1["raw_code"].astype(np.int16)
    new_raw_flat = old_raw_flat.copy()
    changed_flat = (old_raw_flat == 0) & (proposed != 0)
    new_raw_flat[changed_flat] = proposed[changed_flat]

    global TASKS, TASK_FRAMES, FULL_PATHS, META, ANNOTATIONS, MASKS_DIR
    global OLD_RAW, NEW_RAW, OLD_A, OLD_B, CHANGED, OLD_P1_NONEMPTY, NEW_P1_NONEMPTY
    global ALWAYS_NONEMPTY, DATASET
    DATASET = args.dataset
    TASKS = json.loads(
        (
            DOC_ROOT
            / "reports/p1p2_zero_empty_cross_dataset_v1"
            / args.dataset
            / "main/p1/tasks.json"
        ).read_text()
    )
    TASK_FRAMES = candidates["task_frames"].astype(np.int64)
    FULL_PATHS = [str(x) for x in candidates["task_full_path"].astype(str)]
    META = json.loads(cfg["meta"].read_text())["videos"]
    ANNOTATIONS = cfg["annotations"]
    MASKS_DIR = cfg["report"] / "k8_always/task_masks"
    offsets = np.r_[0, np.cumsum(TASK_FRAMES)]
    OLD_RAW = [
        old_raw_flat[offsets[i] : offsets[i + 1]]
        for i in range(len(TASKS))
    ]
    NEW_RAW = [
        new_raw_flat[offsets[i] : offsets[i + 1]]
        for i in range(len(TASKS))
    ]
    CHANGED = [
        changed_flat[offsets[i] : offsets[i + 1]]
        for i in range(len(TASKS))
    ]
    OLD_A = [
        actions["a_selected"].astype(bool)[offsets[i] : offsets[i + 1]]
        for i in range(len(TASKS))
    ]
    OLD_B = [
        actions["b_selected"].astype(bool)[offsets[i] : offsets[i + 1]]
        for i in range(len(TASKS))
    ]
    # Recompute nonempty flags from old masks and K8 always masks per task.
    OLD_P1_NONEMPTY = []
    NEW_P1_NONEMPTY = []
    ALWAYS_NONEMPTY = []
    for ti in range(len(TASKS)):
        n_fr = int(TASK_FRAMES[ti])
        with np.load(FULL_PATHS[ti], allow_pickle=True) as z:
            branches = _unpack(z["masks"]).reshape(n_fr, 4, 96, 96)
        with np.load(MASKS_DIR / f"{ti:04d}.npz", allow_pickle=True) as z:
            always = _unpack(z["always_masks"])
        OLD_P1_NONEMPTY.append(
            np.asarray([_selected(branches[j], int(OLD_RAW[ti][j])).any() for j in range(n_fr)])
        )
        NEW_P1_NONEMPTY.append(
            np.asarray([_selected(branches[j], int(NEW_RAW[ti][j])).any() for j in range(n_fr)])
        )
        ALWAYS_NONEMPTY.append(always.any(axis=(1, 2)))

    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers), mp_context=context
    ) as pool:
        results = list(pool.map(_eval_task, range(len(TASKS))))
    values = np.stack([r["values"] for r in results], axis=0)
    names = [
        "old_p1",
        "adopted_p1",
        "old_p1_p2",
        "adopted_p1_conservative_p2",
        "adopted_p1_union_all_changed",
    ]
    metrics = {name: float(values[:, i].mean()) for i, name in enumerate(names)}
    metrics["changed_frames"] = int(changed_flat.sum())
    metrics["changed_rate"] = float(changed_flat.mean())
    metrics["delta_adopted_p1_vs_old_p1"] = metrics["adopted_p1"] - metrics["old_p1"]
    metrics["delta_union_vs_old_p1_p2"] = (
        metrics["adopted_p1_union_all_changed"] - metrics["old_p1_p2"]
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.dataset}_exact96_report.json").write_text(
        json.dumps(metrics, indent=2) + "\n"
    )
    np.savez_compressed(
        args.out_dir / f"{args.dataset}_task_scores.npz",
        names=np.asarray(names),
        task_values=values.astype(np.float32),
        changed_task=np.asarray([int(CHANGED[i].sum()) for i in range(len(TASKS))]),
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
