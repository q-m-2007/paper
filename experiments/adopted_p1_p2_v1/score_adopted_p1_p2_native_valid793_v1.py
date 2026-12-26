#!/usr/bin/env python3
"""Score adopted P1 and conservative P2 replay at native valid793 resolution."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco_mask
from skimage.morphology import disk

DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
P2_ROOT = DOC_ROOT / "reports/p2_identity_metric_v1"
SAMWISE = DOC_ROOT / "code/SAMWISE"
if str(SAMWISE) not in sys.path:
    sys.path.insert(0, str(SAMWISE))
from tools.metrics import _seg2bmap  # noqa: E402


def _raw_by_key(decisions_path: Path) -> dict[tuple[str, str], np.ndarray]:
    with np.load(decisions_path, allow_pickle=True) as z:
        meta = z["meta"].astype(np.int64)
        keys = z["keys"].astype(str)
        raw = z["raw"].astype(np.int16)
    out = {}
    for j, (video, exp) in enumerate(keys.tolist()):
        rows = np.flatnonzero(meta[:, 0] == j)
        rows = rows[np.argsort(meta[rows, 1])]
        parts = [raw[row, : int(meta[row, 2])] for row in rows.tolist()]
        out[(str(video), str(exp))] = np.concatenate(parts)
    return out


def _selected(raw: np.ndarray, code: int) -> np.ndarray:
    if code == 0:
        return raw[0]
    if 1 <= code <= 3:
        return raw[code]
    if code == 4:
        return raw[0] | raw[1]
    if code == 6:
        return raw.any(axis=0)
    raise ValueError(("unexpected raw_code", code))


def _decode_branches(codes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    decoded = coco_mask.decode(
        [{"size": list(shape), "counts": bytes(code)} for code in codes]
    )
    if decoded.ndim == 2:
        decoded = decoded[..., None]
    return decoded.transpose(2, 0, 1).astype(bool)


def _gt_native(
    mask_dict: dict,
    anno_ids: list[str],
    pos: int,
    shape: tuple[int, int],
) -> np.ndarray:
    gt = np.zeros(shape, dtype=bool)
    for anno in anno_ids:
        seq = mask_dict.get(str(anno))
        if not isinstance(seq, list) or pos >= len(seq):
            continue
        rle = seq[pos]
        if rle is not None:
            gt |= coco_mask.decode(rle).astype(bool)
    return gt


def _score_native(
    pred: np.ndarray,
    gt: np.ndarray,
    gt_b: np.ndarray,
    gt_dil: np.ndarray,
    n_gt: int,
    disk_kernel: np.ndarray,
) -> float:
    inter = int((pred & gt).sum())
    union = int((pred | gt).sum())
    j = 1.0 if union == 0 else float(inter) / float(union)
    fg_b = _seg2bmap(pred).astype(bool)
    n_fg = int(fg_b.sum())
    if n_fg == 0 and n_gt > 0:
        precision, recall = 1.0, 0.0
    elif n_fg > 0 and n_gt == 0:
        precision, recall = 0.0, 1.0
    elif n_fg == 0 and n_gt == 0:
        precision, recall = 1.0, 1.0
    else:
        fg_dil = cv2.dilate(
            fg_b.astype(np.uint8), disk_kernel
        ).astype(bool)
        precision = float((fg_b & gt_dil).sum()) / float(n_fg)
        recall = float((gt_b & fg_dil).sum()) / float(n_gt)
    denom = precision + recall
    f = 0.0 if denom == 0.0 else 2.0 * precision * recall / denom
    return 50.0 * (j + f)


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
    parser.add_argument("--adopted-p1", type=Path, required=True)
    parser.add_argument("--p2-replay", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--verify-sample", type=int, default=50)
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
    per_frame = np.load(
        DOC_ROOT
        / "reports/p3_r12_native_j5_valid793/per_frame_native_exact96_v1.npz",
        allow_pickle=True,
    )
    task = per_frame["task"].astype(np.int64)
    pos = per_frame["frame_pos"].astype(np.int64)
    native_jf = per_frame["native_JF"].astype(np.float64)
    exact96_jf = per_frame["exact96_JF"].astype(np.float64)
    old_p2_action = per_frame["p2_action"].astype(np.int8)

    pool = np.load(
        P2_ROOT
        / "valid793_counterfactual_base_v2/features_v1/pool.npz",
        allow_pickle=True,
    )
    if not (
        np.array_equal(task, pool["frame_task"].astype(np.int64))
        and np.array_equal(pos, pool["frame_pos"].astype(np.int64))
    ):
        raise RuntimeError("pool/per-frame ordering mismatch")
    old_raw = pool["raw_code"].astype(np.int16)

    raw_by_key = _raw_by_key(args.adopted_p1 / "decisions.npz")
    new_raw = np.zeros_like(old_raw)
    for ti, item in enumerate(tasks):
        key = (str(item["video"]), str(item["exp_id"]))
        if key not in raw_by_key:
            raise RuntimeError(("missing adopted P1 task", key))
        rows = np.flatnonzero(task == ti)
        rows = rows[np.argsort(pos[rows])]
        values = raw_by_key[key]
        if len(rows) != len(values):
            raise RuntimeError(("task frame mismatch", ti, len(rows), len(values)))
        new_raw[rows] = values
    changed = new_raw != old_raw
    if np.any(old_raw[changed] != 0) or np.any(new_raw[changed] == 0):
        raise RuntimeError("unexpected adopted P1 transition")

    replay = np.load(
        args.p2_replay / "valid793_frame_deltas.npz",
        allow_pickle=True,
    )
    if not (
        np.array_equal(task, replay["task_id"].astype(np.int64))
        and np.array_equal(pos, replay["frame_pos"].astype(np.int64))
    ):
        raise RuntimeError("P2 replay/per-frame ordering mismatch")
    new_p1_nonempty = replay["p1_nonempty"].astype(bool)
    always_nonempty = replay["always_nonempty"].astype(bool)
    old_fd = np.load(
        P2_ROOT / "supported_always_policy_v1/valid_frame_deltas.npz",
        allow_pickle=True,
    )
    old_b_selected = old_fd["b_selected"].astype(bool)

    info = json.loads(
        (
            DOC_ROOT / "data/MeViS_v1/valid_u/meta_expressions.json"
        ).read_text()
    )["videos"]
    mask_dict = json.loads(
        (DOC_ROOT / "data/MeViS_v1/valid_u/mask_dict.json").read_text()
    )

    new_p1_native = native_jf[:, 1].copy()
    changed_rows = np.flatnonzero(changed)
    for ti in np.unique(task[changed_rows]).tolist():
        item = tasks[int(ti)]
        video = str(item["video"])
        exp_id = str(item["exp_id"])
        anno_ids = [
            str(v)
            for v in info[video]["expressions"][exp_id]["anno_id"]
        ]
        full_path = Path(str(item["full_path"]))
        if not full_path.is_absolute():
            full_path = DOC_ROOT / full_path
        with np.load(full_path, allow_pickle=True) as z:
            rle = z["rle"]
            shape = tuple(int(v) for v in z["shape"].tolist())
        bound_pix = int(
            math.ceil(0.008 * float(np.linalg.norm(shape)))
        )
        disk_kernel = disk(bound_pix).astype(np.uint8)
        rows = changed_rows[task[changed_rows] == ti]
        for row in rows.tolist():
            p = int(pos[row])
            branches = _decode_branches(rle[p], shape)
            pred = _selected(branches, int(new_raw[row]))
            gt = _gt_native(mask_dict, anno_ids, p, shape)
            gt_b = _seg2bmap(gt).astype(bool)
            gt_dil = cv2.dilate(
                gt_b.astype(np.uint8), disk_kernel
            ).astype(bool)
            new_p1_native[row] = _score_native(
                pred, gt, gt_b, gt_dil, int(gt_b.sum()), disk_kernel
            )

    # Sanity check: old P1 scoring should reproduce the cached native column
    # on unchanged frames.
    unchanged = np.flatnonzero(~changed)
    rng = np.random.default_rng(20261226)
    sample_rows = rng.choice(
        unchanged,
        size=min(args.verify_sample, len(unchanged)),
        replace=False,
    )
    cache: dict[int, tuple[np.ndarray, tuple[int, int], np.ndarray, dict]] = {}
    max_err = 0.0
    for row in sample_rows.tolist():
        ti = int(task[row])
        item = tasks[ti]
        video = str(item["video"])
        exp_id = str(item["exp_id"])
        if ti not in cache:
            full_path = Path(str(item["full_path"]))
            if not full_path.is_absolute():
                full_path = DOC_ROOT / full_path
            with np.load(full_path, allow_pickle=True) as z:
                rle = z["rle"]
                shape = tuple(int(v) for v in z["shape"].tolist())
            bound_pix = int(
                math.ceil(0.008 * float(np.linalg.norm(shape)))
            )
            disk_kernel = disk(bound_pix).astype(np.uint8)
            anno_ids = [
                str(v)
                for v in info[video]["expressions"][exp_id]["anno_id"]
            ]
            cache[ti] = (rle, shape, disk_kernel, {"anno_ids": anno_ids})
        rle, shape, disk_kernel, extra = cache[ti]
        p = int(pos[row])
        branches = _decode_branches(rle[p], shape)
        pred = _selected(branches, int(old_raw[row]))
        gt = _gt_native(mask_dict, extra["anno_ids"], p, shape)
        gt_b = _seg2bmap(gt).astype(bool)
        gt_dil = cv2.dilate(
            gt_b.astype(np.uint8), disk_kernel
        ).astype(bool)
        score = _score_native(
            pred, gt, gt_b, gt_dil, int(gt_b.sum()), disk_kernel
        )
        max_err = max(max_err, abs(score - float(native_jf[row, 1])))
    if max_err > 1e-3:
        raise RuntimeError(("native verification failed", max_err))

    old_p1 = native_jf[:, 1]
    old_p2 = native_jf[:, 2]
    old_a = (~old_fd["p1_nonempty"].astype(bool)) & old_fd[
        "always_nonempty"
    ].astype(bool)
    new_a = (~new_p1_nonempty) & always_nonempty
    b_keep_exact = old_b_selected & new_p1_nonempty & (~changed)
    b_keep_all = old_b_selected & new_p1_nonempty
    if np.any(new_a & (old_p2_action == 0)):
        raise RuntimeError("new A frame lacks cached native P2 mask score")
    if np.any(b_keep_exact & (old_p2_action != 2)):
        raise RuntimeError("old B selected frame lacks cached native P2 mask score")

    new_p1_plus_a = np.where(new_a, old_p2, new_p1_native)
    new_p1_plus_b_keep = np.where(b_keep_exact, old_p2, new_p1_native)
    new_p1_plus_conservative = np.where(
        new_a | b_keep_exact, old_p2, new_p1_native
    )
    new_p1_plus_b_all_approx = np.where(
        new_a | b_keep_all, old_p2, new_p1_native
    )

    report = {
        "version": "adopted_p1_valid793_p2_native_score_v1",
        "protocol": "native-resolution expression macro; conservative P2 uses A_always subset and old B selections only where adopted P1 did not change; old B scores are not retrained",
        "changed_frames": int(changed.sum()),
        "native_verify_sample_max_abs_err": float(max_err),
        "old_p1_native": _macro(old_p1, task, task_frames),
        "adopted_p1_native": _macro(new_p1_native, task, task_frames),
        "old_p1_p2_native": _macro(old_p2, task, task_frames),
        "adopted_p1_plus_A_always": _macro(
            new_p1_plus_a, task, task_frames
        ),
        "adopted_p1_plus_B_kept_unchanged_p1": _macro(
            new_p1_plus_b_keep, task, task_frames
        ),
        "adopted_p1_plus_conservative_p2": _macro(
            new_p1_plus_conservative, task, task_frames
        ),
        "adopted_p1_plus_B_all_old_selected_approx": _macro(
            new_p1_plus_b_all_approx, task, task_frames
        ),
        "delta_adopted_p1_vs_old_p1": float(
            _macro(new_p1_native, task, task_frames)
            - _macro(old_p1, task, task_frames)
        ),
        "delta_adopted_p1_conservative_p2_vs_old_p1_p2": float(
            _macro(new_p1_plus_conservative, task, task_frames)
            - _macro(old_p2, task, task_frames)
        ),
        "counts": {
            "new_A_frames": int(new_a.sum()),
            "old_B_kept_unchanged_p1": int(b_keep_exact.sum()),
            "old_B_changed_p1_excluded": int(
                (old_b_selected & new_p1_nonempty & changed).sum()
            ),
        },
        "exact96_reference": {
            "adopted_p1": 62.29475012937395,
            "adopted_p1_plus_A_always": 62.41028812781942,
            "adopted_p1_plus_old_B_union": 62.93411863047784,
            "old_p1": _macro(exact96_jf[:, 1], task, task_frames),
            "old_p1_p2": _macro(exact96_jf[:, 2], task, task_frames),
        },
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "native_score_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    np.savez_compressed(
        args.out_dir / "native_frame_scores.npz",
        task=task.astype(np.int32),
        frame_pos=pos.astype(np.int32),
        old_raw=old_raw.astype(np.int16),
        new_raw=new_raw.astype(np.int16),
        changed=changed,
        new_p1_nonempty=new_p1_nonempty,
        always_nonempty=always_nonempty,
        new_a=new_a,
        b_keep_exact=b_keep_exact,
        new_p1_native=new_p1_native.astype(np.float32),
        new_p1_plus_a=new_p1_plus_a.astype(np.float32),
        new_p1_plus_b_keep=new_p1_plus_b_keep.astype(np.float32),
        new_p1_plus_conservative=new_p1_plus_conservative.astype(np.float32),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
