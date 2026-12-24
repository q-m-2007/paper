"""Exact native valid793 replay of P2-A gate followed by frozen rescue."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from pycocotools import mask as coco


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
    matched = [
        branches[i]
        for i in (2, 3)
        if branches[i].any() and iou(fresh, branches[i]) >= 0.5
    ]
    if not matched:
        return None
    out = fresh.copy()
    for box in matched:
        out |= box
    return out


def union(first, second):
    if first is None:
        return None if second is None else second.copy()
    if second is None:
        return first.copy()
    return first | second


def rescue(swint, swinb, shape):
    pair = union(box_pair(swint), box_pair(swinb))
    if pair is not None:
        if pair.sum() / pair.size < 0.001:
            return np.zeros(shape, dtype=bool)
        return pair
    fresh = union(fresh_consensus(swint), fresh_consensus(swinb))
    if fresh is None or fresh.sum() / fresh.size < 0.001:
        return np.zeros(shape, dtype=bool)
    return fresh


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents")
    )
    ap.add_argument("--gate", type=Path, required=True)
    ap.add_argument("--b-gate", type=Path, default=None)
    ap.add_argument("--feature-views", type=Path, required=True)
    ap.add_argument("--frame-deltas", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--k8-native", type=Path, required=True)
    ap.add_argument("--swinb-full", type=Path, required=True)
    ap.add_argument(
        "--current-native-rescue-total", type=float, default=61.515401846600675
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root = args.root
    sys.path.insert(0, str(root / "code/SAMWISE"))
    from tools.metrics import db_eval_boundary, db_eval_iou

    bundle = joblib.load(args.gate)
    fv = np.load(args.feature_views, allow_pickle=True)
    names = [str(x) for x in fv["feature_names_semantic_b_clip"]]
    index = [names.index(x) for x in bundle["common_features"]]
    p1_ne = fv["p1_nonempty"].astype(bool)
    always_ne = fv["always_nonempty"].astype(bool)
    a_selected = (~p1_ne) & always_ne
    a_rows = np.flatnonzero(a_selected)
    pred = bundle["model"].predict(
        fv["x_semantic_b_clip"][a_rows][:, index].astype(np.float32)
    )
    keep = pred >= float(bundle["threshold"])
    a_keep = np.zeros(len(a_selected), dtype=bool)
    a_keep[a_rows[keep]] = True
    rejected = np.flatnonzero(a_selected & ~a_keep)

    rejected_b = np.zeros(len(a_selected), dtype=bool)
    if args.b_gate is not None:
        bundle_b = joblib.load(args.b_gate)
        fd_for_b = np.load(args.frame_deltas, allow_pickle=True)
        b_selected = fd_for_b["b_selected"].astype(bool)
        b_rows = np.flatnonzero(b_selected)
        pred_b = bundle_b["model"].predict(
            fv["x_semantic_b_clip"][b_rows][
                :,
                [
                    names.index(x)
                    for x in bundle_b["common_features"]
                ],
            ].astype(np.float32)
        )
        b_keep = np.zeros(len(b_selected), dtype=bool)
        b_keep[b_rows[pred_b >= float(bundle_b["threshold"])]] = True
        rejected_b = b_selected & ~b_keep

    fd = np.load(args.frame_deltas, allow_pickle=True)
    task_id = fd["task_id"].astype(np.int64)
    frame_pos = fd["frame_pos"].astype(np.int64)
    rejected_by_task: dict[int, set[int]] = {}
    for row in rejected:
        rejected_by_task.setdefault(int(task_id[row]), set()).add(
            int(frame_pos[row])
        )
    rejected_b_by_task: dict[int, set[int]] = {}
    for row in np.flatnonzero(rejected_b):
        rejected_b_by_task.setdefault(int(task_id[row]), set()).add(
            int(frame_pos[row])
        )

    tasks = json.loads(args.tasks.read_text())
    data_root = root / "data/MeViS_v1/valid_u"
    meta = json.loads(
        (data_root / "meta_expressions.json").read_text()
    )["videos"]
    mask_dict = json.loads((data_root / "mask_dict.json").read_text())

    def score_mask(gt, pred_mask):
        if not gt.any() and not pred_mask.any():
            return 100.0
        if not gt.any() or not pred_mask.any():
            return 0.0
        with np.errstate(invalid="ignore", divide="ignore"):
            return float(
                50.0
                * (
                    db_eval_iou(gt[None], pred_mask[None])[0]
                    + db_eval_boundary(gt[None], pred_mask[None])[0]
                )
            )

    task_changes = np.zeros(len(tasks), dtype=np.float64)
    rescued = 0
    still_empty = 0
    for ti in sorted(set(rejected_by_task) | set(rejected_b_by_task)):
        positions = rejected_by_task.get(ti, set())
        b_positions = rejected_b_by_task.get(ti, set())
        task = tasks[ti]
        video, exp_id = str(task["video"]), str(task["exp_id"])
        n_frames = int(task["frames"])
        anno_ids = [
            str(x)
            for x in meta[video]["expressions"][exp_id]["anno_id"]
        ]
        k8_path = args.k8_native / f"{ti:04d}.npz"
        if not k8_path.exists():
            raise RuntimeError(("missing native K8 task", ti))
        with np.load(k8_path, allow_pickle=True) as z:
            k8_pos = z["frame_pos"].astype(np.int64)
            p2_jf = 50.0 * (
                z["p2_j"].astype(np.float64)
                + z["p2_f"].astype(np.float64)
            )
            old_by_pos = {
                int(pos): float(score)
                for pos, score in zip(k8_pos, p2_jf)
            }
            p1_jf = 50.0 * (
                z["p1_j"].astype(np.float64)
                + z["p1_f"].astype(np.float64)
            )
            p1_by_pos = {
                int(pos): float(score)
                for pos, score in zip(k8_pos, p1_jf)
            }
        full_path = Path(str(task["full_path"]))
        if not full_path.is_absolute():
            full_path = root / full_path
        with np.load(full_path, allow_pickle=True) as z:
            shape = tuple(int(v) for v in z["shape"].tolist())
            swint_rle = z["rle"]
        with np.load(
            args.swinb_full / f"{video}_{exp_id}.npz",
            allow_pickle=True,
        ) as z:
            swinb_rle = z["rle"]

        delta_sum = 0.0
        for pos in sorted(b_positions):
            delta_sum += p1_by_pos[pos] - old_by_pos[pos]
        for pos in sorted(positions):
            swint = np.stack(
                [decode(swint_rle[pos, i], shape) for i in range(4)]
            )
            swinb = np.stack(
                [decode(swinb_rle[pos, i], shape) for i in range(4)]
            )
            final = rescue(swint, swinb, shape)
            if final.any():
                rescued += 1
            else:
                still_empty += 1
            gt = np.zeros(shape, dtype=bool)
            for anno in anno_ids:
                seq = mask_dict[anno]
                if pos < len(seq) and seq[pos] is not None:
                    gt |= coco.decode(seq[pos]).astype(bool)
            new_score = score_mask(gt, final)
            old_score = old_by_pos[pos]
            delta_sum += new_score - old_score
        task_changes[ti] = delta_sum / n_frames

    mean_change = float(task_changes.mean())
    report = {
        "version": "mevis_valid793_native_p2a_gate_rescue_v1",
        "rejected_a_frames": int(len(rejected)),
        "rejected_b_frames": int(rejected_b.sum()),
        "rescued_rejected_frames": rescued,
        "still_empty_rejected_frames": still_empty,
        "mean_native_change_vs_current_rescue_total": mean_change,
        "final_native_total": float(
            args.current_native_rescue_total + mean_change
        ),
        "passes_61": bool(
            args.current_native_rescue_total + mean_change >= 61.0
        ),
        "current_native_total": float(args.current_native_rescue_total),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
