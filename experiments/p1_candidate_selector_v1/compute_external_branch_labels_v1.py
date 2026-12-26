#!/usr/bin/env python3
"""Compute exact-96 J/F labels for external frozen-P1 branch caches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
EXTERNAL = (
    DOC_ROOT
    / "reports/p1_candidate_selector_v1/external_branch_pool_v1"
)
VIEWS = (
    DOC_ROOT
    / "reports/p1_candidate_selector_v1/external_train_views_v1"
)
DATASETS = {
    "davis": {
        "view": VIEWS / "davis_train_view",
        "pool": EXTERNAL / "davis",
        "annotations": DOC_ROOT / "data/ref-davis/train/Annotations",
    },
    "ytvos": {
        "view": VIEWS / "ytvos_train_view",
        "pool": EXTERNAL / "ytvos",
        "annotations": (
            DOC_ROOT / "data/youtube-vos-2019/train/Annotations"
        ),
    },
}


def _unpack(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed.astype(np.uint8), axis=-1)[
        ..., :96
    ].astype(bool)


def _jf(gt: np.ndarray, pred: np.ndarray) -> tuple[float, float, float]:
    gt = np.asarray(gt, dtype=bool)
    pred = np.asarray(pred, dtype=bool)
    inter = int(np.count_nonzero(gt & pred))
    union = int(np.count_nonzero(gt | pred))
    j = float(inter / union) if union else 1.0

    def boundary(mask: np.ndarray) -> np.ndarray:
        pad = np.pad(mask, 1)
        core = pad[1:-1, 1:-1]
        eroded = (
            core
            & pad[:-2, 1:-1]
            & pad[2:, 1:-1]
            & pad[1:-1, :-2]
            & pad[1:-1, 2:]
        )
        return core & ~eroded

    def dilate(mask: np.ndarray) -> np.ndarray:
        pad = np.pad(mask, 1)
        out = np.zeros_like(mask)
        h, w = mask.shape
        for dy in range(3):
            for dx in range(3):
                out |= pad[dy : dy + h, dx : dx + w]
        return out

    bg, bp = boundary(gt), boundary(pred)
    dg, dp = dilate(bg), dilate(bp)
    bg_n, bp_n = int(bg.sum()), int(bp.sum())
    precision = (
        float(np.count_nonzero(bp & dg)) / bp_n
        if bp_n
        else (1.0 if bg_n == 0 else 0.0)
    )
    recall = (
        float(np.count_nonzero(bg & dp)) / bg_n
        if bg_n
        else (1.0 if bp_n == 0 else 0.0)
    )
    denom = precision + recall
    f = float(2.0 * precision * recall / denom) if denom else 0.0
    return j, f, float(50.0 * (j + f))


def _gt96(
    annotation_path: Path,
    mask_values: list[int],
) -> np.ndarray:
    with Image.open(annotation_path) as image:
        values = np.asarray(image)
    mask = np.isin(values, np.asarray(mask_values, dtype=values.dtype))
    return (
        cv2.resize(
            mask.astype(np.uint8),
            (96, 96),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=("davis", "ytvos", "both"), default="both"
    )
    parser.add_argument("--limit-per-dataset", type=int, default=0)
    args = parser.parse_args()
    names = ("davis", "ytvos") if args.dataset == "both" else (args.dataset,)
    cv2.setNumThreads(1)

    for name in names:
        spec = DATASETS[name]
        view = spec["view"]
        pool = spec["pool"]
        tasks = json.loads((view / "tasks.json").read_text())
        meta = json.loads(
            (view / "meta_expressions.json").read_text()
        )["videos"]
        out = pool / "labels"
        out.mkdir(parents=True, exist_ok=True)
        records = []
        missing = []
        frame_count = 0
        branch_values = []
        gt_values = []
        good_values = []
        for index, task in enumerate(tasks):
            if args.limit_per_dataset and index >= args.limit_per_dataset:
                break
            video = str(task["video"])
            exp_id = str(task["exp_id"])
            stem = f"{video}_{exp_id}"
            full_path = pool / "shared/full" / f"{stem}.npz"
            if not full_path.exists():
                missing.append(stem)
                continue
            with np.load(full_path, allow_pickle=True) as z:
                masks = _unpack(z["masks"])
                n = len(masks)
            frames = list(meta[video]["frames"])
            if len(frames) < n:
                raise RuntimeError(("frame mismatch", stem, len(frames), n))
            ann_dir = spec["annotations"] / video
            mask_values = [
                int(task["mask_value"])
                if "mask_value" in task
                else int(x)
                for x in task["anno_id"]
            ]
            j = np.zeros((n, 4), dtype=np.float32)
            f = np.zeros((n, 4), dtype=np.float32)
            jf = np.zeros((n, 4), dtype=np.float32)
            gt_present = np.zeros(n, dtype=bool)
            for pos in range(n):
                ann_path = ann_dir / f"{frames[pos]}.png"
                if not ann_path.exists():
                    raise FileNotFoundError(ann_path)
                gt = _gt96(ann_path, mask_values)
                gt_present[pos] = bool(gt.any())
                for branch in range(4):
                    j[pos, branch], f[pos, branch], jf[
                        pos, branch
                    ] = _jf(gt, masks[pos, branch])
            labels_path = out / f"{stem}.npz"
            np.savez_compressed(
                labels_path,
                branch_j= j.astype(np.float16),
                branch_f=f.astype(np.float16),
                branch_jf=jf.astype(np.float16),
                gt_present=gt_present,
            )
            frame_count += n
            branch_values.append(jf)
            gt_values.append(gt_present)
            good_values.append(jf >= 50.0)
            records.append(
                {
                    "dataset": name,
                    "task_id": str(task["task_id"]),
                    "video": video,
                    "exp_id": exp_id,
                    "split": str(task["split"]),
                    "fold": int(task["fold"]),
                    "frames": int(n),
                    "full_path": str(full_path),
                    "labels_path": str(labels_path),
                }
            )
            if (len(records) % 20 == 0) or index + 1 == len(tasks):
                print(
                    json.dumps(
                        {
                            "dataset": name,
                            "labeled_tasks": len(records),
                            "labeled_frames": frame_count,
                        }
                    ),
                    flush=True,
                )
        if branch_values:
            jf_all = np.concatenate(branch_values, axis=0)
            gt_all = np.concatenate(gt_values, axis=0)
            good_all = np.concatenate(good_values, axis=0)
            stats = {
                "branch_jf_mean": float(jf_all.mean()),
                "branch_nonempty_rate": float(
                    np.mean(jf_all > 0.0)
                ),
                "good_branch_rate": float(good_all.mean()),
                "gt_present_rate": float(gt_all.mean()),
                "per_branch_mean_jf": jf_all.mean(0).tolist(),
                "per_branch_good_rate": good_all.mean(0).tolist(),
            }
        else:
            stats = {}
        summary = {
            "dataset": name,
            "tasks_requested": len(tasks),
            "tasks_labeled": len(records),
            "tasks_missing_full": missing,
            "frames_labeled": frame_count,
            "stats": stats,
            "records": records,
        }
        (pool / "labels_manifest.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(
            json.dumps(
                {k: v for k, v in summary.items() if k != "records"},
                indent=2,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
