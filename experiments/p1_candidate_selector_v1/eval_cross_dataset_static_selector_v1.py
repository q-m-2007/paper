#!/usr/bin/env python3
"""Replay the frozen static P1 candidate switch model on DAVIS/YTVOS."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image


ROOT = Path("/mnt/data0/qiaomai/Documents")
SUPPORT = ROOT / "reports/p2_tlm_mvp_v1"
if str(SUPPORT) not in sys.path:
    sys.path.insert(0, str(SUPPORT))
from build_branch_verifier_data import _branch_static_features  # noqa: E402
from tlm_common import unit_rows  # noqa: E402


MODEL_PATH = (
    ROOT
    / "reports/p1_candidate_selector_v1/results/"
    "base_switch_static_train529_v1/base_switch_ranker.joblib"
)

REPORT_ROOTS = {
    "davis": ROOT / "reports/p1p2_zero_empty_cross_dataset_v1/davis/main/p1",
    "ytvos": ROOT / "reports/p1p2_zero_empty_cross_dataset_v1/ytvos/main/p1",
}
DATA_ROOTS = {
    "davis": ROOT / "data/ref-davis",
    "ytvos": ROOT / "data/ref-youtube-vos-1fps",
}
META_PATHS = {
    "davis": (
        ROOT / "data/ref-davis/meta_expressions/valid/meta_expressions.json"
    ),
    "ytvos": (
        ROOT
        / "data/ref-youtube-vos-1fps/meta_expressions/valid/"
        "meta_expressions.json"
    ),
}
ANNOTATION_ROOTS = {
    "davis": ROOT / "data/ref-davis/valid/Annotations",
    "ytvos": ROOT / "data/ref-youtube-vos/valid/Annotations",
}


def _fast_jf(gt: np.ndarray, pred: np.ndarray) -> float:
    gt = gt.astype(bool)
    pred = pred.astype(bool)
    inter = np.count_nonzero(gt & pred)
    union = np.count_nonzero(gt | pred)
    j = float(inter / union) if union else 1.0

    def boundary(mask):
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

    def dilate(mask):
        pad = np.pad(mask, 1)
        out = np.zeros_like(mask)
        h, w = mask.shape
        for dy in range(3):
            for dx in range(3):
                out |= pad[dy : dy + h, dx : dx + w]
        return out

    bg, bp = boundary(gt), boundary(pred)
    dg, dp = dilate(bg), dilate(bp)
    bg_n = int(bg.sum())
    bp_n = int(bp.sum())
    precision = int((bp & dg).sum()) / max(bp_n, 1)
    recall = int((bg & dp).sum()) / max(bg_n, 1)
    f = (
        2 * precision * recall / max(precision + recall, 1e-8)
        if bg_n or bp_n
        else 1.0
    )
    return float(50.0 * (j + f))


def _gt96(
    dataset: str,
    meta: dict,
    mask_dict: dict,
    video: str,
    exp_id: str,
    frame_name: str,
    position: int,
) -> np.ndarray:
    expression = meta[video]["expressions"][exp_id]
    if dataset == "davis":
        obj = expression["obj_id"]
        obj_ids = [int(obj)] if not isinstance(obj, list) else [int(x) for x in obj]
        path = ANNOTATION_ROOTS[dataset] / video / f"{frame_name}.png"
        with Image.open(path) as image:
            palette = np.asarray(image)
        mask = np.isin(palette, np.asarray(obj_ids, dtype=palette.dtype))
    else:
        obj_ids = [int(x) for x in expression["obj_id"]]
        path = ANNOTATION_ROOTS[dataset] / video / f"{frame_name}.png"
        with Image.open(path) as image:
            palette = np.asarray(image)
        mask = np.isin(palette, np.asarray(obj_ids, dtype=palette.dtype))
    return (
        cv2.resize(
            mask.astype(np.uint8),
            (96, 96),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )


def _unpack_masks(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed.astype(np.uint8), axis=-1)[
        ..., :96
    ].astype(bool)


def _code_map(decisions: np.lib.npyio.NpzFile) -> dict[tuple[int, int], int]:
    output = {}
    meta = decisions["meta"]
    combined = decisions["combined"]
    for row, (task_id, block, count) in enumerate(meta):
        for offset in range(int(count)):
            output[(int(task_id), int(block) * 8 + offset)] = int(
                combined[row, offset]
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("davis", "ytvos"), required=True)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise ValueError("invalid shard")
    if args.max_tasks > 0:
        task_limit = args.max_tasks
    else:
        task_limit = None

    root = REPORT_ROOTS[args.dataset]
    tasks = json.loads((root / "tasks.json").read_text())
    meta = json.loads(META_PATHS[args.dataset].read_text())["videos"]
    decisions = np.load(root / "decisions.npz", allow_pickle=True)
    codes = _code_map(decisions)
    model_bundle = joblib.load(args.model)
    feature_names = [str(x) for x in model_bundle["features"]]
    scaler = model_bundle["scaler"]
    model = model_bundle["model"]
    threshold = float(
        json.loads((args.model.parent / "report.json").read_text())[
            "selected_threshold"
        ]
    )
    indexed_tasks = list(enumerate(tasks))
    if args.shard_count > 1:
        indexed_tasks = indexed_tasks[
            args.shard_index :: args.shard_count
        ]
    if task_limit is not None:
        indexed_tasks = indexed_tasks[:task_limit]

    started = time.monotonic()
    records = []
    task_contrib = np.zeros(len(indexed_tasks), dtype=np.float64)
    base_frames = 0
    score_max = []
    for local_index, (task_index, task) in enumerate(indexed_tasks):
        video = str(task["video"])
        exp_id = str(task.get("source_exp_id", task["exp_id"]))
        n_frames = int(task["frames"])
        from_path = Path(task["full_path"])
        with np.load(from_path, allow_pickle=True) as z:
            masks = _unpack_masks(z["masks"])  # [T,4,96,96]
            identity = unit_rows(z["identity"].astype(np.float32))
            quality = np.nan_to_num(z["quality"].astype(np.float32))
            clip = np.nan_to_num(z["clip"].astype(np.float32))
            boxes = np.nan_to_num(z["boxes"].astype(np.float32))
        frame_names = meta[video]["frames"][:n_frames]
        for pos in range(n_frames):
            if codes.get((task_index, pos), 0) != 0:
                continue
            if args.dataset == "ytvos" and pos == 0:
                continue
            raw_values, raw_names = _branch_static_features(
                masks[pos],
                identity[pos],
                quality[pos],
                clip[pos],
                boxes[pos],
                -1,
            )
            name_to_index = {name: i for i, name in enumerate(raw_names)}
            candidate_features = np.stack(
                [
                    raw_values[branch, name_to_index[name]]
                    for branch in range(4)
                    for name in feature_names
                ],
                axis=0,
            ).reshape(4, len(feature_names))
            diff = (
                candidate_features[1:] - candidate_features[0:1]
            ).reshape(3, -1)
            scores = model.decision_function(scaler.transform(diff))
            base_frames += 1
            score_max.append(float(scores.max()))
            best = int(np.argmax(scores)) + 1 if float(scores.max()) >= threshold else 0
            if best == 0:
                continue
            gt = _gt96(
                args.dataset,
                meta,
                {},
                video,
                exp_id,
                frame_names[pos],
                pos,
            )
            branch_jf = [
                _fast_jf(gt, masks[pos, branch])
                for branch in range(4)
            ]
            records.append(
                {
                    "local_task": int(local_index),
                    "task": int(task_index),
                    "pos": pos,
                    "best": best,
                    "branch_jf": branch_jf,
                    "selected_jf": float(branch_jf[best]),
                    "base_jf": float(branch_jf[0]),
                    "score_margin": float(scores.max()),
                }
            )
            task_contrib[local_index] += (
                float(branch_jf[best] - branch_jf[0])
                / max(
                    n_frames - (1 if args.dataset == "ytvos" else 0),
                    1,
                )
            )
        if (local_index + 1) % 20 == 0 or local_index + 1 == len(indexed_tasks):
            print(
                json.dumps(
                    {
                        "stage": "progress",
                        "dataset": args.dataset,
                        "done": local_index + 1,
                        "total": len(indexed_tasks),
                        "triggered_frames": len(records),
                        "elapsed_s": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )

    payload = {
        "dataset": args.dataset,
        "tasks_processed": len(indexed_tasks),
        "base_frames": base_frames,
        "threshold": threshold,
        "score_max_quantiles": np.quantile(
            np.asarray(score_max),
            [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0],
        ).tolist()
        if score_max
        else [],
        "triggered_frames": len(records),
        "mean_delta_local": float(task_contrib.mean())
        if len(task_contrib)
        else 0.0,
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
