#!/usr/bin/env python3
"""Recompute old P1 actions and J&F on the strict train529 candidate rows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as coco


DOC = Path("/mnt/data0/qiaomai/Documents")
OLD_ROOT = DOC / "reports/p1_rgle_v11/out/d17_baseline"
META_PATH = DOC / "data/MeViS_v1/train/meta_expressions.json"
MASK_PATH = DOC / "data/MeViS_v1/train/mask_dict.json"


def _unpack(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed.astype(np.uint8), axis=-1)[
        ..., :96
    ].astype(bool)


def _jf(gt: np.ndarray, pred: np.ndarray) -> float:
    inter = int(np.count_nonzero(gt & pred))
    union = int(np.count_nonzero(gt | pred))
    j = 1.0 if union == 0 else inter / union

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
    precision = (
        int((bp & dg).sum()) / int(bp.sum())
        if bp.any()
        else (1.0 if not bg.any() else 0.0)
    )
    recall = (
        int((bg & dp).sum()) / int(bg.sum())
        if bg.any()
        else (1.0 if not bp.any() else 0.0)
    )
    denom = precision + recall
    f = 2.0 * precision * recall / denom if denom else 0.0
    return float(50.0 * (j + f))


def _raw_codes(decisions: dict, task_index: int, n_frames: int) -> np.ndarray:
    rows = np.flatnonzero(decisions["meta"][:, 0] == task_index)
    out = np.zeros(n_frames, dtype=np.int16)
    for row in rows:
        _, window, count = decisions["meta"][row].astype(int)
        start = window * 8
        out[start : start + count] = decisions["raw"][row, :count]
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with np.load(args.dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    old_tasks = json.loads((OLD_ROOT / "tasks.json").read_text())
    old_decisions = np.load(
        OLD_ROOT / "replay_decisions.npz", allow_pickle=True
    )
    decisions = {
        key: old_decisions[key]
        for key in ("raw", "meta", "keys")
    }
    old_index = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(old_tasks)
    }
    meta = json.loads(META_PATH.read_text())["videos"]
    mask_dict = json.loads(MASK_PATH.read_text())
    frame_task = data["frame_task"].astype(np.int64)
    frame_pos = data["frame_pos"].astype(np.int64)
    task_video = data["task_video"].astype(str)
    task_exp_id = data["task_exp_id"].astype(str)
    task_full_path = data["task_full_path"].astype(str)
    branch_jf = data["branch_jf"].astype(np.float32)

    raw_out = np.zeros(len(frame_task), dtype=np.int16)
    old_jf = np.zeros(len(frame_task), dtype=np.float32)
    branch_jf_audit = np.zeros((len(frame_task), 4), dtype=np.float32)
    union4_jf = np.zeros(len(frame_task), dtype=np.float32)
    union6_jf = np.zeros(len(frame_task), dtype=np.float32)
    task_ids = []
    for task_index, (video, exp_id) in enumerate(
        zip(task_video.tolist(), task_exp_id.tolist())
    ):
        old_task_index = old_index.get((video, exp_id))
        if old_task_index is None:
            raise KeyError(("old P1 task missing", video, exp_id))
        rows = np.flatnonzero(frame_task == task_index)
        order = np.argsort(frame_pos[rows])
        rows = rows[order]
        codes = _raw_codes(
            decisions, old_task_index, int(data["task_frames"][task_index])
        )
        raw_out[rows] = codes
        frames = meta[video]["frames"]
        annos = [
            str(x)
            for x in meta[video]["expressions"][exp_id]["anno_id"]
        ]
        with np.load(task_full_path[task_index], allow_pickle=True) as z:
            masks = _unpack(z["masks"])
        for pos, row in enumerate(rows.tolist()):
            gt = np.zeros((96, 96), dtype=bool)
            frame = frames[pos]
            for anno in annos:
                seq = mask_dict.get(anno)
                if not isinstance(seq, list) or pos >= len(seq):
                    continue
                value = seq[pos]
                if value is None:
                    continue
                native = coco.decode(value).astype(bool)
                gt |= (
                    cv2.resize(
                        native.astype(np.uint8),
                        (96, 96),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
                )
            code = int(raw_out[row])
            for branch in range(4):
                branch_jf_audit[row, branch] = _jf(
                    gt, masks[pos, branch]
                )
            union4_jf[row] = _jf(
                gt, masks[pos, 0] | masks[pos, 1]
            )
            union6_jf[row] = _jf(gt, masks[pos].any(0))
            if code < 4:
                pred = masks[pos, code]
            elif code == 4:
                pred = masks[pos, 0] | masks[pos, 1]
            elif code == 6:
                pred = masks[pos].any(0)
            else:
                raise ValueError(("unexpected raw code", code))
            old_jf[row] = _jf(gt, pred)
        task_ids.append(task_index)

    def macro(values: np.ndarray) -> float:
        return float(
            np.mean(
                [
                    values[frame_task == task].mean()
                    for task in task_ids
                ]
            )
        )

    mask_0_3 = raw_out < 4
    result = {
        "tasks": len(task_ids),
        "frames": int(len(frame_task)),
        "base_macro_jf": macro(branch_jf[:, 0]),
        "base_macro_jf_audit96": macro(branch_jf_audit[:, 0]),
        "old_p1_macro_jf": macro(old_jf),
        "delta_old_vs_base": macro(old_jf) - macro(branch_jf[:, 0]),
        "raw_codes": {
            str(code): int(np.sum(raw_out == code))
            for code in np.unique(raw_out)
        },
        "old_p1_on_nonunion_macro_jf": macro(
            np.where(mask_0_3, old_jf, branch_jf[:, 0])
        ),
        "union_frames": int(np.sum(~mask_0_3)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out.with_suffix(".npz"),
        raw_code=raw_out,
        old_p1_jf=old_jf.astype(np.float16),
        branch_jf_audit96=branch_jf_audit.astype(np.float16),
        union4_jf=union4_jf.astype(np.float16),
        union6_jf=union6_jf.astype(np.float16),
    )
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
