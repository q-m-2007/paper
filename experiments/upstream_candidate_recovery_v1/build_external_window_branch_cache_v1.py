#!/usr/bin/env python3
"""Build exact J&F window branch tables for external train splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


DOC = Path("/mnt/data0/qiaomai/Documents")
REPORTS = DOC / "reports"
sys.path.insert(0, str(REPORTS / "p2_identity_metric_v1/code"))
from fast_patch_metrics_v1 import score_masks_fast  # noqa: E402


VIEWS = {
    "ytvos": {
        "result": (
            REPORTS
            / "p1_candidate_selector_v1/results/"
            "external_train_p1_v1/ytvos"
        ),
        "meta": (
            REPORTS
            / "p1_candidate_selector_v1/external_train_views_v1/"
            "ytvos_train_view/meta_expressions.json"
        ),
        "annotations": (
            DOC / "data/youtube-vos-2019/train/Annotations"
        ),
    },
    "davis": {
        "result": (
            REPORTS
            / "p1_candidate_selector_v1/results/"
            "external_train_p1_v1/davis"
        ),
        "meta": (
            REPORTS
            / "p1_candidate_selector_v1/external_train_views_v1/"
            "davis_train_view/meta_expressions.json"
        ),
        "annotations": (
            DOC / "data/ref-davis/train/Annotations"
        ),
    },
}


def compose(branches: np.ndarray, code: int) -> np.ndarray:
    if code in (0, 1, 2, 3):
        return branches[code]
    if code == 4:
        return branches[0] | branches[1]
    if code == 6:
        return np.logical_or.reduce(branches, axis=0)
    raise ValueError(code)


def build_domain(name: str, cfg: dict) -> dict:
    result = Path(cfg["result"])
    packed = np.load(result / "packed.npz", allow_pickle=True)
    decisions = np.load(result / "decisions.npz", allow_pickle=True)
    flow = np.load(result / "flow.npz", allow_pickle=True)["flow"]
    tasks = json.loads((result / "tasks.json").read_text())
    meta_view = json.loads(
        Path(cfg["meta"]).read_text()
    )["videos"]
    meta = packed["meta"].astype(np.int64)
    masks = np.unpackbits(
        packed["masks"], axis=-1
    ).reshape(len(meta), 8, 4, 96, 96).astype(bool)
    valid = np.zeros((len(meta), 8), dtype=bool)
    branch_values = np.zeros((len(meta), 8, 6), np.float32)
    p1_values = np.zeros((len(meta), 8), np.float32)
    action = decisions["combined"].astype(np.int64)
    annotation_root = Path(cfg["annotations"])
    for w, row in enumerate(meta):
        tid, k, n = (int(value) for value in row)
        task = tasks[tid]
        video = str(task["video"])
        frames = meta_view[video]["frames"]
        mask_value = int(task["mask_value"])
        start = k * 8
        for t in range(n):
            frame_name = str(frames[start + t])
            gt = (
                np.asarray(
                    Image.open(
                        annotation_root
                        / video
                        / f"{frame_name}.png"
                    )
                )
                == mask_value
            )
            if gt.shape != (96, 96):
                gt = (
                    cv2.resize(
                        gt.astype(np.uint8),
                        (96, 96),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
                )
            branches = masks[w, t]
            codes = np.stack(
                [
                    branches[0],
                    branches[1],
                    branches[2],
                    branches[3],
                    branches[0] | branches[1],
                    np.logical_or.reduce(branches, axis=0),
                ],
                axis=0,
            )
            branch_values[w, t] = score_masks_fast(
                gt, codes
            )[2]
            p1_mask = compose(
                branches, int(action[w, t])
            )
            p1_values[w, t] = float(
                score_masks_fast(
                    gt, p1_mask[None]
                )[2][0]
            )
            valid[w, t] = True
    return {
        "vals": branch_values.astype(np.float16),
        "p1vals": p1_values.astype(np.float16),
        "valid": valid,
        "meta": meta,
        "X": packed["X"].astype(np.float16),
        "flow": flow.astype(np.float16),
        "B": packed["B"].astype(np.float16),
        "loc": packed["loc"].astype(np.float16),
        "quality": packed["quality"].astype(np.float16),
        "clip": packed["clip"].astype(np.float16),
        "sims": packed["sims"].astype(np.float16),
        "domain": np.full(len(meta), name),
    }


def main() -> None:
    domains = {
        name: build_domain(name, cfg)
        for name, cfg in VIEWS.items()
    }
    keys = list(next(iter(domains.values())).keys())
    merged = {
        key: np.concatenate(
            [domains[name][key] for name in ("ytvos", "davis")],
            axis=0,
        )
        for key in keys
    }
    merged["domain_slice"] = np.concatenate(
        [
            np.zeros(len(domains["ytvos"]["meta"]), np.int8),
            np.ones(len(domains["davis"]["meta"]), np.int8),
        ]
    )
    output = (
        Path("/mnt/data0/qiaomai/Documents/reports/"
             "upstream_candidate_recovery_v1/ref_joint/"
             "external_window_branch_cache.npz")
    )
    np.savez_compressed(output, **merged)
    print(
        json.dumps(
            {
                "windows": len(merged["meta"]),
                "ytvos": len(domains["ytvos"]["meta"]),
                "davis": len(domains["davis"]["meta"]),
                "output": str(output),
            }
        )
    )


if __name__ == "__main__":
    main()
