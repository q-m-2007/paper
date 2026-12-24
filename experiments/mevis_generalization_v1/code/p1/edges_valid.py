#!/usr/bin/env python3
"""Build boundary and temporal edge evidence for official valid."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from common.gpu2 import assert_not_valid_u_or_train
from common.paths import DATA_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    assert_not_valid_u_or_train(args.data_root)
    cv2.setNumThreads(1)

    D = args.work_dir
    T = args.data_root
    x = np.load(D / "packed.npz")
    meta = x["meta"]
    info = json.loads(
        (T / "meta_expressions.json").read_text()
    )["videos"]
    packed = x["masks"]
    keys = x["keys"]
    output = np.zeros((len(meta), 8, 4, 10), dtype=np.float32)
    grid = np.stack(
        np.meshgrid(np.arange(96), np.arange(96)), -1
    ).astype(np.float32)
    engine = cv2.DISOpticalFlow_create(
        cv2.DISOPTICAL_FLOW_PRESET_FAST
    )

    def iou(a, b):
        return (a & b).sum((1, 2)) / (a | b).sum((1, 2)).clip(1)

    current = None
    pix = []
    for i, (task_idx, block, n) in enumerate(meta):
        video = str(keys[task_idx, 0])
        if video != current:
            current = video
            pix = [
                cv2.resize(
                    cv2.imread(
                        str(
                            T
                            / "JPEGImages"
                            / video
                            / f"{name}.jpg"
                        ),
                        cv2.IMREAD_REDUCED_GRAYSCALE_2,
                    ),
                    (192, 192),
                    interpolation=cv2.INTER_AREA,
                )
                for name in info[video]["frames"]
            ]
        masks = np.unpackbits(packed[i, :n], axis=-1)
        for local in range(int(n)):
            index = int(block) * 8 + local
            gray = pix[index]
            current_masks = masks[local]
            mag = cv2.magnitude(
                cv2.Sobel(gray, cv2.CV_32F, 1, 0),
                cv2.Sobel(gray, cv2.CV_32F, 0, 1),
            )
            dil = cv2.dilate(mag, np.ones((5, 5), "uint8"))
            for channel, mask in enumerate(current_masks):
                if not mask.any():
                    continue
                large = cv2.resize(
                    mask,
                    (192, 192),
                    interpolation=cv2.INTER_NEAREST,
                )
                bd = cv2.morphologyEx(
                    large,
                    cv2.MORPH_GRADIENT,
                    np.ones((3, 3), "uint8"),
                ).astype(bool)
                if bd.any():
                    output[i, local, channel, :4] = [
                        mag[bd].mean(),
                        dil[bd].mean(),
                        (dil[bd] > 50).mean(),
                        mag[bd].mean() / (mag.mean() + 1),
                    ]
            for neighbor in (local - 1, local + 1):
                if not 0 <= neighbor < int(n):
                    continue
                flow = engine.calc(
                    gray, pix[int(block) * 8 + neighbor], None
                )
                field = (
                    grid
                    + cv2.resize(flow, (96, 96)) * 0.5
                )
                warp = cv2.remap(
                    masks[neighbor].transpose(1, 2, 0),
                    field,
                    None,
                    cv2.INTER_NEAREST,
                ).transpose(2, 0, 1)
                target = (
                    slice(4, 7) if neighbor < local else slice(7, 10)
                )
                output[i, local, :, target] = np.stack(
                    [
                        iou(current_masks, warp[:1]),
                        iou(current_masks, warp),
                        iou(current_masks, masks[neighbor, :1]),
                    ],
                    axis=1,
                )
        if i % 500 == 0 or i + 1 == len(meta):
            print("window", i + 1, len(meta), flush=True)
    np.savez_compressed(D / "edge.npz", edge=output)


if __name__ == "__main__":
    main()

