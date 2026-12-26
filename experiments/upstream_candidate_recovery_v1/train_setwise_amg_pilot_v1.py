#!/usr/bin/env python3
"""Video-grouped OOF set transformer probe over AMG candidates + query boxes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler


SELECTED_BASE = [
    "quality",
    "log_area",
    "bbox_w",
    "bbox_h",
    "bbox_fill",
    "border_ratio",
    "area_ratio_p1",
    "dino_dissim_p1",
    "boxfit_diff_loc",
    "box_iou_loc_diff",
    "prev8_iou_max",
    "prev8_dino_cos",
    "p1_hist_area_stability",
    "p1_hist_empty_rate",
]

QUERY_FEATURES = [
    "ref_top1_box_iou",
    "ref_clip_weighted_box_iou",
    "ref_frame_weighted_box_iou",
    "ref_clip_score_iou_max",
    "ref_frame_score_iou_max",
    "ref_query_support_01",
    "ref_query_support_03",
    "ref_query_support_05",
    "ref_top1_center_distance",
    "ref_top1_area_ratio",
]


def video_fold(video: str) -> int:
    return int(
        hashlib.sha1(video.encode("utf-8")).hexdigest()[:8], 16
    ) % 5


class SetUtility(nn.Module):
    def __init__(self, dim: int, hidden: int = 64, layers: int = 2):
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.2),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=4,
            dim_feedforward=hidden * 2,
            dropout=0.2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=layers, enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = self.input(x)
        z = self.encoder(z, src_key_padding_mask=~mask)
        return self.head(z).squeeze(-1)


def load_pilot(inputs: Path):
    records = []
    feature_names = None
    for path in sorted(inputs.glob("pilot_*.json")):
        payload = json.loads(path.read_text())
        feature_names = list(payload["feature_names"])
        records.extend(payload["records"])
    return records, feature_names


def query_feature_row(feature_block: np.ndarray, refer: dict, names: list[str]):
    bbox = np.asarray(
        [
            feature_block[names.index("bbox_x0")],
            feature_block[names.index("bbox_y0")],
            feature_block[names.index("bbox_x1")],
            feature_block[names.index("bbox_y1")],
        ],
        dtype=np.float32,
    )
    clip_scores = np.asarray(refer["clip_query_scores"], dtype=np.float32)
    frame_scores = np.asarray(
        refer["frame_query_scores"], dtype=np.float32
    )
    raw = np.asarray(refer["query_boxes_cxcywh"], dtype=np.float32)
    boxes = np.empty_like(raw)
    boxes[:, 0] = raw[:, 0] - raw[:, 2] / 2
    boxes[:, 1] = raw[:, 1] - raw[:, 3] / 2
    boxes[:, 2] = raw[:, 0] + raw[:, 2] / 2
    boxes[:, 3] = raw[:, 1] + raw[:, 3] / 2
    boxes = np.clip(boxes, 0, 1)
    clip_weights = clip_scores / max(float(clip_scores.sum()), 1e-8)
    frame_weights = frame_scores / max(float(frame_scores.sum()), 1e-8)
    top = int(clip_scores.argmax())
    inter = np.maximum(
        0.0,
        np.minimum(bbox[2], boxes[:, 2])
        - np.maximum(bbox[0], boxes[:, 0]),
    ) * np.maximum(
        0.0,
        np.minimum(bbox[3], boxes[:, 3])
        - np.maximum(bbox[1], boxes[:, 1]),
    )
    area = max((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1e-8)
    q_area = np.maximum(
        (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
        1e-8,
    )
    ious = inter / np.maximum(area + q_area - inter, 1e-8)
    center = np.asarray([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])
    tc = np.asarray(
        [
            (boxes[top, 0] + boxes[top, 2]) / 2,
            (boxes[top, 1] + boxes[top, 3]) / 2,
        ]
    )
    return np.asarray(
        [
            ious[top],
            (clip_weights * ious).sum(),
            (frame_weights * ious).sum(),
            (clip_scores * ious).max(),
            (frame_scores * ious).max(),
            (clip_weights * (ious > 0.1)).sum(),
            (clip_weights * (ious > 0.3)).sum(),
            (clip_weights * (ious > 0.5)).sum(),
            np.linalg.norm(center - tc),
            area / q_area[top],
        ],
        dtype=np.float32,
    )


def frame_outcome(frames, selected):
    gains = []
    any_pos = 0
    hits = 0
    for frame, idx in zip(frames, selected):
        g = np.asarray([row["gain"] for row in frame["rows"]])
        value = float(g[int(idx)])
        gains.append(value)
        if g.max() > 0.5:
            any_pos += 1
            hits += int(value > 0.5)
    gains = np.asarray(gains)
    return {
        "frames": len(frames),
        "mean_gain": float(gains.mean()),
        "median_gain": float(np.median(gains)),
        "wins_gt_0_5": int((gains > 0.5).sum()),
        "losses_lt_minus_0_5": int((gains < -0.5).sum()),
        "ties": int((np.abs(gains) <= 0.5).sum()),
        "positive_frame_hits": hits,
        "positive_frame_recall": hits / max(any_pos, 1),
        "worst_gain": float(gains.min()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--refer-boxes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records, names = load_pilot(args.inputs)
    refer = {}
    for path in sorted(args.refer_boxes.glob("boxes_*.json")):
        for row in json.loads(path.read_text())["rows"]:
            refer[(int(row["tid"]), int(row["pos"]))] = row

    frame_features = []
    for record in records:
        key = (int(record["tid"]), int(record["pos"]))
        ref_row = refer[key]
        base_blocks = []
        for row in record["rows"]:
            base = np.asarray(row["features"], dtype=np.float32)
            query = query_feature_row(base, ref_row, names)
            base_blocks.append(
                np.concatenate(
                    [
                        np.asarray(
                            [
                                base[names.index(name)]
                                for name in SELECTED_BASE
                            ],
                            dtype=np.float32,
                        ),
                        query,
                    ]
                )
            )
        block = np.stack(base_blocks)
        relative = np.zeros_like(block)
        for f in range(block.shape[-1]):
            values = block[:, f]
            relative[:, f] = (
                values - values.mean()
            ) / max(float(values.std()), 1e-5)
        frame_features.append(
            np.concatenate(
                [block, np.clip(relative, -5, 5)], axis=1
            )
        )

    dim = frame_features[0].shape[1]
    folds = np.asarray(
        [video_fold(str(record["video"])) for record in records],
        dtype=np.int64,
    )
    max_gain = np.asarray(
        [max(row["gain"] for row in record["rows"]) for record in records],
        dtype=np.float64,
    )
    best = np.asarray(
        [
            int(np.argmax([row["gain"] for row in record["rows"]]))
            for record in records
        ],
        dtype=np.int64,
    )
    oof_scores = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for fold in range(5):
        train_frames = [
            i
            for i in range(len(records))
            if folds[i] != fold and max_gain[i] > 0.5
        ]
        all_train_frames = np.flatnonzero(folds != fold)
        scaler = StandardScaler().fit(
            np.concatenate(
                [frame_features[i] for i in all_train_frames], axis=0
            )
        )
        torch.manual_seed(20261227 + fold)
        model = SetUtility(dim, hidden=64, layers=2).to(device)
        opt = torch.optim.AdamW(
            model.parameters(), lr=1e-3, weight_decay=0.03
        )
        rng = np.random.default_rng(20261227 + fold)
        for epoch in range(45):
            model.train()
            order = rng.permutation(train_frames)
            for start in range(0, len(order), 16):
                idxs = order[start : start + 16]
                max_n = max(len(frame_features[int(i)]) for i in idxs)
                xb = np.zeros((len(idxs), max_n, dim), dtype=np.float32)
                mb = np.zeros((len(idxs), max_n), dtype=bool)
                yb = np.asarray([best[int(i)] for i in idxs], dtype=np.int64)
                for b, frame_index in enumerate(idxs):
                    block = np.clip(
                        scaler.transform(frame_features[int(frame_index)]),
                        -5,
                        5,
                    )
                    n = len(block)
                    xb[b, :n] = block
                    mb[b, :n] = True
                logits = model(
                    torch.from_numpy(xb).to(device),
                    torch.from_numpy(mb).to(device),
                )
                logits = logits.masked_fill(
                    ~torch.from_numpy(mb).to(device), -1e9
                )
                loss = F.cross_entropy(
                    logits, torch.from_numpy(yb).to(device)
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 5.0
                )
                opt.step()
        model.eval()
        with torch.inference_mode():
            for frame_index in np.flatnonzero(folds == fold):
                block = np.clip(
                    scaler.transform(frame_features[int(frame_index)]),
                    -5,
                    5,
                )
                xb = torch.from_numpy(
                    block[None].astype(np.float32)
                ).to(device)
                mask = torch.ones(
                    (1, len(block)), dtype=torch.bool, device=device
                )
                score = model(xb, mask)[0].cpu().numpy()
                oof_scores.append((int(frame_index), score))
    selected = np.zeros(len(records), dtype=np.int64)
    for frame_index, score in oof_scores:
        selected[frame_index] = int(score.argmax())

    report = {
        "scope": {
            "frames": len(records),
            "feature_dim": dim,
            "folds": "video-hash grouped 5-fold",
            "model": "2-layer set transformer, hidden=64",
            "strictly_causal_k8": True,
            "threshold_search": False,
        },
        "amg_oracle": frame_outcome(records, best),
        "setwise_oof": frame_outcome(records, selected),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
