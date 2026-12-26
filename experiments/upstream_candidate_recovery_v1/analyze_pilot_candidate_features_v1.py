#!/usr/bin/env python3
"""Analyze causal separability of AMG candidates on the train529 pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def video_fold(video: str) -> int:
    return int(
        hashlib.sha1(video.encode("utf-8")).hexdigest()[:8], 16
    ) % 5


def summarize(values: np.ndarray) -> dict:
    if len(values) == 0:
        return {"n": 0}
    return {
        "n": int(len(values)),
        "mean": float(values.mean()),
        "p10": float(np.percentile(values, 10)),
        "p50": float(np.percentile(values, 50)),
        "p90": float(np.percentile(values, 90)),
        "max": float(values.max()),
    }


def safe_auc(labels: np.ndarray, score: np.ndarray) -> float:
    score = np.nan_to_num(
        score.astype(np.float64),
        nan=0.0,
        posinf=1e6,
        neginf=-1e6,
    )
    if len(np.unique(labels)) < 2 or np.std(score) < 1e-12:
        return float("nan")
    return float(roc_auc_score(labels, score))


def frame_metrics(
    records: list[dict],
    scores: np.ndarray,
    threshold: float | None = None,
) -> dict:
    cursor = 0
    chosen_gains = []
    triggered_gains = []
    wins = 0
    losses = 0
    ties = 0
    hits = 0
    positive_frames = 0
    for record in records:
        n = len(record["rows"])
        frame_scores = scores[cursor : cursor + n]
        cursor += n
        gains = np.asarray(
            [float(row["gain"]) for row in record["rows"]],
            dtype=np.float64,
        )
        index = int(np.argmax(frame_scores))
        chosen = float(gains[index])
        chosen_gains.append(chosen)
        if gains.max() > 0.5:
            positive_frames += 1
            if chosen > 0.5:
                hits += 1
        if threshold is None:
            triggered = True
        else:
            triggered = bool(frame_scores[index] >= threshold)
        if triggered:
            triggered_gains.append(chosen)
            wins += int(chosen > 0.5)
            losses += int(chosen < -0.5)
            ties += int(-0.5 <= chosen <= 0.5)
    if cursor != len(scores):
        raise RuntimeError((cursor, len(scores)))
    tg = np.asarray(triggered_gains, dtype=np.float64)
    return {
        "frames": len(records),
        "positive_frames": positive_frames,
        "top1_positive_hits": hits,
        "top1_positive_hit_rate_given_positive": (
            hits / max(positive_frames, 1)
        ),
        "triggered_frames": len(tg),
        "trigger_rate": len(tg) / max(len(records), 1),
        "triggered_mean_delta_jf": (
            float(tg.mean()) if len(tg) else 0.0
        ),
        "triggered_total_delta_jf": (
            float(tg.sum()) if len(tg) else 0.0
        ),
        "triggered_wins": wins,
        "triggered_losses": losses,
        "triggered_ties": ties,
        "triggered_worst": (
            float(tg.min()) if len(tg) else 0.0
        ),
        "always_replace_mean_delta_jf": float(
            np.mean(chosen_gains)
        ),
        "always_replace_total_delta_jf": float(
            np.sum(chosen_gains)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--refer-boxes", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = []
    feature_names = None
    for path in sorted(args.inputs.glob("pilot_*.json")):
        payload = json.loads(path.read_text())
        if feature_names is None:
            feature_names = list(payload["feature_names"])
        elif feature_names != list(payload["feature_names"]):
            raise RuntimeError("feature-name mismatch")
        records.extend(payload["records"])
    if feature_names is None:
        raise RuntimeError("no pilot inputs")

    rows = [
        row
        for record in records
        for row in record["rows"]
    ]
    x = np.asarray(
        [row["features"] for row in rows], dtype=np.float32
    )
    base_feature_names = list(feature_names)
    query_feature_names: list[str] = []
    query_x = None
    if args.refer_boxes is not None:
        refer_rows = {}
        for path in sorted(args.refer_boxes.glob("boxes_*.json")):
            for row in json.loads(path.read_text())["rows"]:
                refer_rows[(int(row["tid"]), int(row["pos"]))] = row
        query_feature_names = [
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
        query_rows = np.zeros(
            (len(rows), len(query_feature_names)), dtype=np.float32
        )
        cursor = 0
        for record in records:
            n = len(record["rows"])
            key = (int(record["tid"]), int(record["pos"]))
            refer = refer_rows[key]
            clip_scores = np.asarray(
                refer["clip_query_scores"], dtype=np.float32
            )
            frame_scores = np.asarray(
                refer["frame_query_scores"], dtype=np.float32
            )
            boxes_raw = np.asarray(
                refer["query_boxes_cxcywh"], dtype=np.float32
            )
            boxes = np.empty_like(boxes_raw)
            boxes[:, 0] = boxes_raw[:, 0] - boxes_raw[:, 2] / 2
            boxes[:, 1] = boxes_raw[:, 1] - boxes_raw[:, 3] / 2
            boxes[:, 2] = boxes_raw[:, 0] + boxes_raw[:, 2] / 2
            boxes[:, 3] = boxes_raw[:, 1] + boxes_raw[:, 3] / 2
            boxes = np.clip(boxes, 0.0, 1.0)
            clip_weights = clip_scores / max(
                float(clip_scores.sum()), 1e-8
            )
            frame_weights = frame_scores / max(
                float(frame_scores.sum()), 1e-8
            )
            top_query = int(clip_scores.argmax())
            for local in range(n):
                block = x[cursor + local]
                bbox = np.asarray(
                    [
                        block[base_feature_names.index("bbox_x0")],
                        block[base_feature_names.index("bbox_y0")],
                        block[base_feature_names.index("bbox_x1")],
                        block[base_feature_names.index("bbox_y1")],
                    ],
                    dtype=np.float32,
                )
                inter_x = np.maximum(
                    0.0,
                    np.minimum(bbox[2], boxes[:, 2])
                    - np.maximum(bbox[0], boxes[:, 0]),
                )
                inter_y = np.maximum(
                    0.0,
                    np.minimum(bbox[3], boxes[:, 3])
                    - np.maximum(bbox[1], boxes[:, 1]),
                )
                inter = inter_x * inter_y
                area = max(
                    (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]), 1e-8
                )
                q_area = np.maximum(
                    (boxes[:, 2] - boxes[:, 0])
                    * (boxes[:, 3] - boxes[:, 1]),
                    1e-8,
                )
                ious = inter / np.maximum(area + q_area - inter, 1e-8)
                top_box = boxes[top_query]
                center = np.asarray(
                    [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
                )
                top_center = np.asarray(
                    [
                        (top_box[0] + top_box[2]) / 2,
                        (top_box[1] + top_box[3]) / 2,
                    ]
                )
                query_rows[cursor + local] = [
                    float(ious[top_query]),
                    float((clip_weights * ious).sum()),
                    float((frame_weights * ious).sum()),
                    float((clip_scores * ious).max()),
                    float((frame_scores * ious).max()),
                    float((clip_weights * (ious > 0.1)).sum()),
                    float((clip_weights * (ious > 0.3)).sum()),
                    float((clip_weights * (ious > 0.5)).sum()),
                    float(np.linalg.norm(center - top_center)),
                    float(area / max(float(q_area[top_query]), 1e-8)),
                ]
            cursor += n
        query_x = query_rows
        x = np.concatenate([x, query_x], axis=1)
        feature_names = feature_names + query_feature_names
    relative_source_names = [
        "quality",
        "log_area",
        "iou_p1",
        "dino_dissim_p1",
        "boxfit_diff_loc",
        "box_iou_loc_diff",
        "box_iou_branch_diff",
        "prev8_iou_max",
        "prev8_dino_cos",
    ]
    relative_cache = {
        name: np.zeros(len(rows), dtype=np.float32)
        for name in relative_source_names
    }
    cursor = 0
    for record in records:
        n = len(record["rows"])
        block = x[cursor : cursor + n]
        for name in relative_source_names:
            column = base_feature_names.index(name)
            values = block[:, column]
            order = np.argsort(values, kind="stable")
            ranks = np.empty(n, dtype=np.float32)
            ranks[order] = (
                np.arange(n, dtype=np.float32) / max(n - 1, 1)
            )
            relative_cache[name][cursor : cursor + n] = ranks
        cursor += n
    relative_names = [
        f"relative_{name}" for name in relative_source_names
    ]
    relative_x = np.stack(
        [relative_cache[name] for name in relative_source_names],
        axis=1,
    )
    x = np.concatenate([x, relative_x], axis=1)
    feature_names = feature_names + relative_names
    gains = np.asarray(
        [row["gain"] for row in rows], dtype=np.float32
    )
    frame_video = [
        str(record["video"])
        for record in records
        for _ in record["rows"]
    ]
    frame_tid = [
        int(record["tid"])
        for record in records
        for _ in record["rows"]
    ]
    candidate_video = np.asarray(frame_video, dtype=object)
    candidate_tid = np.asarray(frame_tid, dtype=np.int64)
    folds = np.asarray(
        [video_fold(str(video)) for video in candidate_video],
        dtype=np.int64,
    )

    usable = np.abs(gains) > 0.5
    labels = (gains[usable] > 0.5).astype(np.int8)
    feature_auc = {}
    for index, name in enumerate(feature_names):
        auc = safe_auc(labels, x[usable, index])
        feature_auc[name] = {
            "positive_direction_auroc": auc,
            "best_direction_auroc": (
                float(max(auc, 1.0 - auc))
                if np.isfinite(auc)
                else float("nan")
            ),
            "direction": (
                "higher"
                if auc >= 0.5
                else "lower"
            ),
        }

    groups = {
        "intrinsic": list(range(0, 15)),
        "relative_p1": list(range(15, 37)),
        "temporal": list(range(37, 48)),
        "relative_only": list(
            range(len(base_feature_names), len(feature_names))
        ),
        "dino": [
            feature_names.index("dino_cos_p1"),
            feature_names.index("dino_dissim_p1"),
            feature_names.index("prev8_dino_cos"),
            feature_names.index("prev8_dino_dissim"),
            feature_names.index("relative_dino_dissim_p1"),
        ],
        "strong_three": [
            feature_names.index("dino_dissim_p1"),
            feature_names.index("boxfit_diff_loc"),
            feature_names.index("prev8_iou_max"),
            feature_names.index("relative_dino_dissim_p1"),
            feature_names.index("relative_boxfit_diff_loc"),
            feature_names.index("relative_prev8_iou_max"),
        ],
        "all": list(range(len(feature_names))),
    }
    if query_x is not None:
        query_indices = list(
            range(
                len(base_feature_names),
                len(base_feature_names) + len(query_feature_names),
            )
        )
        groups["refer_query"] = query_indices
        groups["all_with_refer_query"] = list(
            range(len(feature_names))
        )
    probes = {}
    for name, indices in groups.items():
        all_labels = (gains > 0.5).astype(np.int8)
        pred = np.zeros(len(rows), dtype=np.float64)
        for fold in range(5):
            train = (folds != fold) & usable
            hold = folds == fold
            scaler = StandardScaler().fit(x[train][:, indices])
            train_x = np.clip(
                scaler.transform(x[train][:, indices]), -5.0, 5.0
            )
            hold_x = np.clip(
                scaler.transform(x[hold][:, indices]), -5.0, 5.0
            )
            model = LogisticRegression(
                C=0.1,
                max_iter=2000,
                class_weight="balanced",
                solver="lbfgs",
            )
            model.fit(train_x, all_labels[train])
            pred[hold] = model.predict_proba(hold_x)[:, 1]
        probes[name] = {
            "candidate_auroc": safe_auc(labels, pred[usable]),
            "always_replace": frame_metrics(records, pred),
            "threshold_0_5": frame_metrics(
                records, pred, threshold=0.5
            ),
        }

    report = {
        "scope": {
            "pilot_frames": len(records),
            "candidate_rows": len(rows),
            "tasks": len(
                {(int(record["tid"]), str(record["video"])) for record in records}
            ),
            "feature_count": len(feature_names),
            "folds": "video-hash grouped 5-fold",
            "strictly_causal_k8": True,
            "future_clip": False,
            "threshold_search": False,
        },
        "candidate_outcomes": {
            "positive_gt_0_5": int((gains > 0.5).sum()),
            "negative_lt_minus_0_5": int((gains < -0.5).sum()),
            "ties": int((np.abs(gains) <= 0.5).sum()),
            "positive_rate_among_untied": float(
                (gains[usable] > 0.5).mean()
            ),
            "gain": summarize(gains),
            "max_gain_per_frame": summarize(
                np.asarray(
                    [record["max_gain"] for record in records],
                    dtype=np.float64,
                )
            ),
        },
        "single_feature_auroc": feature_auc,
        "linear_probes": probes,
        "feature_names": feature_names,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
