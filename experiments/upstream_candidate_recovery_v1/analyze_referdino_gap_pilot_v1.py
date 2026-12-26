#!/usr/bin/env python3
"""Summarize ReferDINO clip-query masks on the train529 gap pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def summarize(values: list[float]) -> dict:
    x = np.asarray(values, dtype=np.float64)
    if not len(x):
        return {"n": 0}
    return {
        "n": int(len(x)),
        "mean": float(x.mean()),
        "p10": float(np.percentile(x, 10)),
        "p50": float(np.percentile(x, 50)),
        "p90": float(np.percentile(x, 90)),
        "max": float(x.max()),
    }


def outcome(rows: list[dict], gain_key: str, iou_key: str) -> dict:
    gains = np.asarray([row[gain_key] for row in rows], dtype=np.float64)
    ious = np.asarray([row[iou_key] for row in rows], dtype=np.float64)
    return {
        "frames": len(rows),
        "mean_delta_jf": float(gains.mean()),
        "median_delta_jf": float(np.median(gains)),
        "total_delta_jf": float(gains.sum()),
        "r50_frames": int((ious >= 0.5).sum()),
        "r50_rate": float((ious >= 0.5).mean()),
        "positive_gain_frames": int((gains > 0.5).sum()),
        "positive_gain_rate": float((gains > 0.5).mean()),
        "wins_gt_0_5": int((gains > 0.5).sum()),
        "losses_lt_minus_0_5": int((gains < -0.5).sum()),
        "ties": int((np.abs(gains) <= 0.5).sum()),
        "worst_delta_jf": float(gains.min()),
        "gain": summarize(gains.tolist()),
    }


def safe_auc(labels: np.ndarray, score: np.ndarray) -> float | None:
    if len(np.unique(labels)) < 2 or np.std(score) < 1e-12:
        return None
    return float(roc_auc_score(labels, score))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--pilot-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    window_count = 0
    for path in sorted(args.inputs.glob("ref_*.json")):
        payload = json.loads(path.read_text())
        window_count += int(payload["windows"])
        rows.extend(payload["rows"])
    keys = [(int(row["tid"]), int(row["pos"])) for row in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate pilot frames")

    amg_gain = {}
    for path in sorted(args.pilot_features.glob("pilot_*.json")):
        for record in json.loads(path.read_text())["records"]:
            amg_gain[(int(record["tid"]), int(record["pos"]))] = float(
                record["max_gain"]
            )
    if set(keys) != set(amg_gain):
        raise RuntimeError(
            (
                "pilot coverage mismatch",
                len(set(keys)),
                len(set(amg_gain)),
            )
        )
    amg_gains = np.asarray([amg_gain[key] for key in keys])

    clip_gains = np.asarray(
        [row["clip_top_gain"] for row in rows], dtype=np.float64
    )
    clip_scores = np.asarray(
        [row["clip_top_query_score"] for row in rows],
        dtype=np.float64,
    )
    frame_gains = np.asarray(
        [row["frame_top_gain"] for row in rows], dtype=np.float64
    )
    best_gains = np.asarray(
        [row["best_gain"] for row in rows], dtype=np.float64
    )
    present = clip_gains > 0.5
    loss = clip_gains < -0.5
    untied = present | loss

    report = {
        "scope": {
            "pilot_frames": len(rows),
            "clip_windows": window_count,
            "checkpoint": "ryt_swinb.pth",
            "checkpoint_training_data": ["COCO", "Ref-YouTube-VOS"],
            "mevis_checkpoint_used": False,
            "strictly_causal_k8": True,
            "future_clip": False,
            "threshold_search": False,
            "online_qwen": False,
        },
        "clip_top_query": outcome(
            rows, "clip_top_gain", "clip_top_iou"
        ),
        "frame_top_query": {
            "frames": len(rows),
            "mean_delta_jf": float(frame_gains.mean()),
            "median_delta_jf": float(np.median(frame_gains)),
            "wins_gt_0_5": int((frame_gains > 0.5).sum()),
            "losses_lt_minus_0_5": int((frame_gains < -0.5).sum()),
            "ties": int((np.abs(frame_gains) <= 0.5).sum()),
            "gain": summarize(frame_gains.tolist()),
        },
        "query_oracle": {
            "mean_delta_jf": float(best_gains.mean()),
            "median_delta_jf": float(np.median(best_gains)),
            "positive_gain_frames": int((best_gains > 0.5).sum()),
            "r50_frames": int(
                sum(row["best_iou"] >= 0.5 for row in rows)
            ),
            "gain": summarize(best_gains.tolist()),
        },
        "source_comparison": {
            "amg_oracle_mean_gain_same_frames": float(amg_gains.mean()),
            "referdino_clip_top1_mean_gain_same_frames": float(
                clip_gains.mean()
            ),
            "referdino_vs_amg_oracle_mean_gap": float(
                clip_gains.mean() - amg_gains.mean()
            ),
            "frames_referdino_gt_0_5": int(
                (clip_gains > 0.5).sum()
            ),
            "frames_amg_oracle_gt_0_5": int(
                (amg_gains > 0.5).sum()
            ),
            "both_gt_0_5": int(
                ((clip_gains > 0.5) & (amg_gains > 0.5)).sum()
            ),
        },
        "confidence_signal": {
            "clip_score_auc_for_gain_gt_0_5": safe_auc(
                present.astype(np.int8), clip_scores
            ),
            "clip_score_untied_auc": safe_auc(
                (clip_gains[untied] > 0).astype(np.int8),
                clip_scores[untied],
            ),
            "clip_score": summarize(clip_scores.tolist()),
            "clip_score_positive_mean": (
                float(clip_scores[present].mean())
                if present.any()
                else None
            ),
            "clip_score_negative_mean": (
                float(clip_scores[loss].mean()) if loss.any() else None
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
