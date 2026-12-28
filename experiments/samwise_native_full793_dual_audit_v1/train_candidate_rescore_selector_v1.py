#!/usr/bin/env python3
"""Calibrated low-dimensional selector over SAMWISE candidate rescoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import dense_phrase_identity_adapter_v1 as dense
import evaluate_candidate_rescore_v1 as rescore_eval


FEATURE_NAMES = [
    "rec_iou_mean",
    "rec_iou_frac_pos",
    "obj_score_mean",
    "obj_score_frac_pos",
    "iou_pred_mean",
    "iou_pred_frac_pos",
    "delta_mean",
]


def build_clip_rows(split: dict) -> list[dict]:
    rows = []
    for key, expr in split["expressions"].items():
        frame_rows = expr["rows"]
        for clip in expr["clips"]:
            if len(clip["conflict_local"]) == 0:
                continue
            local_rows = [
                frame_rows[int(clip["local"][int(i)])]
                for i in clip["conflict_local"]
            ]
            rec = np.asarray(
                [
                    float(r["rescore_l_rec_iou"])
                    - float(r["rescore_m_rec_iou"])
                    for r in local_rows
                ],
                dtype=np.float32,
            )
            obj = np.asarray(
                [
                    float(r["rescore_l_obj_score"])
                    - float(r["rescore_m_obj_score"])
                    for r in local_rows
                ],
                dtype=np.float32,
            )
            iou = np.asarray(
                [
                    float(r["rescore_l_iou_pred"])
                    - float(r["rescore_m_iou_pred"])
                    for r in local_rows
                ],
                dtype=np.float32,
            )
            delta = np.asarray(
                [
                    float(r["rescore_m_delta"])
                    - float(r["rescore_l_delta"])
                    for r in local_rows
                ],
                dtype=np.float32,
            )
            labels = []
            for r in local_rows:
                m_ok = float(r["m_J"]) >= 50.0
                l_ok = float(r["l_J"]) >= 50.0
                if m_ok != l_ok:
                    labels.append(1 if l_ok else 0)
            if labels:
                nm = labels.count(0)
                nl = labels.count(1)
                y = 0 if nm > nl else 1 if nl > nm else -1
            else:
                y = -1
            feature = np.asarray(
                [
                    rec.mean(),
                    (rec > 0).mean(),
                    obj.mean(),
                    (obj > 0).mean(),
                    iou.mean(),
                    (iou > 0).mean(),
                    delta.mean(),
                ],
                dtype=np.float32,
            )
            rows.append(
                {
                    "key": key,
                    "video": expr["video"],
                    "clip_id": int(clip["clip_id"]),
                    "x": feature,
                    "label": y,
                }
            )
    return rows


def fit_model(rows: list[dict], *, l2: float = 0.1) -> dict:
    train = [row for row in rows if row["label"] >= 0]
    x = np.stack([row["x"] for row in train]).astype(np.float32)
    y = np.asarray([row["label"] for row in train], dtype=np.float32)
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), 1e-5)
    xt = torch.from_numpy((x - mean) / std)
    yt = torch.from_numpy(y)
    w = torch.zeros(len(FEATURE_NAMES), requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    for _ in range(400):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(xt @ w + b, yt)
        loss = loss + l2 * w.pow(2).sum()
        loss.backward()
        opt.step()
    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "weight": w.detach().numpy().astype(np.float32),
        "bias": float(b.detach()),
        "train_clips": len(train),
        "train_accuracy": float(
            (((xt @ w + b).detach().numpy() > 0) == (y > 0.5)).mean()
        ),
    }


def predict(rows: list[dict], model: dict) -> np.ndarray:
    x = np.stack([row["x"] for row in rows]).astype(np.float32)
    z = (x - model["mean"]) / model["std"]
    return z @ model["weight"] + model["bias"]


def choices_from_logits(
    rows: list[dict],
    logits: np.ndarray,
) -> dict[tuple[str, int], bool]:
    return {
        (row["key"], row["clip_id"]): bool(value > 0.0)
        for row, value in zip(rows, logits)
    }


def fit_oof(
    rows: list[dict],
    fold_map: dict[str, int],
) -> tuple[dict, dict, float, float]:
    choices = {}
    clip_scores = {}
    frame_scores = []
    frame_labels = []
    for fold in range(5):
        train = [
            row
            for row in rows
            if row["label"] >= 0
            and fold_map[row["video"]] != fold
        ]
        model = fit_model(train)
        val = [row for row in rows if fold_map[row["video"]] == fold]
        logits = predict(val, model)
        choices.update(choices_from_logits(val, logits))
        clip_scores.update(
            {
                (row["key"], row["clip_id"]): float(value)
                for row, value in zip(val, logits)
            }
        )
    full = fit_model(rows)
    labeled = [row for row in rows if row["label"] >= 0]
    score = np.asarray(
        [clip_scores[(row["key"], row["clip_id"])] for row in labeled]
    )
    label = np.asarray([row["label"] for row in labeled])
    return (
        choices,
        full,
        dense.rank_auroc(score, label),
        float(((score > 0) == (label == 1)).mean()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--dev32-dirs", type=Path, nargs="+")
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_split = rescore_eval.load_rescore_split(args.train_dirs)
    manifest = json.loads(args.train_manifest.read_text())
    fold_map = {
        str(row["video"]): int(row["fold"])
        for row in manifest["expressions"]
    }
    rows = build_clip_rows(train_split)
    choices, full_model, clip_auroc, clip_acc = fit_oof(
        rows, fold_map
    )
    train_metrics = dense.evaluate_choices(
        train_split,
        choices,
        manifest_fold=fold_map,
    )
    dense.write_per_expression_csv(
        args.output_dir / "train64_oof_per_expression.csv",
        train_metrics,
    )
    report = {
        "protocol": "samwise_candidate_rescore_clip_logistic_v1",
        "feature_names": FEATURE_NAMES,
        "train64_oof": {
            "clip_auroc": clip_auroc,
            "clip_accuracy": clip_acc,
            "delta_JF": train_metrics["delta_JF"],
            "bootstrap_95ci": train_metrics["bootstrap_95ci"],
            "wins": train_metrics["wins"],
            "losses": train_metrics["losses"],
            "ties": train_metrics["ties"],
            "worst_fold_delta": train_metrics["worst_fold_delta"],
            "fold_delta_JF": train_metrics["fold_delta_JF"],
            "conflict_flip_rate": train_metrics["conflict_flip_rate"],
            "selected_L_rate_conflict": train_metrics[
                "selected_L_rate_conflict"
            ],
        },
        "full_model": {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in full_model.items()
        },
    }
    np.savez(
        args.output_dir / "full_model.npz",
        mean=full_model["mean"],
        std=full_model["std"],
        weight=full_model["weight"],
        bias=np.asarray([full_model["bias"]], dtype=np.float32),
        feature_names=np.asarray(FEATURE_NAMES),
    )
    pregate = train_metrics["delta_JF"] > 0.0
    report["train64_pregate"] = {
        "passed": bool(pregate),
        "rule": "train64 five-fold OOF delta_JF > 0",
    }
    if pregate and args.dev32_dirs:
        dev32_split = rescore_eval.load_rescore_split(args.dev32_dirs)
        dev_rows = build_clip_rows(dev32_split)
        logits = predict(dev_rows, full_model)
        dev_choices = choices_from_logits(dev_rows, logits)
        dev_metrics = dense.evaluate_choices(dev32_split, dev_choices)
        dense.write_per_expression_csv(
            args.output_dir / "dev32_per_expression.csv",
            dev_metrics,
        )
        report["dev32"] = {
            k: v for k, v in dev_metrics.items() if k != "per_expression"
        }
        report["dev32_gate"] = {
            "passed": bool(dev_metrics["delta_JF"] > 0),
            "delta_JF": dev_metrics["delta_JF"],
        }
        if dev_metrics["delta_JF"] > 0:
            report["status"] = "DEV32_PASSED"
        else:
            report["status"] = "DEV32_FAILED"
    elif not pregate:
        report["status"] = "TRAIN64_PREGATE_FAILED"
    else:
        report["status"] = "TRAIN64_PREGATE_PASSED_DEV32_NOT_RUN"
    (args.output_dir / "rescore_selector_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
