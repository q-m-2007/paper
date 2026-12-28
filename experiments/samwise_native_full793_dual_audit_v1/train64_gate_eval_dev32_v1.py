#!/usr/bin/env python3
"""Fit the frozen internal P1 gate on train64 and test on dev32."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import dev32_lovo_logistic_v1 as base
import dev32_enhanced_lovo_v1 as enhanced


def load_split(root: Path):
    rows = []
    for path in sorted(root.glob("shard*_perframe.jsonl")):
        rows.extend(
            json.loads(line)
            for line in path.read_text().splitlines()
            if line.strip()
        )
    by_video = defaultdict(list)
    for row in rows:
        by_video[row["video"]].append(row)
    for values in by_video.values():
        values.sort(key=lambda r: int(r["frame"]))
    x = {}
    y = {}
    frames = {}
    for video, values in by_video.items():
        eid = str(values[0]["exp_id"])
        x[video] = enhanced._enhanced_features(
            values, root / "expressions" / f"{video}__{eid}.npz"
        )
        y[video] = np.asarray(
            [base._frame_delta(r) for r in values]
        )
        frames[video] = values
    return x, y, frames


def actual_policy(records_by_video, choose_by_video):
    per_expr = []
    for video, rows in sorted(records_by_video.items()):
        choices = choose_by_video[video]
        j = float(
            np.mean(
                [
                    float(r["l_J"] if c else r["m_J"])
                    for r, c in zip(rows, choices)
                ]
            )
        )
        f = float(
            np.mean(
                [
                    float(r["l_F"] if c else r["m_F"])
                    for r, c in zip(rows, choices)
                ]
            )
        )
        native = float(np.mean([float(r["native_JF"]) for r in rows]))
        per_expr.append(
            {
                "video": video,
                "exp_id": str(rows[0]["exp_id"]),
                "n_frames": len(rows),
                "JF_policy": 0.5 * (j + f),
                "JF_native": native,
                "delta": 0.5 * (j + f) - native,
                "n_L": int(np.asarray(choices).sum()),
            }
        )
    deltas = np.asarray([r["delta"] for r in per_expr])
    return {
        "native_JF": float(np.mean([r["JF_native"] for r in per_expr])),
        "policy_JF": float(np.mean([r["JF_policy"] for r in per_expr])),
        "delta_JF": float(deltas.mean()),
        "wins": int((deltas > 1e-9).sum()),
        "losses": int((deltas < -1e-9).sum()),
        "ties": int((np.abs(deltas) <= 1e-9).sum()),
        "worst": float(deltas.min()),
        "best": float(deltas.max()),
        "L_selected_frames": int(sum(r["n_L"] for r in per_expr)),
        "n_frames": int(sum(r["n_frames"] for r in per_expr)),
        "per_expression": per_expr,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dir", type=Path, required=True)
    ap.add_argument("--dev-dir", type=Path, required=True)
    ap.add_argument("--train-manifest", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_manifest = json.loads(args.train_manifest.read_text())
    fold_by_video = {
        row["video"]: int(row["fold"])
        for row in train_manifest["expressions"]
    }
    tx, ty, tf = load_split(args.train_dir)
    dx, dy, df = load_split(args.dev_dir)

    def fit(x_by, y_by, videos):
        xt = np.concatenate([x_by[v] for v in videos], axis=0)
        yt = np.concatenate([y_by[v] for v in videos], axis=0)
        scaler = StandardScaler().fit(xt)
        clf = LogisticRegression(
            C=0.5,
            max_iter=3000,
            solver="lbfgs",
            random_state=0,
        ).fit(
            scaler.transform(xt),
            (yt > 1e-9).astype(np.int64),
            sample_weight=np.maximum(np.abs(yt), 1e-6),
        )
        return scaler, clf

    # Video-grouped train OOF.
    oof_choices = {}
    fold_rows = []
    for fold in range(5):
        val_videos = [v for v in sorted(tx) if fold_by_video[v] == fold]
        train_videos = [v for v in sorted(tx) if fold_by_video[v] != fold]
        scaler, clf = fit(tx, ty, train_videos)
        chosen = {}
        for video in val_videos:
            p = clf.predict_proba(
                scaler.transform(tx[video])
            )[:, 1]
            chosen[video] = p >= 0.5
        oof_choices.update(chosen)
        fold_metric = actual_policy(
            {v: tf[v] for v in val_videos},
            {v: oof_choices[v] for v in val_videos},
        )
        fold_rows.append(
            {
                "fold": fold,
                "n_expressions": len(val_videos),
                "native_JF": fold_metric["native_JF"],
                "policy_JF": fold_metric["policy_JF"],
                "delta_JF": fold_metric["delta_JF"],
                "L_selected_frames": fold_metric["L_selected_frames"],
                "n_frames": fold_metric["n_frames"],
            }
        )
    train_oof = actual_policy(tf, oof_choices)

    # Fit on all train64 and apply once to dev32.
    scaler, clf = fit(tx, ty, sorted(tx))
    dev_choices = {}
    for video in sorted(dx):
        p = clf.predict_proba(
            scaler.transform(dx[video])
        )[:, 1]
        dev_choices[video] = p >= 0.5
    dev_result = actual_policy(df, dev_choices)
    result = {
        "status": (
            "TRAIN64_TO_DEV32_P1_POSITIVE"
            if dev_result["delta_JF"] > 0
            else "TRAIN64_TO_DEV32_P1_NOT_POSITIVE"
        ),
        "train64_oof": {
            k: v for k, v in train_oof.items() if k != "per_expression"
        },
        "train64_folds": fold_rows,
        "dev32": {
            k: v for k, v in dev_result.items() if k != "per_expression"
        },
        "dev32_per_expression": dev_result["per_expression"],
    }
    (args.output_dir / "train64_dev32_gate_report.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    with (args.output_dir / "train64_dev32_gate_predictions.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(dev_result["per_expression"][0].keys())
        )
        writer.writeheader()
        writer.writerows(dev_result["per_expression"])
    print(
        json.dumps(
            {
                "status": result["status"],
                "train64_oof": result["train64_oof"],
                "train64_folds": fold_rows,
                "dev32": result["dev32"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
