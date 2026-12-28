#!/usr/bin/env python3
"""Evaluate candidate mask-decoder rescoring features from audit shard dirs."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import dense_phrase_identity_adapter_v1 as dense


FEATURES = {
    "rec_iou": 1.0,
    "obj_score": 1.0,
    "iou_pred": 1.0,
    "delta": -1.0,
}


def load_rescore_split(dirs: list[Path]) -> dict:
    rows_by_key: dict[str, list[dict]] = defaultdict(list)
    for root in dirs:
        for path in sorted(root.glob("shard*_perframe.jsonl")):
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                key = f"{row['video']}__{row['exp_id']}"
                rows_by_key[key].append(row)
    expressions = {}
    for key, rows in rows_by_key.items():
        rows.sort(key=lambda row: int(row["frame"]))
        if [int(row["frame"]) for row in rows] != list(range(len(rows))):
            raise RuntimeError(("non-contiguous frames", key))
        video, eid = key.split("__", 1)
        packed_path = None
        for root in dirs:
            candidate = root / "expressions" / f"{video}__{eid}.npz"
            if candidate.exists():
                packed_path = candidate
                break
        if packed_path is None:
            raise RuntimeError(("missing expression npz", key))
        with np.load(packed_path) as data:
            m96 = dense._packed_masks(data["m96_packed"])
            l96 = dense._packed_masks(data["l96_packed"])
            native96 = dense._packed_masks(data["native96_packed"])
        clips = []
        for clip_id in sorted(set(int(row["frame"]) // 8 for row in rows)):
            local = np.asarray(
                [
                    i
                    for i, row in enumerate(rows)
                    if int(row["frame"]) // 8 == clip_id
                ],
                dtype=np.int64,
            )
            conflict_local = np.asarray(
                [
                    j
                    for j, i in enumerate(local)
                    if float(rows[int(i)]["m_l_mask_iou96"]) < 0.5
                ],
                dtype=np.int64,
            )
            clips.append(
                {
                    "clip_id": int(clip_id),
                    "local": local,
                    "conflict_local": conflict_local,
                }
            )
        expressions[key] = {
            "key": key,
            "video": video,
            "exp_id": eid,
            "rows": rows,
            "clips": clips,
            "m96": m96,
            "l96": l96,
            "native96": native96,
        }
    return {"expressions": expressions}


def choices_for_feature(
    split: dict,
    feature: str,
    sign: float,
) -> tuple[dict[tuple[str, int], bool], np.ndarray, np.ndarray]:
    choices = {}
    scores = []
    labels = []
    for key, expr in split["expressions"].items():
        rows = expr["rows"]
        for clip in expr["clips"]:
            if len(clip["conflict_local"]) == 0:
                continue
            local_rows = [
                rows[int(clip["local"][int(i)])]
                for i in clip["conflict_local"]
            ]
            values = [
                sign
                * (
                    float(row[f"rescore_l_{feature}"])
                    - float(row[f"rescore_m_{feature}"])
                )
                for row in local_rows
            ]
            choices[(key, clip["clip_id"])] = bool(np.mean(values) > 0.0)
            for row in local_rows:
                m_ok = float(row["m_J"]) >= 50.0
                l_ok = float(row["l_J"]) >= 50.0
                if m_ok == l_ok:
                    continue
                labels.append(1 if l_ok else 0)
                scores.append(
                    sign
                    * (
                        float(row[f"rescore_l_{feature}"])
                        - float(row[f"rescore_m_{feature}"])
                    )
                )
    return choices, np.asarray(scores), np.asarray(labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", type=Path, nargs="+", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path)
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split = load_rescore_split(args.dirs)
    fold_map = None
    if args.manifest:
        manifest = json.loads(args.manifest.read_text())
        fold_map = {
            str(row["video"]): int(row["fold"])
            for row in manifest["expressions"]
        }
    report = {
        "protocol": "candidate_mask_decoder_self_consistency_v1",
        "n_expressions": len(split["expressions"]),
        "n_frames": sum(
            len(expr["rows"]) for expr in split["expressions"].values()
        ),
        "models": {},
    }
    for feature, sign in FEATURES.items():
        choices, scores, labels = choices_for_feature(
            split, feature, sign
        )
        metrics = dense.evaluate_choices(
            split, choices, manifest_fold=fold_map
        )
        report["models"][feature] = {
            "labeled_frame_auroc": dense.rank_auroc(scores, labels),
            **{
                k: v
                for k, v in metrics.items()
                if k != "per_expression"
            },
        }
        dense.write_per_expression_csv(
            args.output_dir / f"{feature}_per_expression.csv",
            metrics,
        )
    (args.output_dir / "rescore_policy_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
