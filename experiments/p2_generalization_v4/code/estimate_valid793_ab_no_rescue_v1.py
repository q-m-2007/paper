#!/usr/bin/env python3
"""Estimate valid793 native J&F when P2 A/B gates run without Rescue."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from pycocotools import mask as coco


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
MEG_ROOT = DOC_ROOT / "reports/mevis_generalization_v1"
P2_ROOT = DOC_ROOT / "reports/p2_identity_metric_v1"


def main() -> None:
    feature_views = np.load(
        MEG_ROOT / "valid793_feature_views/feature_views.npz",
        allow_pickle=True,
    )
    frame_deltas = np.load(
        P2_ROOT / "supported_always_policy_v1/valid_frame_deltas.npz",
        allow_pickle=True,
    )
    tasks = json.loads(
        (DOC_ROOT / "reports/p1_valid793_tasks_v1.json").read_text()
    )
    meta = json.loads(
        (
            DOC_ROOT
            / "data/MeViS_v1/valid_u/meta_expressions.json"
        ).read_text()
    )["videos"]
    mask_dict = json.loads(
        (DOC_ROOT / "data/MeViS_v1/valid_u/mask_dict.json").read_text()
    )

    names = [
        str(x)
        for x in feature_views["feature_names_semantic_b_clip"]
    ]
    p1_nonempty = feature_views["p1_nonempty"].astype(bool)
    always_nonempty = feature_views["always_nonempty"].astype(bool)
    a_selected = (~p1_nonempty) & always_nonempty
    b_selected = frame_deltas["b_selected"].astype(bool)

    gate_a = joblib.load(MEG_ROOT / "p2a_gate.joblib")
    gate_b = joblib.load(MEG_ROOT / "p2b_gate.joblib")

    def keep_rows(bundle, selected):
        rows = np.flatnonzero(selected)
        index = [names.index(x) for x in bundle["common_features"]]
        pred = bundle["model"].predict(
            feature_views["x_semantic_b_clip"][rows][:, index]
            .astype(np.float32)
        )
        keep = np.zeros(len(selected), dtype=bool)
        keep[rows[pred >= float(bundle["threshold"])]] = True
        return keep

    a_keep = keep_rows(gate_a, a_selected)
    b_keep = keep_rows(gate_b, b_selected)
    rejected_a = a_selected & ~a_keep
    rejected_ab = (a_selected & ~a_keep) | (b_selected & ~b_keep)

    task_id = frame_deltas["task_id"].astype(np.int64)
    frame_pos = frame_deltas["frame_pos"].astype(np.int64)
    rejected_a_by_task: dict[int, set[int]] = {}
    rejected_b_by_task: dict[int, set[int]] = {}
    for row in np.flatnonzero(rejected_a):
        rejected_a_by_task.setdefault(int(task_id[row]), set()).add(
            int(frame_pos[row])
        )
    for row in np.flatnonzero(b_selected & ~b_keep):
        rejected_b_by_task.setdefault(int(task_id[row]), set()).add(
            int(frame_pos[row])
        )

    native = P2_ROOT.parent / "p3_r12_native_j5_valid793/k8_native"
    per_task_delta = {
        "gate_a_no_rescue": np.zeros(len(tasks), dtype=np.float64),
        "gate_ab_no_rescue": np.zeros(len(tasks), dtype=np.float64),
    }
    old_cache: dict[tuple[int, int], tuple[float, float, float]] = {}
    for ti, task in enumerate(tasks):
        if ti not in rejected_a_by_task and ti not in rejected_b_by_task:
            continue
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        n_frames = len(meta[video]["frames"])
        path = native / f"{ti:04d}.npz"
        with np.load(path, allow_pickle=True) as z:
            pos_values = z["frame_pos"].astype(np.int64)
            p1_j = z["p1_j"].astype(np.float64)
            p1_f = z["p1_f"].astype(np.float64)
            p2_j = z["p2_j"].astype(np.float64)
            p2_f = z["p2_f"].astype(np.float64)
            for pos, p1j, p1f, p2j, p2f in zip(
                pos_values, p1_j, p1_f, p2_j, p2_f
            ):
                old_cache[(ti, int(pos))] = (
                    float(50.0 * (p1j + p1f)),
                    float(50.0 * (p2j + p2f)),
                    float(0.0),
                )

        rejected_a_pos = rejected_a_by_task.get(ti, set())
        rejected_b_pos = rejected_b_by_task.get(ti, set())
        if not rejected_a_pos and not rejected_b_pos:
            continue

        anno_ids = [
            str(x)
            for x in meta[video]["expressions"][exp_id]["anno_id"]
        ]
        seqs = [mask_dict[anno] for anno in anno_ids]
        for pos in rejected_a_pos | rejected_b_pos:
            if (ti, pos) not in old_cache:
                continue
            p1_score, p2_score, _ = old_cache[(ti, pos)]
            gt_present = False
            for seq in seqs:
                if pos < len(seq) and seq[pos] is not None:
                    if coco.decode(seq[pos]).any():
                        gt_present = True
                        break
            empty_score = 100.0 if not gt_present else 0.0
            if pos in rejected_b_pos:
                delta_b = p1_score - p2_score
            else:
                delta_a = empty_score - p2_score
            if pos in rejected_a_pos:
                per_task_delta["gate_a_no_rescue"][ti] += (
                    delta_a / n_frames
                )
                per_task_delta["gate_ab_no_rescue"][ti] += (
                    delta_a / n_frames
                )
            if pos in rejected_b_pos:
                per_task_delta["gate_ab_no_rescue"][ti] += (
                    delta_b / n_frames
                )

    current_with_rescue = 61.515401846600675
    result = {
        "current_native_p2_with_rescue": current_with_rescue,
        "gate_a_no_rescue_total": float(
            current_with_rescue
            + per_task_delta["gate_a_no_rescue"].mean()
        ),
        "gate_ab_no_rescue_total": float(
            current_with_rescue
            + per_task_delta["gate_ab_no_rescue"].mean()
        ),
        "gate_a_no_rescue_delta_vs_current": float(
            per_task_delta["gate_a_no_rescue"].mean()
        ),
        "gate_ab_no_rescue_delta_vs_current": float(
            per_task_delta["gate_ab_no_rescue"].mean()
        ),
        "rejected_a": int(rejected_a.sum()),
        "rejected_b": int((b_selected & ~b_keep).sum()),
    }
    out = (
        DOC_ROOT
        / "reports/P2_GENERALIZATION_V4/out/"
        "valid793_ab_no_rescue.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
