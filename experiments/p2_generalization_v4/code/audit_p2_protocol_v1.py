#!/usr/bin/env python3
"""Offline anti-overfitting audit for the frozen SAMWISE P2 A/B policy.

This script does not modify the P2 runtime. It builds an action-level cache
across train529, fresh70, Ref-DAVIS17, and Ref-YouTube-VOS, then runs:

1. frozen component leave-one-out;
2. representation/domain invariance perturbations;
3. source-only video-group nested CV and conservative fallback thresholds.

Target labels are used only for offline validation and are never used to
select a threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
from pycocotools import mask as coco
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
CROSS_ROOT = DOC_ROOT / "reports/p1p2_zero_empty_cross_dataset_v1"
P2_REPORT_ROOT = DOC_ROOT / "reports/p2_identity_metric_v1"
MEG_ROOT = DOC_ROOT / "reports/mevis_generalization_v1"
OUT_ROOT = DOC_ROOT / "reports/P2_GENERALIZATION_V4"

GATE_A = MEG_ROOT / "p2a_gate.joblib"
GATE_B = MEG_ROOT / "p2b_gate.joblib"
MODEL_B = P2_REPORT_ROOT / "k8_always_b_expected_gain_v4/models.joblib"

B_THRESHOLD = 0.44586453783512114
CORRECT_MAX = 0.8
SEED = 20261226


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    )


def unpack_masks(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed, axis=-1).reshape(
        len(packed), 96, 96
    ).astype(bool)


def resize_mask(mask: np.ndarray) -> np.ndarray:
    return (
        cv2.resize(
            mask.astype(np.uint8),
            (96, 96),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )


def frame_jf(pred: np.ndarray, gt: np.ndarray, iou_fn, boundary_fn) -> float:
    if not pred.any() and not gt.any():
        return 100.0
    if not pred.any() or not gt.any():
        return 0.0
    j = float(iou_fn(gt[None], pred[None])[0])
    f = float(boundary_fn(gt[None], pred[None])[0])
    return 50.0 * (j + f)


def feature_group(name: str) -> str:
    if name.startswith("stable_prefix:"):
        return "temporal_history"
    if name.startswith("clip_"):
        return "clip_history"
    if name.startswith("clip3:"):
        return "clip_semantic"
    if name.startswith("motion"):
        return "motion"
    if name.startswith("dino"):
        return "dino_evidence"
    if name.startswith("patchmem:"):
        return "patch_memory"
    if name.startswith("region:"):
        return "region_quality"
    if name.startswith("nomem:"):
        return "nomem_support"
    return "identity_geometry"


def take_columns(
    x: np.ndarray, source_names: list[str], target_names: list[str]
) -> np.ndarray:
    index = [source_names.index(name) for name in target_names]
    return x[:, index].astype(np.float32)


def predict_gate(bundle: dict, x: np.ndarray) -> np.ndarray:
    return bundle["model"].predict(x).astype(np.float32)


def prefix_features_causal(
    values: np.ndarray, task_id: np.ndarray, frame_pos: np.ndarray
) -> np.ndarray:
    n, dim = values.shape
    out = np.zeros((n, dim * 3), dtype=np.float32)
    for task in np.unique(task_id).tolist():
        rows = np.flatnonzero(task_id == task)
        rows = rows[np.argsort(frame_pos[rows])]
        seq = values[rows].astype(np.float64)
        running_sum = np.cumsum(seq, axis=0)
        count = np.arange(1, len(rows) + 1, dtype=np.float64)[:, None]
        mean = running_sum / count
        ewma = np.empty_like(seq)
        ewma[0] = seq[0]
        for i in range(1, len(seq)):
            ewma[i] = 0.8 * ewma[i - 1] + 0.2 * seq[i]
        roll = np.empty_like(seq)
        for i in range(len(seq)):
            roll[i] = seq[max(0, i - 7) : i + 1].mean(axis=0)
        out[rows] = np.concatenate([mean, ewma, roll], axis=1)
    return out


def predict_b_model(bundle: dict, x: np.ndarray) -> np.ndarray:
    models = bundle["c15"]["p_models"]
    return np.mean(
        [model.predict_proba(x)[:, 1] for model in models], axis=0
    ).astype(np.float32)


def policy_delta(
    records: dict, keep: np.ndarray, task_denom: np.ndarray
) -> float:
    task = records["task"].astype(np.int64)
    contribution = (
        keep.astype(bool).astype(np.float64)
        * records["gain"].astype(np.float64)
        / task_denom[task]
    )
    per_task = np.bincount(task, weights=contribution, minlength=len(task_denom))
    return float(per_task.mean())


def weighted_delta_subset(
    gain: np.ndarray,
    keep: np.ndarray,
    task: np.ndarray,
    task_denom: np.ndarray,
) -> float:
    if len(task) == 0:
        return 0.0
    contribution = (
        keep.astype(np.float64)
        * gain.astype(np.float64)
        / task_denom[task]
    )
    summed = np.bincount(
        task,
        weights=contribution,
        minlength=len(task_denom),
    )
    return float(summed.mean())


def safe_auc(y: np.ndarray, score: np.ndarray) -> float | None:
    if len(y) < 2 or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, score))


def load_source_records(
    gate_names: list[str], b_names: list[str]
) -> dict:
    path = (
        DOC_ROOT
        / "reports/p3_r4_audit_v1/out/r4_train529_action_dataset.npz"
    )
    data = np.load(path, allow_pickle=True)
    source_names = [str(x) for x in data["feature_names"]]
    task_frames_npz = np.load(
        P2_REPORT_ROOT
        / "supported_always_policy_v1/train_frame_deltas.npz",
        allow_pickle=True,
    )
    task_frames = np.bincount(
        task_frames_npz["task_id"].astype(np.int64)
    ).astype(np.float32)
    category = data["category"].astype(np.int8)
    correct_cache = np.load(
        P2_REPORT_ROOT
        / "k8_always_train529_v1/root/"
        "clear_correct_head_v16_1531/predictions.npz",
        allow_pickle=True,
    )
    frame_correct = correct_cache["cache_correct"].astype(np.float32)
    correct_by_key = {
        (int(t), int(p)): float(value)
        for t, p, value in zip(
            task_frames_npz["task_id"].astype(np.int64),
            task_frames_npz["frame_pos"].astype(np.int64),
            correct_cache["cache_correct"].astype(np.float32),
        )
    }
    correct = np.asarray(
        [
            correct_by_key[(int(t), int(p))]
            for t, p in zip(data["task"], data["frame_pos"])
        ],
        dtype=np.float32,
    )
    combined_records = read_json(
        P2_REPORT_ROOT
        / "k8_always_train529_v1/features_combined/"
        "train_combined_records.json"
    )
    if len(combined_records) != len(frame_correct):
        raise ValueError("combined record count mismatch")
    if not (
        np.array_equal(
            np.asarray([int(r["task"]) for r in combined_records]),
            task_frames_npz["task_id"].astype(np.int64),
        )
        and np.array_equal(
            np.asarray([int(r["frame_pos"]) for r in combined_records]),
            task_frames_npz["frame_pos"].astype(np.int64),
        )
    ):
        raise ValueError("combined record frame order mismatch")
    always_quality_frame = np.asarray(
        [float(r["always_quality"]) for r in combined_records],
        dtype=np.float32,
    )
    p1_error_frame = (1.0 - frame_correct) * always_quality_frame
    prefix_frame = prefix_features_causal(
        p1_error_frame[:, None],
        task_frames_npz["task_id"].astype(np.int64),
        task_frames_npz["frame_pos"].astype(np.int64),
    )
    frame_index = {
        (int(t), int(p)): i
        for i, (t, p) in enumerate(
            zip(
                task_frames_npz["task_id"].astype(np.int64),
                task_frames_npz["frame_pos"].astype(np.int64),
            )
        )
    }
    derived_by_key = {
        (int(t), int(p)): {
            "correct_prob": float(
                frame_correct[frame_index[(int(t), int(p))]]
            ),
            "harm": float(
                correct_cache["cache_harm"][
                    frame_index[(int(t), int(p))]
                ]
            ),
            "p1_error_x_always_quality": float(
                p1_error_frame[frame_index[(int(t), int(p))]]
            ),
            "stable_prefix:p1_error_x_always_quality:mean": float(
                prefix_frame[frame_index[(int(t), int(p))], 0]
            ),
            "stable_prefix:p1_error_x_always_quality:ewma": float(
                prefix_frame[frame_index[(int(t), int(p))], 1]
            ),
            "stable_prefix:p1_error_x_always_quality:roll": float(
                prefix_frame[frame_index[(int(t), int(p))], 2]
            ),
        }
        for t, p in zip(data["task"], data["frame_pos"])
    }
    x_b_columns = []
    for name in b_names:
        if name in source_names:
            x_b_columns.append(
                data["features_before_action"][
                    :, source_names.index(name)
                ].astype(np.float32)
            )
        else:
            x_b_columns.append(
                np.asarray(
                    [
                        derived_by_key[(int(t), int(p))][name]
                        for t, p in zip(data["task"], data["frame_pos"])
                    ],
                    dtype=np.float32,
                )
            )
    x_b = np.column_stack(x_b_columns).astype(np.float32)
    if x_b.shape[1] != len(b_names):
        raise ValueError(("source B feature rebuild mismatch", x_b.shape))
    return {
        "name": "train529",
        "x_gate": take_columns(
            data["features_before_action"], source_names, gate_names
        ),
        "x_b": x_b.astype(np.float32),
        "category": category,
        "gain": data["gain_apply"].astype(np.float32),
        "task": data["task"].astype(np.int32),
        "frame_pos": data["frame_pos"].astype(np.int32),
        "video": data["video"].astype(str),
        "selected_orig": np.ones(len(category), dtype=bool),
        "p1_nonempty": np.ones(len(category), dtype=bool),
        "always_nonempty": np.ones(len(category), dtype=bool),
        "correct_prob": correct,
        "task_frames": task_frames,
    }


def sample_rows(
    a_rows: np.ndarray,
    b_selected: np.ndarray,
    b_other: np.ndarray,
    max_b_other: int = 2000,
) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    if len(b_other) > max_b_other:
        b_other = np.sort(
            rng.choice(b_other, size=max_b_other, replace=False)
        )
    return np.concatenate(
        [
            a_rows.astype(np.int64),
            b_selected.astype(np.int64),
            b_other.astype(np.int64),
        ]
    )


def compute_mevis_gain(
    work: Path,
    domain: str,
    selected_rows: np.ndarray,
    category: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    sys.path.insert(0, str(DOC_ROOT / "code/SAMWISE"))
    from tools.metrics import db_eval_boundary, db_eval_iou

    tasks = read_json(work / "main/p1/tasks.json")
    p2 = np.load(work / "main/p2/p2_actions.npz", allow_pickle=True)
    task_id = p2["task_id"].astype(np.int32)
    frame_pos = p2["frame_pos"].astype(np.int32)
    train_root = DOC_ROOT / "data/MeViS_v1/train"
    meta = read_json(train_root / "meta_expressions.json")["videos"]
    mask_dict = read_json(train_root / "mask_dict.json")

    gains = np.zeros(len(selected_rows), dtype=np.float32)
    evaluable = np.ones(len(selected_rows), dtype=bool)
    by_task: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for local, row in enumerate(selected_rows):
        by_task[int(task_id[row])].append((local, int(row)))

    for ti, items in by_task.items():
        task = tasks[ti]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frames = meta[video]["frames"]
        anno_ids = [
            str(x)
            for x in meta[video]["expressions"][exp_id]["anno_id"]
        ]
        with np.load(
            work / f"main/p2/k8_always/task_masks/{ti:04d}.npz",
            allow_pickle=True,
        ) as archive:
            p1_masks = unpack_masks(archive["p1_masks"])
            always_masks = unpack_masks(archive["always_masks"])
        for local, row in items:
            pos = int(frame_pos[row])
            if pos >= len(frames):
                evaluable[local] = False
                continue
            native = None
            for anno in anno_ids:
                seq = mask_dict[str(anno)]
                encoded = seq[pos] if pos < len(seq) else None
                if encoded is None:
                    continue
                current = coco.decode(encoded).astype(bool)
                native = current if native is None else native | current
            gt = (
                np.zeros((96, 96), dtype=bool)
                if native is None
                else resize_mask(native)
            )
            base = p1_masks[pos]
            post = (
                always_masks[pos]
                if category[local] == 0
                else (base | always_masks[pos])
            )
            gains[local] = frame_jf(
                post, gt, db_eval_iou, db_eval_boundary
            ) - frame_jf(base, gt, db_eval_iou, db_eval_boundary)
    return gains, evaluable


def load_mevis_domain(
    domain: str,
    work: Path,
    gate_names: list[str],
    b_names: list[str],
) -> dict:
    fv = np.load(
        work / "main/p2/feature_views_b/feature_views.npz",
        allow_pickle=True,
    )
    p2 = np.load(work / "main/p2/p2_actions.npz", allow_pickle=True)
    stable_names = [str(x) for x in fv["feature_names_semantic_stable"]]
    if stable_names != b_names:
        raise ValueError(("stable feature name mismatch", domain))

    p1_nonempty = fv["p1_nonempty"].astype(bool)
    always_nonempty = fv["always_nonempty"].astype(bool)
    a_rows = np.flatnonzero(~p1_nonempty & always_nonempty)
    b_selected = np.flatnonzero(p2["b_selected"].astype(bool))
    b_other = np.flatnonzero(
        p1_nonempty & always_nonempty & ~p2["b_selected"].astype(bool)
    )
    rows = sample_rows(a_rows, b_selected, b_other)
    selected_set = set(int(x) for x in b_selected)
    category = np.asarray(
        [0 if not p1_nonempty[r] else 1 for r in rows],
        dtype=np.int8,
    )
    selected_orig = np.asarray(
        [
            (not p1_nonempty[r]) or (int(r) in selected_set)
            for r in rows
        ],
        dtype=bool,
    )
    gains, evaluable = compute_mevis_gain(
        work, domain, rows, category
    )
    return {
        "name": domain,
        "x_gate": fv["x_semantic_b_clip"][rows].astype(np.float32)[
            :,
            [
                [
                    str(x)
                    for x in fv["feature_names_semantic_b_clip"]
                ].index(name)
                for name in gate_names
            ],
        ],
        "x_b": fv["x_semantic_stable"][rows].astype(np.float32),
        "category": category,
        "gain": gains,
        "task": p2["task_id"].astype(np.int32)[rows],
        "frame_pos": p2["frame_pos"].astype(np.int32)[rows],
        "video": p2["task_video"].astype(str)[
            p2["task_id"].astype(np.int32)[rows]
        ],
        "selected_orig": selected_orig,
        "p1_nonempty": p1_nonempty[rows],
        "always_nonempty": always_nonempty[rows],
        "correct_prob": fv["correct_prob"].astype(np.float32)[rows],
        "task_frames": fv["task_frames"].astype(np.float32),
        "evaluable": evaluable,
    }


def load_external_domain(
    domain: str,
    gate_names: list[str],
    b_names: list[str],
) -> dict:
    sys.path.insert(0, str(DOC_ROOT / "code/SAMWISE"))
    from tools.metrics import db_eval_boundary, db_eval_iou

    dataset_root = CROSS_ROOT / domain
    work = dataset_root / "main/p2"
    fv = np.load(
        work / "feature_views_b/feature_views.npz",
        allow_pickle=True,
    )
    p2 = np.load(work / "p2_actions.npz", allow_pickle=True)
    p1_nonempty = fv["p1_nonempty"].astype(bool)
    always_nonempty = fv["always_nonempty"].astype(bool)
    a_rows = np.flatnonzero(~p1_nonempty & always_nonempty)
    b_selected = np.flatnonzero(p2["b_selected"].astype(bool))
    b_other = np.flatnonzero(
        p1_nonempty & always_nonempty & ~p2["b_selected"].astype(bool)
    )
    rows = sample_rows(a_rows, b_selected, b_other)
    selected_set = set(int(x) for x in b_selected)
    category = np.asarray(
        [0 if not p1_nonempty[r] else 1 for r in rows],
        dtype=np.int8,
    )
    selected_orig = np.asarray(
        [
            (not p1_nonempty[r]) or (int(r) in selected_set)
            for r in rows
        ],
        dtype=bool,
    )
    task = p2["task_id"].astype(np.int32)[rows]
    pos_arr = p2["frame_pos"].astype(np.int32)[rows]

    if domain == "davis":
        tasks = read_json(dataset_root / "main/p1/tasks.json")
        meta = read_json(
            DOC_ROOT / "data/MeViS_v1/cross_davis17_valid/meta_expressions.json"
        )["videos"]
        gt_root = DOC_ROOT / "data/ref-davis/valid/Annotations"
        skip_first = False
    else:
        tasks = read_json(dataset_root / "main/p1/tasks.json")
        meta = read_json(
            DOC_ROOT
            / "data/ref-youtube-vos-1fps/meta_expressions/valid/meta_expressions.json"
        )["videos"]
        gt_root = DOC_ROOT / "data/ref-youtube-vos-1fps/valid/Annotations"
        skip_first = True

    gains = np.zeros(len(rows), dtype=np.float32)
    evaluable = np.ones(len(rows), dtype=bool)
    by_task: dict[int, list[int]] = defaultdict(list)
    for local, ti in enumerate(task):
        by_task[int(ti)].append(local)

    for ti, local_items in by_task.items():
        task_info = tasks[ti]
        video = str(task_info["video"])
        exp_id = str(task_info["exp_id"])
        frames = meta[video]["frames"]
        expr = meta[video]["expressions"][exp_id]
        raw_ids = expr.get("obj_id", [])
        if not isinstance(raw_ids, (list, tuple)):
            raw_ids = [raw_ids]
        obj_ids = [int(x) for x in raw_ids]
        with np.load(
            work / f"k8_always/task_masks/{ti:04d}.npz",
            allow_pickle=True,
        ) as archive:
            p1_masks = unpack_masks(archive["p1_masks"])
            always_masks = unpack_masks(archive["always_masks"])
        for local in local_items:
            pos = int(pos_arr[local])
            if pos >= len(frames) or (skip_first and pos == 0):
                evaluable[local] = False
                continue
            gt_path = gt_root / video / f"{frames[pos]}.png"
            if not gt_path.is_file():
                evaluable[local] = False
                continue
            labels = np.asarray(Image.open(gt_path))
            gt_native = np.isin(labels, obj_ids)
            gt = resize_mask(gt_native)
            base = p1_masks[pos]
            post = (
                always_masks[pos]
                if category[local] == 0
                else (base | always_masks[pos])
            )
            gains[local] = frame_jf(
                post, gt, db_eval_iou, db_eval_boundary
            ) - frame_jf(base, gt, db_eval_iou, db_eval_boundary)

    feature_names = [
        str(x) for x in fv["feature_names_semantic_b_clip"]
    ]
    gate_index = [feature_names.index(name) for name in gate_names]
    stable_names = [
        str(x) for x in fv["feature_names_semantic_stable"]
    ]
    if stable_names != b_names:
        raise ValueError(("external stable feature mismatch", domain))
    task_frames = fv["task_frames"].astype(np.float32)
    return {
        "name": domain,
        "x_gate": fv["x_semantic_b_clip"][rows][:, gate_index].astype(np.float32),
        "x_b": fv["x_semantic_stable"][rows].astype(np.float32),
        "category": category,
        "gain": gains,
        "task": task,
        "frame_pos": pos_arr,
        "video": p2["task_video"].astype(str)[task],
        "selected_orig": selected_orig,
        "p1_nonempty": p1_nonempty[rows],
        "always_nonempty": always_nonempty[rows],
        "correct_prob": fv["correct_prob"].astype(np.float32)[rows],
        "task_frames": task_frames,
        "evaluable": evaluable,
    }


def component_loo_report() -> dict:
    out = {}
    for dataset in ("davis", "ytvos"):
        root = CROSS_ROOT / dataset / "transfer_ablations"
        names = (
            "p1_only",
            "p1_rescue",
            "p2_a_only",
            "p2_a_only_rescue",
            "p2_b_only",
            "p2_b_only_rescue",
            "p2_full_no_rescue",
            "p2_full_rescue",
        )
        scores = {}
        for name in names:
            payload = read_json(root / name / "evaluation/score.json")
            scores[name] = float(payload["jf_percent"])
        full = scores["p2_full_rescue"]
        out[dataset] = {
            "scores": scores,
            "loo_from_full": {
                "remove_rescue": scores["p2_full_no_rescue"] - full,
                "remove_A": scores["p2_b_only_rescue"] - full,
                "remove_B": scores["p2_a_only_rescue"] - full,
                "remove_A_and_B": scores["p1_rescue"] - full,
            },
            "rescue_delta": {
                "on_p1": scores["p1_rescue"] - scores["p1_only"],
                "on_a": scores["p2_a_only_rescue"] - scores["p2_a_only"],
                "on_b": scores["p2_b_only_rescue"] - scores["p2_b_only"],
                "on_ab": scores["p2_full_rescue"] - scores["p2_full_no_rescue"],
            },
        }
    fresh = read_json(MEG_ROOT / "fresh70_ab_gates.json")
    fresh_scores = {
        row["name"]: float(row["jf"])
        for row in fresh["variants"]
    }
    out["source_fresh70"] = {
        "scores": fresh_scores,
        "delta_vs_p1": {
            row["name"]: float(row["delta_vs_p1"])
            for row in fresh["variants"]
        },
    }
    return out


def model_scores(
    records: dict,
    gate_a_model,
    gate_b_model,
    b_model,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a_score = np.full(len(records["gain"]), np.nan, dtype=np.float32)
    b_score = np.full(len(records["gain"]), np.nan, dtype=np.float32)
    b_head = np.full(len(records["gain"]), np.nan, dtype=np.float32)
    a_mask = records["category"] == 0
    b_mask = records["category"] == 1
    a_score[a_mask] = predict_gate(
        gate_a_model, records["x_gate"][a_mask]
    )
    b_score[b_mask] = predict_gate(
        gate_b_model, records["x_gate"][b_mask]
    )
    b_head[b_mask] = predict_b_model(
        b_model, records["x_b"][b_mask]
    )
    return a_score, b_score, b_head


def source_oof_scores(
    records: dict, gate_a_model, gate_b_model, b_model
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = records
    a_score = np.full(len(source["gain"]), np.nan, dtype=np.float32)
    b_score = np.full(len(source["gain"]), np.nan, dtype=np.float32)
    b_head = np.full(len(source["gain"]), np.nan, dtype=np.float32)
    for category, output, seed_base in (
        (0, a_score, 1000),
        (1, b_score, 2100),
    ):
        mask = source["category"] == category
        x = source["x_gate"][mask]
        y = source["gain"][mask]
        video = source["video"][mask]
        rows = np.flatnonzero(mask)
        pred = np.zeros(len(x), dtype=np.float32)
        for fold, (fit, val) in enumerate(
            GroupKFold(n_splits=5).split(x, y, video)
        ):
            model = hgb_model(seed_base + fold)
            model.fit(x[fit], y[fit])
            pred[val] = model.predict(x[val])
        output[rows] = pred

    mask = source["category"] == 1
    rows = np.flatnonzero(mask)
    for row in rows:
        digest = hashlib.sha256(
            f"samwise-p2-counterfactual-v1|{source['video'][row]}".encode()
        ).hexdigest()
        fold = int(digest[:8], 16) % 5
        b_head[row] = b_model["c15"]["p_models"][fold].predict_proba(
            source["x_b"][row : row + 1]
        )[0, 1]
    return a_score, b_score, b_head


def score_report(records: dict, scores: dict) -> dict:
    output = {"n": int(len(records["gain"]))}
    evaluable = records.get(
        "evaluable", np.ones(len(records["gain"]), dtype=bool)
    )
    for component, score in scores.items():
        cat = 0 if component.startswith("A") else 1
        mask = (
            (records["category"] == cat)
            & evaluable
            & np.isfinite(score)
        )
        output[component] = {
            "n": int(mask.sum()),
            "mean": float(score[mask].mean()),
            "std": float(score[mask].std()),
            "auroc_gain_gt_0": safe_auc(
                (records["gain"][mask] > 0).astype(np.int8),
                score[mask],
            ),
            "selected_rate_threshold": float(
                np.mean(score[mask] >= (
                    float(GATE_A_THRESHOLD)
                    if cat == 0
                    else float(GATE_B_THRESHOLD)
                ))
            )
            if component.endswith("gate")
            else None,
        }
    return output


def domain_shift_report(
    source: dict,
    target: dict,
    feature_names: list[str],
) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, name in enumerate(feature_names):
        groups[feature_group(name)].append(i)
    output = {}
    for group, cols in sorted(groups.items()):
        smds = []
        domain_aucs = []
        for cat in (0, 1):
            src = source["x_gate"][source["category"] == cat]
            tgt = target["x_gate"][target["category"] == cat]
            if len(src) < 10 or len(tgt) < 10:
                continue
            src_group = src[:, cols]
            tgt_group = tgt[:, cols]
            mean_s = src_group.mean(0)
            std_s = np.maximum(src_group.std(0), 1e-6)
            mean_t = tgt_group.mean(0)
            smds.extend(np.abs((mean_t - mean_s) / std_s).tolist())
            rng = np.random.default_rng(SEED)
            n = min(len(src_group), len(tgt_group), 1000)
            s_idx = rng.choice(len(src_group), n, replace=False)
            t_idx = rng.choice(len(tgt_group), n, replace=False)
            for col in range(len(cols)):
                y = np.r_[
                    np.zeros(n, dtype=np.int8),
                    np.ones(n, dtype=np.int8),
                ]
                v = np.r_[
                    src_group[s_idx, col],
                    tgt_group[t_idx, col],
                ]
                auc = safe_auc(y, v)
                if auc is not None:
                    domain_aucs.append(abs(2.0 * auc - 1.0))
        output[group] = {
            "features": len(cols),
            "abs_smd_p50": (
                float(np.quantile(smds, 0.5)) if smds else None
            ),
            "abs_smd_p90": (
                float(np.quantile(smds, 0.9)) if smds else None
            ),
            "fraction_abs_smd_gt_1": (
                float(np.mean(np.asarray(smds) > 1.0))
                if smds
                else None
            ),
            "domain_separability_p50": (
                float(np.quantile(domain_aucs, 0.5))
                if domain_aucs
                else None
            ),
            "domain_separability_p90": (
                float(np.quantile(domain_aucs, 0.9))
                if domain_aucs
                else None
            ),
        }
    return output


def replace_groups_and_score(
    source: dict,
    target: dict,
    feature_names: list[str],
    baseline: np.ndarray,
    model_kind: str,
    gate_model,
    gate_b_model,
    b_model,
) -> dict:
    groups: dict[str, list[int]] = defaultdict(list)
    for i, name in enumerate(feature_names):
        groups[feature_group(name)].append(i)
    output = {}
    for group, cols in sorted(groups.items()):
        flipped = []
        shifts = []
        categories = (1,) if model_kind == "b_head" else (0, 1)
        for cat in categories:
            src_idx = np.flatnonzero(source["category"] == cat)
            tgt_idx = np.flatnonzero(target["category"] == cat)
            if not len(src_idx) or not len(tgt_idx):
                continue
            x = (
                target["x_gate"][tgt_idx]
                if model_kind == "gate"
                else target["x_b"][tgt_idx]
            )
            src_x = (
                source["x_gate"][src_idx]
                if model_kind == "gate"
                else source["x_b"][src_idx]
            )
            rng = np.random.default_rng(SEED + cat)
            sampled = src_x[
                rng.choice(
                    len(src_x),
                    size=len(tgt_idx),
                    replace=len(src_x) < len(tgt_idx),
                )
            ]
            perturbed = x.copy()
            perturbed[:, cols] = sampled[:, cols]
            if model_kind == "gate":
                score = predict_gate(
                    gate_model if cat == 0 else gate_b_model,
                    perturbed,
                )
            else:
                score = predict_b_model(b_model, perturbed)
            base = baseline[tgt_idx]
            if model_kind == "gate":
                threshold = (
                    GATE_A_THRESHOLD if cat == 0 else GATE_B_THRESHOLD
                )
                flipped.extend(
                    ((score >= threshold) != (base >= threshold)).tolist()
                )
            else:
                flipped.extend(
                    ((score >= B_THRESHOLD) != (base >= B_THRESHOLD)).tolist()
                )
            shifts.extend(np.abs(score - base).tolist())
        output[group] = {
            "selection_flip_rate": (
                float(np.mean(flipped)) if flipped else None
            ),
            "mean_abs_score_shift": (
                float(np.mean(shifts)) if shifts else None
            ),
        }
    return output


def shuffle_groups_and_score(
    records: dict,
    feature_names: list[str],
    baseline: np.ndarray,
    selected_groups: set[str],
    model_kind: str,
    gate_a_model,
    gate_b_model,
    b_model,
) -> dict:
    cols = [
        i
        for i, name in enumerate(feature_names)
        if feature_group(name) in selected_groups
    ]
    x = (
        records["x_gate"].copy()
        if model_kind == "gate"
        else records["x_b"].copy()
    )
    rng = np.random.default_rng(SEED)
    order = np.lexsort((records["frame_pos"], records["task"]))
    task = records["task"][order]
    splits = np.flatnonzero(np.diff(task)) + 1
    blocks = np.split(order, splits)
    for block in blocks:
        if len(block) > 1:
            perm = rng.permutation(block)
            x[np.ix_(block, cols)] = x[np.ix_(perm, cols)]
    if model_kind == "gate":
        score = np.zeros(len(x), dtype=np.float32)
        for cat, model in ((0, gate_a_model), (1, gate_b_model)):
            mask = records["category"] == cat
            if mask.any():
                score[mask] = predict_gate(model, x[mask])
    else:
        score = predict_b_model(b_model, x)
    flips = []
    categories = (1,) if model_kind == "b_head" else (0, 1)
    for cat in categories:
        mask = records["category"] == cat
        if not mask.any():
            continue
        if model_kind == "gate":
            threshold = (
                GATE_A_THRESHOLD if cat == 0 else GATE_B_THRESHOLD
            )
            flips.extend(
                (
                    (score[mask] >= threshold)
                    != (baseline[mask] >= threshold)
                ).tolist()
            )
        else:
            flips.extend(
                (
                    (score[mask] >= B_THRESHOLD)
                    != (baseline[mask] >= B_THRESHOLD)
                ).tolist()
            )
    return {
        "groups": sorted(selected_groups),
        "selection_flip_rate": float(np.mean(flips)) if flips else None,
        "mean_abs_score_shift": float(np.mean(
            np.abs(
                score[np.isin(records["category"], categories)]
                - baseline[np.isin(records["category"], categories)]
            )
        )),
    }


def hgb_model(seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=35,
        learning_rate=0.05,
        max_leaf_nodes=7,
        min_samples_leaf=30,
        l2_regularization=30,
        max_features=0.35,
        max_bins=32,
        early_stopping=False,
        random_state=seed,
    )


def select_threshold(
    score: np.ndarray,
    gain: np.ndarray,
    task: np.ndarray,
    task_denom: np.ndarray,
) -> tuple[float, float, int]:
    grid = np.quantile(score, np.linspace(0.0, 0.95, 96))
    best = (float(grid[0]), -1e9, 0)
    for threshold in grid:
        keep = score >= threshold
        delta = weighted_delta_subset(
            gain, keep, task, task_denom
        )
        if delta > best[1]:
            best = (float(threshold), delta, int(keep.sum()))
    return best


def nested_cv(
    source: dict,
    category: int,
    seed_base: int,
) -> dict:
    mask = source["category"] == category
    x = source["x_gate"][mask]
    gain = source["gain"][mask]
    video = source["video"][mask]
    task = source["task"][mask]
    denom = source["task_frames"]
    outer = GroupKFold(n_splits=5)
    oof_score = np.zeros(len(x), dtype=np.float32)
    folds = []
    for fold, (train_idx, val_idx) in enumerate(
        outer.split(x, gain, video)
    ):
        inner_oof = np.zeros(len(train_idx), dtype=np.float32)
        inner = GroupKFold(n_splits=4)
        for inner_fold, (fit_idx, hold_idx) in enumerate(
            inner.split(
                train_idx,
                gain[train_idx],
                video[train_idx],
            )
        ):
            model = hgb_model(seed_base + fold * 10 + inner_fold)
            model.fit(x[train_idx[fit_idx]], gain[train_idx[fit_idx]])
            inner_oof[hold_idx] = model.predict(
                x[train_idx[hold_idx]]
            )
        threshold, _, _ = select_threshold(
            inner_oof,
            gain[train_idx],
            task[train_idx],
            denom,
        )
        model = hgb_model(seed_base + 100 + fold)
        model.fit(x[train_idx], gain[train_idx])
        pred = model.predict(x[val_idx]).astype(np.float32)
        oof_score[val_idx] = pred
        val_delta = weighted_delta_subset(
            gain[val_idx],
            pred >= threshold,
            task[val_idx],
            denom,
        )
        all_delta = weighted_delta_subset(
            gain[val_idx],
            np.ones(len(val_idx), dtype=bool),
            task[val_idx],
            denom,
        )
        folds.append(
            {
                "fold": fold,
                "threshold": float(threshold),
                "selected": int((pred >= threshold).sum()),
                "actions": int(len(val_idx)),
                "validation_delta": float(val_delta),
                "all_action_delta": float(all_delta),
                "auroc": safe_auc(
                    (gain[val_idx] > 0).astype(np.int8), pred
                ),
                "fold_ids_internal": True,
            }
        )

    threshold, delta, selected = select_threshold(
        oof_score, gain, task, denom
    )
    # Stricter source-only threshold: retain >=90% of best nested OOF gain
    # while keeping every outer fold non-negative.
    fold_of_row = np.zeros(len(x), dtype=np.int8)
    outer = GroupKFold(n_splits=5)
    for fold, (_, val_idx) in enumerate(outer.split(x, gain, video)):
        fold_of_row[val_idx] = fold
    strict_threshold = float(np.quantile(oof_score, 0.95))
    strict_delta = -1e9
    for candidate in reversed(
        np.quantile(oof_score, np.linspace(0.0, 0.95, 96))
    ):
        keep = oof_score >= candidate
        overall = weighted_delta_subset(
            gain, keep, task, denom
        )
        fold_deltas = []
        for fold in range(5):
            fm = fold_of_row == fold
            fold_deltas.append(
                weighted_delta_subset(
                    gain[fm], keep[fm], task[fm], denom
                )
            )
        if overall >= 0.9 * delta and min(fold_deltas) >= 0.0:
            strict_threshold = float(candidate)
            strict_delta = float(overall)
            break
    return {
        "threshold_selected_oof": threshold,
        "oof_delta": delta,
        "oof_selected": selected,
        "oof_auroc": safe_auc(
            (gain > 0).astype(np.int8), oof_score
        ),
        "mean_fold_delta": float(
            np.mean([f["validation_delta"] for f in folds])
        ),
        "worst_fold_delta": float(
            min(f["validation_delta"] for f in folds)
        ),
        "strict_threshold": strict_threshold,
        "strict_oof_delta": strict_delta,
        "folds": folds,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = parser.parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)

    gate_a_model = joblib.load(GATE_A)
    gate_b_model = joblib.load(GATE_B)
    b_model = joblib.load(MODEL_B)
    gate_names = [str(x) for x in gate_a_model["common_features"]]
    if gate_names != [str(x) for x in gate_b_model["common_features"]]:
        raise ValueError("A/B gate feature order differs")

    probe = np.load(
        MEG_ROOT / "work70x1/main/p2/feature_views_b/feature_views.npz",
        allow_pickle=True,
    )
    b_names = [
        str(x) for x in probe["feature_names_semantic_stable"]
    ]

    records = {
        "train529": load_source_records(gate_names, b_names),
        "fresh70": load_mevis_domain(
            "fresh70", MEG_ROOT / "work70x1", gate_names, b_names
        ),
        "davis": load_external_domain("davis", gate_names, b_names),
        "ytvos": load_external_domain("ytvos", gate_names, b_names),
    }
    cache_payload = {}
    for domain, rec in records.items():
        for key in (
            "x_gate",
            "x_b",
            "category",
            "gain",
            "task",
            "frame_pos",
            "selected_orig",
            "p1_nonempty",
            "always_nonempty",
            "correct_prob",
            "task_frames",
        ):
            cache_payload[f"{domain}__{key}"] = rec[key]
        cache_payload[f"{domain}__video"] = np.asarray(
            rec["video"], dtype=str
        )
        cache_payload[f"{domain}__evaluable"] = np.asarray(
            rec.get(
                "evaluable",
                np.ones(len(rec["gain"]), dtype=bool),
            ),
            dtype=bool,
        )
    np.savez_compressed(
        args.out_root / "action_records.npz", **cache_payload
    )

    global GATE_A_THRESHOLD, GATE_B_THRESHOLD
    GATE_A_THRESHOLD = float(gate_a_model["threshold"])
    GATE_B_THRESHOLD = float(gate_b_model["threshold"])

    all_scores = {
        name: model_scores(rec, gate_a_model, gate_b_model, b_model)
        for name, rec in records.items()
    }

    # Proxy component policy scores. These are 96x96 expression-macro J&F deltas.
    proxy_policies = {}
    for name, rec in records.items():
        a_score, b_score, b_head = all_scores[name]
        cat = rec["category"]
        orig = rec["selected_orig"]
        a_orig = orig & (cat == 0)
        b_orig = orig & (cat == 1)
        a_gate = a_orig & (a_score >= GATE_A_THRESHOLD)
        b_gate = b_orig & (b_score >= GATE_B_THRESHOLD)
        task_denom = rec["task_frames"].astype(np.float64)
        if name == "ytvos":
            task_denom = np.maximum(task_denom - 1.0, 1.0)
        proxy_policies[name] = {
            "p1": 0.0,
            "full_A": policy_delta(rec, a_orig, task_denom),
            "full_B": policy_delta(rec, b_orig, task_denom),
            "full_AB": policy_delta(rec, a_orig | b_orig, task_denom),
            "gate_A": policy_delta(rec, a_gate, task_denom),
            "gate_B": policy_delta(rec, b_gate, task_denom),
            "gate_AB": policy_delta(
                rec, a_gate | b_gate, task_denom
            ),
            "actions": {
                "A_original": int(a_orig.sum()),
                "B_original": int(b_orig.sum()),
                "A_gate": int(a_gate.sum()),
                "B_gate": int(b_gate.sum()),
            },
        }

    nested = {
        "A": nested_cv(records["train529"], 0, 1000),
        "B": nested_cv(records["train529"], 1, 2100),
    }

    # Source-only strict thresholds are applied unchanged to all domains.
    strict = {"A": nested["A"]["strict_threshold"], "B": nested["B"]["strict_threshold"]}
    strict_proxy = {}
    for name, rec in records.items():
        a_score, b_score, _ = all_scores[name]
        cat = rec["category"]
        orig = rec["selected_orig"]
        a_orig = orig & (cat == 0)
        b_orig = orig & (cat == 1)
        a_strict = a_orig & (a_score >= strict["A"])
        b_strict = b_orig & (b_score >= strict["B"])
        task_denom = rec["task_frames"].astype(np.float64)
        if name == "ytvos":
            task_denom = np.maximum(task_denom - 1.0, 1.0)
        strict_proxy[name] = {
            "strict_A": policy_delta(rec, a_strict, task_denom),
            "strict_B": policy_delta(rec, b_strict, task_denom),
            "strict_AB": policy_delta(
                rec, a_strict | b_strict, task_denom
            ),
            "actions": {
                "A": int(a_strict.sum()),
                "B": int(b_strict.sum()),
            },
        }

    score_reports = {
        "train529": score_report(
            records["train529"],
            dict(zip(
                ("A_gate", "B_gate", "B_head"),
                source_oof_scores(
                    records["train529"],
                    gate_a_model,
                    gate_b_model,
                    b_model,
                ),
            )),
        )
    }
    production_b = read_json(
        P2_REPORT_ROOT
        / "k8_always_b_expected_gain_v4/analysis.json"
    )
    full_pool_auc = next(
        float(row["auc_pos"])
        for row in production_b["results"]["train"]
        if row["score"] == "c15:p_pos"
    )
    score_reports["train529"]["B_head"][
        "full_candidate_pool_auroc_oof"
    ] = full_pool_auc
    score_reports["train529"]["B_head"]["context"] = (
        "auroc_gain_gt_0 is on the selected supported-action subset; "
        "full_candidate_pool_auroc_oof is the production OOF value"
    )
    for name, rec in records.items():
        if name == "train529":
            continue
        a_score, b_score, b_head = all_scores[name]
        score_reports[name] = score_report(
            rec,
            {
                "A_gate": a_score,
                "B_gate": b_score,
                "B_head": b_head,
            },
        )

    shift_reports = {}
    for target in ("fresh70", "davis", "ytvos"):
        shift_reports[target] = domain_shift_report(
            records["train529"], records[target], gate_names
        )

    replacement_reports = {}
    shuffle_reports = {}
    for target in ("fresh70", "davis", "ytvos"):
        a_score, b_score, b_head = all_scores[target]
        gate_baseline = np.where(
            records[target]["category"] == 0, a_score, b_score
        )
        gate_replace = replace_groups_and_score(
            records["train529"],
            records[target],
            gate_names,
            gate_baseline,
            "gate",
            gate_a_model,
            gate_b_model,
            b_model,
        )
        replacement_reports[target] = {
            "risk_gates": gate_replace,
            "B_head": replace_groups_and_score(
                records["train529"],
                records[target],
                b_names,
                b_head,
                "b_head",
                gate_a_model,
                gate_b_model,
                b_model,
            ),
        }
        shuffle_reports[target] = {
            "gate_temporal": shuffle_groups_and_score(
                records[target],
                gate_names,
                gate_baseline,
                {"temporal_history"},
                "gate",
                gate_a_model,
                gate_b_model,
                b_model,
            ),
            "gate_context": shuffle_groups_and_score(
                records[target],
                gate_names,
                gate_baseline,
                {
                    "patch_memory",
                    "region_quality",
                    "nomem_support",
                },
                "gate",
                gate_a_model,
                gate_b_model,
                b_model,
            ),
            "gate_clip_history": shuffle_groups_and_score(
                records[target],
                gate_names,
                gate_baseline,
                {"clip_history", "clip_semantic"},
                "gate",
                gate_a_model,
                gate_b_model,
                b_model,
            ),
            "b_head_temporal": shuffle_groups_and_score(
                records[target],
                b_names,
                b_head,
                {"temporal_history"},
                "b_head",
                gate_a_model,
                gate_b_model,
                b_model,
            ),
            "b_head_context": shuffle_groups_and_score(
                records[target],
                b_names,
                b_head,
                {
                    "patch_memory",
                    "region_quality",
                    "nomem_support",
                },
                "b_head",
                gate_a_model,
                gate_b_model,
                b_model,
            ),
        }

    report = {
        "version": "p2-generalization-protocol-audit-v1",
        "protocol": {
            "strict_causal": True,
            "clip_window": 8,
            "future_frames": False,
            "online_llm": False,
            "v4_read": False,
            "extra223_read": False,
            "target_labels_used_for_selection": False,
            "source_selection_split": "train529 video-group nested CV",
        },
        "thresholds": {
            "gate_A_existing": GATE_A_THRESHOLD,
            "gate_B_existing": GATE_B_THRESHOLD,
            "strict_A_source_only": strict["A"],
            "strict_B_source_only": strict["B"],
            "b_head_existing": B_THRESHOLD,
            "correct_max": CORRECT_MAX,
        },
        "component_loo": component_loo_report(),
        "proxy_policy_scores": proxy_policies,
        "strict_fallback_proxy_scores": strict_proxy,
        "nested_cv_source": nested,
        "frozen_score_audit": score_reports,
        "domain_shift": shift_reports,
        "feature_replacement": replacement_reports,
        "context_shuffle": shuffle_reports,
    }
    write_json(args.out_root / "audit_report.json", report)
    print(json.dumps(
        {
            "out": str(args.out_root / "audit_report.json"),
            "nested_cv": {
                k: {
                    "oof_delta": v["oof_delta"],
                    "worst_fold_delta": v["worst_fold_delta"],
                    "strict_threshold": v["strict_threshold"],
                    "strict_oof_delta": v["strict_oof_delta"],
                }
                for k, v in nested.items()
            },
            "proxy_policy_scores": proxy_policies,
            "strict_fallback_proxy_scores": strict_proxy,
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
