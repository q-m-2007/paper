#!/usr/bin/env python3
"""One-shot R1 pixel-correction value objective validation.

This script uses the exact 496-feature CCMF v3 clean feature budget. It trains
one matched old-target head and one four-ratio pixel-correction head on the
same five folds of a fixed 260-task source OOF sample. No threshold or epoch
scan is performed.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"
os.environ["VECLIB_MAXIMUM_THREADS"] = "4"
os.environ["BLIS_NUM_THREADS"] = "4"

import joblib
import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import roc_auc_score


DOC = Path("/mnt/data0/qiaomai/Documents")
P2 = DOC / "reports/p2_identity_metric_v1"
RUN = P2 / "k8_always_train529_v1"
F = RUN / "features_combined"
AUDIT = (
    DOC
    / "reports/p1p2_r1_component_correction_v1/"
    "candidate_reconstruction_audit.json"
)
OUT = DOC / "reports/p1p2_r1_component_correction_v1_run2"
R0_SAMPLE = (
    DOC / "reports/p1p2_ccmf_rescue_mvp_v1/r0_source/source_sample_manifest.json"
)

CODE = P2 / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from evaluate_patch_gate_jf_v1 import _gt_mask, _unpack  # noqa: E402
from train_b_action_context_v1 import _aggregates  # noqa: E402
from train_ccmf_component_quality_oof_v1 import (  # noqa: E402
    EXTRA_KEYS,
    P1_KEYS,
    _gate_grids,
)
from train_ccmf_component_quality_oof_v2 import (  # noqa: E402
    _component_aggregates_v2,
    _frame_extras,
    _parse,
)
from train_ccmf_component_quality_oof_v3 import (  # noqa: E402
    LEAKY_FRAME_COLUMNS,
    _clean_semantic_frame_base,
)
from train_k8_always_b_expected_gain_v1 import _load as _load_policy  # noqa: E402
from train_patch_gate_v1 import _norm  # noqa: E402


EMPTY_ENTER = 0.4519179178628365
EMPTY_EXIT = 0.3163425425039853
A_THRESHOLD = 0.7496240210807781
FROZEN_CCMF_THRESHOLD = 1.0
R1_THRESHOLD = 0.0
EXPECTED_X_DIM = 496


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _acquire_one_shot_lock(out: Path) -> Path:
    outputs = (
        "pre_run_manifest.json",
        "sample_manifest.json",
        "r1_predictions.npz",
        "r1_models.joblib",
        "r1_report.json",
    )
    existing = [name for name in outputs if (out / name).exists()]
    if existing:
        raise RuntimeError(("R1 output already exists", existing))
    lock = out / ".r1_run.lock"
    try:
        fd = os.open(
            lock,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o644,
        )
    except FileExistsError as exc:
        raise RuntimeError("R1 one-shot lock already exists") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"pid": os.getpid()}) + "\n")
    return lock


def _verify_frozen_assets() -> tuple[Path, dict]:
    path = (
        DOC
        / "reports/p1p2_ccmf_rescue_mvp_v1/frozen_assets.json"
    )
    assets = json.loads(path.read_text())
    thresholds = assets["thresholds"]
    expected_thresholds = {
        "empty_enter_absent_score": EMPTY_ENTER,
        "empty_exit_absent_score": EMPTY_EXIT,
        "a_gate": A_THRESHOLD,
        "ccmf_pred_jf": FROZEN_CCMF_THRESHOLD,
    }
    for key, expected in expected_thresholds.items():
        if not np.isclose(
            float(thresholds[key]), expected, rtol=0.0, atol=1e-12
        ):
            raise RuntimeError(("frozen threshold drift", key))
    for name, model in assets["models"].items():
        observed = _sha256(Path(model["path"]))
        if observed != model["expected_sha256"]:
            raise RuntimeError(("frozen model hash mismatch", name))
    return path, assets


def _video_fold(video: str) -> int:
    value = hashlib.sha256(
        f"samwise-p2-counterfactual-v1|{video}".encode()
    ).hexdigest()
    return int(value[:8], 16) % 5


def _hysteresis(
    task_id: np.ndarray,
    frame_pos: np.ndarray,
    score: np.ndarray,
) -> np.ndarray:
    out = np.zeros(len(score), dtype=np.float32)
    for task in np.unique(task_id):
        rows = np.flatnonzero(task_id == task)
        rows = rows[np.argsort(frame_pos[rows])]
        active = False
        for row in rows:
            value = float(score[row])
            if active:
                if value < EMPTY_EXIT:
                    active = False
            elif value >= EMPTY_ENTER:
                active = True
            out[row] = 1.0 if active else 0.0
    return out


def _norm_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.clip(a.astype(np.float64), 0.0, 1.0)
    b = np.clip(b.astype(np.float64), 0.0, 1.0)
    total = a + b
    valid = total > 1e-8
    aa = np.where(valid, a / np.maximum(total, 1e-8), 0.5)
    bb = np.where(valid, b / np.maximum(total, 1e-8), 0.5)
    return aa.astype(np.float32), bb.astype(np.float32)


def _hgb() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_iter=200,
        learning_rate=0.03,
        max_leaf_nodes=15,
        min_samples_leaf=80,
        l2_regularization=50.0,
        max_features=0.50,
        early_stopping=False,
        max_bins=64,
        random_state=0,
    )


def _hgb_classifier() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        loss="log_loss",
        max_iter=200,
        learning_rate=0.03,
        max_leaf_nodes=15,
        min_samples_leaf=80,
        l2_regularization=50.0,
        max_features=0.50,
        early_stopping=False,
        max_bins=64,
        random_state=0,
    )


def _fit_hgb(
    x: np.ndarray,
    target: np.ndarray,
    weight: np.ndarray,
    fit_rows: np.ndarray,
    valid_rows: np.ndarray,
    target_mask: np.ndarray | None,
    seed: int,
) -> tuple[HistGradientBoostingRegressor | None, np.ndarray, dict]:
    use = fit_rows.copy()
    if target_mask is not None:
        use &= target_mask
    values_all = target[use]
    meta = {
        "fit_rows_with_nonzero_weight": int((use & (weight > 0)).sum()),
        "target_rows": int(len(values_all)),
        "target_mean": (
            float(values_all.mean()) if len(values_all) else None
        ),
        "target_std": (
            float(values_all.std()) if len(values_all) else None
        ),
        "fallback": "fitted",
    }
    if int(use.sum()) < 100:
        meta["fallback"] = "insufficient_rows_zero"
        return None, np.zeros(
            int(valid_rows.sum()), dtype=np.float32
        ), meta
    values = values_all
    if float(values.std()) < 1e-8:
        meta["fallback"] = "constant_train_mean"
        return None, np.full(
            int(valid_rows.sum()), float(values.mean()), dtype=np.float32
        ), meta
    model = _hgb()
    model.set_params(random_state=seed)
    model.fit(
        x[use],
        values,
        sample_weight=weight[use],
    )
    return (
        model,
        model.predict(x[valid_rows]).astype(np.float32),
        meta,
    )


def _fit_hgb_classifier(
    x: np.ndarray,
    target: np.ndarray,
    weight: np.ndarray,
    fit_rows: np.ndarray,
    valid_rows: np.ndarray,
    target_mask: np.ndarray | None,
    seed: int,
) -> tuple[HistGradientBoostingClassifier | None, np.ndarray, dict]:
    use = fit_rows.copy()
    if target_mask is not None:
        use &= target_mask
    values_all = target[use].astype(np.int8)
    meta = {
        "fit_rows_with_nonzero_weight": int((use & (weight > 0)).sum()),
        "target_rows": int(len(values_all)),
        "positive_rows": int(values_all.sum()) if len(values_all) else 0,
        "positive_rate": (
            float(values_all.mean()) if len(values_all) else None
        ),
        "fallback": "fitted",
    }
    if int(use.sum()) < 100:
        meta["fallback"] = "insufficient_rows_zero"
        return None, np.zeros(
            int(valid_rows.sum()), dtype=np.float32
        ), meta
    if np.unique(values_all).size < 2:
        meta["fallback"] = "constant_train_rate"
        return None, np.full(
            int(valid_rows.sum()),
            float(values_all.mean()),
            dtype=np.float32,
        ), meta
    model = _hgb_classifier()
    model.set_params(random_state=seed)
    model.fit(
        x[use],
        values_all,
        sample_weight=weight[use],
    )
    return (
        model,
        model.predict_proba(x[valid_rows])[:, 1].astype(np.float32),
        meta,
    )


def _build_pixel_targets(
    d: dict[str, np.ndarray],
    tasks: list[dict],
    supervised_tasks: np.ndarray,
) -> dict[str, np.ndarray]:
    """Construct mask-only areas for all rows and GT ratios for fit tasks.

    Candidate masks and D+/D- areas do not use GT. GT is loaded only for the
    260 selected fitting tasks, each of which is a training fold in four of the
    five outer folds. Evaluation-only GT diagnostics are computed later.
    """
    mask_root = RUN / "tasks/cache249_plus_extra200_plus_v3"
    masks_dir = mask_root / "task_masks"
    data_root = DOC / "data/MeViS_v1/train"
    meta = json.loads(
        (data_root / "meta_expressions.json").read_text()
    )["videos"]
    mask_dict = json.loads(
        (data_root / "mask_dict.json").read_text()
    )

    task_rows = {}
    for row, (task, pos) in enumerate(
        zip(d["task"].astype(np.int64), d["pos"].astype(np.int64))
    ):
        task_rows.setdefault(int(task), {}).setdefault(
            int(pos), []
        ).append(row)

    n = len(d["task"])
    dplus_area = np.zeros(n, dtype=np.int32)
    dminus_area = np.zeros(n, dtype=np.int32)
    tp_plus_ratio = np.zeros(n, dtype=np.float32)
    fp_plus_ratio = np.zeros(n, dtype=np.float32)
    tp_minus_ratio = np.zeros(n, dtype=np.float32)
    fp_minus_ratio = np.zeros(n, dtype=np.float32)
    valid_plus = np.zeros(n, dtype=bool)
    valid_minus = np.zeros(n, dtype=bool)
    gt_present_label = np.zeros(n, dtype=bool)
    present_label_valid = np.zeros(n, dtype=bool)
    cand_iou_ge_0p5_label = np.zeros(n, dtype=bool)
    iou_label_valid = np.zeros(n, dtype=bool)
    supervised = np.zeros(len(tasks), dtype=bool)
    supervised[supervised_tasks.astype(np.int64)] = True

    for task_idx, task in enumerate(tasks):
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        frames = list(meta[video]["frames"])
        gt_by_pos = None
        if supervised[task_idx]:
            anno_ids = [
                str(v)
                for v in meta[video]["expressions"][exp_id]["anno_id"]
            ]
            gt_by_pos = [
                _gt_mask(mask_dict, anno_ids, pos)
                for pos in range(len(frames))
            ]
        with np.load(
            masks_dir / f"{task_idx:04d}.npz",
            allow_pickle=True,
        ) as z:
            p1_masks = _unpack(z["p1_masks"])
            al_masks = _unpack(z["always_masks"])
        if len(p1_masks) != len(frames):
            raise RuntimeError(("pixel mask frame mismatch", task_idx))
        for pos in range(len(frames)):
            rows = np.asarray(
                sorted(task_rows.get(task_idx, {}).get(pos, [])),
                dtype=np.int64,
            )
            if len(rows) == 0:
                raise RuntimeError(("missing candidate frame", task_idx, pos))
            p1 = p1_masks[pos]
            al = al_masks[pos]
            union = p1 | al
            inter = p1 & al
            for row in rows.tolist():
                kind = int(d["kind"][row])
                if kind == 0:
                    mask = p1
                elif kind == 1:
                    mask = al
                elif kind == 2:
                    mask = union
                elif kind == 3:
                    mask = inter
                elif kind in (4, 5):
                    comp = np.unpackbits(
                        d["comp_pack"][row].astype(np.uint8)
                    )[:256].reshape(16, 16).astype(bool)
                    c96 = np.repeat(
                        np.repeat(comp, 6, axis=0), 6, axis=1
                    )
                    if kind == 4:
                        mask = p1 | (al & ~p1 & c96)
                    else:
                        mask = union & ~(p1 & ~al & c96)
                else:
                    raise RuntimeError(("candidate kind", kind))
                dplus = mask & ~p1
                dminus = p1 & ~mask
                dplus_area[row] = int(dplus.sum())
                dminus_area[row] = int(dminus.sum())
                if gt_by_pos is not None:
                    gt = gt_by_pos[pos]
                    present = bool(gt.any())
                    gt_present_label[row] = present
                    present_label_valid[row] = True
                    if kind != 0:
                        cand_iou_ge_0p5_label[row] = bool(
                            present and float(d["cand_j"][row]) >= 0.5
                        )
                        iou_label_valid[row] = True
                if dplus_area[row] > 0 and gt_by_pos is not None:
                    tp = float((dplus & gt).sum())
                    fp = float((dplus & ~gt).sum())
                    valid_plus[row] = True
                    tp_plus_ratio[row] = tp / float(dplus_area[row])
                    fp_plus_ratio[row] = fp / float(dplus_area[row])
                if dminus_area[row] > 0 and gt_by_pos is not None:
                    tp = float((dminus & gt).sum())
                    fp = float((dminus & ~gt).sum())
                    valid_minus[row] = True
                    tp_minus_ratio[row] = tp / float(dminus_area[row])
                    fp_minus_ratio[row] = fp / float(dminus_area[row])
        if (task_idx + 1) % 100 == 0 or task_idx + 1 == len(tasks):
            print(
                json.dumps({"target_tasks": task_idx + 1}),
                flush=True,
            )

    plus_sum = tp_plus_ratio[valid_plus] + fp_plus_ratio[valid_plus]
    minus_sum = tp_minus_ratio[valid_minus] + fp_minus_ratio[valid_minus]
    if (
        np.any(np.abs(plus_sum - 1.0) > 1e-6)
        or np.any(np.abs(minus_sum - 1.0) > 1e-6)
    ):
        raise RuntimeError("pixel correction ratios do not partition D+/D-")
    return {
        "dplus_area": dplus_area,
        "dminus_area": dminus_area,
        "tp_plus_ratio": tp_plus_ratio,
        "fp_plus_ratio": fp_plus_ratio,
        "tp_minus_ratio": tp_minus_ratio,
        "fp_minus_ratio": fp_minus_ratio,
        "valid_plus": valid_plus,
        "valid_minus": valid_minus,
        "gt_present_label": gt_present_label,
        "present_label_valid": present_label_valid,
        "cand_iou_ge_0p5_label": cand_iou_ge_0p5_label,
        "iou_label_valid": iou_label_valid,
    }


def _frame_row_groups(row_frame: np.ndarray, n_frames: int) -> list[np.ndarray]:
    order = np.argsort(row_frame, kind="mergesort")
    sorted_frames = row_frame[order]
    starts = np.searchsorted(
        sorted_frames, np.arange(n_frames), side="left"
    )
    ends = np.searchsorted(
        sorted_frames, np.arange(n_frames), side="right"
    )
    return [
        order[int(start) : int(end)]
        for start, end in zip(starts.tolist(), ends.tolist())
    ]


def _frame_probability_mean(
    row_prob: np.ndarray,
    row_groups: list[np.ndarray],
) -> np.ndarray:
    out = np.zeros(len(row_groups), dtype=np.float32)
    for frame, rows in enumerate(row_groups):
        if len(rows):
            out[frame] = float(row_prob[rows].mean())
    return out


def _frame_a_choice(
    *,
    iou_prob: np.ndarray,
    kind: np.ndarray,
    row_groups: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    a_row = np.full(len(row_groups), -1, dtype=np.int32)
    a_iou = np.zeros(len(row_groups), dtype=np.float32)
    for frame, rows in enumerate(row_groups):
        candidates = rows[kind[rows] != 0]
        if len(candidates) == 0:
            continue
        local = int(np.argmax(iou_prob[candidates]))
        row = int(candidates[local])
        a_row[frame] = row
        a_iou[frame] = float(iou_prob[row])
    return a_row, a_iou


def _task_metrics(
    values: np.ndarray,
    frame_task: np.ndarray,
    n_tasks: int,
) -> np.ndarray:
    counts = np.bincount(
        frame_task, minlength=n_tasks
    ).astype(np.float64)
    if np.any(counts <= 0):
        raise RuntimeError("task without evaluation frames")
    sums = np.bincount(
        frame_task,
        weights=values.astype(np.float64),
        minlength=n_tasks,
    )
    return sums / counts


def _frame_rank_and_oracle(
    *,
    score: np.ndarray,
    kind: np.ndarray,
    delta_jf: np.ndarray,
    row_groups: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_frames = len(row_groups)
    rank_row = np.full(n_frames, -1, dtype=np.int32)
    best_score = np.full(n_frames, -np.inf, dtype=np.float32)
    oracle_row = np.full(n_frames, -1, dtype=np.int32)
    for frame, rows in enumerate(row_groups):
        candidates = rows[kind[rows] != 0]
        if len(candidates) == 0:
            continue
        local = int(np.argmax(score[candidates]))
        rank_row[frame] = int(candidates[local])
        best_score[frame] = float(score[candidates[local]])
        gains = delta_jf[candidates]
        local_oracle = int(np.argmax(gains))
        if float(gains[local_oracle]) > 0.0:
            oracle_row[frame] = int(candidates[local_oracle])
    return rank_row, best_score, oracle_row


def _assemble_candidate_policy(
    *,
    selected_row: np.ndarray,
    p1_j: np.ndarray,
    p1_f: np.ndarray,
    p1_jf: np.ndarray,
    cand_j: np.ndarray,
    cand_f: np.ndarray,
    cand_jf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pol_j = p1_j.astype(np.float64).copy()
    pol_f = p1_f.astype(np.float64).copy()
    pol_jf = p1_jf.astype(np.float64).copy()
    selected = selected_row >= 0
    rows = selected_row[selected]
    pol_j[selected] = cand_j[rows]
    pol_f[selected] = cand_f[rows]
    pol_jf[selected] = cand_jf[rows]
    return pol_j, pol_f, pol_jf


def _select_actions(
    *,
    best_row: np.ndarray,
    best_score: np.ndarray,
    present_prob: np.ndarray,
    a_row: np.ndarray,
    a_iou_prob: np.ndarray,
    p1_j: np.ndarray,
    p1_f: np.ndarray,
    p1_jf: np.ndarray,
    gt_present: np.ndarray,
    p1_nonempty: np.ndarray,
    always_nonempty: np.ndarray,
    empty_active: np.ndarray,
    a_score: np.ndarray,
    cand_j: np.ndarray,
    cand_f: np.ndarray,
    cand_jf: np.ndarray,
    threshold: float,
    threshold_inclusive: bool,
    use_explicit_a: bool,
    use_clear: bool,
) -> dict[str, np.ndarray]:
    n_frames = len(p1_j)
    clear = (
        p1_nonempty & (empty_active > 0.5)
        if use_clear
        else np.zeros(n_frames, dtype=bool)
    )
    is_a = (~p1_nonempty) & always_nonempty
    primary_ok = (
        (best_score >= threshold)
        if threshold_inclusive
        else (best_score > threshold)
    )
    non_a_ok = (~is_a) & primary_ok & (best_row >= 0)
    if use_explicit_a:
        a_ok = (
            is_a
            & (present_prob >= 0.5)
            & (a_row >= 0)
            & (a_iou_prob >= 0.5)
        )
        a_selected_row = a_row
    else:
        a_ok = (
            is_a
            & (a_score >= A_THRESHOLD)
            & primary_ok
            & (best_row >= 0)
        )
        a_selected_row = best_row
    non_a_ok &= ~clear
    a_ok &= ~clear
    selected_row = np.full(n_frames, -1, dtype=np.int32)
    selected_row[non_a_ok] = best_row[non_a_ok]
    selected_row[a_ok] = a_selected_row[a_ok]
    selectable = selected_row >= 0
    pol_j, pol_f, pol_jf = _assemble_candidate_policy(
        selected_row=selected_row,
        p1_j=p1_j,
        p1_f=p1_f,
        p1_jf=p1_jf,
        cand_j=cand_j,
        cand_f=cand_f,
        cand_jf=cand_jf,
    )
    clear_j = np.where(gt_present, 0.0, 100.0)
    clear_f = clear_j.copy()
    clear_jf = 50.0 * (clear_j + clear_f)
    pol_j[clear] = clear_j[clear]
    pol_f[clear] = clear_f[clear]
    pol_jf[clear] = clear_jf[clear]
    return {
        "selected_row": selected_row,
        "selected": selectable,
        "clear": clear,
        "policy_j": pol_j,
        "policy_f": pol_f,
        "policy_jf": pol_jf,
    }


def _delta_summary(
    base_task: np.ndarray,
    policy_task: np.ndarray,
    task_ids: np.ndarray,
) -> dict:
    base = base_task[task_ids]
    policy = policy_task[task_ids]
    delta = policy - base
    return {
        "base": float(base.mean()),
        "policy": float(policy.mean()),
        "delta": float(policy.mean() - base.mean()),
        "mean_task_delta": float(delta.mean()),
        "positive_tasks": int((delta > 1e-8).sum()),
        "negative_tasks": int((delta < -1e-8).sum()),
        "tie_tasks": int((np.abs(delta) <= 1e-8).sum()),
        "worst_task_delta": float(delta.min()),
    }


def _candidate_auroc(
    score: np.ndarray,
    delta_jf: np.ndarray,
    row_task: np.ndarray,
    kind: np.ndarray,
    task_ids: np.ndarray,
) -> dict:
    rows = np.isin(row_task, task_ids) & (kind != 0)
    labels = delta_jf[rows] > 1e-8
    n_positive = int(labels.sum())
    n_total = int(len(labels))
    if n_positive == 0 or n_positive == n_total:
        value = None
    else:
        value = float(roc_auc_score(labels, score[rows]))
    return {
        "rows": n_total,
        "positive_rows": n_positive,
        "positive_rate": float(n_positive / max(1, n_total)),
        "auroc_delta_jf_positive": value,
    }


def _evaluate_policy(
    *,
    frame_task: np.ndarray,
    n_tasks: int,
    p1_j: np.ndarray,
    p1_f: np.ndarray,
    p1_jf: np.ndarray,
    task_p1_j: np.ndarray,
    task_p1_f: np.ndarray,
    task_p1_jf: np.ndarray,
    gt_present: np.ndarray,
    p1_nonempty: np.ndarray,
    always_nonempty: np.ndarray,
    empty_active: np.ndarray,
    a_score: np.ndarray,
    present_prob: np.ndarray,
    a_row: np.ndarray,
    a_iou_prob: np.ndarray,
    cand_j: np.ndarray,
    cand_f: np.ndarray,
    cand_jf: np.ndarray,
    cand_iou: np.ndarray,
    row_task: np.ndarray,
    kind: np.ndarray,
    delta_jf: np.ndarray,
    score: np.ndarray,
    threshold: float,
    threshold_inclusive: bool,
    use_explicit_a: bool,
    use_clear: bool,
    row_groups: list[np.ndarray],
    slice_tasks: dict[str, np.ndarray],
) -> dict:
    rank_row, best_score, oracle_row = _frame_rank_and_oracle(
        score=score,
        kind=kind,
        delta_jf=delta_jf,
        row_groups=row_groups,
    )
    action = _select_actions(
        best_row=rank_row,
        best_score=best_score,
        present_prob=present_prob,
        a_row=a_row,
        a_iou_prob=a_iou_prob,
        p1_j=p1_j,
        p1_f=p1_f,
        p1_jf=p1_jf,
        gt_present=gt_present,
        p1_nonempty=p1_nonempty,
        always_nonempty=always_nonempty,
        empty_active=empty_active,
        a_score=a_score,
        cand_j=cand_j,
        cand_f=cand_f,
        cand_jf=cand_jf,
        threshold=threshold,
        threshold_inclusive=threshold_inclusive,
        use_explicit_a=use_explicit_a,
        use_clear=use_clear,
    )
    rank_j, rank_f, rank_jf = _assemble_candidate_policy(
        selected_row=rank_row,
        p1_j=p1_j,
        p1_f=p1_f,
        p1_jf=p1_jf,
        cand_j=cand_j,
        cand_f=cand_f,
        cand_jf=cand_jf,
    )
    oracle_j, oracle_f, oracle_jf = _assemble_candidate_policy(
        selected_row=oracle_row,
        p1_j=p1_j,
        p1_f=p1_f,
        p1_jf=p1_jf,
        cand_j=cand_j,
        cand_f=cand_f,
        cand_jf=cand_jf,
    )
    task_policy_j = _task_metrics(action["policy_j"], frame_task, n_tasks)
    task_policy_f = _task_metrics(action["policy_f"], frame_task, n_tasks)
    task_policy_jf = _task_metrics(action["policy_jf"], frame_task, n_tasks)
    task_rank_jf = _task_metrics(rank_jf, frame_task, n_tasks)
    task_oracle_jf = _task_metrics(oracle_jf, frame_task, n_tasks)

    rank_frame_delta = rank_jf - p1_jf
    oracle_frame_delta = oracle_jf - p1_jf
    selected_iou = np.zeros(len(p1_j), dtype=np.float32)
    selected = action["selected"]
    selected_iou[selected] = cand_iou[action["selected_row"][selected]]
    is_a = (~p1_nonempty) & always_nonempty
    a_selected = is_a & selected
    a_present = a_selected & gt_present
    a_absent = a_selected & (~gt_present)
    a_good = a_present & (selected_iou >= 0.5)
    false_recovery = selected & (~p1_nonempty) & (~gt_present)
    gt_empty_selected = selected & (~gt_present)
    clear_true = action["clear"] & (~gt_present)
    clear_false = action["clear"] & gt_present

    slices = {}
    for name, task_ids in slice_tasks.items():
        frames = np.isin(frame_task, task_ids)
        j = _delta_summary(task_p1_j, task_policy_j, task_ids)
        f = _delta_summary(task_p1_f, task_policy_f, task_ids)
        jf = _delta_summary(task_p1_jf, task_policy_jf, task_ids)
        rank = _delta_summary(task_p1_jf, task_rank_jf, task_ids)
        oracle = _delta_summary(task_p1_jf, task_oracle_jf, task_ids)
        slices[name] = {
            "tasks": int(len(task_ids)),
            "frames": int(frames.sum()),
            "base_j": j["base"],
            "base_f": f["base"],
            "base_jf": jf["base"],
            "policy_j": j["policy"],
            "policy_f": f["policy"],
            "policy_jf": jf["policy"],
            "delta_j": j["delta"],
            "delta_f": f["delta"],
            "delta_jf": jf["delta"],
            "mean_task_delta_jf": jf["mean_task_delta"],
            "positive_tasks": jf["positive_tasks"],
            "negative_tasks": jf["negative_tasks"],
            "tie_tasks": jf["tie_tasks"],
            "worst_task_delta_jf": jf["worst_task_delta"],
            "action_frames": int(
                (selected | action["clear"])[frames].sum()
            ),
            "selected_frames": int(selected[frames].sum()),
            "clear_frames": int(action["clear"][frames].sum()),
            "clear_true": int(clear_true[frames].sum()),
            "clear_false": int(clear_false[frames].sum()),
            "gt_empty_selected_frames": int(
                gt_empty_selected[frames].sum()
            ),
            "gt_empty_false_recovery": int(
                false_recovery[frames].sum()
            ),
            "gt_empty_false_recovery_rate_among_selected": float(
                false_recovery[frames].sum()
                / max(1, int(selected[frames].sum()))
            ),
            "a_opportunities": int((is_a & frames).sum()),
            "a_selected": int(a_selected[frames].sum()),
            "a_gt_present_selected": int(a_present[frames].sum()),
            "a_gt_absent_selected": int(a_absent[frames].sum()),
            "a_gt_present_rate_among_selected": float(
                a_present[frames].sum()
                / max(1, int(a_selected[frames].sum()))
            ),
            "a_good_iou_ge_0p5": int(a_good[frames].sum()),
            "a_precision_iou_ge_0p5": float(
                a_good[frames].sum()
                / max(1, int(a_selected[frames].sum()))
            ),
            "rank_top1_delta_jf": rank["delta"],
            "rank_top1_frame_delta_jf_mean": float(
                rank_frame_delta[frames].mean()
                if frames.any()
                else 0.0
            ),
            "gt_oracle_top1_delta_jf": oracle["delta"],
            "gt_oracle_top1_frame_delta_jf_mean": float(
                oracle_frame_delta[frames].mean()
                if frames.any()
                else 0.0
            ),
            "oracle_top1_gap_jf": float(
                oracle["delta"] - rank["delta"]
            ),
            "oracle_top1_frame_gap_jf_mean": float(
                (oracle_frame_delta[frames] - rank_frame_delta[frames]).mean()
                if frames.any()
                else 0.0
            ),
            "candidate_scoring": _candidate_auroc(
                score, delta_jf, row_task, kind, task_ids
            ),
        }
    return {
        "report": {"slices": slices},
        "actions": action,
        "task_policy_j": task_policy_j,
        "task_policy_f": task_policy_f,
        "task_policy_jf": task_policy_jf,
        "rank_row": rank_row,
        "oracle_row": oracle_row,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    run_lock = _acquire_one_shot_lock(OUT)
    frozen_assets_path, frozen_assets = _verify_frozen_assets()
    spec = ",".join(
        [
            "name=train",
            f"root={RUN}/root",
            f"records={F}/train_combined_records.json",
            f"tasks={RUN}/tasks/cache249_plus_extra200_plus_v3",
            f"motion={F}/train_combined_mask_motion.npz",
            f"dino={F}/train_combined_dino_evidence.npz",
            f"patch={F}/train_combined_patch_memory_v2.npz",
            f"region={F}/train_combined_region_quality_v1.npz",
            f"nomem={F}/train_combined_nomem_support_v1.npz",
            f"clip3={F}/train_combined_clip_patch_v3.npz",
            f"labels={RUN}/exact96_labels/exact96_jf.npz",
            f"gate={F}/train_combined_patch_gate_context_v1.npz",
        ]
    )
    item = _load_policy(spec)
    data = item["data"]
    agg, agg_names = _aggregates(
        data, Path(_parse(spec)["gate"])
    )
    semantic, semantic_names, dropped = _clean_semantic_frame_base(
        data
    )
    if any(
        name in LEAKY_FRAME_COLUMNS
        for name in semantic_names
    ):
        raise RuntimeError("leaky semantic feature remained")

    with np.load(
        P2 / "ccmf_candidate_dataset_v1/train529.npz",
        allow_pickle=True,
    ) as z:
        d = {key: z[key] for key in z.files}
    if len(d["task"]) != 217036:
        raise RuntimeError(("candidate row count", len(d["task"])))
    frame_keys = list(
        zip(
            d["task"].astype(np.int64).tolist(),
            d["pos"].astype(np.int64).tolist(),
        )
    )
    extra_grids, extra_names = _gate_grids(
        F / "train_combined_patch_gate_context_v1.npz",
        EXTRA_KEYS,
    )
    p1_grids, p1_names = _gate_grids(
        F / "train_combined_p1only_gate_dino_v1.npz",
        P1_KEYS,
    )
    comp_mean, comp_max = _component_aggregates_v2(
        d, frame_keys, extra_grids, p1_grids
    )
    data_row_map = {
        (int(t), int(p)): i
        for i, (t, p) in enumerate(
            zip(data["task_id"], data["frame_pos"])
        )
    }
    row_data = np.asarray(
        [data_row_map[key] for key in frame_keys],
        dtype=np.int64,
    )
    frame_base = np.concatenate(
        [semantic, agg], axis=1
    )[row_data]
    frame_extra, extra_frame_names = _frame_extras(
        data, row_data
    )
    kind = d["kind"].astype(np.int64)
    kind_onehot = np.eye(6, dtype=np.float32)[kind]
    meta = np.column_stack(
        [
            d["comp_size"],
            d["geom"].astype(np.float32),
            np.log1p(d["cand_area"]),
            np.log1p(d["p1_area"]),
            np.log1p(d["always_area"]),
            np.log1p(d["union_area"]),
            np.log1p(d["inter_area"]),
            d["area_ratio_p1"],
            d["cand_iou_p1"],
            d["cand_iou_k8"],
        ]
    ).astype(np.float32)
    x = np.concatenate(
        [
            frame_base,
            frame_extra,
            kind_onehot,
            meta,
            comp_mean,
            comp_max,
        ],
        axis=1,
    )
    x = np.nan_to_num(
        x, nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    if x.shape[1] != EXPECTED_X_DIM:
        raise RuntimeError(("clean feature dimension", x.shape))
    print(
        json.dumps(
            {
                "feature_dim": int(x.shape[1]),
                "rows": int(len(x)),
                "semantic_features": len(semantic_names),
                "aggregate_features": len(agg_names),
                "extra_frame_features": len(extra_frame_names),
                "dropped": dropped,
            }
        ),
        flush=True,
    )

    pool = np.load(
        RUN / "tasks/cache249_plus_extra200_plus_v3/pool.npz",
        allow_pickle=True,
    )
    task_frames = pool["task_frames"].astype(np.int64)
    task_video = pool["task_video"].astype(str)
    task_exp = pool["task_exp_id"].astype(str)
    if len(task_frames) != 529 or len(set(task_video.tolist())) != 529:
        raise RuntimeError("expected 529 unique source tasks")
    task_fold = np.asarray(
        [_video_fold(v) for v in task_video], dtype=np.int64
    )
    r0 = json.loads(R0_SAMPLE.read_text())
    r0_exclude = {
        int(item["task"])
        for item in r0["natural32"] + r0["error24"]
    }
    remaining = [
        t for t in range(len(task_frames)) if t not in r0_exclude
    ]
    fresh = sorted(
        remaining,
        key=lambda t: hashlib.sha256(
            f"p1p2-r1-fresh-natural-v1|{task_video[t]}|{task_exp[t]}".encode()
        ).hexdigest(),
    )[:32]
    fresh_set = set(fresh)
    remaining2 = [t for t in remaining if t not in fresh_set]
    r1_train = []
    for fold in range(5):
        candidates = sorted(
            [t for t in remaining2 if int(task_fold[t]) == fold],
            key=lambda t: hashlib.sha256(
                f"p1p2-r1-train-v1|{task_video[t]}|{task_exp[t]}".encode()
            ).hexdigest(),
        )
        if len(candidates) < 52:
            raise RuntimeError(("fold task availability", fold, len(candidates)))
        r1_train.extend(candidates[:52])
    r1_train = np.asarray(sorted(r1_train), dtype=np.int64)
    fresh = np.asarray(sorted(fresh), dtype=np.int64)
    if len(r1_train) != 260 or len(fresh) != 32:
        raise RuntimeError(("R1 sample size", len(r1_train), len(fresh)))
    if set(r1_train.tolist()) & set(fresh.tolist()):
        raise RuntimeError("R1 train/fresh overlap")
    if (
        set(r1_train.tolist()) | set(fresh.tolist())
    ) & r0_exclude:
        raise RuntimeError("R0 diagnostic leaked into R1 fitting")
    if set(task_video[r1_train].tolist()) & set(task_video[fresh].tolist()):
        raise RuntimeError("R1 train/fresh video overlap")
    for left in range(5):
        for right in range(left + 1, 5):
            left_videos = set(
                task_video[
                    r1_train[task_fold[r1_train] == left]
                ].tolist()
            )
            right_videos = set(
                task_video[
                    r1_train[task_fold[r1_train] == right]
                ].tolist()
            )
            if left_videos & right_videos:
                raise RuntimeError(
                    ("video span across fit folds", left, right)
                )
    print(
        json.dumps(
            {
                "r1_train": len(r1_train),
                "r1_fold_counts": {
                    str(f): int((task_fold[r1_train] == f).sum())
                    for f in range(5)
                },
                "fresh": len(fresh),
                "fresh_fold_counts": {
                    str(f): int((task_fold[fresh] == f).sum())
                    for f in range(5)
                },
            }
        ),
        flush=True,
    )
    tasks = json.loads(
        (
            RUN / "tasks/cache249_plus_extra200_plus_v3/tasks.json"
        ).read_text()
    )
    reconstruction_audit = json.loads(
        AUDIT.read_text()
    )
    if not bool(reconstruction_audit.get("pass")):
        raise RuntimeError("candidate reconstruction audit did not pass")
    targets = _build_pixel_targets(d, tasks, r1_train)
    pre_run_manifest = {
        "experiment_id": "p1p2_r1_pixel_correction_mvp_v1",
        "scope": (
            "single fixed small-sample OOF validation of the pixel-correction "
            "value objective; no threshold or epoch scan"
        ),
        "command": (
            "/mnt/data0/qiaomai/Documents/envs/samwise/bin/python "
            f"{Path(__file__).resolve()}"
        ),
        "script_path": str(Path(__file__).resolve()),
        "script_sha256": _sha256(Path(__file__).resolve()),
        "feature_dim": int(x.shape[1]),
        "sample": {
            "r0_excluded_tasks": len(r0_exclude),
            "r1_train_tasks": int(len(r1_train)),
            "r1_fold_counts": {
                str(f): int((task_fold[r1_train] == f).sum())
                for f in range(5)
            },
            "fresh32_tasks": int(len(fresh)),
            "fresh32_fold_counts": {
                str(f): int((task_fold[fresh] == f).sum())
                for f in range(5)
            },
            "fresh32_video_overlap_with_train": 0,
        },
        "frozen_assets": {
            "manifest": str(frozen_assets_path),
            "sha256": _sha256(frozen_assets_path),
            "thresholds": frozen_assets["thresholds"],
            "models_verified": sorted(frozen_assets["models"].keys()),
        },
        "inputs": {
            "candidate_dataset": str(
                P2 / "ccmf_candidate_dataset_v1/train529.npz"
            ),
            "candidate_reconstruction_audit": str(
                AUDIT
            ),
            "feature_records": str(F / "train_combined_records.json"),
            "exact96_labels": str(
                RUN / "exact96_labels/exact96_jf.npz"
            ),
            "frozen_v3_scores": str(
                P2
                / "ccmf_component_quality_oof_v3_clean/"
                "train_oof_candidate_scores.npz"
            ),
            "frozen_v5_scores": str(
                P2
                / "ccmf_component_quality_oof_v5_clip/"
                "train_oof_candidate_scores.npz"
            ),
        },
        "model": {
            "old_matched_targets": ["delta_jf", "delta_j", "delta_f"],
            "value_matched_targets": [
                "tp_plus_ratio",
                "fp_plus_ratio",
                "tp_minus_ratio",
                "fp_minus_ratio",
            ],
            "shared_a_targets": [
                "gt_present",
                "gt_present_and_candidate_j_ge_0p5",
            ],
            "hgb": {
                "max_iter": 200,
                "learning_rate": 0.03,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 80,
                "l2_regularization": 50.0,
                "max_features": 0.50,
                "max_bins": 64,
                "early_stopping": False,
                "loss": "squared_error",
            },
            "hgb_classifier": {
                "max_iter": 200,
                "learning_rate": 0.03,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 80,
                "l2_regularization": 50.0,
                "max_features": 0.50,
                "max_bins": 64,
                "early_stopping": False,
                "loss": "log_loss",
            },
            "fixed_action_threshold": R1_THRESHOLD,
            "frozen_ccmf_threshold": FROZEN_CCMF_THRESHOLD,
            "frozen_ccmf_threshold_inclusive": True,
            "matched_action_threshold_inclusive": False,
            "frozen_a_threshold": A_THRESHOLD,
            "explicit_a_present_threshold": 0.5,
            "explicit_a_iou_ge_0p5_threshold": 0.5,
            "frozen_clear_enter": EMPTY_ENTER,
            "frozen_clear_exit": EMPTY_EXIT,
        },
        "resource_policy": {
            "device": "CPU",
            "gpu0": "untouched",
            "thread_environment": {
                "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
                "OPENBLAS_NUM_THREADS": os.environ[
                    "OPENBLAS_NUM_THREADS"
                ],
                "MKL_NUM_THREADS": os.environ["MKL_NUM_THREADS"],
                "NUMEXPR_NUM_THREADS": os.environ[
                    "NUMEXPR_NUM_THREADS"
                ],
                "VECLIB_MAXIMUM_THREADS": os.environ[
                    "VECLIB_MAXIMUM_THREADS"
                ],
                "BLIS_NUM_THREADS": os.environ["BLIS_NUM_THREADS"],
            },
            "one_shot_lock": str(run_lock),
        },
        "visibility": {
            "fit_gt_tasks": int(len(r1_train)),
            "sealed_splits_read": [],
            "online_gt_or_future_inputs": False,
        },
    }
    (OUT / "pre_run_manifest.json").write_text(
        json.dumps(pre_run_manifest, indent=2) + "\n"
    )

    tid = d["task"].astype(np.int64)
    fid_nodes, frame_ids = np.unique(
        np.asarray(
            [t * 100000 + p for t, p in frame_keys],
            dtype=np.int64,
        ),
        return_inverse=True,
    )
    counts = np.bincount(frame_ids).astype(np.float64)
    n_tasks = len(task_frames)
    weight = _norm(
        1.0
        / (
            task_frames[tid].astype(np.float64)
            * n_tasks
            * counts[frame_ids]
        )
    )
    row_fold = task_fold[tid]
    train_rows = np.isin(tid, r1_train)

    old_y = {
        "jf": np.clip(d["delta_jf"], -50.0, 80.0).astype(np.float32),
        "j": (d["cand_j"] - d["p1_j"]).astype(np.float32),
        "f": (d["cand_f"] - d["p1_f"]).astype(np.float32),
    }
    new_y = {
        "tp_plus": targets["tp_plus_ratio"],
        "fp_plus": targets["fp_plus_ratio"],
        "tp_minus": targets["tp_minus_ratio"],
        "fp_minus": targets["fp_minus_ratio"],
    }
    masks_new = {
        "tp_plus": targets["valid_plus"],
        "fp_plus": targets["valid_plus"],
        "tp_minus": targets["valid_minus"],
        "fp_minus": targets["valid_minus"],
    }
    a_y = {
        "present": targets["gt_present_label"],
        "iou_ge_0p5": targets["cand_iou_ge_0p5_label"],
    }
    masks_a = {
        "present": targets["present_label_valid"],
        "iou_ge_0p5": targets["iou_label_valid"],
    }
    pred_old = {
        key: np.zeros(len(x), dtype=np.float32)
        for key in old_y
    }
    pred_new = {
        key: np.zeros(len(x), dtype=np.float32)
        for key in new_y
    }
    pred_a = {
        key: np.zeros(len(x), dtype=np.float32)
        for key in a_y
    }
    models = {"old": {}, "new": {}, "a": {}}
    fit_metadata: dict[str, dict] = {"old": {}, "new": {}, "a": {}}
    for fold in range(5):
        fit_rows = train_rows & (row_fold != fold)
        valid_rows = row_fold == fold
        models["old"][int(fold)] = {}
        fit_metadata["old"][str(fold)] = {}
        for name, arr in old_y.items():
            model, values, meta = _fit_hgb(
                x, arr, weight, fit_rows, valid_rows, None,
                20261218 + fold,
            )
            if model is not None:
                models["old"][int(fold)][name] = model
            fit_metadata["old"][str(fold)][name] = meta
            pred_old[name][valid_rows] = values
        models["new"][int(fold)] = {}
        fit_metadata["new"][str(fold)] = {}
        for name, arr in new_y.items():
            model, values, meta = _fit_hgb(
                x, arr, weight, fit_rows, valid_rows,
                masks_new[name], 20261218 + fold,
            )
            if model is not None:
                models["new"][int(fold)][name] = model
            fit_metadata["new"][str(fold)][name] = meta
            pred_new[name][valid_rows] = values
        models["a"][int(fold)] = {}
        fit_metadata["a"][str(fold)] = {}
        for name, arr in a_y.items():
            model, values, meta = _fit_hgb_classifier(
                x, arr, weight, fit_rows, valid_rows,
                masks_a[name], 20261218 + fold,
            )
            if model is not None:
                models["a"][int(fold)][name] = model
            fit_metadata["a"][str(fold)][name] = meta
            pred_a[name][valid_rows] = values
        print(json.dumps({"trained_fold": fold}), flush=True)

    # Fixed value formula. Invalid-denominator rows have zero contribution.
    tp_add, fp_add = _norm_pair(
        pred_new["tp_plus"], pred_new["fp_plus"]
    )
    tp_del, fp_del = _norm_pair(
        pred_new["tp_minus"], pred_new["fp_minus"]
    )
    dplus = targets["dplus_area"].astype(np.float64)
    dminus = targets["dminus_area"].astype(np.float64)
    good_add = tp_add * dplus
    bad_add = fp_add * dplus
    good_del = tp_del * dminus
    bad_del = fp_del * dminus
    value = (
        good_add + bad_del - bad_add - good_del
    ) / np.maximum(d["p1_area"].astype(np.float64) + dplus, 1.0)
    value = value.astype(np.float32)
    if not np.isfinite(value).all():
        raise RuntimeError("non-finite pixel-correction value")

    frozen_v3 = np.load(
        P2 / "ccmf_component_quality_oof_v3_clean/train_oof_candidate_scores.npz",
        allow_pickle=True,
    )
    frozen_v5 = np.load(
        P2 / "ccmf_component_quality_oof_v5_clip/train_oof_candidate_scores.npz",
        allow_pickle=True,
    )
    for key in ("task", "pos", "kind", "delta_jf"):
        if not np.array_equal(frozen_v3[key], frozen_v5[key]):
            raise RuntimeError(("frozen v3/v5 alignment", key))
    if not (
        np.array_equal(frozen_v3["task"], d["task"])
        and np.array_equal(frozen_v3["pos"], d["pos"])
        and np.array_equal(frozen_v3["kind"], d["kind"])
    ):
        raise RuntimeError("frozen score/current candidate order mismatch")
    frozen_score = np.minimum(
        frozen_v3["pred_jf"], frozen_v5["pred_jf"]
    ).astype(np.float32)

    # Frame-level tables.
    frame_keys_unique = np.asarray(
        [t * 100000 + p for t, p in frame_keys], dtype=np.int64
    )
    order = np.argsort(frame_keys_unique, kind="mergesort")
    kind0_rows = order[kind[order] == 0]
    if len(kind0_rows) != 28247:
        raise RuntimeError(("frame rows", len(kind0_rows)))
    frame_task = d["task"][kind0_rows].astype(np.int64)
    frame_pos = d["pos"][kind0_rows].astype(np.int64)
    frame_order_key = frame_task * 100000 + frame_pos
    # Candidate row -> frame row.
    lookup = {int(k): i for i, k in enumerate(frame_order_key.tolist())}
    row_frame = np.asarray(
        [lookup[int(t) * 100000 + int(p)] for t, p in frame_keys],
        dtype=np.int64,
    )
    p1_frame_j = d["p1_j"][kind0_rows].astype(np.float64)
    p1_frame_f = d["p1_f"][kind0_rows].astype(np.float64)
    p1_frame_jf = d["p1_jf"][kind0_rows].astype(np.float64)
    clear_labels = np.load(
        RUN / "exact96_labels/exact96_jf.npz", allow_pickle=True
    )
    label_map = {
        (int(t), int(p)): i
        for i, (t, p) in enumerate(
            zip(clear_labels["task_id"], clear_labels["frame_pos"])
        )
    }
    label_rows = np.asarray(
        [label_map[(int(t), int(p))] for t, p in zip(frame_task, frame_pos)],
        dtype=np.int64,
    )
    gt_present = clear_labels["gt_present"].astype(bool)[label_rows]
    if not np.allclose(
        clear_labels["p1_jf"][label_rows],
        p1_frame_jf,
        atol=1e-5,
    ):
        raise RuntimeError("frame p1_jf alignment")
    records = json.loads(
        (F / "train_combined_records.json").read_text()
    )
    rec_map = {
        (int(r["task"]), int(r["frame_pos"])): r for r in records
    }
    p1_nonempty = np.asarray(
        [
            bool(rec_map[(int(t), int(p))]["p1_nonempty"])
            for t, p in zip(frame_task, frame_pos)
        ],
        dtype=bool,
    )
    always_nonempty = np.asarray(
        [
            bool(rec_map[(int(t), int(p))]["always_nonempty"])
            for t, p in zip(frame_task, frame_pos)
        ],
        dtype=bool,
    )
    empty_score = np.load(
        P2 / "unified_presence_oof_v1/train_scores.npz"
    )
    u2_score = np.load(
        P2 / "unified_presence_oof_v2_clip/train_scores.npz"
    )
    et_scores = [
        np.load(P2 / name / "train_scores.npz")
        for name in (
            "unified_presence_et",
            "unified_presence_et_s20261219",
            "unified_presence_et_s20261220",
        )
    ]
    for table in (empty_score, u2_score, *et_scores):
        if not (
            np.array_equal(table["task_id"], clear_labels["task_id"])
            and np.array_equal(table["frame_pos"], clear_labels["frame_pos"])
        ):
            raise RuntimeError("presence score alignment")
    empty_by_key = {
        (int(t), int(p)): float(1.0 - empty_score["hgb"][i])
        for i, (t, p) in enumerate(
            zip(empty_score["task_id"], empty_score["frame_pos"])
        )
    }
    a_by_key = {}
    for i, (t, p) in enumerate(
        zip(clear_labels["task_id"], clear_labels["frame_pos"])
    ):
        score_value = 0.5 * float(u2_score["hgb"][i])
        score_value += sum(float(et["et"][i]) / 6.0 for et in et_scores)
        a_by_key[(int(t), int(p))] = score_value
    empty_absent = np.asarray(
        [empty_by_key[(int(t), int(p))] for t, p in zip(frame_task, frame_pos)],
        dtype=np.float32,
    )
    empty_active = _hysteresis(frame_task, frame_pos, empty_absent)
    a_score = np.asarray(
        [a_by_key[(int(t), int(p))] for t, p in zip(frame_task, frame_pos)],
        dtype=np.float32,
    )
    # score_masks_fast defines J as exact binary mask IoU; d["cand_j"] is
    # therefore the candidate-GT IoU used only for offline A diagnostics.
    cand_iou = d["cand_j"].astype(np.float32)
    delta_jf = d["delta_jf"].astype(np.float64)
    if not np.allclose(
        delta_jf,
        d["cand_jf"].astype(np.float64)
        - d["p1_jf"].astype(np.float64),
        atol=1e-5,
    ):
        raise RuntimeError("delta_jf alignment")

    frame_task_counts = np.bincount(
        frame_task, minlength=len(task_frames)
    ).astype(np.int64)
    if not np.array_equal(frame_task_counts, task_frames):
        raise RuntimeError(("frame task counts", frame_task_counts, task_frames))
    task_p1_j = _task_metrics(p1_frame_j, frame_task, len(task_frames))
    task_p1_f = _task_metrics(p1_frame_f, frame_task, len(task_frames))
    task_p1_jf = _task_metrics(p1_frame_jf, frame_task, len(task_frames))
    high_p1 = np.flatnonzero(task_p1_jf >= 80.0).astype(np.int64)
    if len(high_p1) != 210:
        raise RuntimeError(("high-P1 task count", len(high_p1)))
    slices = {
        "r1_train260_oof": r1_train,
        "fresh_natural32": fresh,
        "r0_natural32_diagnostic": np.asarray(
            sorted(int(x["task"]) for x in r0["natural32"]),
            dtype=np.int64,
        ),
        "r0_error24_diagnostic": np.asarray(
            sorted(int(x["task"]) for x in r0["error24"]),
            dtype=np.int64,
        ),
        "high_p1_ge80_all529_diagnostic": high_p1,
    }
    row_groups = _frame_row_groups(row_frame, len(frame_task))
    present_prob = _frame_probability_mean(
        pred_a["present"], row_groups
    )
    a_row, a_iou_prob = _frame_a_choice(
        iou_prob=pred_a["iou_ge_0p5"],
        kind=kind,
        row_groups=row_groups,
    )
    policies = {
        "old_matched": (
            pred_old["jf"],
            R1_THRESHOLD,
            False,
            True,
        ),
        "value_matched": (
            value,
            R1_THRESHOLD,
            False,
            True,
        ),
        "frozen_v3_v5": (
            frozen_score,
            FROZEN_CCMF_THRESHOLD,
            True,
            False,
        ),
    }
    all_reports = {}
    evaluations = {}
    for name, (
        score,
        threshold,
        threshold_inclusive,
        use_explicit_a,
    ) in policies.items():
        full_eval = _evaluate_policy(
            frame_task=frame_task,
            n_tasks=len(task_frames),
            p1_j=p1_frame_j,
            p1_f=p1_frame_f,
            p1_jf=p1_frame_jf,
            task_p1_j=task_p1_j,
            task_p1_f=task_p1_f,
            task_p1_jf=task_p1_jf,
            gt_present=gt_present,
            p1_nonempty=p1_nonempty,
            always_nonempty=always_nonempty,
            empty_active=empty_active,
            a_score=a_score,
            present_prob=present_prob,
            a_row=a_row,
            a_iou_prob=a_iou_prob,
            cand_j=d["cand_j"],
            cand_f=d["cand_f"],
            cand_jf=d["cand_jf"],
            cand_iou=cand_iou,
            row_task=d["task"].astype(np.int64),
            kind=kind,
            delta_jf=delta_jf,
            score=score,
            threshold=threshold,
            threshold_inclusive=threshold_inclusive,
            use_explicit_a=use_explicit_a,
            use_clear=True,
            row_groups=row_groups,
            slice_tasks=slices,
        )
        evaluations[name] = full_eval
        report = full_eval["report"]
        report["threshold"] = threshold
        report["threshold_inclusive"] = threshold_inclusive
        report["a_branch_mode"] = (
            "explicit_present_and_iou_ge_0p5"
            if use_explicit_a
            else "frozen_a_score"
        )
        no_clear_report = _evaluate_policy(
            frame_task=frame_task,
            n_tasks=len(task_frames),
            p1_j=p1_frame_j,
            p1_f=p1_frame_f,
            p1_jf=p1_frame_jf,
            task_p1_j=task_p1_j,
            task_p1_f=task_p1_f,
            task_p1_jf=task_p1_jf,
            gt_present=gt_present,
            p1_nonempty=p1_nonempty,
            always_nonempty=always_nonempty,
            empty_active=empty_active,
            a_score=a_score,
            present_prob=present_prob,
            a_row=a_row,
            a_iou_prob=a_iou_prob,
            cand_j=d["cand_j"],
            cand_f=d["cand_f"],
            cand_jf=d["cand_jf"],
            cand_iou=cand_iou,
            row_task=d["task"].astype(np.int64),
            kind=kind,
            delta_jf=delta_jf,
            score=score,
            threshold=threshold,
            threshold_inclusive=threshold_inclusive,
            use_explicit_a=use_explicit_a,
            use_clear=False,
            row_groups=row_groups,
            slice_tasks=slices,
        )["report"]["slices"]
        report["no_clear"] = no_clear_report
        all_reports[name] = report

    # Gate summary; no choice or threshold is selected from these values.
    val = all_reports["value_matched"]["slices"]
    old = all_reports["old_matched"]["slices"]
    frozen = all_reports["frozen_v3_v5"]["slices"]
    r1_folds = {}
    # Per-fold task macro deltas for value_matched on the fixed R1 train set.
    value_task_policy_jf = evaluations["value_matched"]["task_policy_jf"]
    for fold in range(5):
        fold_tasks = r1_train[task_fold[r1_train] == fold]
        r1_folds[str(fold)] = float(
            (
                value_task_policy_jf[fold_tasks]
                - task_p1_jf[fold_tasks]
            ).mean()
        )
    gate = {
        "r1_train_all_folds_positive": all(v > 0 for v in r1_folds.values()),
        "fresh_natural32_ge_1p8": bool(
            val["fresh_natural32"]["delta_jf"] >= 1.8
        ),
        "r0_error24_ge_3p0": bool(
            val["r0_error24_diagnostic"]["delta_jf"] >= 3.0
        ),
        "value_beats_old_on_r1_train": bool(
            val["r1_train260_oof"]["delta_jf"]
            > old["r1_train260_oof"]["delta_jf"]
        ),
        "value_beats_old_on_fresh32": bool(
            val["fresh_natural32"]["delta_jf"]
            > old["fresh_natural32"]["delta_jf"]
        ),
        "high_p1_not_degraded": bool(
            val["high_p1_ge80_all529_diagnostic"]["delta_jf"] >= 0.0
        ),
        "high_p1_gt_empty_false_recovery_not_increased": bool(
            val["high_p1_ge80_all529_diagnostic"][
                "gt_empty_false_recovery"
            ]
            <= frozen["high_p1_ge80_all529_diagnostic"][
                "gt_empty_false_recovery"
            ]
        ),
        "a_gt_present_not_lost_on_r1_train": bool(
            val["r1_train260_oof"]["a_gt_present_selected"]
            >= frozen["r1_train260_oof"]["a_gt_present_selected"]
        ),
        "a_gt_present_not_lost_on_fresh32": bool(
            val["fresh_natural32"]["a_gt_present_selected"]
            >= frozen["fresh_natural32"]["a_gt_present_selected"]
        ),
        "a_precision_not_lost_on_r1_train": bool(
            val["r1_train260_oof"]["a_precision_iou_ge_0p5"]
            >= frozen["r1_train260_oof"]["a_precision_iou_ge_0p5"]
        ),
        "a_precision_not_lost_on_fresh32": bool(
            val["fresh_natural32"]["a_precision_iou_ge_0p5"]
            >= frozen["fresh_natural32"]["a_precision_iou_ge_0p5"]
        ),
        "value_auroc_beats_old_on_r1_train": bool(
            val["r1_train260_oof"]["candidate_scoring"][
                "auroc_delta_jf_positive"
            ]
            is not None
            and old["r1_train260_oof"]["candidate_scoring"][
                "auroc_delta_jf_positive"
            ]
            is not None
            and val["r1_train260_oof"]["candidate_scoring"][
                "auroc_delta_jf_positive"
            ]
            > old["r1_train260_oof"]["candidate_scoring"][
                "auroc_delta_jf_positive"
            ]
        ),
        "value_auroc_beats_old_on_fresh32": bool(
            val["fresh_natural32"]["candidate_scoring"][
                "auroc_delta_jf_positive"
            ]
            is not None
            and old["fresh_natural32"]["candidate_scoring"][
                "auroc_delta_jf_positive"
            ]
            is not None
            and val["fresh_natural32"]["candidate_scoring"][
                "auroc_delta_jf_positive"
            ]
            > old["fresh_natural32"]["candidate_scoring"][
                "auroc_delta_jf_positive"
            ]
        ),
    }
    gate["source_r1_gate_pass"] = bool(all(gate.values()))
    gate["decision"] = (
        "SOURCE_R1_PASS_EXTERNAL_STILL_REQUIRED"
        if gate["source_r1_gate_pass"]
        else "STOP_PIXEL_CORRECTION_OBJECTIVE"
    )

    # Save compact predictions and model bundle.
    np.savez_compressed(
        OUT / "r1_predictions.npz",
        task=d["task"].astype(np.int32),
        pos=d["pos"].astype(np.int32),
        kind=d["kind"].astype(np.uint8),
        pred_old_jf=pred_old["jf"].astype(np.float32),
        pred_value=value.astype(np.float32),
        pred_tp_plus=tp_add.astype(np.float32),
        pred_fp_plus=fp_add.astype(np.float32),
        pred_tp_minus=tp_del.astype(np.float32),
        pred_fp_minus=fp_del.astype(np.float32),
        pred_raw_tp_plus=pred_new["tp_plus"].astype(np.float32),
        pred_raw_fp_plus=pred_new["fp_plus"].astype(np.float32),
        pred_raw_tp_minus=pred_new["tp_minus"].astype(np.float32),
        pred_raw_fp_minus=pred_new["fp_minus"].astype(np.float32),
        pred_old_j=pred_old["j"].astype(np.float32),
        pred_old_f=pred_old["f"].astype(np.float32),
        pred_present=pred_a["present"].astype(np.float32),
        pred_iou_ge_0p5=pred_a["iou_ge_0p5"].astype(np.float32),
        dplus_area=targets["dplus_area"].astype(np.int32),
        dminus_area=targets["dminus_area"].astype(np.int32),
        target_tp_plus=targets["tp_plus_ratio"].astype(np.float32),
        target_fp_plus=targets["fp_plus_ratio"].astype(np.float32),
        target_tp_minus=targets["tp_minus_ratio"].astype(np.float32),
        target_fp_minus=targets["fp_minus_ratio"].astype(np.float32),
        target_valid_plus=targets["valid_plus"].astype(bool),
        target_valid_minus=targets["valid_minus"].astype(bool),
        target_gt_present=targets["gt_present_label"].astype(bool),
        target_cand_iou_ge_0p5=targets[
            "cand_iou_ge_0p5_label"
        ].astype(bool),
        target_present_valid=targets["present_label_valid"].astype(bool),
        target_iou_valid=targets["iou_label_valid"].astype(bool),
        target_supervised_task=np.isin(
            d["task"].astype(np.int64), r1_train
        ).astype(bool),
        cand_iou=cand_iou.astype(np.float32),
    )
    joblib.dump(models, OUT / "r1_models.joblib")
    sample_manifest = {
        "selection_seed": "p1p2-r1-fresh-natural-v1 / p1p2-r1-train-v1",
        "unique_videos": {
            "all529": int(len(set(task_video.tolist()))),
            "r1_train": int(
                len(set(task_video[r1_train].tolist()))
            ),
            "fresh32": int(len(set(task_video[fresh].tolist()))),
        },
        "r0_excluded_tasks": sorted(r0_exclude),
        "r1_train_tasks": [
            {
                "task": int(t),
                "video": task_video[t],
                "exp_id": task_exp[t],
                "fold": int(task_fold[t]),
                "frames": int(task_frames[t]),
            }
            for t in r1_train.tolist()
        ],
        "fresh32_tasks": [
            {
                "task": int(t),
                "video": task_video[t],
                "exp_id": task_exp[t],
                "fold": int(task_fold[t]),
                "frames": int(task_frames[t]),
            }
            for t in fresh.tolist()
        ],
        "high_p1_all529_tasks": [
            {
                "task": int(t),
                "video": task_video[t],
                "exp_id": task_exp[t],
                "p1_jf": float(task_p1_jf[t]),
            }
            for t in high_p1.tolist()
        ],
    }
    (OUT / "sample_manifest.json").write_text(
        json.dumps(sample_manifest, indent=2) + "\n"
    )
    supervised_rows = np.isin(tid, r1_train)
    target_diagnostics = {
        "supervised_rows": int(supervised_rows.sum()),
        "valid_plus_rows": int(
            (supervised_rows & targets["valid_plus"]).sum()
        ),
        "valid_minus_rows": int(
            (supervised_rows & targets["valid_minus"]).sum()
        ),
        "dplus_zero_rows": int(
            (supervised_rows & (targets["dplus_area"] == 0)).sum()
        ),
        "dminus_zero_rows": int(
            (supervised_rows & (targets["dminus_area"] == 0)).sum()
        ),
        "present_positive_rows": int(
            (
                targets["present_label_valid"]
                & targets["gt_present_label"]
            ).sum()
        ),
        "iou_ge_0p5_positive_rows": int(
            (
                targets["iou_label_valid"]
                & targets["cand_iou_ge_0p5_label"]
            ).sum()
        ),
    }
    report = {
        "version": "p1p2_r1_pixel_correction_mvp_v1",
        "scope": (
            "one fixed small-sample OOF objective validation; no threshold "
            "or model scan; no full529 or external claim"
        ),
        "feature_dim": int(x.shape[1]),
        "feature_sources": {
            "semantic": semantic_names,
            "aggregate": agg_names,
            "extra_frame": extra_frame_names,
            "extra_gate": extra_names,
            "p1_gate": p1_names,
            "dropped": dropped,
        },
        "task_counts": {
            "all": len(task_frames),
            "r1_train": len(r1_train),
            "fresh32": len(fresh),
            "high_p1_all529": len(high_p1),
        },
        "r1_train_fold_counts": {
            str(f): int((task_fold[r1_train] == f).sum())
            for f in range(5)
        },
        "r1_train_fold_delta_jf": r1_folds,
        "target_diagnostics": target_diagnostics,
        "model": {
            "old_matched_targets": ["delta_jf", "delta_j", "delta_f"],
            "value_matched_targets": [
                "tp_plus_ratio",
                "fp_plus_ratio",
                "tp_minus_ratio",
                "fp_minus_ratio",
            ],
            "shared_a_targets": [
                "gt_present",
                "gt_present_and_candidate_j_ge_0p5",
            ],
            "hgb": {
                "max_iter": 200,
                "learning_rate": 0.03,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 80,
                "l2_regularization": 50.0,
                "max_features": 0.50,
                "max_bins": 64,
            },
            "hgb_classifier": {
                "max_iter": 200,
                "learning_rate": 0.03,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 80,
                "l2_regularization": 50.0,
                "max_features": 0.50,
                "max_bins": 64,
                "loss": "log_loss",
            },
            "threshold": R1_THRESHOLD,
            "threshold_inclusive": False,
            "frozen_ccmf_threshold": FROZEN_CCMF_THRESHOLD,
            "frozen_ccmf_threshold_inclusive": True,
            "a_gate_threshold": A_THRESHOLD,
            "explicit_a_present_threshold": 0.5,
            "explicit_a_iou_ge_0p5_threshold": 0.5,
            "clear_branch_mode": (
                "frozen independent empty_absent score with fixed hysteresis"
            ),
            "clear_enter": EMPTY_ENTER,
            "clear_exit": EMPTY_EXIT,
        },
        "fit_metadata": fit_metadata,
        "policies": all_reports,
        "gate": gate,
        "artifacts": {
            "pre_run_manifest": str(OUT / "pre_run_manifest.json"),
            "pre_run_manifest_sha256": _sha256(
                OUT / "pre_run_manifest.json"
            ),
            "predictions": str(OUT / "r1_predictions.npz"),
            "predictions_sha256": _sha256(OUT / "r1_predictions.npz"),
            "models": str(OUT / "r1_models.joblib"),
            "models_sha256": _sha256(OUT / "r1_models.joblib"),
            "sample_manifest": str(OUT / "sample_manifest.json"),
            "sample_manifest_sha256": _sha256(
                OUT / "sample_manifest.json"
            ),
        },
    }
    (OUT / "r1_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
