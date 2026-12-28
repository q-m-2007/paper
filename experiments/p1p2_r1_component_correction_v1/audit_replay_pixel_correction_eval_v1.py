#!/usr/bin/env python3
"""Evaluation-only replay of R1 predictions with consistent J/F units.

The trained predictions in run2 are preserved and never modified. This script
recomputes metrics after converting candidate and P1 J/F from [0,1] to [0,100]
while keeping J&F in [0,100]. No model fitting, threshold selection, or sample
selection occurs.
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

import numpy as np


DOC = Path("/mnt/data0/qiaomai/Documents")
P2 = DOC / "reports/p2_identity_metric_v1"
RUN = P2 / "k8_always_train529_v1"
F = RUN / "features_combined"
RUN2 = DOC / "reports/p1p2_r1_component_correction_v1_run2"
OUT = DOC / "reports/p1p2_r1_component_correction_v1_eval_audit_v1"
R0_SAMPLE = (
    DOC / "reports/p1p2_ccmf_rescue_mvp_v1/r0_source/source_sample_manifest.json"
)

if str(RUN2) not in sys.path:
    sys.path.insert(0, str(RUN2))

import train_pixel_correction_mvp_v1 as r1  # noqa: E402
from train_pixel_correction_mvp_v1 import (  # noqa: E402
    A_THRESHOLD,
    EMPTY_ENTER,
    EMPTY_EXIT,
    FROZEN_CCMF_THRESHOLD,
    R1_THRESHOLD,
    _frame_a_choice,
    _frame_probability_mean,
    _frame_row_groups,
    _hysteresis,
    _task_metrics,
)

_ORIGINAL_SELECT_ACTIONS = r1._select_actions


def _select_actions_percent_points(**kwargs) -> dict[str, np.ndarray]:
    """Preserve run2 action selection and correct only metric assembly units."""
    action = _ORIGINAL_SELECT_ACTIONS(**kwargs)
    selected = action["selected"]
    clear = action["clear"]
    selected_row = action["selected_row"]
    pol_j = kwargs["p1_j"].astype(np.float64).copy()
    pol_f = kwargs["p1_f"].astype(np.float64).copy()
    pol_jf = kwargs["p1_jf"].astype(np.float64).copy()
    rows = selected_row[selected]
    pol_j[selected] = kwargs["cand_j"][rows]
    pol_f[selected] = kwargs["cand_f"][rows]
    pol_jf[selected] = kwargs["cand_jf"][rows]
    clear_j = np.where(kwargs["gt_present"], 0.0, 100.0)
    clear_f = clear_j.copy()
    clear_jf = 0.5 * (clear_j + clear_f)
    pol_j[clear] = clear_j[clear]
    pol_f[clear] = clear_f[clear]
    pol_jf[clear] = clear_jf[clear]
    action["policy_j"] = pol_j
    action["policy_f"] = pol_f
    action["policy_jf"] = pol_jf
    return action


# _evaluate_policy resolves this module global at call time. Action selection
# is delegated unchanged to the original run2 implementation; only post-action
# metric arrays use percentage-point J/F and J&F=0.5*(J+F).
r1._select_actions = _select_actions_percent_points


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _acquire_eval_lock() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / ".eval_replay.lock"
    try:
        fd = os.open(
            lock,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o644,
        )
    except FileExistsError as exc:
        raise RuntimeError("evaluation replay already exists") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"pid": os.getpid()}) + "\n")
    return lock


def main() -> None:
    lock = _acquire_eval_lock()
    for name in (
        "r1_report_corrected.json",
        "replay_policy_rows.npz",
        "evaluation_audit.json",
    ):
        if (OUT / name).exists():
            raise RuntimeError(("evaluation replay output exists", name))

    with np.load(
        P2 / "ccmf_candidate_dataset_v1/train529.npz",
        allow_pickle=True,
    ) as z:
        d = {key: z[key] for key in z.files}
    with np.load(RUN2 / "r1_predictions.npz", allow_pickle=True) as z:
        pred = {key: z[key] for key in z.files}
    for key in ("task", "pos", "kind"):
        if not np.array_equal(pred[key], d[key]):
            raise RuntimeError(("run2 prediction alignment", key))

    unit_ranges = {
        "p1_j_max": float(d["p1_j"].max()),
        "p1_f_max": float(d["p1_f"].max()),
        "p1_jf_max": float(d["p1_jf"].max()),
        "cand_j_max": float(d["cand_j"].max()),
        "cand_f_max": float(d["cand_f"].max()),
        "cand_jf_max": float(d["cand_jf"].max()),
    }
    if not (
        unit_ranges["p1_j_max"] <= 1.0 + 1e-6
        and unit_ranges["p1_f_max"] <= 1.0 + 1e-6
        and unit_ranges["cand_j_max"] <= 1.0 + 1e-6
        and unit_ranges["cand_f_max"] <= 1.0 + 1e-6
        and unit_ranges["p1_jf_max"] <= 100.0 + 1e-6
        and unit_ranges["cand_jf_max"] <= 100.0 + 1e-6
    ):
        raise RuntimeError(("candidate unit ranges", unit_ranges))

    frame_keys = list(
        zip(
            d["task"].astype(np.int64).tolist(),
            d["pos"].astype(np.int64).tolist(),
        )
    )
    order = np.argsort(
        np.asarray(
            [t * 100000 + p for t, p in frame_keys],
            dtype=np.int64,
        ),
        kind="mergesort",
    )
    kind = d["kind"].astype(np.int64)
    kind0_rows = order[kind[order] == 0]
    if len(kind0_rows) != 28247:
        raise RuntimeError(("frame rows", len(kind0_rows)))
    frame_task = d["task"][kind0_rows].astype(np.int64)
    frame_pos = d["pos"][kind0_rows].astype(np.int64)
    frame_order_key = frame_task * 100000 + frame_pos
    lookup = {
        int(key): index for index, key in enumerate(frame_order_key.tolist())
    }
    row_frame = np.asarray(
        [
            lookup[int(t) * 100000 + int(p)]
            for t, p in frame_keys
        ],
        dtype=np.int64,
    )

    labels = np.load(
        RUN / "exact96_labels/exact96_jf.npz",
        allow_pickle=True,
    )
    label_map = {
        (int(t), int(p)): index
        for index, (t, p) in enumerate(
            zip(labels["task_id"], labels["frame_pos"])
        )
    }
    label_rows = np.asarray(
        [label_map[(int(t), int(p))] for t, p in zip(frame_task, frame_pos)],
        dtype=np.int64,
    )
    gt_present = labels["gt_present"].astype(bool)[label_rows]

    # J and F are stored as fractions [0,1]; J&F is stored in [0,100].
    # Scale only J and F for metric assembly so CLEAR's 0/100 values and
    # task-macro J/F/J&F all share percentage-point units.
    p1_j_points = d["p1_j"][kind0_rows].astype(np.float64) * 100.0
    p1_f_points = d["p1_f"][kind0_rows].astype(np.float64) * 100.0
    p1_jf_points = d["p1_jf"][kind0_rows].astype(np.float64)
    cand_j_points = d["cand_j"].astype(np.float64) * 100.0
    cand_f_points = d["cand_f"].astype(np.float64) * 100.0
    cand_jf_points = d["cand_jf"].astype(np.float64)
    cand_iou_fraction = d["cand_j"].astype(np.float32)
    delta_jf = d["delta_jf"].astype(np.float64)
    if not np.allclose(
        p1_jf_points,
        labels["p1_jf"][label_rows],
        atol=1e-5,
    ):
        raise RuntimeError("P1 J&F alignment")

    records = json.loads(
        (F / "train_combined_records.json").read_text()
    )
    rec_map = {
        (int(record["task"]), int(record["frame_pos"])): record
        for record in records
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
            np.array_equal(table["task_id"], labels["task_id"])
            and np.array_equal(table["frame_pos"], labels["frame_pos"])
        ):
            raise RuntimeError("presence score alignment")
    empty_by_key = {
        (int(t), int(p)): float(1.0 - empty_score["hgb"][index])
        for index, (t, p) in enumerate(
            zip(empty_score["task_id"], empty_score["frame_pos"])
        )
    }
    a_by_key = {}
    for index, (t, p) in enumerate(
        zip(labels["task_id"], labels["frame_pos"])
    ):
        value = 0.5 * float(u2_score["hgb"][index])
        value += sum(float(et["et"][index]) / 6.0 for et in et_scores)
        a_by_key[(int(t), int(p))] = value
    empty_absent = np.asarray(
        [
            empty_by_key[(int(t), int(p))]
            for t, p in zip(frame_task, frame_pos)
        ],
        dtype=np.float32,
    )
    a_score = np.asarray(
        [
            a_by_key[(int(t), int(p))]
            for t, p in zip(frame_task, frame_pos)
        ],
        dtype=np.float32,
    )
    empty_active = _hysteresis(frame_task, frame_pos, empty_absent)

    frozen_v3 = np.load(
        P2
        / "ccmf_component_quality_oof_v3_clean/"
        "train_oof_candidate_scores.npz",
        allow_pickle=True,
    )
    frozen_v5 = np.load(
        P2
        / "ccmf_component_quality_oof_v5_clip/"
        "train_oof_candidate_scores.npz",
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
        raise RuntimeError("frozen score/current candidate alignment")
    frozen_score = np.minimum(
        frozen_v3["pred_jf"], frozen_v5["pred_jf"]
    ).astype(np.float32)

    task_counts = np.bincount(
        frame_task, minlength=529
    ).astype(np.int64)
    pool = np.load(
        RUN / "tasks/cache249_plus_extra200_plus_v3/pool.npz",
        allow_pickle=True,
    )
    if not np.array_equal(task_counts, pool["task_frames"].astype(np.int64)):
        raise RuntimeError("task frame count alignment")
    task_p1_j = _task_metrics(p1_j_points, frame_task, 529)
    task_p1_f = _task_metrics(p1_f_points, frame_task, 529)
    task_p1_jf = _task_metrics(p1_jf_points, frame_task, 529)
    all_p1_jf = float(task_p1_jf.mean())
    if abs(all_p1_jf - 61.2677108) > 1e-5:
        raise RuntimeError(("all529 P1 J&F drift", all_p1_jf))

    sample_manifest = json.loads(
        (RUN2 / "sample_manifest.json").read_text()
    )
    r1_train = np.asarray(
        sorted(item["task"] for item in sample_manifest["r1_train_tasks"]),
        dtype=np.int64,
    )
    fresh = np.asarray(
        sorted(item["task"] for item in sample_manifest["fresh32_tasks"]),
        dtype=np.int64,
    )
    high_p1 = np.flatnonzero(task_p1_jf >= 80.0).astype(np.int64)
    if len(r1_train) != 260 or len(fresh) != 32 or len(high_p1) != 210:
        raise RuntimeError(("sample counts", len(r1_train), len(fresh), len(high_p1)))
    r0 = json.loads(R0_SAMPLE.read_text())
    slices = {
        "r1_train260_oof": r1_train,
        "fresh_natural32": fresh,
        "r0_natural32_diagnostic": np.asarray(
            sorted(int(item["task"]) for item in r0["natural32"]),
            dtype=np.int64,
        ),
        "r0_error24_diagnostic": np.asarray(
            sorted(int(item["task"]) for item in r0["error24"]),
            dtype=np.int64,
        ),
        "high_p1_ge80_all529_diagnostic": high_p1,
    }

    row_groups = _frame_row_groups(row_frame, len(frame_task))
    present_prob = _frame_probability_mean(
        pred["pred_present"].astype(np.float32),
        row_groups,
    )
    a_row, a_iou_prob = _frame_a_choice(
        iou_prob=pred["pred_iou_ge_0p5"].astype(np.float32),
        kind=kind,
        row_groups=row_groups,
    )
    policies = {
        "old_matched": (
            pred["pred_old_jf"].astype(np.float32),
            R1_THRESHOLD,
            False,
            True,
        ),
        "value_matched": (
            pred["pred_value"].astype(np.float32),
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

    reports = {}
    evaluations = {}
    replay_rows = {}
    for name, (
        score,
        threshold,
        threshold_inclusive,
        use_explicit_a,
    ) in policies.items():
        full = r1._evaluate_policy(
            frame_task=frame_task,
            n_tasks=529,
            p1_j=p1_j_points,
            p1_f=p1_f_points,
            p1_jf=p1_jf_points,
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
            cand_j=cand_j_points,
            cand_f=cand_f_points,
            cand_jf=cand_jf_points,
            cand_iou=cand_iou_fraction,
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
        evaluations[name] = full
        report = full["report"]
        report["threshold"] = threshold
        report["threshold_inclusive"] = threshold_inclusive
        report["a_branch_mode"] = (
            "explicit_present_and_iou_ge_0p5"
            if use_explicit_a
            else "frozen_a_score"
        )
        no_clear = r1._evaluate_policy(
            frame_task=frame_task,
            n_tasks=529,
            p1_j=p1_j_points,
            p1_f=p1_f_points,
            p1_jf=p1_jf_points,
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
            cand_j=cand_j_points,
            cand_f=cand_f_points,
            cand_jf=cand_jf_points,
            cand_iou=cand_iou_fraction,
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
        )
        report["no_clear"] = no_clear["report"]["slices"]
        reports[name] = report

        action = full["actions"]
        prefix = name
        replay_rows[f"{prefix}_selected"] = action["selected"]
        replay_rows[f"{prefix}_clear"] = action["clear"]
        replay_rows[f"{prefix}_selected_row"] = action["selected_row"]
        replay_rows[f"{prefix}_rank_row"] = full["rank_row"]
        replay_rows[f"{prefix}_oracle_row"] = full["oracle_row"]
        replay_rows[f"{prefix}_policy_j"] = action["policy_j"]
        replay_rows[f"{prefix}_policy_f"] = action["policy_f"]
        replay_rows[f"{prefix}_policy_jf"] = action["policy_jf"]

    for name, report in reports.items():
        for slice_name, metrics in report["slices"].items():
            for key in (
                "base_j",
                "base_f",
                "base_jf",
                "policy_j",
                "policy_f",
                "policy_jf",
            ):
                value = float(metrics[key])
                if not (-1e-6 <= value <= 100.0 + 1e-6):
                    raise RuntimeError(
                        ("metric outside 0..100", name, slice_name, key, value)
                    )

    clear_frames = replay_rows["value_matched_clear"]
    value_jf = replay_rows["value_matched_policy_jf"]
    if np.any(value_jf[clear_frames & gt_present] != 0.0):
        raise RuntimeError("GT-present CLEAR must score 0 J&F")
    if np.any(value_jf[clear_frames & ~gt_present] != 100.0):
        raise RuntimeError("GT-absent CLEAR must score 100 J&F")

    val = reports["value_matched"]["slices"]
    old = reports["old_matched"]["slices"]
    frozen = reports["frozen_v3_v5"]["slices"]
    value_task_policy_jf = evaluations["value_matched"]["task_policy_jf"]
    r1_folds = {}
    fold_ids = np.asarray(
        [
            int(
                hashlib.sha256(
                    f"samwise-p2-counterfactual-v1|{video}".encode()
                ).hexdigest()[:8],
                16,
            )
            % 5
            for video in pool["task_video"].astype(str)
        ],
        dtype=np.int64,
    )
    for fold in range(5):
        fold_tasks = r1_train[fold_ids[r1_train] == fold]
        r1_folds[str(fold)] = float(
            (
                value_task_policy_jf[fold_tasks]
                - task_p1_jf[fold_tasks]
            ).mean()
        )
    gate = {
        "r1_train_all_folds_positive": all(value > 0 for value in r1_folds.values()),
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
            val["high_p1_ge80_all529_diagnostic"]["gt_empty_false_recovery"]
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

    np.savez_compressed(
        OUT / "replay_policy_rows.npz",
        frame_task=frame_task.astype(np.int32),
        frame_pos=frame_pos.astype(np.int32),
        p1_j_points=p1_j_points.astype(np.float32),
        p1_f_points=p1_f_points.astype(np.float32),
        p1_jf_points=p1_jf_points.astype(np.float32),
        present_prob=present_prob.astype(np.float32),
        a_row=a_row.astype(np.int32),
        a_iou_prob=a_iou_prob.astype(np.float32),
        **replay_rows,
    )
    report = {
        "version": "p1p2_r1_pixel_correction_eval_audit_v1",
        "scope": (
            "evaluation-only unit correction from preserved run2 predictions; "
            "no training, threshold selection, or sample change"
        ),
        "source_run": str(RUN2),
        "source_report_sha256": _sha256(RUN2 / "r1_report.json"),
        "source_predictions_sha256": _sha256(RUN2 / "r1_predictions.npz"),
        "source_models_sha256": _sha256(RUN2 / "r1_models.joblib"),
        "unit_correction": {
            "stored_j_f_scale": [0.0, 1.0],
            "stored_jf_scale": [0.0, 100.0],
            "metric_j_f_scale": [0.0, 100.0],
            "clear_gt_present_jf": 0.0,
            "clear_gt_absent_jf": 100.0,
            "clear_jf_formula": "0.5 * (J + F)",
            "selection_changed": False,
            "observed_raw_ranges": unit_ranges,
            "all529_p1_jf": all_p1_jf,
        },
        "task_counts": {
            "all": 529,
            "r1_train": len(r1_train),
            "fresh32": len(fresh),
            "high_p1_ge80": len(high_p1),
        },
        "r1_train_fold_delta_jf": r1_folds,
        "policies": reports,
        "gate": gate,
        "artifacts": {
            "replay_rows": str(OUT / "replay_policy_rows.npz"),
            "replay_rows_sha256": _sha256(OUT / "replay_policy_rows.npz"),
            "evaluation_lock": str(lock),
        },
    }
    (OUT / "r1_report_corrected.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    audit = {
        "version": "p1p2_r1_eval_correction_audit_v1",
        "reason": (
            "run2 evaluation mixed fraction-scale J/F [0,1] with CLEAR "
            "percentage values [0,100], inflating cleared-frame J&F to 10000"
        ),
        "run2_training_validity": (
            "model fitting used ratio/A labels unaffected by the evaluation "
            "J/F scaling bug; run2 predictions and models are preserved"
        ),
        "action": (
            "recompute only policy metrics/actions from preserved predictions "
            "with J and F scaled to percentage points"
        ),
        "checks": {
            "prediction_rows": len(d["task"]),
            "frame_rows": len(frame_task),
            "raw_ranges_verified": True,
            "all529_p1_jf_verified": all_p1_jf,
            "clear_jf_exact": True,
            "selection_unchanged": True,
            "all_metric_values_in_0_100": True,
            "thresholds_unchanged": True,
            "sample_unchanged": True,
            "models_unchanged": True,
            "no_retraining": True,
        },
        "source_hashes": {
            "run2_report": _sha256(RUN2 / "r1_report.json"),
            "run2_predictions": _sha256(RUN2 / "r1_predictions.npz"),
            "run2_models": _sha256(RUN2 / "r1_models.joblib"),
            "candidate_dataset": _sha256(
                P2 / "ccmf_candidate_dataset_v1/train529.npz"
            ),
        },
    }
    (OUT / "evaluation_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    print(json.dumps(report["gate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
