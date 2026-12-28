#!/usr/bin/env python3
"""Read-only K=8 diagnostic for delayed P1/P2 target commitment."""

from __future__ import annotations

import csv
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
OUT = DOC / "reports/p1p2_delayed_commit_diagnostic_v1"
R0_SOURCE = DOC / "reports/p1p2_ccmf_rescue_mvp_v1/r0_source"
R0_SAMPLE = R0_SOURCE / "source_sample_manifest.json"
R0_REPORT = R0_SOURCE / "source_policy_report.json"

CANDIDATE_SCORE_THRESHOLD = 1.0
A_THRESHOLD = 0.7496240210807781
BOOTSTRAP_ROUNDS = 2000
BOOTSTRAP_SEED = 20261228


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def _quantiles(values: np.ndarray) -> dict | None:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return None
    return {
        "n": int(len(values)),
        "p10": float(np.quantile(values, 0.10)),
        "p25": float(np.quantile(values, 0.25)),
        "p50": float(np.quantile(values, 0.50)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
    }


def _bootstrap_ci(values: np.ndarray, label: str) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    seed = int.from_bytes(
        hashlib.sha256(
            f"{BOOTSTRAP_SEED}|{label}".encode()
        ).digest()[:8],
        "big",
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(values), size=(BOOTSTRAP_ROUNDS, len(values))
    )
    means = values[indices].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def _task_means(
    frame_values: np.ndarray,
    frame_task: np.ndarray,
    task_frames: np.ndarray,
) -> np.ndarray:
    sums = np.bincount(
        frame_task,
        weights=frame_values.astype(np.float64),
        minlength=len(task_frames),
    )
    return sums / task_frames.astype(np.float64)


def _policy_metrics(
    *,
    selected: np.ndarray,
    frame_gain: np.ndarray,
    frame_task: np.ndarray,
    task_frames: np.ndarray,
    slices: dict[str, np.ndarray],
) -> tuple[dict, np.ndarray]:
    task_gain = _task_means(frame_gain, frame_task, task_frames)
    result = {}
    for name, task_ids in slices.items():
        values = task_gain[task_ids]
        frame_mask = np.isin(frame_task, task_ids)
        selected_slice = selected[frame_mask]
        result[name] = {
            "tasks": int(len(task_ids)),
            "delta_jf": float(values.mean()),
            "bootstrap": _bootstrap_ci(values, name),
            "positive_tasks": int((values > 1e-8).sum()),
            "negative_tasks": int((values < -1e-8).sum()),
            "tie_tasks": int((np.abs(values) <= 1e-8).sum()),
            "worst_task_delta": float(values.min()),
            "action_frames": int(selected_slice.sum()),
            "positive_action_frames": int(
                (
                    selected_slice
                    & (frame_gain[frame_mask] > 1e-8)
                ).sum()
            ),
            "negative_action_frames": int(
                (
                    selected_slice
                    & (frame_gain[frame_mask] < -1e-8)
                ).sum()
            ),
        }
    return result, task_gain


def _same_branch_roll8(
    *,
    task_offsets: np.ndarray,
    best_score: np.ndarray,
    branch_id: np.ndarray,
    m0_selected: np.ndarray,
) -> np.ndarray:
    out = np.zeros(len(best_score), dtype=bool)
    for task in range(len(task_offsets) - 1):
        start = int(task_offsets[task])
        end = int(task_offsets[task + 1])
        for row in range(start, end):
            branch = int(branch_id[row])
            if branch == 0 or not m0_selected[row]:
                continue
            left = max(start, row - 7)
            same = branch_id[left : row + 1] == branch
            values = best_score[left : row + 1][same]
            if len(values) and float(values.mean()) >= CANDIDATE_SCORE_THRESHOLD:
                out[row] = True
    return out


def _persist2_selected(
    *,
    task_offsets: np.ndarray,
    branch_id: np.ndarray,
    m0_selected: np.ndarray,
) -> np.ndarray:
    out = np.zeros(len(m0_selected), dtype=bool)
    for task in range(len(task_offsets) - 1):
        start = int(task_offsets[task])
        end = int(task_offsets[task + 1])
        if end - start < 2:
            continue
        current = m0_selected[start + 1 : end]
        previous = m0_selected[start : end - 1]
        same_branch = branch_id[start + 1 : end] == branch_id[start : end - 1]
        out[start + 1 : end] = current & previous & same_branch
    return out


def _first_index(mask: np.ndarray) -> int:
    indices = np.flatnonzero(mask)
    return int(indices[0]) if len(indices) else -1


def _oracle_until(
    *,
    task_offsets: np.ndarray,
    m0_selected: np.ndarray,
    trigger: np.ndarray,
) -> np.ndarray:
    out = np.zeros(len(m0_selected), dtype=bool)
    for task in range(len(task_offsets) - 1):
        start = int(task_offsets[task])
        end = int(task_offsets[task + 1])
        first = _first_index(trigger[start:end])
        if first >= 0:
            out[start + first : end] = m0_selected[
                start + first : end
            ]
    return out


def _timing_stats(
    *,
    task_offsets: np.ndarray,
    frame_task: np.ndarray,
    frame_pos: np.ndarray,
    p1_jf: np.ndarray,
    m0_selected: np.ndarray,
    m0_gain: np.ndarray,
    oracle_gain: np.ndarray,
    branch_id: np.ndarray,
    group: str,
) -> tuple[dict, dict[str, np.ndarray]]:
    if group == "all":
        group_mask = (branch_id == 1) | (branch_id == 2)
    elif group == "A":
        group_mask = branch_id == 1
    elif group == "B":
        group_mask = branch_id == 2
    else:
        raise RuntimeError(("timing group", group))

    n_tasks = len(task_offsets) - 1
    action = m0_selected & group_mask
    positive = action & (m0_gain > 1e-8)
    negative = action & (m0_gain < -1e-8)
    first_pos = np.full(n_tasks, -1, dtype=np.int32)
    first_good = np.full(n_tasks, -1, dtype=np.int32)
    frame_counts = np.zeros(n_tasks, dtype=np.int32)
    action_counts = np.zeros(n_tasks, dtype=np.int32)
    positive_counts = np.zeros(n_tasks, dtype=np.int32)
    negative_counts = np.zeros(n_tasks, dtype=np.int32)
    early_false_loss = np.zeros(n_tasks, dtype=np.float64)
    no_positive_negative_loss = np.zeros(n_tasks, dtype=np.float64)
    prefix_oracle_gap = np.zeros(n_tasks, dtype=np.float64)
    prefix_p1_jf = np.full(n_tasks, np.nan, dtype=np.float64)
    post_p1_jf = np.full(n_tasks, np.nan, dtype=np.float64)
    prefix_good_frames = np.zeros(n_tasks, dtype=np.int32)
    all_negative_loss = np.zeros(n_tasks, dtype=np.float64)

    for task in range(n_tasks):
        start = int(task_offsets[task])
        end = int(task_offsets[task + 1])
        length = end - start
        frame_counts[task] = length
        task_action = action[start:end]
        task_positive = positive[start:end]
        task_negative = negative[start:end]
        task_gain = m0_gain[start:end]
        task_oracle = oracle_gain[start:end]
        task_group = group_mask[start:end]
        task_good = (task_oracle > 1e-8) & task_group
        action_counts[task] = int(task_action.sum())
        positive_counts[task] = int(task_positive.sum())
        negative_counts[task] = int(task_negative.sum())
        all_negative_loss[task] = float(
            -task_gain[task_negative].sum() / length
        )
        pos_idx = _first_index(task_positive)
        good_idx = _first_index(task_good)
        first_pos[task] = pos_idx
        first_good[task] = good_idx
        if pos_idx >= 0:
            before = np.arange(length) < pos_idx
            if pos_idx > 0:
                early_false_loss[task] = float(
                    -m0_gain[start:end][task_negative & before].sum()
                    / length
                )
                prefix_oracle_gap[task] = float(
                    task_oracle[before & task_group].sum() / length
                )
                prefix_p1_jf[task] = float(
                    p1_jf[start:end][before].mean()
                )
                post_p1_jf[task] = float(
                    p1_jf[start:end][~before].mean()
                )
                prefix_good_frames[task] = int(
                    task_good[before].sum()
                )
        else:
            no_positive_negative_loss[task] = float(
                -task_gain[task_negative].sum() / length
            )

    has_action = action_counts > 0
    has_positive = first_pos >= 0
    late_positive = has_positive & (first_pos > 0)
    immediate_positive = has_positive & (first_pos == 0)
    negative_only = (action_counts > 0) & (~has_positive)
    no_action = action_counts == 0
    has_good = first_good >= 0
    good_before_commit = (
        has_positive & has_good & (first_good < first_pos)
    )
    good_at_commit = (
        has_positive & has_good & (first_good == first_pos)
    )
    good_never_committed = (
        (~has_positive) & has_good
    )
    recognition_lag = np.full(n_tasks, np.nan, dtype=np.float64)
    recognition_lag[good_before_commit] = (
        first_pos[good_before_commit] - first_good[good_before_commit]
    )
    first_pos_fraction = np.full(n_tasks, np.nan, dtype=np.float64)
    first_pos_fraction[has_positive] = (
        first_pos[has_positive]
        / np.maximum(frame_counts[has_positive] - 1, 1)
    )

    summary = {
        "tasks": int(n_tasks),
        "tasks_with_action": int(has_action.sum()),
        "tasks_with_positive_action": int(has_positive.sum()),
        "tasks_immediate_positive_at_frame0": int(
            immediate_positive.sum()
        ),
        "tasks_late_positive_after_frame0": int(
            late_positive.sum()
        ),
        "tasks_negative_only_actions": int(negative_only.sum()),
        "tasks_no_action": int(no_action.sum()),
        "tasks_any_good_candidate": int(has_good.sum()),
        "tasks_good_candidate_before_commit": int(
            good_before_commit.sum()
        ),
        "tasks_good_candidate_at_commit": int(
            good_at_commit.sum()
        ),
        "tasks_good_candidate_never_committed": int(
            good_never_committed.sum()
        ),
        "action_frames": int(action.sum()),
        "positive_action_frames": int(positive.sum()),
        "negative_action_frames": int(negative.sum()),
        "first_positive_frame_quantiles": _quantiles(
            first_pos[has_positive]
        ),
        "first_positive_fraction_quantiles": _quantiles(
            first_pos_fraction[has_positive]
        ),
        "first_good_candidate_frame_quantiles": _quantiles(
            first_good[has_good]
        ),
        "recognition_lag_frame_quantiles": _quantiles(
            recognition_lag[good_before_commit]
        ),
        "task_macro_early_false_loss_before_commit": float(
            early_false_loss.mean()
        ),
        "task_macro_negative_loss_on_no_positive_action_tasks": float(
            no_positive_negative_loss.mean()
        ),
        "task_macro_all_negative_action_loss": float(
            all_negative_loss.mean()
        ),
        "late_positive_prefix_oracle_gap_per_task": float(
            prefix_oracle_gap[late_positive].mean()
            if late_positive.any()
            else 0.0
        ),
        "late_positive_prefix_p1_jf": float(
            np.nanmean(prefix_p1_jf[late_positive])
            if late_positive.any()
            else 0.0
        ),
        "late_positive_post_prefix_p1_jf": float(
            np.nanmean(post_p1_jf[late_positive])
            if late_positive.any()
            else 0.0
        ),
        "late_positive_prefix_good_candidate_frames_mean": float(
            prefix_good_frames[late_positive].mean()
            if late_positive.any()
            else 0.0
        ),
    }
    arrays = {
        "first_positive_frame": first_pos,
        "first_good_candidate_frame": first_good,
        "recognition_lag": recognition_lag,
        "early_false_loss": early_false_loss,
        "no_positive_negative_loss": no_positive_negative_loss,
        "prefix_oracle_gap": prefix_oracle_gap,
        "prefix_p1_jf": prefix_p1_jf,
        "post_p1_jf": post_p1_jf,
        "prefix_good_frames": prefix_good_frames,
        "all_negative_loss": all_negative_loss,
        "action_counts": action_counts,
        "positive_counts": positive_counts,
        "negative_counts": negative_counts,
    }
    return summary, arrays


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "report.json").exists():
        raise RuntimeError("diagnostic output already exists")

    with np.load(
        P2 / "ccmf_candidate_dataset_v1/train529.npz",
        allow_pickle=True,
    ) as z:
        d = {key: z[key] for key in z.files}
    with np.load(
        P2
        / "ccmf_ensemble_v3_v5/min/train_oof_candidate_scores.npz",
        allow_pickle=True,
    ) as z:
        scores = {key: z[key] for key in z.files}
    with np.load(
        P2
        / "ccmf_component_quality_oof_v3_clean/train_oof_candidate_scores.npz",
        allow_pickle=True,
    ) as z:
        v3 = {key: z[key] for key in z.files}
    with np.load(
        P2
        / "ccmf_component_quality_oof_v5_clip/train_oof_candidate_scores.npz",
        allow_pickle=True,
    ) as z:
        v5 = {key: z[key] for key in z.files}
    for key in ("task", "pos", "kind"):
        if not (
            np.array_equal(scores[key], d[key])
            and np.array_equal(v3[key], d[key])
            and np.array_equal(v5[key], d[key])
        ):
            raise RuntimeError(("candidate score alignment", key))
    if not np.allclose(
        scores["pred_jf"],
        np.minimum(v3["pred_jf"], v5["pred_jf"]),
        atol=1e-6,
    ):
        raise RuntimeError("ensemble min score mismatch")
    if not np.array_equal(scores["delta_jf"], d["delta_jf"]):
        raise RuntimeError("candidate gain label mismatch")

    labels = np.load(
        RUN / "exact96_labels/exact96_jf.npz",
        allow_pickle=True,
    )
    with np.load(
        RUN / "tasks/cache249_plus_extra200_plus_v3/pool.npz",
        allow_pickle=True,
    ) as z:
        task_frames = z["task_frames"].astype(np.int64)
        task_video = z["task_video"].astype(str)
        task_exp = z["task_exp_id"].astype(str)
    if len(task_frames) != 529 or len(set(task_video.tolist())) != 529:
        raise RuntimeError("task pool coverage")

    frame_task = labels["task_id"].astype(np.int64)
    frame_pos = labels["frame_pos"].astype(np.int64)
    p1_jf = labels["p1_jf"].astype(np.float64)
    gt_present = labels["gt_present"].astype(bool)
    if len(frame_task) != 28247 or len(d["task"]) != 217036:
        raise RuntimeError("source coverage")
    if not np.array_equal(
        np.bincount(frame_task, minlength=529).astype(np.int64),
        task_frames,
    ):
        raise RuntimeError("task frame counts")
    if not np.array_equal(
        frame_task,
        np.repeat(np.arange(529, dtype=np.int64), task_frames),
    ):
        raise RuntimeError("frame_task is not task-contiguous")
    if not np.array_equal(
        frame_pos,
        np.concatenate(
            [np.arange(length, dtype=np.int64) for length in task_frames]
        ),
    ):
        raise RuntimeError("frame_pos is not contiguous per task")

    records = json.loads(
        (F / "train_combined_records.json").read_text()
    )
    if len(records) != len(frame_task):
        raise RuntimeError("record coverage")
    if not (
        np.array_equal(
            np.asarray([r["task"] for r in records], dtype=np.int64),
            frame_task,
        )
        and np.array_equal(
            np.asarray([r["frame_pos"] for r in records], dtype=np.int64),
            frame_pos,
        )
    ):
        raise RuntimeError("record/label order")
    # The JSON p1_jf field is a stale/different cache. Only its nonempty flags
    # are used here; all J&F metrics come from exact96_jf.npz.
    p1_nonempty = np.asarray(
        [bool(r["p1_nonempty"]) for r in records], dtype=bool
    )
    always_nonempty = np.asarray(
        [bool(r["always_nonempty"]) for r in records], dtype=bool
    )

    u2 = np.load(
        P2 / "unified_presence_oof_v2_clip/train_scores.npz",
        allow_pickle=True,
    )
    ets = [
        np.load(P2 / name / "train_scores.npz", allow_pickle=True)
        for name in (
            "unified_presence_et",
            "unified_presence_et_s20261219",
            "unified_presence_et_s20261220",
        )
    ]
    for table in (u2, *ets):
        if not (
            np.array_equal(table["task_id"], labels["task_id"])
            and np.array_equal(table["frame_pos"], labels["frame_pos"])
        ):
            raise RuntimeError("presence score alignment")
    a_score = 0.5 * u2["hgb"].astype(np.float64)
    a_score += sum(et["et"].astype(np.float64) / 6.0 for et in ets)

    branch_id = np.zeros(len(frame_task), dtype=np.int8)
    branch_id[p1_nonempty & always_nonempty] = 2
    branch_id[(~p1_nonempty) & always_nonempty] = 1

    frame_index = {
        (int(t), int(p)): index
        for index, (t, p) in enumerate(zip(frame_task, frame_pos))
    }
    row_frame = np.asarray(
        [
            frame_index[(int(t), int(p))]
            for t, p in zip(d["task"], d["pos"])
        ],
        dtype=np.int64,
    )
    best_row = np.full(len(frame_task), -1, dtype=np.int32)
    best_score = np.full(len(frame_task), -np.inf, dtype=np.float64)
    oracle_gain = np.zeros(len(frame_task), dtype=np.float64)
    for row in np.flatnonzero(d["kind"] != 0).tolist():
        frame = int(row_frame[row])
        score = float(scores["pred_jf"][row])
        if score > best_score[frame]:
            best_score[frame] = score
            best_row[frame] = row
        gain = float(d["delta_jf"][row])
        if gain > oracle_gain[frame]:
            oracle_gain[frame] = gain
    if np.any(best_row < 0):
        raise RuntimeError("frame without non-P1 candidate")

    m0_eligible = (branch_id == 2) | (
        (branch_id == 1) & (a_score >= A_THRESHOLD)
    )
    m0_selected = (
        m0_eligible
        & (best_score >= CANDIDATE_SCORE_THRESHOLD)
    )
    m0_gain = np.zeros(len(frame_task), dtype=np.float64)
    m0_gain[m0_selected] = d["delta_jf"][
        best_row[m0_selected]
    ].astype(np.float64)

    task_offsets = np.zeros(530, dtype=np.int64)
    np.cumsum(task_frames, out=task_offsets[1:])
    roll8_selected = _same_branch_roll8(
        task_offsets=task_offsets,
        best_score=best_score,
        branch_id=branch_id,
        m0_selected=m0_selected,
    )
    persist2_selected = _persist2_selected(
        task_offsets=task_offsets,
        branch_id=branch_id,
        m0_selected=m0_selected,
    )
    wait8_selected = m0_selected & (frame_pos >= 8)
    oracle_first_positive_selected = _oracle_until(
        task_offsets=task_offsets,
        m0_selected=m0_selected,
        trigger=m0_gain > 1e-8,
    )
    oracle_first_good_selected = _oracle_until(
        task_offsets=task_offsets,
        m0_selected=m0_selected,
        trigger=oracle_gain > 1e-8,
    )
    oracle_all_negative_removed_selected = (
        m0_selected & (m0_gain > 1e-8)
    )

    r0 = json.loads(R0_REPORT.read_text())
    r0_arms = r0["policies"]
    sample = json.loads(R0_SAMPLE.read_text())
    task_p1 = _task_means(p1_jf, frame_task, task_frames)
    all529 = np.arange(529, dtype=np.int64)
    natural32 = np.asarray(
        sorted(int(item["task"]) for item in sample["natural32"]),
        dtype=np.int64,
    )
    error24 = np.asarray(
        sorted(int(item["task"]) for item in sample["error24"]),
        dtype=np.int64,
    )
    high_p1 = np.flatnonzero(task_p1 >= 80.0).astype(np.int64)
    slices = {
        "all529": all529,
        "natural32": natural32,
        "error24": error24,
        "high_p1_ge80": high_p1,
    }

    m0_a_gain = np.where(branch_id == 1, m0_gain, 0.0)
    m0_b_gain = np.where(branch_id == 2, m0_gain, 0.0)
    m0_a_metrics, m0_a_task = _policy_metrics(
        selected=m0_selected & (branch_id == 1),
        frame_gain=m0_a_gain,
        frame_task=frame_task,
        task_frames=task_frames,
        slices=slices,
    )
    m0_b_metrics, m0_b_task = _policy_metrics(
        selected=m0_selected & (branch_id == 2),
        frame_gain=m0_b_gain,
        frame_task=frame_task,
        task_frames=task_frames,
        slices=slices,
    )

    policies = {
        "m0_frozen_immediate": (m0_selected, m0_gain),
        "wait8": (
            wait8_selected,
            np.where(wait8_selected, m0_gain, 0.0),
        ),
        "roll8_same_branch": (
            roll8_selected,
            np.where(roll8_selected, m0_gain, 0.0),
        ),
        "persist2_same_branch": (
            persist2_selected,
            np.where(persist2_selected, m0_gain, 0.0),
        ),
        "oracle_first_positive": (
            oracle_first_positive_selected,
            np.where(oracle_first_positive_selected, m0_gain, 0.0),
        ),
        "oracle_first_good_candidate": (
            oracle_first_good_selected,
            np.where(oracle_first_good_selected, m0_gain, 0.0),
        ),
        "oracle_all_negative_removed": (
            oracle_all_negative_removed_selected,
            np.where(oracle_all_negative_removed_selected, m0_gain, 0.0),
        ),
    }
    policy_reports = {}
    task_gain_by_policy = {}
    for name, (selected, gain) in policies.items():
        metrics, task_gain = _policy_metrics(
            selected=selected,
            frame_gain=gain,
            frame_task=frame_task,
            task_frames=task_frames,
            slices=slices,
        )
        policy_reports[name] = metrics
        task_gain_by_policy[name] = task_gain

    m0_task = task_gain_by_policy["m0_frozen_immediate"]
    for name in policies:
        for slice_name, task_ids in slices.items():
            diff = task_gain_by_policy[name][task_ids] - m0_task[task_ids]
            policy_reports[name][slice_name]["improvement_vs_m0"] = (
                _bootstrap_ci(diff, f"{name}|{slice_name}|diff")
            )
            policy_reports[name][slice_name][
                "improvement_vs_m0"
            ]["delta_jf"] = float(diff.mean())

    if abs(
        policy_reports["m0_frozen_immediate"]["all529"]["delta_jf"]
        - float(r0_arms["ccmf_only"]["delta_jf"])
    ) > 1e-6:
        raise RuntimeError(
            (
                "m0 ccmf_only reproduction",
                policy_reports["m0_frozen_immediate"]["all529"][
                    "delta_jf"
                ],
                r0_arms["ccmf_only"]["delta_jf"],
            )
        )
    if abs(
        m0_a_metrics["all529"]["delta_jf"]
        - float(r0_arms["a_only"]["delta_jf"])
    ) > 1e-6:
        raise RuntimeError("m0 a_only reproduction")
    if abs(
        m0_b_metrics["all529"]["delta_jf"]
        - float(r0_arms["b_only"]["delta_jf"])
    ) > 1e-6:
        raise RuntimeError("m0 b_only reproduction")

    timing = {}
    timing_arrays = {}
    for group in ("all", "A", "B"):
        summary, arrays = _timing_stats(
            task_offsets=task_offsets,
            frame_task=frame_task,
            frame_pos=frame_pos,
            p1_jf=p1_jf,
            m0_selected=m0_selected,
            m0_gain=m0_gain,
            oracle_gain=oracle_gain,
            branch_id=branch_id,
            group=group,
        )
        timing[group] = summary
        timing_arrays[group] = arrays

    early8_mask = frame_pos < 8
    early8_gain = np.where(early8_mask, m0_gain, 0.0)
    late8_gain = np.where(~early8_mask, m0_gain, 0.0)
    early8_task = _task_means(early8_gain, frame_task, task_frames)
    late8_task = _task_means(late8_gain, frame_task, task_frames)
    early_late = {
        "early8_task_macro_contribution": float(early8_task.mean()),
        "late8_task_macro_contribution": float(late8_task.mean()),
        "early8_bootstrap": _bootstrap_ci(
            early8_task, "early8_task_macro"
        ),
        "late8_bootstrap": _bootstrap_ci(
            late8_task, "late8_task_macro"
        ),
        "early8_positive_action_frames": int(
            (early8_mask & m0_selected & (m0_gain > 1e-8)).sum()
        ),
        "early8_negative_action_frames": int(
            (early8_mask & m0_selected & (m0_gain < -1e-8)).sum()
        ),
    }

    causal_decisions = {}
    for name in ("roll8_same_branch", "persist2_same_branch"):
        all_gain = policy_reports[name]["all529"]["improvement_vs_m0"]
        nat_gain = policy_reports[name]["natural32"][
            "improvement_vs_m0"
        ]["delta_jf"]
        high_gain = policy_reports[name]["high_p1_ge80"][
            "improvement_vs_m0"
        ]["delta_jf"]
        wait_all = policy_reports["wait8"]["all529"]["delta_jf"]
        wait_high = policy_reports["wait8"]["high_p1_ge80"]["delta_jf"]
        current_all = policy_reports[name]["all529"]["delta_jf"]
        current_high = policy_reports[name]["high_p1_ge80"]["delta_jf"]
        causal_decisions[name] = {
            "all529_improvement": all_gain,
            "natural32_improvement": float(nat_gain),
            "high_p1_improvement": float(high_gain),
            "beats_m0_all529_with_positive_ci": bool(
                all_gain["delta_jf"] > 0.0
                and all_gain["ci95_low"] > 0.0
            ),
            "natural_not_degraded": bool(nat_gain >= 0.0),
            "high_p1_not_degraded": bool(high_gain >= 0.0),
            "beats_wait8_all529": bool(current_all > wait_all),
            "beats_wait8_high_p1": bool(current_high >= wait_high),
        }
        causal_decisions[name]["passes_diagnostic_signal"] = bool(
            causal_decisions[name]["beats_m0_all529_with_positive_ci"]
            and causal_decisions[name]["natural_not_degraded"]
            and causal_decisions[name]["high_p1_not_degraded"]
            and causal_decisions[name]["beats_wait8_all529"]
            and causal_decisions[name]["beats_wait8_high_p1"]
        )

    oracle_headroom = {
        name: {
            "all529": policy_reports[name]["all529"][
                "improvement_vs_m0"
            ],
            "high_p1_ge80": policy_reports[name]["high_p1_ge80"][
                "improvement_vs_m0"
            ],
        }
        for name in (
            "oracle_first_positive",
            "oracle_first_good_candidate",
            "oracle_all_negative_removed",
        )
    }
    causal_signal = any(
        value["passes_diagnostic_signal"]
        for value in causal_decisions.values()
    )
    oracle_positive = (
        oracle_headroom["oracle_first_positive"]["all529"]["delta_jf"] > 0.0
        and oracle_headroom["oracle_first_positive"]["high_p1_ge80"][
            "delta_jf"
        ]
        > 0.0
    )
    if causal_signal:
        verdict = "CAUSAL_ACCUMULATION_SIGNAL"
    elif not oracle_positive:
        verdict = "NO_ORACLE_TIMING_HEADROOM"
    else:
        verdict = "ORACLE_HEADROOM_NOT_CAUSALLY_OPERATIONALIZED"

    # Per-task CSV for independent aggregation.
    with (OUT / "per_task.csv").open("w", newline="") as handle:
        fieldnames = [
            "task",
            "video",
            "exp_id",
            "frames",
            "p1_jf",
            "m0_delta",
            "wait8_delta",
            "roll8_delta",
            "persist2_delta",
            "oracle_first_positive_delta",
            "oracle_first_good_candidate_delta",
            "oracle_all_negative_removed_delta",
            "m0_action_frames",
            "first_positive_frame_all",
            "first_good_candidate_frame_all",
            "first_positive_frame_A",
            "first_positive_frame_B",
            "early_false_loss_all",
            "prefix_oracle_gap_all",
            "prefix_p1_jf_all",
        ]
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            lineterminator="\n",
        )
        writer.writeheader()
        for task in range(529):
            writer.writerow(
                {
                    "task": task,
                    "video": task_video[task],
                    "exp_id": task_exp[task],
                    "frames": int(task_frames[task]),
                    "p1_jf": float(task_p1[task]),
                    "m0_delta": float(
                        task_gain_by_policy["m0_frozen_immediate"][task]
                    ),
                    "wait8_delta": float(
                        task_gain_by_policy["wait8"][task]
                    ),
                    "roll8_delta": float(
                        task_gain_by_policy["roll8_same_branch"][task]
                    ),
                    "persist2_delta": float(
                        task_gain_by_policy["persist2_same_branch"][task]
                    ),
                    "oracle_first_positive_delta": float(
                        task_gain_by_policy["oracle_first_positive"][task]
                    ),
                    "oracle_first_good_candidate_delta": float(
                        task_gain_by_policy[
                            "oracle_first_good_candidate"
                        ][task]
                    ),
                    "oracle_all_negative_removed_delta": float(
                        task_gain_by_policy[
                            "oracle_all_negative_removed"
                        ][task]
                    ),
                    "m0_action_frames": int(
                        timing_arrays["all"]["action_counts"][task]
                    ),
                    "first_positive_frame_all": int(
                        timing_arrays["all"]["first_positive_frame"][task]
                    ),
                    "first_good_candidate_frame_all": int(
                        timing_arrays["all"][
                            "first_good_candidate_frame"
                        ][task]
                    ),
                    "first_positive_frame_A": int(
                        timing_arrays["A"]["first_positive_frame"][task]
                    ),
                    "first_positive_frame_B": int(
                        timing_arrays["B"]["first_positive_frame"][task]
                    ),
                    "early_false_loss_all": float(
                        timing_arrays["all"]["early_false_loss"][task]
                    ),
                    "prefix_oracle_gap_all": float(
                        timing_arrays["all"]["prefix_oracle_gap"][task]
                    ),
                    "prefix_p1_jf_all": float(
                        timing_arrays["all"]["prefix_p1_jf"][task]
                        if np.isfinite(
                            timing_arrays["all"]["prefix_p1_jf"][task]
                        )
                        else np.nan
                    ),
                }
            )

    np.savez_compressed(
        OUT / "diagnostic_arrays.npz",
        frame_task=frame_task.astype(np.int32),
        frame_pos=frame_pos.astype(np.int32),
        branch_id=branch_id,
        best_score=best_score.astype(np.float32),
        best_delta=m0_gain.astype(np.float32),
        oracle_gain=oracle_gain.astype(np.float32),
        m0_selected=m0_selected,
        roll8_selected=roll8_selected,
        persist2_selected=persist2_selected,
        wait8_selected=wait8_selected,
        oracle_first_positive_selected=oracle_first_positive_selected,
        oracle_first_good_selected=oracle_first_good_selected,
        oracle_all_negative_removed_selected=(
            oracle_all_negative_removed_selected
        ),
        **{
            f"{group}_{key}": value
            for group, arrays in timing_arrays.items()
            for key, value in arrays.items()
        },
    )

    report = {
        "version": "p1p2_delayed_commit_diagnostic_v1",
        "hypothesis_id": "p1p2-delayed-commit-v1",
        "scope": (
            "read-only frozen-score K=8 timing diagnostic on train529; "
            "no model fitting or threshold selection"
        ),
        "baseline_reproduction": {
            "r0_ccmf_only_expected": float(
                r0_arms["ccmf_only"]["delta_jf"]
            ),
            "m0_all529_reproduced": policy_reports[
                "m0_frozen_immediate"
            ]["all529"]["delta_jf"],
            "r0_a_only_expected": float(
                r0_arms["a_only"]["delta_jf"]
            ),
            "m0_a_only_reproduced": m0_a_metrics["all529"]["delta_jf"],
            "r0_b_only_expected": float(
                r0_arms["b_only"]["delta_jf"]
            ),
            "m0_b_only_reproduced": m0_b_metrics["all529"]["delta_jf"],
            "task_p1_jf_all529": float(task_p1.mean()),
        },
        "slices": {
            name: {
                "tasks": int(len(ids)),
                "p1_jf": float(task_p1[ids].mean()),
            }
            for name, ids in slices.items()
        },
        "policies": policy_reports,
        "early8_vs_late8": early_late,
        "timing_structure": timing,
        "causal_decisions": causal_decisions,
        "oracle_headroom": oracle_headroom,
        "verdict": verdict,
        "artifacts": {
            "per_task_csv": str(OUT / "per_task.csv"),
            "per_task_csv_sha256": _sha256(OUT / "per_task.csv"),
            "diagnostic_arrays": str(OUT / "diagnostic_arrays.npz"),
            "diagnostic_arrays_sha256": _sha256(
                OUT / "diagnostic_arrays.npz"
            ),
        },
    }
    _write_json(OUT / "report.json", report)
    _write_json(
        OUT / "manifest.json",
        {
            "version": "p1p2_delayed_commit_diagnostic_v1_manifest",
            "script": str(Path(__file__).resolve()),
            "script_sha256": _sha256(Path(__file__).resolve()),
            "contract_sha256": _sha256(
                Path(__file__).resolve().parent / "contract.md"
            ),
            "inputs": {
                "candidate_dataset": {
                    "path": str(
                        P2 / "ccmf_candidate_dataset_v1/train529.npz"
                    ),
                    "sha256": _sha256(
                        P2 / "ccmf_candidate_dataset_v1/train529.npz"
                    ),
                },
                "ensemble_min": {
                    "path": str(
                        P2
                        / "ccmf_ensemble_v3_v5/min/"
                        "train_oof_candidate_scores.npz"
                    ),
                    "sha256": _sha256(
                        P2
                        / "ccmf_ensemble_v3_v5/min/"
                        "train_oof_candidate_scores.npz"
                    ),
                },
                "exact96_labels": {
                    "path": str(
                        RUN / "exact96_labels/exact96_jf.npz"
                    ),
                    "sha256": _sha256(
                        RUN / "exact96_labels/exact96_jf.npz"
                    ),
                },
            },
            "outputs": {
                "report": str(OUT / "report.json"),
                "report_sha256": _sha256(OUT / "report.json"),
                "per_task_csv": str(OUT / "per_task.csv"),
                "per_task_csv_sha256": _sha256(OUT / "per_task.csv"),
                "diagnostic_arrays": str(OUT / "diagnostic_arrays.npz"),
                "diagnostic_arrays_sha256": _sha256(
                    OUT / "diagnostic_arrays.npz"
                ),
            },
            "visibility": {
                "train529_only": True,
                "sealed_splits_read": [],
                "gt_usage": "training-side diagnostic/oracle timing only",
                "no_model_fitting": True,
                "no_threshold_scan": True,
            },
        },
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
