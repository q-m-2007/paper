#!/usr/bin/env python3
"""Offline 96x96 J&F replay of ReferDINO-selected P1 legal branches."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as coco


def _fast_jf(gt: np.ndarray, pred: np.ndarray) -> float:
    gt = gt.astype(bool)
    pred = pred.astype(bool)
    inter = np.count_nonzero(gt & pred, axis=(-2, -1))
    union = np.count_nonzero(gt | pred, axis=(-2, -1))
    j = np.where(union > 0, inter / np.maximum(union, 1), 1.0)

    def boundary(mask):
        pad = np.pad(mask, [(0, 0)] * (mask.ndim - 2) + [(1, 1), (1, 1)])
        core = pad[..., 1:-1, 1:-1]
        eroded = (
            core
            & pad[..., :-2, 1:-1]
            & pad[..., 2:, 1:-1]
            & pad[..., 1:-1, :-2]
            & pad[..., 1:-1, 2:]
        )
        return core & ~eroded

    def dilate(mask):
        pad = np.pad(mask, [(0, 0)] * (mask.ndim - 2) + [(1, 1), (1, 1)])
        out = np.zeros_like(mask)
        h, w = mask.shape[-2:]
        for dy in range(3):
            for dx in range(3):
                out |= pad[..., dy : dy + h, dx : dx + w]
        return out

    bg, bp = boundary(gt), boundary(pred)
    dg, dp = dilate(bg), dilate(bp)
    bg_n = np.count_nonzero(bg, axis=(-2, -1))
    bp_n = np.count_nonzero(bp, axis=(-2, -1))
    precision = np.count_nonzero(bp & dg, axis=(-2, -1)) / np.maximum(bp_n, 1)
    recall = np.count_nonzero(bg & dp, axis=(-2, -1)) / np.maximum(bg_n, 1)
    f = 2 * precision * recall / np.maximum(precision + recall, 1e-8)
    f = np.where((bg_n == 0) & (bp_n == 0), 1.0, f)
    return float(50.0 * (j + f))


def _compose(masks: np.ndarray, code: int) -> np.ndarray:
    if code < 4:
        return masks[code]
    if code == 4:
        return masks[0] | masks[1]
    if code == 6:
        return masks.any(axis=0)
    raise ValueError(code)


def _unpack(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1)[
        ..., :96
    ].astype(bool)


def _gt96(mask_dict: dict, annos: list[str], pos: int) -> np.ndarray:
    gt = np.zeros((96, 96), dtype=bool)
    for aid in annos:
        seq = mask_dict.get(str(aid))
        if isinstance(seq, list) and pos < len(seq) and seq[pos] is not None:
            mask = coco.decode(seq[pos]).astype(bool)
            gt |= cv2.resize(
                mask.astype(np.uint8),
                (96, 96),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
    return gt


def _policy_stats(
    rows: list[dict],
    threshold: float,
    mode: str,
) -> dict:
    selected = []
    for row in rows:
        if mode == "top1":
            act = True
        elif mode == "branch_margin":
            act = row["branch_margin"] >= threshold
        elif mode == "query_margin":
            act = row["query_margin"] >= threshold
        else:
            raise ValueError(mode)
        act = act and not row["current_same"]
        selected.append(act)
    deltas = np.asarray(
        [row["delta"] if act else 0.0 for row, act in zip(rows, selected)],
        dtype=np.float64,
    )
    task_contrib = defaultdict(float)
    for row, delta in zip(rows, deltas):
        task_contrib[int(row["task"])] += float(delta) / max(
            int(row["task_frames"]), 1
        )
    macro = float(sum(task_contrib.values()) / 529.0)
    cases = np.asarray(
        [row["delta"] for row, act in zip(rows, selected) if act],
        dtype=np.float64,
    )
    return {
        "eligible_rows": len(rows),
        "current_same_rows": int(sum(row["current_same"] for row in rows)),
        "triggered": int(np.sum(selected)),
        "trigger_rate": float(np.mean(selected)) if rows else 0.0,
        "net_full_train529_macro": macro,
        "triggered_mean_delta": float(cases.mean()) if len(cases) else 0.0,
        "triggered_wins_gt_0_5": int(np.sum(cases > 0.5)),
        "triggered_losses_lt_minus_0_5": int(np.sum(cases < -0.5)),
        "triggered_gain_sum": float(np.maximum(cases, 0).sum()),
        "triggered_loss_sum": float(np.minimum(cases, 0).sum()),
    }


def _direction(rows: list[dict]) -> dict[str, list[dict]]:
    output: dict[str, list[dict]] = {
        "zero_to_candidate": [],
        "candidate_to_zero": [],
        "candidate_to_other_candidate": [],
        "union_or_mixed_to_branch": [],
    }
    for row in rows:
        codes = row["current_codes"]
        target = int(row["packed_ref_branch"])
        unique = set(codes)
        if all(code == 0 for code in codes) and target in {1, 2, 3}:
            output["zero_to_candidate"].append(row)
        elif len(unique) == 1:
            code = next(iter(unique))
            if code in {1, 2, 3} and target == 0:
                output["candidate_to_zero"].append(row)
            elif code in {1, 2, 3} and target in {1, 2, 3} and code != target:
                output["candidate_to_other_candidate"].append(row)
            elif code in {4, 6}:
                output["union_or_mixed_to_branch"].append(row)
        else:
            output["union_or_mixed_to_branch"].append(row)
    return output


def _fresh_stats(
    rows: list[dict],
    mode: str,
    threshold: float,
    denominator_rows: int | None = None,
) -> dict:
    fireable = [
        row
        for row in rows
        if all(code == 0 for code in row["current_codes"])
        and int(row["packed_ref_branch"]) == 1
    ]
    selected = []
    for row in fireable:
        if mode == "top1":
            act = True
        elif mode in {"branch_margin", "query_margin"}:
            act = float(row[mode]) >= threshold
        else:
            raise ValueError(mode)
        selected.append(act)
    deltas = np.asarray(
        [
            row["delta"] if act else 0.0
            for row, act in zip(fireable, selected)
        ],
        dtype=np.float64,
    )
    task_contrib = defaultdict(float)
    for row, delta in zip(fireable, deltas):
        task_contrib[int(row["task"])] += float(delta) / max(
            int(row["task_frames"]), 1
        )
    cases = deltas[np.asarray(selected, dtype=bool)] if selected else np.asarray([])
    denominator = denominator_rows if denominator_rows is not None else len(rows)
    return {
        "mode": mode,
        "threshold": float(threshold),
        "eligible_rows": denominator,
        "fireable_zero_to_fresh_rows": len(fireable),
        "triggered": int(np.sum(selected)),
        "trigger_rate_all_rows": (
            float(np.sum(selected) / denominator) if denominator else 0.0
        ),
        "net_full_train529_macro": float(
            sum(task_contrib.values()) / 529.0
        ),
        "triggered_mean_delta": float(cases.mean()) if len(cases) else 0.0,
        "triggered_wins_gt_0_5": int(np.sum(cases > 0.5)),
        "triggered_losses_lt_minus_0_5": int(np.sum(cases < -0.5)),
        "triggered_gain_sum": float(np.maximum(cases, 0).sum()),
        "triggered_loss_sum": float(np.minimum(cases, 0).sum()),
    }


def _per_frame_fresh_stats(
    rows: list[dict],
    threshold: float,
    low_overlap_only: bool = True,
) -> dict:
    task_contrib = defaultdict(float)
    selected_frames = 0
    selected_rows = 0
    deltas = []
    for row in rows:
        similarities = row.get("branch_similarity_per_frame")
        if not similarities:
            continue
        sim = np.asarray(similarities, dtype=np.float64)
        candidate_jf = np.asarray(
            row["candidate_jf_per_frame"], dtype=np.float64
        )
        base_jf = np.asarray(row["base_jf_per_frame"], dtype=np.float64)
        codes = row["current_codes"]
        overlaps = np.asarray(
            row.get("base_fresh_iou_per_frame", [0.0] * len(codes)),
            dtype=np.float64,
        )
        row_triggered = 0
        row_delta = 0.0
        for frame_index, code in enumerate(codes):
            if int(code) != 0:
                continue
            if low_overlap_only and float(overlaps[frame_index]) >= 0.1:
                continue
            order = np.argsort(-sim[frame_index])
            if int(order[0]) != 1:
                continue
            margin = float(
                sim[frame_index, order[0]] - sim[frame_index, order[1]]
            )
            if margin < threshold:
                continue
            delta = float(
                candidate_jf[1, frame_index] - base_jf[frame_index]
            )
            row_triggered += 1
            row_delta += delta
            deltas.append(delta)
        if row_triggered:
            selected_rows += 1
            selected_frames += row_triggered
            task_contrib[int(row["task"])] += row_delta / max(
                int(row["task_frames"]), 1
            )
    case_values = np.asarray(deltas, dtype=np.float64)
    return {
        "threshold": float(threshold),
        "eligible_rows": len(rows),
        "triggered_rows": selected_rows,
        "triggered_frames": selected_frames,
        "row_trigger_rate": (
            float(selected_rows / len(rows)) if rows else 0.0
        ),
        "net_full_train529_macro": float(
            sum(task_contrib.values()) / 529.0
        ),
        "frame_mean_delta": (
            float(case_values.mean()) if len(case_values) else 0.0
        ),
        "frame_wins_gt_0_5": int(np.sum(case_values > 0.5)),
        "frame_losses_lt_minus_0_5": int(np.sum(case_values < -0.5)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents"),
    )
    parser.add_argument(
        "--probe-shards",
        type=Path,
        nargs="+",
        required=True,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "/mnt/data0/qiaomai/Documents/reports/p3_ctvc_v1/query_local_v1/manifest.json"
        ),
    )
    parser.add_argument(
        "--packed",
        type=Path,
        default=Path(
            "/mnt/data0/qiaomai/Documents/reports/p1_rgle_v11/out/d17_baseline/packed.npz"
        ),
    )
    parser.add_argument(
        "--decisions",
        type=Path,
        default=Path(
            "/mnt/data0/qiaomai/Documents/reports/p1_rgle_v11/out/d17_baseline/replay_decisions.npz"
        ),
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path(
            "/mnt/data0/qiaomai/Documents/reports/p1_rgle_v11/out/d17_baseline/tasks.json"
        ),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--all-windows", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = args.root

    probe_by_id = {}
    for shard_path in args.probe_shards:
        for item in json.loads(shard_path.read_text())["groups"]:
            group_id = int(item["group_id"])
            if group_id in probe_by_id:
                raise RuntimeError(f"Duplicate group_id {group_id}")
            probe_by_id[group_id] = item

    manifest = json.loads(args.manifest.read_text())["groups"]
    groups = (
        manifest
        if args.all_windows
        else [
            group
            for group in manifest
            if any(group["positive_mask"]) and not all(group["positive_mask"])
        ]
    )
    group_by_id = {int(group["group_id"]): group for group in groups}
    tasks = json.loads(args.tasks.read_text())
    task_by_key = {
        (str(task["video"]), str(task["exp_id"])): index
        for index, task in enumerate(tasks)
    }
    task_frames = np.asarray([int(task["frames"]) for task in tasks], dtype=np.int32)
    packed_data = np.load(args.packed, allow_pickle=True)
    meta = packed_data["meta"]
    row_by_pos = {}
    for row, (task_id, block, count) in enumerate(meta):
        for offset in range(int(count)):
            row_by_pos[(int(task_id), int(block) * 8 + offset)] = (row, offset)
    packed_masks = packed_data["masks"]
    decisions = np.load(args.decisions, allow_pickle=True)["combined"]
    meta_expr = json.loads(
        (root / "data/MeViS_v1/train/meta_expressions.json").read_text()
    )["videos"]
    mask_dict = json.loads(
        (root / "data/MeViS_v1/train/mask_dict.json").read_text()
    )

    rows = []
    skipped_not_in_tasks = 0
    skipped_missing_position = 0
    skipped_missing_probe = 0
    for group_id, group in group_by_id.items():
        video = str(group["video"])
        exp_id = str(group["eid"])
        if group_id not in probe_by_id:
            skipped_missing_probe += 1
            continue
        if (video, exp_id) not in task_by_key:
            skipped_not_in_tasks += 1
            continue
        task = int(task_by_key[(video, exp_id)])
        positions = [int(position) for position in group["positions"]]
        if any((task, position) not in row_by_pos for position in positions):
            skipped_missing_position += 1
            continue
        annos = [
            str(value)
            for value in meta_expr[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        base_jf = np.zeros(len(positions), dtype=np.float32)
        candidate_jf = np.zeros((4, len(positions)), dtype=np.float32)
        base_fresh_iou = np.zeros(len(positions), dtype=np.float32)
        codes = []
        for frame_index, position in enumerate(positions):
            row_index, offset = row_by_pos[(task, position)]
            branch = _unpack(packed_masks[row_index, offset])
            gt = _gt96(mask_dict, annos, position)
            code = int(decisions[row_index, offset])
            codes.append(code)
            base_jf[frame_index] = _fast_jf(
                gt, _compose(branch, code)
            )
            for branch_index in range(4):
                candidate_jf[branch_index, frame_index] = _fast_jf(
                    gt, branch[branch_index]
                )
            base_flat = branch[0].reshape(-1)
            fresh_flat = branch[1].reshape(-1)
            union = int(np.logical_or(base_flat, fresh_flat).sum())
            base_fresh_iou[frame_index] = (
                float(
                    np.logical_and(base_flat, fresh_flat).sum()
                    / max(union, 1)
                )
                if fresh_flat.any()
                else 1.0
            )

        row0, offset0 = row_by_pos[(task, positions[0])]
        packed0 = _unpack(packed_masks[row0, offset0])
        feature0 = np.unpackbits(
            np.load(
                group["feature_path"], allow_pickle=True
            )["masks"][positions[0]].astype(np.uint8),
            axis=-1,
        )[..., :96].astype(bool)
        permutation = []
        for branch_index in range(4):
            inter = (feature0[branch_index][None] & packed0).sum(axis=(-1, -2))
            union = (feature0[branch_index][None] | packed0).sum(axis=(-1, -2))
            permutation.append(
                int(np.argmax(inter / np.maximum(union, 1)))
            )

        probe = probe_by_id[group_id]["k8"]
        ref_branch = int(probe["ref_selected_branch"])
        ref_similarity = np.asarray(
            probe["branch_similarity_mean_iou"], dtype=np.float64
        )
        order = np.argsort(-ref_similarity)
        branch_margin = float(
            ref_similarity[order[0]] - ref_similarity[order[1]]
        )
        query_scores = np.asarray(
            probe["returned_query_scores"], dtype=np.float64
        )
        query_margin = float(
            np.sort(query_scores)[-1] - np.sort(query_scores)[-2]
        )
        packed_ref = int(permutation[ref_branch])
        packed_quality = int(
            permutation[int(np.argmax(group["quality_scores"]))]
        )
        current_same = bool(all(code == packed_ref for code in codes))
        rows.append(
            {
                "group_id": int(group_id),
                "video": video,
                "exp_id": exp_id,
                "task": task,
                "task_frames": int(task_frames[task]),
                "split": str(group["split"]),
                "fold": int(group["fold"]),
                "ref_branch": ref_branch,
                "packed_ref_branch": packed_ref,
                "packed_quality_branch": packed_quality,
                "branch_margin": branch_margin,
                "query_margin": query_margin,
                "current_codes": codes,
                "current_all_base": bool(all(code == 0 for code in codes)),
                "current_same": current_same,
                "base_jf": float(base_jf.mean()),
                "selected_branch_jf": float(candidate_jf[packed_ref].mean()),
                "delta": float((candidate_jf[packed_ref] - base_jf).mean()),
                "quality_top1_delta": float(
                    (candidate_jf[packed_quality] - base_jf).mean()
                ),
                "base_jf_per_frame": base_jf.tolist(),
                "candidate_jf_per_frame": candidate_jf.tolist(),
                "base_fresh_iou_per_frame": base_fresh_iou.tolist(),
                "branch_similarity_per_frame": probe.get(
                    "branch_similarity_per_frame"
                ),
            }
        )

    val_rows = [row for row in rows if row["split"] == "val"]
    test_rows = [row for row in rows if row["split"] == "test"]
    train_rows = [row for row in rows if row["split"] == "train"]
    report = {
        "version": "p1_generalization_v2_referdino_jf_replay",
        "probe_groups": len(probe_by_id),
        "manifest_mixed_groups": len(groups),
        "replayed_rows": len(rows),
        "skipped_not_in_tasks": skipped_not_in_tasks,
        "skipped_missing_position": skipped_missing_position,
        "skipped_missing_probe": skipped_missing_probe,
        "all_rows": _policy_stats(rows, 0.0, "top1"),
        "train_top1": _policy_stats(train_rows, 0.0, "top1"),
        "val_top1": _policy_stats(val_rows, 0.0, "top1"),
        "test_top1": _policy_stats(test_rows, 0.0, "top1"),
        "fresh_zero_to_one_all": _fresh_stats(rows, "top1", 0.0),
        "fresh_zero_to_one_train": _fresh_stats(train_rows, "top1", 0.0, len(train_rows)),
        "fresh_zero_to_one_val": _fresh_stats(val_rows, "top1", 0.0, len(val_rows)),
        "fresh_zero_to_one_test": _fresh_stats(test_rows, "top1", 0.0, len(test_rows)),
        "fresh_threshold_grid": [],
        "per_frame_fresh_threshold_grid": [],
    }
    for mode in ("branch_margin", "query_margin"):
        for threshold in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            report["fresh_threshold_grid"].append(
                {
                    "split": "all",
                    **(_fresh_stats(rows, mode, threshold)),
                }
            )
            for split_name, split_rows in (
                ("train", train_rows),
                ("val", val_rows),
                ("test", test_rows),
            ):
                report["fresh_threshold_grid"].append(
                    {
                        "split": split_name,
                        **_fresh_stats(
                            split_rows,
                            mode,
                            threshold,
                            len(split_rows),
                        ),
                    }
                )
    for threshold in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5):
        report["per_frame_fresh_threshold_grid"].append(
            {"split": "all", **_per_frame_fresh_stats(rows, threshold)}
        )
        for split_name, split_rows in (
            ("train", train_rows),
            ("val", val_rows),
            ("test", test_rows),
        ):
            report["per_frame_fresh_threshold_grid"].append(
                {
                    "split": split_name,
                    **_per_frame_fresh_stats(split_rows, threshold),
                }
            )
    directions = _direction(rows)
    report["by_direction"] = {}
    for name, subset in directions.items():
        report["by_direction"][name] = {
            "overall": _policy_stats(subset, 0.0, "top1"),
            "val": _policy_stats(
                [row for row in subset if row["split"] == "val"],
                0.0,
                "top1",
            ),
            "test": _policy_stats(
                [row for row in subset if row["split"] == "test"],
                0.0,
                "top1",
            ),
        }
    migration = defaultdict(
        lambda: {
            "rows": 0,
            "wins_gt_0_5": 0,
            "losses_lt_minus_0_5": 0,
            "delta_sum": 0.0,
        }
    )
    for row in rows:
        dominant = int(
            max(
                set(row["current_codes"]),
                key=row["current_codes"].count,
            )
        )
        key = f"{dominant}->{int(row['packed_ref_branch'])}"
        bucket = migration[key]
        bucket["rows"] += 1
        bucket["wins_gt_0_5"] += int(row["delta"] > 0.5)
        bucket["losses_lt_minus_0_5"] += int(row["delta"] < -0.5)
        bucket["delta_sum"] += float(row["delta"])
    report["migration_matrix"] = dict(sorted(migration.items()))
    report["rows"] = rows
    # Diagnostic sweeps only; no threshold is promoted from test.
    for mode in ("branch_margin", "query_margin"):
        values = np.asarray([row[mode] for row in rows], dtype=np.float64)
        thresholds = np.unique(
            np.r_[
                -np.inf,
                np.quantile(
                    values,
                    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
                ),
                np.inf,
            ]
        )
        sweep = []
        for threshold in thresholds:
            sweep.append(
                {
                    "threshold": float(threshold),
                    **_policy_stats(val_rows, float(threshold), mode),
                }
            )
        viable = [
            item
            for item in sweep
            if item["triggered"] >= 5
            and item["net_full_train529_macro"] > 0
        ]
        best = (
            max(
                viable,
                key=lambda item: (
                    item["net_full_train529_macro"],
                    item["triggered"],
                ),
            )
            if viable
            else None
        )
        chosen = float(best["threshold"]) if best else float("inf")
        report[f"{mode}_val_sweep"] = sweep
        report[f"{mode}_chosen_on_val"] = chosen
        report[f"{mode}_chosen_test"] = _policy_stats(
            test_rows, chosen, mode
        )
    (args.out_dir / "referdino_jf_replay.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
