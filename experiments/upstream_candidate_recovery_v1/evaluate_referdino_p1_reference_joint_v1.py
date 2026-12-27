#!/usr/bin/env python3
"""Complete-denominator evaluation for the P1-reference joint tracker."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
import torch.nn.functional as F


REMOTE_RECOVERY = Path(
    "/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1"
)
sys.path.insert(0, str(REMOTE_RECOVERY))

import pilot_referdino_gap_v1 as pilot  # noqa: E402
import train_referdino_causal_finetune_v1 as base  # noqa: E402
import train_referdino_p1_reference_joint_v1 as joint  # noqa: E402
from window_trajectory_module_v1 import (  # noqa: E402
    WindowTrajectoryUtility,
    build_trajectory_features,
)


def build_action_lookup() -> dict[tuple[str, str, int], int]:
    return joint.build_p1_action_lookup()


def build_model_and_runner(
    checkpoint_path: Path,
    device: torch.device,
    load_utility: bool = True,
):
    cfg = joint.ref._load_cfg()
    cfg.dataset_name = "mevis"
    cfg.binary = True
    cfg.enable_amp = False
    cfg.pretrained_weights = str(
        base.REFERDINO_ROOT / "ckpt/ryt_swinb.pth"
    )
    cfg.GroundingDINO.pretrained_path = str(
        base.DOC / "weights/groundingdino_swinb_cogcoor.pth"
    )
    import transformers

    joint.ref._install_python_only_deform_attn()
    original = transformers.BertModel.from_pretrained

    def from_pretrained(cls, name_or_path, *args, **kwargs):
        path = Path(str(name_or_path))
        has_weights = path.is_dir() and any(
            (path / name).exists()
            for name in (
                "pytorch_model.bin",
                "model.safetensors",
                "tf_model.h5",
                "model.ckpt.index",
            )
        )
        if path.is_dir() and not has_weights:
            config = transformers.AutoConfig.from_pretrained(path)
            return cls(config, *args, **kwargs)
        return original(name_or_path, *args, **kwargs)

    transformers.BertModel.from_pretrained = classmethod(
        from_pretrained
    )
    from models import build_model

    model, _, _ = build_model(cfg)
    transformers.BertModel.from_pretrained = original
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    state = (
        checkpoint["model_state_dict"]
        if "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state, strict=False)
    utility = joint.P1ReferenceUtility()
    if load_utility and "utility_state_dict" in checkpoint:
        utility.load_state_dict(
            checkpoint["utility_state_dict"], strict=True
        )
    window_utility = None
    if (
        load_utility
        and "window_utility_state_dict" in checkpoint
    ):
        window_utility = WindowTrajectoryUtility()
        window_utility.load_state_dict(
            checkpoint["window_utility_state_dict"],
            strict=True,
        )
    runner = joint.JointRunner(
        model, utility, window_utility
    ).to(device)
    runner.eval()
    return runner


@torch.inference_mode()
def evaluate_shard(
    runner,
    held_set,
    held_tasks,
    global_tids,
    meta,
    mask_dict,
    action_lookup,
    p1_lookup,
    local_indices,
    device,
    physical_p1_nonempty=False,
):
    from fast_patch_metrics_v1 import score_masks_fast

    gt_decoder = pilot.make_gt_decoder(mask_dict)
    records = []
    seen = set()
    started = time.monotonic()
    for order, index in enumerate(local_indices, 1):
        images, target = held_set[index]
        local_tid, start = held_set.samples[index]
        task = held_tasks[local_tid]
        global_tid = global_tids[local_tid]
        video = str(task["video"])
        exp_id = str(task["exp_id"])
        samples = base.nested_tensor_from_videos_list(
            images[None], size_divisibility=32
        ).to(device)
        height, width = samples.tensors.shape[-2:]
        runner.captured.clear()
        outputs = runner.model.infer(
            samples,
            [target["caption"]],
            [{"size": torch.as_tensor([height, width], device=device)}],
        )
        p1_masks = target["p1_masks"].to(device)
        p1_valid = target["p1_valid"].to(device)
        if runner.window_utility is not None:
            pred_logits_tmp = outputs["pred_logits"][0]
            pred_boxes_tmp = outputs["pred_boxes"][0]
            inputs = runner.utility.build_inputs(
                runner.captured["mask_embeds"],
                runner.captured["mask_features"],
                outputs["pred_masks"][0],
                pred_logits_tmp,
                pred_boxes_tmp,
                p1_masks,
                p1_valid,
            )
            features = build_trajectory_features(
                inputs, outputs, p1_masks, runner.captured
            )
            window_choice, window_gain = runner.window_utility(
                features[None].float()
            )
            window_scores = window_gain[0]
            window_selected = int(
                window_scores.argmax()
            )
        else:
            window_selected = None
            window_scores = None
            scores, _ = runner.utility_scores(
                outputs, p1_masks, p1_valid
            )
        pred_logits = outputs["pred_masks"][0]
        pred_96 = F.interpolate(
            pred_logits.reshape(
                -1,
                1,
                pred_logits.shape[-2],
                pred_logits.shape[-1],
            ).float(),
            size=(96, 96),
            mode="bilinear",
            align_corners=False,
        ).reshape(
            pred_logits.shape[0],
            pred_logits.shape[1],
            96,
            96,
        )
        query_masks_96 = (
            torch.sigmoid(pred_96).cpu().numpy() > 0.5
        )
        ids = [
            str(value)
            for value in meta[video]["expressions"][exp_id].get(
                "anno_id", []
            )
        ]
        for offset in range(p1_masks.shape[0]):
            pos = int(start + offset)
            key = (local_tid, pos)
            if key in seen:
                continue
            seen.add(key)
            gtmask = np.zeros((96, 96), dtype=bool)
            for aid in ids:
                gtmask |= gt_decoder(aid, pos)
            p1_96 = (
                p1_lookup[(video, exp_id, pos)] > 0.5
            )
            if window_selected is not None:
                selected = (
                    15
                    if window_selected == 0
                    else window_selected - 1
                )
                if (
                    physical_p1_nonempty
                    and not bool(
                        p1_masks[offset].bool().any()
                    )
                ):
                    selected = 15
            else:
                selected = (
                    15
                    if physical_p1_nonempty
                    and not bool(p1_masks[offset].bool().any())
                    else int(scores[offset].argmax())
                )
            p1_jf = float(
                score_masks_fast(gtmask, p1_96[None])[2][0]
            )
            query_jfs = score_masks_fast(
                gtmask, query_masks_96[offset]
            )[2]
            chosen_jf = float(
                p1_jf
                if selected == pred_logits.shape[1]
                else query_jfs[selected]
            )
            if window_scores is not None:
                top_query = int(
                    window_scores[1:15 + 1].argmax()
                )
                query_margin = float(
                    window_scores[1:16].max()
                    - window_scores[0]
                )
                stored_window_score = (
                    window_scores.detach().cpu().numpy()
                    .astype(np.float16)
                )
            else:
                top_query = int(scores[offset, :-1].argmax())
                query_margin = float(
                    scores[offset, :-1].max()
                    - scores[offset, -1]
                )
                stored_window_score = np.zeros(
                    16, dtype=np.float16
                )
            top_query_jf = float(query_jfs[top_query])
            best_query_jf = float(query_jfs.max())
            records.append(
                {
                    "local_tid": int(local_tid),
                    "global_tid": int(global_tid),
                    "pos": pos,
                    "selected": selected,
                    "p1_jf": p1_jf,
                    "chosen_jf": chosen_jf,
                    "top_query_jf": top_query_jf,
                    "best_query_jf": best_query_jf,
                    "gt_present": bool(gtmask.any()),
                    "gt_area": float(gtmask.mean()),
                    "action": int(
                        action_lookup[(video, exp_id, pos)]
                    ),
                    "query_margin": query_margin,
                    "clip_start": int(start),
                    "query_jf_all": query_jfs.astype(np.float16),
                    "window_score": stored_window_score,
                }
            )
        if order == 1 or order % 20 == 0 or order == len(local_indices):
            print(
                json.dumps(
                    {
                        "stage": "shard_eval",
                        "clips_done": order,
                        "clips_total": len(local_indices),
                        "frames": len(records),
                        "elapsed_s": round(
                            time.monotonic() - started, 1
                        ),
                    }
                ),
                flush=True,
            )
        if runner.window_utility is None:
            del scores
        del outputs, pred_logits, pred_96, query_masks_96, p1_masks
    return records


def collect_gap_keys(tasks: list[dict]) -> set[tuple[int, int]]:
    gaps = set()
    for path in sorted(
        (base.REPORTS / "upstream_candidate_recovery_v1/shards").glob(
            "shard_*.json"
        )
    ):
        for row in json.loads(path.read_text())["rows"]:
            gaps.add((int(row["tid"]), int(row["pos"])))
    return gaps


def slice_metrics(rows: list[dict], mask: np.ndarray) -> dict:
    chosen = np.asarray(
        [rows[index]["chosen_jf"] for index in np.flatnonzero(mask)],
        dtype=np.float64,
    )
    baseline = np.asarray(
        [rows[index]["p1_jf"] for index in np.flatnonzero(mask)],
        dtype=np.float64,
    )
    delta = chosen - baseline
    return {
        "n": int(mask.sum()),
        "p1_jf": float(baseline.mean()) if len(baseline) else 0.0,
        "policy_jf": float(chosen.mean()) if len(chosen) else 0.0,
        "delta_jf": float(delta.mean()) if len(delta) else 0.0,
        "win_gt_0_5": int((delta > 0.5).sum()),
        "lose_gt_0_5": int((delta < -0.5).sum()),
        "p1_selected": int(
            sum(
                rows[index]["selected"] == 15
                for index in np.flatnonzero(mask)
            )
        ),
    }


def aggregate_shards(
    shard_dir: Path,
    tasks: list[dict],
    held_fold: int,
    output: Path,
) -> dict:
    paths = sorted(shard_dir.glob("shard_*.npz"))
    if not paths:
        raise RuntimeError(("no shards", shard_dir))
    arrays = [np.load(path, allow_pickle=True) for path in paths]
    keys = [
        "local_tid",
        "global_tid",
        "pos",
        "selected",
        "p1_jf",
        "chosen_jf",
        "top_query_jf",
        "best_query_jf",
        "gt_present",
        "gt_area",
        "action",
        "query_margin",
    ]
    combined = {
        key: np.concatenate([array[key] for array in arrays], axis=0)
        for key in keys
    }
    rows = [
        {
            key: combined[key][index].item()
            if hasattr(combined[key][index], "item")
            else combined[key][index]
            for key in keys
        }
        for index in range(len(combined["pos"]))
    ]
    unique = {(row["local_tid"], row["pos"]) for row in rows}
    held_global = [
        tid
        for tid, task in enumerate(tasks)
        if base.video_fold(str(task["video"])) == held_fold
    ]
    expected = {
        (local_tid, pos)
        for local_tid, global_tid in enumerate(held_global)
        for pos in range(int(tasks[global_tid]["frames"]))
    }
    if unique != expected:
        raise RuntimeError(
            {
                "missing": len(expected - unique),
                "extra": len(unique - expected),
                "unique": len(unique),
                "expected": len(expected),
            }
        )
    by_task: dict[int, list[dict]] = {}
    for row in rows:
        by_task.setdefault(int(row["local_tid"]), []).append(row)
    if len(by_task) != len(held_global):
        raise RuntimeError(("task coverage", len(by_task), len(held_global)))
    oracle = np.load(
        base.REPORTS
        / "p2_identity_metric_v1/k8_always_train529_v1/"
        "expanded_oracle_exact96_v2.npz",
        allow_pickle=True,
    )
    oracle_p1 = {
        (int(task), int(pos)): float(score)
        for task, pos, score in zip(
            oracle["task_id"],
            oracle["frame_pos"],
            oracle["scores"][:, 0],
        )
    }
    p1_errors = np.asarray(
        [
            abs(
                float(row["p1_jf"])
                - oracle_p1[
                    (int(row["global_tid"]), int(row["pos"]))
                ]
            )
            for row in rows
        ],
        dtype=np.float64,
    )
    if float(p1_errors.max()) > 0.05:
        raise RuntimeError(
            {
                "p1_baseline_mae": float(p1_errors.mean()),
                "p1_baseline_max_error": float(p1_errors.max()),
            }
        )
    baseline_macro = float(
        np.mean(
            [
                np.mean([row["p1_jf"] for row in values])
                for values in by_task.values()
            ]
        )
    )
    policy_macro = float(
        np.mean(
            [
                np.mean([row["chosen_jf"] for row in values])
                for values in by_task.values()
            ]
        )
    )
    delta = np.asarray(
        [row["chosen_jf"] - row["p1_jf"] for row in rows],
        dtype=np.float64,
    )
    gap_keys = collect_gap_keys(tasks)
    gap_mask = np.asarray(
        [
            (int(row["global_tid"]), int(row["pos"])) in gap_keys
            for row in rows
        ],
        dtype=bool,
    )
    present = np.asarray(
        [bool(row["gt_present"]) for row in rows], dtype=bool
    )
    area = np.asarray(
        [float(row["gt_area"]) for row in rows], dtype=np.float64
    )
    action = np.asarray(
        [int(row["action"]) for row in rows], dtype=np.int64
    )
    slices = {
        "gap": slice_metrics(rows, gap_mask),
        "non_gap": slice_metrics(rows, ~gap_mask),
        "gt_present": slice_metrics(rows, present),
        "gt_absent": slice_metrics(rows, ~present),
        "area_lt_1pct": slice_metrics(
            rows, present & (area < 0.01)
        ),
        "area_1_to_5pct": slice_metrics(
            rows, present & (area >= 0.01) & (area < 0.05)
        ),
        "area_ge_5pct": slice_metrics(
            rows, present & (area >= 0.05)
        ),
    }
    for code in (0, 1, 2, 3, 4, 6):
        slices[f"p1_action_{code}"] = slice_metrics(
            rows, action == code
        )
    eligible = [
        value["delta_jf"]
        for key, value in slices.items()
        if value["n"] >= 100
    ]
    report = {
        "scope": {
            "held_fold": held_fold,
            "tasks": len(held_global),
            "frames": len(rows),
            "metric": "exact96 J&F expression macro, complete fold denominator",
            "strictly_causal_k8": True,
            "blind_splits_touched": False,
            "p1_baseline_mae": float(p1_errors.mean()),
            "p1_baseline_max_error": float(p1_errors.max()),
        },
        "metrics": {
            "p1_macro_jf": baseline_macro,
            "policy_macro_jf": policy_macro,
            "delta_jf": policy_macro - baseline_macro,
            "frame_delta_mean": float(delta.mean()),
            "win_gt_0_5": int((delta > 0.5).sum()),
            "lose_gt_0_5": int((delta < -0.5).sum()),
            "tie_le_0_5": int((np.abs(delta) <= 0.5).sum()),
            "p1_selected": int(
                sum(int(row["selected"]) == 15 for row in rows)
            ),
            "p1_selected_rate": float(
                np.mean(
                    [int(row["selected"]) == 15 for row in rows]
                )
            ),
            "query_margin_p10_p50_p90": [
                float(value)
                for value in np.quantile(
                    [float(row["query_margin"]) for row in rows],
                    [0.1, 0.5, 0.9],
                )
            ],
            "top_query_delta_mean": float(
                np.mean(
                    [
                        float(row["top_query_jf"])
                        - float(row["p1_jf"])
                        for row in rows
                    ]
                )
            ),
            "top_query_win_gt_0_5": int(
                sum(
                    float(row["top_query_jf"])
                    - float(row["p1_jf"])
                    > 0.5
                    for row in rows
                )
            ),
            "best_query_oracle_delta_mean": float(
                np.mean(
                    [
                        float(row["best_query_jf"])
                        - float(row["p1_jf"])
                        for row in rows
                    ]
                )
            ),
            "best_query_oracle_win_gt_0_5": int(
                sum(
                    float(row["best_query_jf"])
                    - float(row["p1_jf"])
                    > 0.5
                    for row in rows
                )
            ),
            "worst_eligible_slice_delta_jf": (
                float(min(eligible)) if eligible else 0.0
            ),
        },
        "slices": slices,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--held-fold", type=int, required=True)
    parser.add_argument("--resolution", type=int, default=288)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--physical-p1-nonempty",
        action="store_true",
    )
    args = parser.parse_args()
    tasks = json.loads(base.TASKS.read_text())
    if args.aggregate:
        if args.output is None:
            raise RuntimeError("--output required with --aggregate")
        aggregate_shards(
            args.output_dir,
            tasks,
            args.held_fold,
            args.output,
        )
        return
    if args.checkpoint is None:
        raise RuntimeError("--checkpoint required for shard eval")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    meta = json.loads(base.META.read_text())["videos"]
    mask_dict = json.loads(base.MASK_DICT_PATH.read_text())
    p1_lookup = joint.build_p1_lookup()
    action_lookup = build_action_lookup()
    held_tasks = [
        task
        for task in tasks
        if base.video_fold(str(task["video"])) == args.held_fold
    ]
    key_to_global = {
        (str(task["video"]), str(task["exp_id"])): tid
        for tid, task in enumerate(tasks)
    }
    global_tids = [
        key_to_global[(str(task["video"]), str(task["exp_id"]))]
        for task in held_tasks
    ]
    held_set = joint.P1CausalClipDataset(
        held_tasks,
        meta,
        mask_dict,
        args.resolution,
        p1_lookup,
    )
    local_indices = [
        index
        for index, (local_tid, _) in enumerate(held_set.samples)
        if local_tid % args.shard_count == args.shard_index
    ]
    print(
        json.dumps(
            {
                "stage": "shard_ready",
                "held_tasks": len(held_tasks),
                "held_clips": len(held_set),
                "shard_clips": len(local_indices),
                "shard_index": args.shard_index,
                "shard_count": args.shard_count,
            }
        ),
        flush=True,
    )
    runner = build_model_and_runner(args.checkpoint, device)
    rows = evaluate_shard(
        runner,
        held_set,
        held_tasks,
        global_tids,
        meta,
        mask_dict,
        action_lookup,
        p1_lookup,
        local_indices,
        device,
        physical_p1_nonempty=args.physical_p1_nonempty,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"shard_{args.shard_index:02d}.npz"
    np.savez_compressed(output, **{
        key: np.asarray([row[key] for row in rows])
        for key in rows[0]
    })
    print(
        json.dumps(
            {
                "stage": "shard_done",
                "rows": len(rows),
                "output": str(output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
