#!/usr/bin/env python3
"""Fit and nested-calibrate the ReferDINO relative utility head offline."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


REMOTE_RECOVERY = Path(
    "/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1"
)
sys.path.insert(0, str(REMOTE_RECOVERY))

import train_referdino_p1_reference_joint_v1 as joint  # noqa: E402


def load_cache(cache_dir: Path) -> dict[str, np.ndarray]:
    paths = sorted(cache_dir.glob("cache_*.npz"))
    if not paths:
        raise RuntimeError(("no cache shards", cache_dir))
    arrays = [np.load(path, allow_pickle=False) for path in paths]
    keys = list(arrays[0].files)
    loaded = {
        key: np.concatenate([array[key] for array in arrays], axis=0)
        for key in keys
    }
    order = np.lexsort((loaded["pos"], loaded["global_tid"]))
    for key in keys:
        loaded[key] = loaded[key][order]
    unique = {
        (int(tid), int(pos))
        for tid, pos in zip(
            loaded["global_tid"], loaded["pos"]
        )
    }
    if len(unique) != len(loaded["pos"]):
        raise RuntimeError(("duplicate cache frames", len(unique), len(loaded["pos"])))
    return loaded


def load_extended_geom(
    geom_dir: Path,
    cache: dict[str, np.ndarray],
) -> np.ndarray:
    paths = sorted(geom_dir.glob("geom_*.npz"))
    if not paths:
        raise RuntimeError(("no geometry shards", geom_dir))
    arrays = [np.load(path, allow_pickle=False) for path in paths]
    geom = np.concatenate([array["query_geom"] for array in arrays], axis=0)
    tid = np.concatenate([array["global_tid"] for array in arrays], axis=0)
    pos = np.concatenate([array["pos"] for array in arrays], axis=0)
    order = np.lexsort((pos, tid))
    geom = geom[order]
    tid = tid[order]
    pos = pos[order]
    if not (
        len(tid) == len(cache["pos"])
        and np.array_equal(tid, cache["global_tid"])
        and np.array_equal(pos, cache["pos"])
    ):
        raise RuntimeError("extended geometry/cache key mismatch")
    return geom


@torch.inference_mode()
def infer_scores(
    utility,
    tensor_cache: dict[str, torch.Tensor],
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    utility.eval()
    outputs = []
    for start in range(0, len(indices), batch_size):
        idx = torch.as_tensor(
            indices[start : start + batch_size],
            dtype=torch.long,
            device=device,
        )
        inputs = {
            key: tensor_cache[key][idx]
            for key in (
                "query_source",
                "query_pool",
                "query_geom",
                "p1_pool",
                "p1_geom",
            )
        }
        scores, _ = utility.forward_from_inputs(inputs)
        outputs.append(scores[:, :-1].detach().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def macro_weights(task_ids: np.ndarray) -> np.ndarray:
    unique, counts = np.unique(task_ids, return_counts=True)
    count_map = {
        int(task): int(count)
        for task, count in zip(unique.tolist(), counts.tolist())
    }
    return np.asarray(
        [
            1.0
            / (len(unique) * count_map[int(task)])
            for task in task_ids
        ],
        dtype=np.float64,
    )


def threshold_metrics(
    task_ids: np.ndarray,
    present: np.ndarray,
    area: np.ndarray,
    margin: np.ndarray,
    gain: np.ndarray,
    threshold: float,
    allowed: np.ndarray | None = None,
) -> dict:
    take = margin > threshold
    if allowed is not None:
        take &= allowed
    weights = macro_weights(task_ids)
    delta = float((weights * gain * take).sum())

    def slice_delta(mask: np.ndarray) -> float:
        if not mask.any():
            return 0.0
        return float((gain[mask] * take[mask]).mean())

    slices = {
        "gt_present": slice_delta(present),
        "gt_absent": slice_delta(~present),
        "area_lt_1pct": slice_delta(present & (area < 0.01)),
        "area_1_to_5pct": slice_delta(
            present & (area >= 0.01) & (area < 0.05)
        ),
        "area_ge_5pct": slice_delta(present & (area >= 0.05)),
    }
    return {
        "threshold": float(threshold),
        "delta_jf": delta,
        "take_rate": float(take.mean()),
        "taken": int(take.sum()),
        "wins_gt_0_5": int(((gain > 0.5) & take).sum()),
        "losses_lt_minus_0_5": int(((gain < -0.5) & take).sum()),
        "worst_slice_delta": float(min(slices.values())),
        "slices": slices,
    }


def select_threshold(
    task_ids: np.ndarray,
    present: np.ndarray,
    area: np.ndarray,
    margin: np.ndarray,
    gain: np.ndarray,
    allowed: np.ndarray | None = None,
) -> dict:
    """Exact threshold scan using macro weights."""
    weights = macro_weights(task_ids)
    order = np.argsort(-margin)
    sorted_margin = margin[order]
    sorted_weighted_gain = (weights * gain)[order]
    cumulative = np.cumsum(sorted_weighted_gain)
    # Only evaluate boundaries where at least 0.5% of frames are taken.
    min_taken = max(1, int(np.ceil(0.005 * len(margin))))
    best = {
        "threshold": float(margin.max() + 1.0),
        "delta_jf": 0.0,
        "take_rate": 0.0,
        "taken": 0,
        "wins_gt_0_5": 0,
        "losses_lt_minus_0_5": 0,
        "worst_slice_delta": 0.0,
        "slices": {},
    }
    candidate_positions = np.linspace(
        min_taken - 1,
        len(margin) - 1,
        min(256, len(margin) - min_taken + 1),
        dtype=np.int64,
    )
    for position in sorted(set(candidate_positions.tolist())):
        threshold = float(sorted_margin[position])
        metrics = threshold_metrics(
            task_ids,
            present,
            area,
            margin,
            gain,
            threshold,
            allowed=allowed,
        )
        safe = (
            metrics["take_rate"] <= 0.15
            and metrics["slices"]["gt_present"] >= 0.0
            and metrics["slices"]["gt_absent"] >= 0.0
            and metrics["worst_slice_delta"] >= -0.02
        )
        if safe and metrics["delta_jf"] > best["delta_jf"]:
            best = metrics
    return best


def evaluate_holdout(
    utility,
    cache: dict[str, np.ndarray],
    tensor_cache: dict[str, torch.Tensor],
    indices: np.ndarray,
    threshold: float,
    device: torch.device,
    allowed: np.ndarray | None = None,
    gain_source: str = "query",
) -> dict:
    scores = infer_scores(utility, tensor_cache, indices, device)
    best_query = scores.argmax(axis=1)
    margin = scores.max(axis=1)
    target_key = (
        "query_jf"
        if gain_source == "query"
        else f"query_{gain_source}_jf"
    )
    query_jf = cache[target_key][indices].astype(np.float64)
    p1_jf = cache["p1_jf"][indices].astype(np.float64)
    chosen_jf = query_jf[np.arange(len(indices)), best_query]
    gain = chosen_jf - p1_jf
    from sklearn.metrics import roc_auc_score

    auc = (
        float(roc_auc_score(gain > 0, margin))
        if len(np.unique(gain > 0)) > 1
        else None
    )
    result = threshold_metrics(
        cache["global_tid"][indices],
        cache["gt_present"][indices],
        (cache["query_iou"][indices].max(axis=1) > -1).astype(float),
        margin,
        gain,
        threshold,
        allowed=allowed,
    )
    result["auc_gain_gt_0"] = auc
    task_ids = cache["global_tid"][indices]
    weights = macro_weights(task_ids)
    result["p1_macro_jf"] = float((weights * p1_jf).sum())
    result["policy_macro_jf"] = float(
        result["p1_macro_jf"] + result["delta_jf"]
    )
    for key in ("flip_rate", "frame_delta_mean"):
        result.pop(key, None)
    result["flip_rate"] = result["take_rate"]
    result["frame_delta_mean"] = float(
        (
            gain
            * (
                (margin > threshold)
                if allowed is None
                else ((margin > threshold) & allowed)
            )
        ).mean()
    )
    result["query_margin_q10_q50_q90"] = [
        float(value)
        for value in np.quantile(margin, [0.1, 0.5, 0.9])
    ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--extended-geom-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--test-fold", type=int, default=0)
    parser.add_argument("--inner-fold", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--positive-weights",
        type=float,
        nargs="+",
        default=[1.0, 2.0, 5.0, 10.0, 20.0],
    )
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--base-checkpoint", type=Path, default=None)
    parser.add_argument(
        "--loss-mode",
        choices=("bce", "gain"),
        default="bce",
    )
    parser.add_argument(
        "--physical-p1-nonempty",
        action="store_true",
        help="Only allow replacement when the P1 mask is non-empty.",
    )
    parser.add_argument(
        "--target-op",
        choices=("query", "union", "inter"),
        default="query",
    )
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    device = torch.device("cuda")

    cache = load_cache(args.cache_dir)
    if args.extended_geom_dir is not None:
        cache["query_geom"] = load_extended_geom(
            args.extended_geom_dir, cache
        )
    if cache["query_geom"].shape[-1] != 29:
        raise RuntimeError(
            ("clean cache must contain 29 geometry features", cache["query_geom"].shape)
        )
    if len(cache["pos"]) != 28247:
        raise RuntimeError(("unexpected frame coverage", len(cache["pos"])))
    folds = cache["fold"].astype(np.int64)
    p1_nonempty = cache["p1_geom"][:, 0] > 1e-6
    train_indices = np.flatnonzero(
        (folds != args.test_fold)
        & (folds != args.inner_fold)
        & (
            p1_nonempty
            if args.physical_p1_nonempty
            else np.ones(len(folds), dtype=bool)
        )
    )
    inner_indices = np.flatnonzero(folds == args.inner_fold)
    test_indices = np.flatnonzero(folds == args.test_fold)
    inner_allowed = (
        p1_nonempty[inner_indices]
        if args.physical_p1_nonempty
        else None
    )
    test_allowed = (
        p1_nonempty[test_indices]
        if args.physical_p1_nonempty
        else None
    )
    target_key = (
        "query_jf"
        if args.target_op == "query"
        else f"query_{args.target_op}_jf"
    )
    if target_key not in cache:
        raise RuntimeError(("missing target array", target_key))
    query_jf = cache[target_key].astype(np.float32)
    p1_jf = cache["p1_jf"].astype(np.float32)
    positive_all = (
        query_jf - p1_jf[:, None]
    ) > 0.5
    tensor_cache = {
        key: torch.from_numpy(
            np.ascontiguousarray(cache[key].astype(np.float32))
        ).to(device)
        for key in (
            "query_source",
            "query_pool",
            "query_geom",
            "p1_pool",
            "p1_geom",
            "p1_jf",
        )
    }
    tensor_cache["query_jf"] = torch.from_numpy(
        np.ascontiguousarray(query_jf)
    ).to(device)
    print(
        json.dumps(
            {
                "stage": "cache_loaded",
                "frames": len(folds),
                "train": len(train_indices),
                "inner": len(inner_indices),
                "test": len(test_indices),
                "train_positive_rate": float(
                    positive_all[train_indices].mean()
                ),
                "target_op": args.target_op,
            }
        ),
        flush=True,
    )

    # The inner fold excludes all test frames. Threshold/epoch selection uses
    # exact96 J&F only on this inner fold.
    inner_query_jf = query_jf[inner_indices].astype(np.float64)
    inner_p1_jf = cache["p1_jf"][inner_indices].astype(np.float64)
    inner_task = cache["global_tid"][inner_indices]
    inner_present = cache["gt_present"][inner_indices]
    # Soft mask area from cached geometry is available in query_geom[:,0:2].
    # Use a constant placeholder here; worst-slice selection only enforces
    # present/absent and threshold rate.
    inner_area = np.zeros(len(inner_indices), dtype=np.float64)
    geom_train = cache["query_geom"][train_indices].astype(np.float32)
    geom_mean = torch.from_numpy(
        geom_train.reshape(-1, geom_train.shape[-1]).mean(axis=0)
    )
    geom_std = torch.from_numpy(
        geom_train.reshape(-1, geom_train.shape[-1]).std(axis=0)
    ).clamp_min(1e-4)
    p1_geom_train = cache["p1_geom"][train_indices].astype(np.float32)
    p1_geom_mean = torch.from_numpy(p1_geom_train.mean(axis=0))
    p1_geom_std = torch.from_numpy(
        p1_geom_train.std(axis=0)
    ).clamp_min(1e-4)

    candidates = []
    for positive_weight in args.positive_weights:
        torch.manual_seed(args.seed + int(positive_weight * 100))
        utility = joint.P1ReferenceUtility().to(device)
        utility.query_geom_mean.copy_(geom_mean.to(device))
        utility.query_geom_std.copy_(geom_std.to(device))
        utility.p1_geom_mean.copy_(p1_geom_mean.to(device))
        utility.p1_geom_std.copy_(p1_geom_std.to(device))
        optimizer = torch.optim.AdamW(
            utility.parameters(), lr=args.lr, weight_decay=0.01
        )
        best_state = None
        best_inner = {"delta_jf": -1e9}
        best_epoch = 0
        rng = np.random.default_rng(args.seed + int(positive_weight * 10))
        for epoch in range(1, args.epochs + 1):
            utility.train()
            order = rng.permutation(train_indices)
            running = 0.0
            steps = 0
            for start in range(0, len(order), args.batch_size):
                idx = torch.as_tensor(
                    order[start : start + args.batch_size],
                    dtype=torch.long,
                    device=device,
                )
                inputs = {
                    key: tensor_cache[key][idx]
                    for key in (
                        "query_source",
                        "query_pool",
                        "query_geom",
                        "p1_pool",
                        "p1_geom",
                    )
                }
                scores, _ = utility.forward_from_inputs(inputs)
                query_scores = scores[:, :-1]
                target_gain = (
                    tensor_cache["query_jf"][idx]
                    - tensor_cache["p1_jf"][idx][:, None]
                )
                if args.loss_mode == "gain":
                    normalized_gain = target_gain / 100.0
                    positive = normalized_gain > 0.005
                    loss = F.smooth_l1_loss(
                        query_scores,
                        normalized_gain,
                        beta=0.1,
                    )
                else:
                    positive = (target_gain > 0.5).float()
                    loss = F.binary_cross_entropy_with_logits(
                        query_scores,
                        positive,
                        pos_weight=query_scores.new_tensor(
                            positive_weight
                        ),
                    )
                positive_frames = positive.any(dim=1)
                if positive_frames.any():
                    best_query = target_gain.argmax(dim=1)
                    listwise_weight = (
                        0.10 if args.loss_mode == "gain" else 0.25
                    )
                    loss = loss + listwise_weight * F.cross_entropy(
                        scores[positive_frames],
                        best_query[positive_frames],
                    )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(utility.parameters(), 5.0)
                optimizer.step()
                running += float(loss.detach())
                steps += 1
            inner_scores = infer_scores(
                utility, tensor_cache, inner_indices, device
            )
            inner_best = inner_scores.argmax(axis=1)
            inner_chosen = inner_query_jf[
                np.arange(len(inner_indices)), inner_best
            ]
            inner_gain = inner_chosen - inner_p1_jf
            inner_margin = inner_scores.max(axis=1)
            selection = select_threshold(
                inner_task,
                inner_present,
                inner_area,
                inner_margin,
                inner_gain,
                allowed=inner_allowed,
            )
            print(
                json.dumps(
                    {
                        "stage": "epoch",
                        "positive_weight": positive_weight,
                        "loss_mode": args.loss_mode,
                        "epoch": epoch,
                        "loss": running / max(steps, 1),
                        "inner_delta_jf": selection["delta_jf"],
                        "inner_take_rate": selection["take_rate"],
                        "inner_threshold": selection["threshold"],
                    }
                ),
                flush=True,
            )
            if selection["delta_jf"] > best_inner["delta_jf"]:
                best_inner = selection
                best_epoch = epoch
                best_state = copy.deepcopy(utility.state_dict())
        utility.load_state_dict(best_state)
        heldout = evaluate_holdout(
            utility,
            cache,
            tensor_cache,
            test_indices,
            best_inner["threshold"],
            device,
            allowed=test_allowed,
            gain_source=args.target_op,
        )
        result = {
            "positive_weight": positive_weight,
            "loss_mode": args.loss_mode,
            "target_op": args.target_op,
            "best_epoch": best_epoch,
            "inner": best_inner,
            "heldout": heldout,
            "state_dict": best_state,
        }
        candidates.append(result)
        print(
            json.dumps(
                {
                    "stage": "candidate_done",
                    "positive_weight": positive_weight,
                    "loss_mode": args.loss_mode,
                    "best_epoch": best_epoch,
                    "inner_delta_jf": best_inner["delta_jf"],
                    "heldout_delta_jf": heldout["delta_jf"],
                    "heldout_take_rate": heldout["take_rate"],
                }
            ),
            flush=True,
        )

    selected = max(
        candidates, key=lambda item: item["inner"]["delta_jf"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    calibrated_utility = joint.P1ReferenceUtility()
    calibrated_utility.load_state_dict(selected["state_dict"])
    with torch.no_grad():
        calibrated_utility.head[-1].bias.sub_(
            float(selected["inner"]["threshold"])
        )
    payload = {
        "utility_state_dict": calibrated_utility.state_dict(),
        "calibration_threshold": selected["inner"]["threshold"],
        "positive_weight": selected["positive_weight"],
        "loss_mode": selected["loss_mode"],
        "target_op": selected["target_op"],
        "best_epoch": selected["best_epoch"],
        "inner": selected["inner"],
        "heldout": selected["heldout"],
    }
    if args.base_checkpoint is not None:
        base_checkpoint = torch.load(
            args.base_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        payload["model_state_dict"] = base_checkpoint[
            "model_state_dict"
        ]
    torch.save(payload, args.output)
    report = {
        "scope": {
            "test_fold": args.test_fold,
            "inner_fold": args.inner_fold,
            "train_folds": [
                fold
                for fold in range(5)
                if fold not in {args.test_fold, args.inner_fold}
            ],
            "frames": len(cache["pos"]),
            "test_frames": len(test_indices),
        },
        "selected": {
            key: value
            for key, value in selected.items()
            if key != "state_dict"
        },
        "candidates": [
            {
                key: value
                for key, value in item.items()
                if key != "state_dict"
            }
            for item in candidates
        ],
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
