#!/usr/bin/env python3
"""Train a minimal video-grouped OOF causal clip set selector.

The model is a small permutation-equivariant DeepSets scorer:
  * encode each current-clip tracklet,
  * pool the clip state (mean and max),
  * predict tracklet inclusion logits and one SET-vs-KEEP logit.

Training uses only the other four folds' GT-derived clip labels.  The
saved row scores are masked to -1e9 whenever the clip-level SET logit is
not positive, so the existing exact96 policy evaluator can apply the
predeclared SET/KEEP threshold without any threshold scan.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_clip_tracklet_selector_oof_v1 as base


ARMS = {
    "a1_replace_k1": ("replace", 1),
    "a2_replace_k4": ("replace", 4),
    "a3_union_p1_k4": ("union_p1", 4),
}

DIRECT_FEATURES = {
    "eligible_frames",
    "clip_coverage",
    "is_static",
    "clip_tracklets",
    "clip_static_tracklets",
    "clip_reseed_tracklets",
    "motion_mean_dx",
    "motion_mean_dy",
    "motion_mean_speed",
    "motion_max_speed",
    "motion_net_dx",
    "motion_net_dy",
    "motion_net_speed",
    "motion_path_length",
    "motion_straightness",
    "motion_direction_consistency",
}

AGGREGATE_FEATURE_TOKENS = (
    "object_score_logit",
    "logit_z",
    "logit_margin_top",
    "logit_rel_mean",
    "log_mask_area",
    "area_rel_median",
    "p1_iou",
    "p1_dice",
    "p1_inter_over_p1",
    "p1_proxy_logit_gap",
    "prev_mask_iou",
    "obj_ptr_cos_prev",
    "maskmem_cos_prev",
    "track_observation_ratio",
    "track_gap_penalty",
    "track_age_frames",
    "ref_query_score_margin",
    "ref_boxfit_diff_loc",
    "ref_loc_valid",
)

def allowed_feature(name: str) -> bool:
    if name in {"object_id", "online_clip"}:
        return False
    if name in DIRECT_FEATURES:
        return True
    if name.startswith("clip_full_") or name.startswith(
        "clip_motion_"
    ):
        return False
    candidates = [name]
    for outer_prefix in ("z_", "rank_"):
        if name.startswith(outer_prefix):
            candidates.append(name[len(outer_prefix) :])
    for candidate in candidates:
        for aggregate_prefix in ("mean_", "max_"):
            if candidate.startswith(aggregate_prefix):
                token = candidate[len(aggregate_prefix) :]
                if token in AGGREGATE_FEATURE_TOKENS:
                    return True
    return False


class DeepSetClipSelector(nn.Module):
    def __init__(self, feature_dim: int, hidden: int = 64):
        super().__init__()
        self.row_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.state_encoder = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.row_head = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, 1),
        )
        self.set_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(
        self, rows: torch.Tensor, counts: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.row_encoder(rows)
        states = []
        offset = 0
        for count in counts.tolist():
            chunk = encoded[offset : offset + count]
            mean = chunk.mean(dim=0)
            max_value = chunk.max(dim=0).values
            states.append(
                self.state_encoder(torch.cat([mean, max_value], dim=0))
            )
            offset += count
        state = torch.stack(states, dim=0)
        state_for_rows = torch.repeat_interleave(
            state, counts, dim=0
        )
        row_logits = self.row_head(
            torch.cat(
                [encoded, state_for_rows, encoded * state_for_rows],
                dim=-1,
            )
        ).squeeze(-1)
        set_logits = self.set_head(state).squeeze(-1)
        return row_logits, set_logits


def load_labels(
    labels_dir: Path,
) -> dict[tuple[int, int, str, int], dict]:
    lookup = {}
    paths = sorted(labels_dir.glob("**/labels_fold*.jsonl"))
    if not paths:
        paths = sorted(labels_dir.glob("**/labels_all.jsonl"))
    if not paths:
        raise FileNotFoundError(labels_dir)
    for path in paths:
        with path.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (
                    int(row["task"]),
                    int(row["online_clip"]),
                    str(row["mode"]),
                    int(row["k"]),
                )
                if key in lookup:
                    raise RuntimeError(f"duplicate label key: {key}")
                lookup[key] = row
    return lookup


def build_clip_groups(
    metadata: list[dict],
) -> tuple[list[tuple[int, int]], list[np.ndarray]]:
    lookup: dict[tuple[int, int], int] = {}
    groups: list[list[int]] = []
    for row_index, row in enumerate(metadata):
        key = (int(row["task"]), int(row["online_clip"]))
        if key not in lookup:
            lookup[key] = len(groups)
            groups.append([])
        groups[lookup[key]].append(row_index)
    keys = [None] * len(groups)
    for key, index in lookup.items():
        keys[index] = key
    return list(keys), [
        np.asarray(group, dtype=np.int64) for group in groups
    ]


def arm_targets(
    metadata: list[dict],
    clip_keys: list[tuple[int, int]],
    clip_groups: list[np.ndarray],
    labels: dict[tuple[int, int, str, int], dict],
    mode: str,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    row_target = np.zeros(len(metadata), dtype=np.float32)
    clip_target = np.zeros(len(clip_keys), dtype=np.float32)
    for clip_index, (key, group) in enumerate(
        zip(clip_keys, clip_groups)
    ):
        label = labels.get((key[0], key[1], mode, k))
        if label is None:
            raise KeyError(
                f"missing label task={key[0]} clip={key[1]} "
                f"mode={mode} k={k}"
            )
        clip_fold = int(metadata[group[0]]["fold"])
        if int(label["fold"]) != clip_fold:
            raise RuntimeError(
                f"label/fold mismatch at task={key[0]} "
                f"clip={key[1]}"
            )
        if any(
            int(metadata[row_index]["fold"]) != clip_fold
            for row_index in group.tolist()
        ):
            raise RuntimeError(
                f"mixed folds inside clip task={key[0]} "
                f"clip={key[1]}"
            )
        use_set = bool(label["use_set"])
        clip_target[clip_index] = float(use_set)
        if not use_set:
            continue
        selected_ids = {
            int(value) for value in label["selected_ids"]
        }
        for row_index in group.tolist():
            if int(metadata[row_index]["object_id"]) in selected_ids:
                row_target[row_index] = 1.0
    return row_target, clip_target


def standardize_train_fold(
    X: np.ndarray,
    train_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    values = X[train_rows]
    dim = X.shape[1]
    median = np.zeros(dim, dtype=np.float32)
    scale = np.ones(dim, dtype=np.float32)
    for column in range(dim):
        current = values[:, column]
        finite = current[np.isfinite(current)]
        if finite.size == 0:
            continue
        med = float(np.median(finite))
        q25, q75 = np.quantile(finite, [0.25, 0.75])
        span = float(q75 - q25)
        if span < 1e-6:
            span = float(np.std(finite))
        median[column] = med
        scale[column] = max(span, 1e-6)
    return median, scale


def apply_standardization(
    X: np.ndarray,
    median: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    normalized = (X - median[None, :]) / scale[None, :]
    normalized = np.where(
        np.isfinite(normalized), normalized, 0.0
    )
    return np.clip(
        normalized.astype(np.float32), -10.0, 10.0
    )


def make_batch(
    clip_indices: list[int],
    clip_groups: list[np.ndarray],
    normalized_X: np.ndarray,
    row_target: np.ndarray,
    clip_target: np.ndarray,
    clip_weights: np.ndarray,
) -> dict[str, torch.Tensor]:
    rows = np.concatenate(
        [clip_groups[index] for index in clip_indices],
        axis=0,
    )
    counts = [len(clip_groups[index]) for index in clip_indices]
    return {
        "rows": torch.from_numpy(normalized_X[rows]),
        "counts": torch.as_tensor(counts, dtype=torch.int64),
        "row_target": torch.from_numpy(row_target[rows]),
        "clip_target": torch.from_numpy(
            clip_target[clip_indices]
        ),
        "clip_weight": torch.from_numpy(
            clip_weights[clip_indices]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-features", type=Path, required=True)
    parser.add_argument("--track-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=base.ROOT / "referdino_train529_v1",
    )
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path(
            "/mnt/data0/qiaomai/Documents/reports/"
            "upstream_candidate_recovery_v1/"
            "tasks_train529_fold0_completed_v1.json"
        ),
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)

    X_all, target_all, folds, tasks, feature_names, metadata = (
        base.build_tracklet_table(
            args.candidate_features,
            args.track_dir,
            args.audit_dir,
            args.ref_dir,
            None,
        )
    )
    selected_feature_indices = [
        index
        for index, name in enumerate(feature_names)
        if allowed_feature(name)
    ]
    if len(selected_feature_indices) < 10:
        raise RuntimeError("feature allowlist unexpectedly small")
    selected_feature_names = [
        feature_names[index] for index in selected_feature_indices
    ]
    X = X_all[:, selected_feature_indices].astype(np.float32)

    labels = load_labels(args.labels_dir)
    clip_keys, clip_groups = build_clip_groups(metadata)
    clip_folds = np.asarray(
        [int(metadata[group[0]]["fold"]) for group in clip_groups],
        dtype=np.int64,
    )
    tasks_manifest = json.loads(args.tasks.read_text())
    manifest_folds = {}
    video_folds: dict[str, set[int]] = defaultdict(set)
    for task_index, task in enumerate(tasks_manifest):
        fold = int(
            task.get("fold")
            if task.get("fold") is not None
            else 0
        )
        manifest_folds[int(task_index)] = fold
        video_folds[str(task["video"])].add(fold)
    if any(len(folds_set) != 1 for folds_set in video_folds.values()):
        raise RuntimeError("video-grouped fold violation in manifest")
    for row in metadata:
        if int(row["fold"]) != manifest_folds[int(row["task"])]:
            raise RuntimeError(
                f"metadata/manifest fold mismatch task={row['task']}"
            )
    task_frames = {
        int(index): int(task["frames"])
        for index, task in enumerate(tasks_manifest)
    }
    clip_weights = np.zeros(len(clip_keys), dtype=np.float32)
    for clip_index, (task_index, online_clip) in enumerate(clip_keys):
        total_frames = max(int(task_frames[int(task_index)]), 1)
        clip_frames = min(
            8, max(total_frames - int(online_clip) * 8, 1)
        )
        clip_weights[clip_index] = clip_frames / total_frames

    arm_targets_by_name = {}
    for arm_name, (mode, k) in ARMS.items():
        arm_targets_by_name[arm_name] = arm_targets(
            metadata,
            clip_keys,
            clip_groups,
            labels,
            mode,
            k,
        )

    arm_reports = {}
    normalized_by_fold = {}
    for fold in sorted(np.unique(clip_folds).tolist()):
        train_rows = np.concatenate(
            [
                clip_groups[index]
                for index in np.flatnonzero(clip_folds != fold)
            ],
            axis=0,
        )
        median, scale = standardize_train_fold(X, train_rows)
        normalized_by_fold[int(fold)] = apply_standardization(
            X, median, scale
        )

    for arm_name, (mode, k) in ARMS.items():
        row_target, clip_target = arm_targets_by_name[arm_name]
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        oof_scores = np.full(len(metadata), -1e9, dtype=np.float64)
        fold_reports = {}
        for held_fold in sorted(np.unique(clip_folds).tolist()):
            normalized_X = normalized_by_fold[int(held_fold)]
            train_clips = np.flatnonzero(clip_folds != held_fold)
            test_clips = np.flatnonzero(clip_folds == held_fold)
            positive_rows = np.concatenate(
                [
                    clip_groups[index]
                    for index in train_clips[
                        clip_target[train_clips] > 0.5
                    ]
                ]
            ) if bool(
                (clip_target[train_clips] > 0.5).any()
            ) else np.asarray([], dtype=np.int64)
            positive = float(row_target[positive_rows].sum())
            total = float(len(positive_rows))
            negative = max(total - positive, 1.0)
            pos_weight = torch.tensor(
                min(
                    10.0,
                    max(1.0, negative / max(positive, 1.0)),
                ),
                dtype=torch.float32,
            )
            model = DeepSetClipSelector(normalized_X.shape[1])
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=1e-3, weight_decay=1e-2
            )
            rng = np.random.default_rng(args.seed + held_fold)
            epoch_losses = []
            for _epoch in range(1, args.epochs + 1):
                model.train()
                order = np.asarray(train_clips, dtype=np.int64)
                rng.shuffle(order)
                batch_losses = []
                for start in range(0, len(order), args.batch_size):
                    batch = make_batch(
                        order[
                            start : start + args.batch_size
                        ].tolist(),
                        clip_groups,
                        normalized_X,
                        row_target,
                        clip_target,
                        clip_weights,
                    )
                    row_logits, set_logits = model(
                        batch["rows"], batch["counts"]
                    )
                    set_loss = F.binary_cross_entropy_with_logits(
                        set_logits,
                        batch["clip_target"],
                        reduction="none",
                    )
                    row_bce = F.binary_cross_entropy_with_logits(
                        row_logits,
                        batch["row_target"],
                        pos_weight=pos_weight,
                        reduction="none",
                    )
                    row_losses = []
                    offset = 0
                    for count in batch["counts"].tolist():
                        row_losses.append(
                            row_bce[
                                offset : offset + count
                            ].mean()
                        )
                        offset += count
                    conditional_row_loss = (
                        torch.stack(row_losses)
                        * batch["clip_target"]
                    )
                    weights = batch["clip_weight"]
                    clip_loss = (
                        set_loss + 0.5 * conditional_row_loss
                    )
                    loss = (
                        clip_loss * weights
                    ).sum() / weights.sum()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 1.0
                    )
                    optimizer.step()
                    batch_losses.append(float(loss.detach()))
                epoch_losses.append(
                    float(np.mean(batch_losses))
                )

            model.eval()
            predicted_set_clips = 0
            with torch.inference_mode():
                for start in range(
                    0, len(test_clips), args.batch_size
                ):
                    batch_clip_indices = test_clips[
                        start : start + args.batch_size
                    ].tolist()
                    batch = make_batch(
                        batch_clip_indices,
                        clip_groups,
                        normalized_X,
                        row_target,
                        clip_target,
                        clip_weights,
                    )
                    row_logits, set_logits = model(
                        batch["rows"], batch["counts"]
                    )
                    row_logits_np = row_logits.cpu().numpy()
                    set_logits_np = set_logits.cpu().numpy()
                    offset = 0
                    for local_index, clip_index in enumerate(
                        batch_clip_indices
                    ):
                        count = len(
                            clip_groups[clip_index]
                        )
                        masked = np.where(
                            set_logits_np[local_index] > 0.0,
                            row_logits_np[
                                offset : offset + count
                            ],
                            -1e9,
                        )
                        oof_scores[
                            clip_groups[clip_index]
                        ] = masked
                        predicted_set_clips += int(
                            bool(
                                set_logits_np[local_index] > 0.0
                                and np.any(masked > 0.0)
                            )
                        )
                        offset += count
            fold_reports[str(held_fold)] = {
                "train_clips": int(len(train_clips)),
                "test_clips": int(len(test_clips)),
                "train_positive_set_clips": int(
                    clip_target[train_clips].sum()
                ),
                "test_positive_set_clips": int(
                    clip_target[test_clips].sum()
                ),
                "predicted_set_clips": int(
                    predicted_set_clips
                ),
                "row_pos_weight": float(pos_weight),
                "epoch_loss_last": epoch_losses[-1],
            }
        arm_reports[arm_name] = {
            "arm": arm_name,
            "mode": mode,
            "k": k,
            "by_fold": fold_reports,
        }
        score_path = args.output_dir / f"{arm_name}_scores.npz"
        np.savez_compressed(
            score_path,
            task=tasks,
            fold=folds,
            target=target_all,
            pred_model=oof_scores.astype(np.float64),
        )
        print(
            json.dumps(
                {
                    "stage": "arm_complete",
                    "arm": arm_name,
                    "score_path": str(score_path),
                }
            ),
            flush=True,
        )

    report = {
        "protocol": {
            "name": "train_causal_clip_set_selector_v1",
            "strictly_causal_k8": True,
            "clip_level_bidirectional": True,
            "outer_oof": "video-grouped five folds",
            "model": "64-d DeepSets with row encoder + mean/max clip state",
            "thresholds": {
                "clip_set_logit": 0.0,
                "row_include_logit": 0.0,
                "label_margin_jf": 0.5,
            },
            "loss": (
                "task-frame weighted SET BCE + 0.5 conditional "
                "inclusion BCE on SET clips"
            ),
            "forbidden_runtime_features": [
                "GT",
                "object_id",
                "online_clip",
                "CLIP_diff",
                "box_score_diff",
            ],
            "p1_empty_policy": "P1-empty frames forced to retain P1",
        },
        "tracklet_rows": int(len(metadata)),
        "clip_groups": int(len(clip_keys)),
        "features": selected_feature_names,
        "feature_count": int(len(selected_feature_names)),
        "arms": arm_reports,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
