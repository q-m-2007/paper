#!/usr/bin/env python3
"""Build the frozen P2/P3 causal feature views without reading GT labels."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common.paths import add_frozen_paths
from common.provenance import write_json


def _align_features(
    path: Path,
    prefix: str,
    task_id: np.ndarray,
    frame_pos: np.ndarray,
) -> tuple[np.ndarray, list[str]]:
    with np.load(path, allow_pickle=True) as z:
        features = z["features"].astype(np.float32)
        names = [str(v) for v in z["feature_names"].astype(str)]
        source_task = z["frame_task"].astype(np.int64)
        source_pos = z["frame_pos"].astype(np.int64)
    lookup = {
        (int(t), int(p)): i
        for i, (t, p) in enumerate(zip(source_task, source_pos))
    }
    try:
        order = np.asarray(
            [
                lookup[(int(t), int(p))]
                for t, p in zip(task_id, frame_pos)
            ],
            dtype=np.int64,
        )
    except KeyError as error:
        raise ValueError(
            ("feature alignment missing row", path, error)
        ) from error
    return features[order], [f"{prefix}:{name}" for name in names]


def _load_clear_correct(
    path: Path, n: int
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        correct = None
        harm = None
        for key in ("correct", "cache_correct", "val_correct"):
            if key in z.files and len(z[key]) == n:
                correct = z[key].astype(np.float32)
                break
        for key in ("harm", "cache_harm", "val_harm"):
            if key in z.files and len(z[key]) == n:
                harm = z[key].astype(np.float32)
                break
    if correct is None or harm is None:
        raise ValueError(
            ("clear/correct prediction alignment failed", path, n)
        )
    return correct, harm


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool-dir", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--dino-evidence", type=Path, required=True)
    parser.add_argument("--patch-memory", type=Path, required=True)
    parser.add_argument("--region-quality", type=Path, required=True)
    parser.add_argument("--nomem-support", type=Path, required=True)
    parser.add_argument("--clip-patch", type=Path, required=True)
    parser.add_argument("--clear-correct", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    add_frozen_paths()
    from train_evidence_switch_v1 import _video_fold
    from train_k8_always_policy_v2 import (
        BRANCH_KEYS,
        CLIP3_STABLE_NAMES,
        CLIP_BRANCH_STABLE_NAMES,
        NOMEM_SUPPORT_NAMES,
        REGION_QUALITY_NAMES,
        STABLE_BASE_NAMES,
        STABLE_CAUSAL_NAMES,
        _prefix_features_causal,
        _selected_branch,
    )

    with np.load(
        args.pool_dir / "pool.npz", allow_pickle=True
    ) as z:
        pool = {key: z[key] for key in z.files}
    task_id = pool["frame_task"].astype(np.int64)
    frame_pos = pool["frame_pos"].astype(np.int64)
    n = len(task_id)
    n_tasks = len(pool["task_video"])
    branch_x = pool["branch_x"].astype(np.float32)
    branch_names = [
        str(v) for v in pool["feature_names"].astype(str)
    ]
    bidx = {name: i for i, name in enumerate(branch_names)}
    raw_code = pool["raw_code"].astype(np.int64)

    records_all = json.loads(args.records.read_text())
    rec_map = {
        (int(r["task"]), int(r["frame_pos"])): r
        for r in records_all
    }
    if len(rec_map) != n:
        raise ValueError(("record count mismatch", len(rec_map), n))
    records = [
        rec_map[(int(t), int(p))]
        for t, p in zip(task_id, frame_pos)
    ]

    def rec(name: str) -> np.ndarray:
        return np.asarray(
            [float(r[name]) for r in records], dtype=np.float32
        )

    p1_nonempty = rec("p1_nonempty") > 0.5
    always_nonempty = rec("always_nonempty") > 0.5
    p1_area = rec("p1_area")
    always_area = rec("always_area")
    union_area = rec("union_area")
    inter_area = rec("inter_area")
    iou = rec("p1_always_iou")
    center_dist = rec("center_dist")
    p1_prev_iou = rec("p1_prev_iou")
    always_prev_iou = rec("always_prev_iou")
    p1_quality = rec("p1_quality")
    always_quality = rec("always_quality")
    always_object_score = rec("always_object_score")
    correct, harm = _load_clear_correct(args.clear_correct, n)

    quality_diff = always_quality - p1_quality
    area_ratio = always_area / np.maximum(p1_area, 1.0)
    lookup: dict[str, np.ndarray] = {
        "p1_nonempty": p1_nonempty.astype(np.float32),
        "always_nonempty": always_nonempty.astype(np.float32),
        "p1_area": p1_area,
        "always_area": always_area,
        "union_area": union_area,
        "inter_area": inter_area,
        "iou": iou,
        "center_dist": center_dist,
        "p1_prev_iou": p1_prev_iou,
        "always_prev_iou": always_prev_iou,
        "p1_quality": p1_quality,
        "always_quality": always_quality,
        "always_object_score": always_object_score,
        "p1_b1_iou": rec("p1_b1_iou"),
        "p1_b1_id_cos": rec("p1_b1_id_cos"),
        "p1_proto_cos": rec("p1_proto_cos"),
        "p1_trust_cos": rec("p1_trust_cos"),
        "p1_anchor_cos": rec("p1_anchor_cos"),
        "correct_prob": correct,
        "harm": harm,
        "quality_diff": quality_diff,
        "quality_abs_diff": np.abs(quality_diff),
        "always_object_score_norm": always_object_score / 10.0,
        "union_over_p1": union_area / np.maximum(p1_area, 1.0),
        "inter_over_p1": inter_area / np.maximum(p1_area, 1.0),
        # Matches frozen _build_rows: always_quality * always_object_score.
        "quality_x_area_ratio": always_quality * always_object_score,
        "p1_quality_x_iou": p1_quality * iou,
        "p1_error_x_always_quality": (1.0 - correct)
        * always_quality,
    }

    chosen_branch = _selected_branch(branch_x, raw_code)
    branch_keys = [k for k in BRANCH_KEYS if k in bidx]
    missing_branch = set(BRANCH_KEYS) - set(branch_keys)
    if missing_branch:
        raise ValueError(("missing branch keys", sorted(missing_branch)))
    for key in (
        "contain_to_0",
        "iou_to_0",
        "id_cos_to_0",
        "quality",
        "log_area",
        "union_other_iou",
    ):
        lookup[f"branch0_minus_branch1:{key}"] = (
            branch_x[:, 0, bidx[key]]
            - branch_x[:, 1, bidx[key]]
        ).astype(np.float32)
    for key in (
        "quality",
        "log_area",
        "iou_to_0",
        "contain_to_0",
        "union_other_iou",
    ):
        lookup[f"p1chosen:{key}"] = chosen_branch[:, bidx[key]]

    clip_lookup: dict[str, np.ndarray] = {}
    for branch in range(4):
        for key in ("clip_0", "clip_1", "clip_3", "clip_4"):
            clip_lookup[f"clip_b{branch}:{key}"] = branch_x[
                :, branch, bidx[key]
            ].astype(np.float32)
    for key in (
        "clip_0",
        "clip_1",
        "clip_3",
        "clip_4",
        "clip_4_mean_delta",
    ):
        clip_lookup[f"clip_chosen:{key}"] = chosen_branch[
            :, bidx[key]
        ].astype(np.float32)
    for branch in range(4):
        clip_lookup[f"clip_b{branch}:clip_4_mean_delta"] = (
            branch_x[:, branch, bidx["clip_4_mean_delta"]]
            .astype(np.float32)
        )
    for key in ("clip_1", "clip_4"):
        clip_lookup[f"clip_b0_minus_b1:{key}"] = (
            clip_lookup[f"clip_b0:{key}"]
            - clip_lookup[f"clip_b1:{key}"]
        )
        clip_lookup[f"clip_b0_minus_chosen:{key}"] = (
            clip_lookup[f"clip_b0:{key}"]
            - clip_lookup[f"clip_chosen:{key}"]
        )
    lookup.update(clip_lookup)

    aligned_blocks: list[tuple[str, np.ndarray, list[str]]] = []
    for prefix, path in (
        ("motion", args.motion),
        ("dinok", args.dino_evidence),
        ("patchmem", args.patch_memory),
        ("region", args.region_quality),
        ("nomem", args.nomem_support),
        ("clip3", args.clip_patch),
    ):
        values, names = _align_features(
            path, prefix, task_id, frame_pos
        )
        aligned_blocks.append((prefix, values, names))
        for index, name in enumerate(names):
            lookup[name] = values[:, index]

    def optional(name: str) -> np.ndarray:
        if name not in lookup:
            raise KeyError(("missing causal feature", name))
        return lookup[name]

    lookup["motion_cue_diff"] = optional(
        "motion:always_minus_p1_cue_alignment"
    )
    lookup["motion_warp_diff"] = optional(
        "motion:always_minus_p1_warp_iou"
    )
    lookup["motion_mag_diff"] = optional(
        "motion:always_minus_p1_mag"
    )
    lookup["dino_self_diff"] = optional("dinok:self_prev_m_diff")
    lookup["dino_cross"] = optional("dinok:cross_m")
    lookup["dino_consensus_diff"] = optional(
        "dinok:consensus_max_m_diff"
    )

    stable_base_names = [
        name for name in STABLE_BASE_NAMES if name in lookup
    ]
    if len(stable_base_names) != len(STABLE_BASE_NAMES):
        missing = [
            name
            for name in STABLE_BASE_NAMES
            if name not in lookup
        ]
        raise KeyError(("missing stable base features", missing))
    stable_causal_names = [
        name for name in STABLE_CAUSAL_NAMES if name in lookup
    ]
    if len(stable_causal_names) != len(STABLE_CAUSAL_NAMES):
        missing = [
            name
            for name in STABLE_CAUSAL_NAMES
            if name not in lookup
        ]
        raise KeyError(("missing stable causal features", missing))

    stable_parts = [
        np.column_stack(
            [lookup[name] for name in stable_base_names]
        )
    ]
    stable_names = list(stable_base_names)
    stable_source = np.column_stack(
        [lookup[name] for name in stable_causal_names]
    ).astype(np.float32)
    stable_prefix = _prefix_features_causal(
        stable_source, task_id, frame_pos
    )
    stable_parts.append(stable_prefix)
    stable_names.extend(
        [
            f"stable_prefix:{name}:mean"
            for name in stable_causal_names
        ]
        + [
            f"stable_prefix:{name}:ewma"
            for name in stable_causal_names
        ]
        + [
            f"stable_prefix:{name}:roll"
            for name in stable_causal_names
        ]
    )
    semantic_stable = np.concatenate(
        stable_parts, axis=1
    ).astype(np.float32)

    for prefix, names in (
        ("region", REGION_QUALITY_NAMES),
        ("nomem", NOMEM_SUPPORT_NAMES),
    ):
        additions = [
            f"{prefix}:{name}"
            for name in names
            if f"{prefix}:{name}" in lookup
            and f"{prefix}:{name}" not in stable_names
        ]
        if additions:
            semantic_stable = np.concatenate(
                [
                    semantic_stable,
                    np.column_stack(
                        [lookup[name] for name in additions]
                    ).astype(np.float32),
                ],
                axis=1,
            )
            stable_names.extend(additions)
    clip_stable_names = [
        name
        for name in CLIP_BRANCH_STABLE_NAMES
        if name in lookup and name not in stable_names
    ]
    if clip_stable_names:
        semantic_stable = np.concatenate(
            [
                semantic_stable,
                np.column_stack(
                    [lookup[name] for name in clip_stable_names]
                ).astype(np.float32),
            ],
            axis=1,
        )
        stable_names.extend(clip_stable_names)
    if semantic_stable.shape[1] != 181:
        raise ValueError(
            ("semantic_stable dim mismatch", semantic_stable.shape)
        )

    clip3_additions = [
        name
        for name in CLIP3_STABLE_NAMES
        if name in lookup and name not in stable_names
    ]
    if len(clip3_additions) != len(CLIP3_STABLE_NAMES):
        missing = [
            name
            for name in CLIP3_STABLE_NAMES
            if name not in lookup
        ]
        raise KeyError(("missing clip3 features", missing))
    semantic_b_clip = np.concatenate(
        [
            semantic_stable,
            np.column_stack(
                [lookup[name] for name in clip3_additions]
            ).astype(np.float32),
        ],
        axis=1,
    )
    semantic_b_clip_names = list(stable_names) + clip3_additions
    if semantic_b_clip.shape[1] != 205:
        raise ValueError(
            ("semantic_b_clip dim mismatch", semantic_b_clip.shape)
        )

    # A broad named table supports CCMF _frame_extras() lookups.
    all_names: list[str] = []
    all_columns: list[np.ndarray] = []
    seen: set[str] = set()
    for name, values in lookup.items():
        if name in seen:
            continue
        seen.add(name)
        all_names.append(name)
        all_columns.append(
            np.asarray(values, dtype=np.float32).reshape(-1)
        )
    for _prefix, values, names in aligned_blocks:
        for index, name in enumerate(names):
            if name in seen:
                continue
            seen.add(name)
            all_names.append(name)
            all_columns.append(values[:, index])
    x_all = np.column_stack(all_columns).astype(np.float32)

    task_video = pool["task_video"].astype(str)
    task_fold = np.asarray(
        [_video_fold(video) for video in task_video],
        dtype=np.int64,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_dir / "feature_views.npz",
        x_semantic_stable=semantic_stable,
        feature_names_semantic_stable=np.asarray(stable_names),
        x_semantic_b_clip=semantic_b_clip,
        feature_names_semantic_b_clip=np.asarray(
            semantic_b_clip_names
        ),
        x_all=x_all,
        feature_names_all=np.asarray(all_names),
        task_id=task_id.astype(np.int32),
        frame_pos=frame_pos.astype(np.int32),
        task_frames=pool["task_frames"].astype(np.int32),
        task_video=task_video,
        task_exp_id=pool["task_exp_id"].astype(str),
        task_fold=task_fold.astype(np.int32),
        p1_nonempty=p1_nonempty,
        always_nonempty=always_nonempty,
        correct_prob=correct,
        harm=harm,
        raw_code=raw_code.astype(np.int16),
    )
    write_json(
        args.out_dir / "manifest.json",
        {
            "frames": n,
            "tasks": n_tasks,
            "semantic_stable_dim": int(
                semantic_stable.shape[1]
            ),
            "semantic_b_clip_dim": int(
                semantic_b_clip.shape[1]
            ),
            "all_dim": int(x_all.shape[1]),
            "gt_used": False,
        },
    )
    print(
        json.dumps(
            {
                "frames": n,
                "tasks": n_tasks,
                "semantic_stable": list(semantic_stable.shape),
                "semantic_b_clip": list(semantic_b_clip.shape),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
