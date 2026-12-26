#!/usr/bin/env python3
"""Frozen-threshold evaluation on external inner_val and untouched outer splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from audit_setwise_oof_v1 import _lovo, _metrics
from train_setwise_candidate_ranker_v1 import (
    CandidateSetRanker,
    _load_history_candidate,
    _load_roi,
)


def _load_roi_files(paths: list[Path], frame_count: int) -> tuple[np.ndarray, np.ndarray]:
    roi = None
    valid = None
    for path in paths:
        roi, valid = _load_roi(path, frame_count, roi=roi, valid=valid)
    if roi is None:
        return (
            np.zeros((frame_count, 4, 0), dtype=np.float32),
            np.zeros((frame_count, 4), dtype=bool),
        )
    return roi, valid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--roi-features", type=Path, action="append", default=None)
    parser.add_argument("--history-features", type=Path, default=None)
    parser.add_argument(
        "--row-set",
        choices=("external", "valid793", "train_all", "official_valid"),
        default="external",
    )
    parser.add_argument("--old-p1", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda")

    with np.load(args.dataset, allow_pickle=True) as z:
        data = {key: z[key] for key in z.files}
    frame_task = data["frame_task"].astype(np.int64)
    frame_pos = data["frame_pos"].astype(np.int64)
    task_domain = data["task_domain"].astype(str)
    task_split = data["task_split"].astype(str)
    task_video = data["task_video"].astype(str)
    frame_domain = task_domain[frame_task]
    frame_split = task_split[frame_task]
    if args.row_set == "external":
        rows = np.flatnonzero(
            (frame_domain != "mevis_train529")
            & np.isin(frame_split, ["inner_val", "outer"])
        )
    elif args.row_set == "valid793":
        rows = np.flatnonzero(frame_domain == "mevis_valid793")
    elif args.row_set == "official_valid":
        rows = np.flatnonzero(frame_domain == "official_valid")
    else:
        rows = np.flatnonzero(
            (
                ((frame_domain == "mevis_train529") & (frame_split == "oof"))
                | (
                    (frame_domain != "mevis_train529")
                    & (frame_split == "train")
                )
            )
            & (data["task_fold"][frame_task] >= 0)
        )

    identity = data["identity"].astype(np.float32)
    identity = identity - identity.mean(axis=1, keepdims=True)
    identity = identity / np.maximum(
        np.linalg.norm(identity, axis=-1, keepdims=True), 1e-8
    )
    shape = data["shape"].astype(np.float32)
    checkpoints = sorted(args.model_dir.glob("fold_*.pt"))
    if len(checkpoints) != 5:
        raise RuntimeError(("expected five fold checkpoints", checkpoints))
    sample_ckpt = torch.load(
        checkpoints[0], map_location="cpu", weights_only=False
    )
    static_keep = sample_ckpt.get("static_keep_indices")
    static = data["static"].astype(np.float32)
    if static_keep is not None:
        static = static[:, :, np.asarray(static_keep, dtype=np.int64)]
    if args.history_features is not None:
        static = np.concatenate(
            [
                static,
                _load_history_candidate(
                    args.history_features, len(static)
                ),
            ],
            axis=-1,
        )
    temporal = data["temporal"].astype(np.float32)
    clip = data["clip"].astype(np.float32)
    clip_mode = str(sample_ckpt.get("clip_mode", "raw_plus_center"))
    if clip_mode == "none":
        clip = np.zeros((len(clip), 4, 0), dtype=np.float32)
    elif clip_mode == "raw_plus_center":
        clip = np.concatenate(
            [clip, clip - clip.mean(axis=1, keepdims=True)], axis=-1
        )
    elif clip_mode != "raw":
        raise RuntimeError(("unknown clip mode", clip_mode))
    base_scalars = np.concatenate([static, temporal, clip], axis=-1)
    roi, roi_valid = _load_roi_files(
        args.roi_features or [], len(frame_task)
    )

    models = []
    has_presence_head = True
    for path in checkpoints:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = CandidateSetRanker(
            ckpt["identity_dim"],
            ckpt["shape_dim"],
            ckpt["scalar_dim"],
            roi_dim=ckpt["roi_dim"],
            hidden=ckpt["hidden"],
            layers=ckpt["layers"],
            heads=ckpt["heads"],
            dropout=ckpt["dropout"],
        ).to(device)
        missing, unexpected = model.load_state_dict(
            ckpt["model"], strict=False
        )
        if unexpected or any(
            not key.startswith("presence_head.") for key in missing
        ):
            raise RuntimeError(
                ("checkpoint mismatch", path, missing, unexpected)
            )
        has_presence_head &= not any(
            key.startswith("presence_head.") for key in missing
        )
        model.eval()
        models.append((model, ckpt["stats"], int(ckpt["roi_dim"])))

    fold_scores = []
    fold_presence = []
    fold_identity = []
    with torch.inference_mode():
        for model, stats, roi_dim in models:
            scaled = np.clip(
                (
                    base_scalars
                    - np.asarray(stats["mean"]).reshape(1, 1, -1)
                )
                / np.asarray(stats["std"]).reshape(1, 1, -1),
                -5.0,
                5.0,
            )
            scalars = np.concatenate(
                [
                    scaled,
                    np.eye(4, dtype=np.float32)[None, :, :].repeat(
                        len(frame_task), axis=0
                    ),
                ],
                axis=-1,
            )
            scores = []
            presence = []
            identities = []
            for start in range(0, len(rows), 128):
                batch = rows[start : start + 128]
                x_id = torch.from_numpy(identity[batch]).to(device)
                x_shape = torch.from_numpy(shape[batch]).to(device)
                x_scalar = torch.from_numpy(scalars[batch]).to(device)
                x_roi = (
                    torch.from_numpy(roi[batch]).to(device)
                    if roi_dim > 0
                    else None
                )
                x_valid = (
                    torch.from_numpy(roi_valid[batch]).to(device)
                    if roi_dim > 0
                    else None
                )
                score, identity_score, _, frame_presence = model(
                    x_id, x_shape, x_scalar, x_roi, x_valid
                )
                scores.append(score.cpu().numpy())
                identities.append(identity_score.cpu().numpy())
                if has_presence_head:
                    presence.append(frame_presence.cpu().numpy())
            fold_scores.append(np.concatenate(scores, axis=0))
            if has_presence_head:
                fold_presence.append(np.concatenate(presence, axis=0))
            fold_identity.append(np.concatenate(identities, axis=0))
    scores = np.mean(fold_scores, axis=0).astype(np.float32)
    jf = data["branch_jf"].astype(np.float32)
    result = {
        "version": "p1_candidate_selector_v1_frozen_external_eval",
        "threshold": float(args.threshold),
        "ensemble": len(models),
        "overall": {},
        "by_domain_split": {},
    }
    for domain in sorted(set(frame_domain[rows].tolist())):
        if args.row_set != "external":
            break
        for split in ("inner_val", "outer"):
            mask = (frame_domain[rows] == domain) & (
                frame_split[rows] == split
            )
            if not mask.any():
                continue
            metrics = _metrics(
                scores[mask],
                jf[rows[mask]],
                frame_task[rows[mask]],
                args.threshold,
            )
            metrics |= _lovo(
                scores[mask],
                jf[rows[mask]],
                frame_task[rows[mask]],
                task_video,
                args.threshold,
            )
            result["by_domain_split"][f"{domain}:{split}"] = metrics
    result["overall"] = _metrics(
        scores, jf[rows], frame_task[rows], args.threshold
    )
    if args.row_set == "external":
        result["overall"] |= _lovo(
            scores,
            jf[rows],
            frame_task[rows],
            task_video,
            args.threshold,
        )
    if args.row_set == "valid793":
        if args.old_p1 is None:
            raise RuntimeError("valid793 row-set requires --old-p1")
        with np.load(args.old_p1, allow_pickle=True) as old:
            old_rows = old["rows"].astype(np.int64)
            old_jf_all = old["p1_jf"].astype(np.float32)
            old_raw_all = old["raw_code"].astype(np.int16)
        lookup = {int(row): i for i, row in enumerate(old_rows.tolist())}
        old_idx = np.asarray([lookup[int(row)] for row in rows])
        old_jf = old_jf_all[old_idx]
        old_raw = old_raw_all[old_idx]
        relative = scores[:, 1:] - scores[:, 0:1]
        best = relative.argmax(1)
        best_score = relative[np.arange(len(relative)), best]
        new_choice = np.where(
            best_score > args.threshold, best + 1, 0
        )
        direct_jf = jf[rows][np.arange(len(rows)), new_choice]
        additive_jf = np.where(old_raw != 0, old_jf, direct_jf)
        active = old_raw != 0

        def macro(values: np.ndarray) -> float:
            tasks = frame_task[rows]
            return float(
                np.mean(
                    [
                        values[tasks == task].mean()
                        for task in np.unique(tasks)
                    ]
                )
            )

        result["valid793_additive"] = {
            "base_macro_jf": macro(jf[rows, 0]),
            "old_p1_macro_jf": macro(old_jf),
            "direct_policy_macro_jf": macro(direct_jf),
            "additive_policy_macro_jf": macro(additive_jf),
            "direct_delta_vs_base": macro(direct_jf)
            - macro(jf[rows, 0]),
            "additive_delta_vs_old_p1": macro(additive_jf)
            - macro(old_jf),
            "old_p1_active_frames": int(active.sum()),
            "new_action_frames_on_base": int(
                np.sum(new_choice[~active] != 0)
            ),
            "new_action_rate_on_base": float(
                np.mean(new_choice[~active] != 0)
            ),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    payload = {
        "rows": rows,
        "scores": scores,
        "fold_scores": np.stack(fold_scores, axis=0),
        "fold_identity": np.stack(fold_identity, axis=0),
    }
    if has_presence_head:
        payload["fold_presence"] = np.stack(fold_presence, axis=0)
    np.savez_compressed(
        args.out.with_suffix(".npz"),
        **payload,
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
