#!/usr/bin/env python3
"""Offline 96x96 J&F replay of identity-selected P1 branches."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as coco


def _fast_jf(gt, pred):
    gt = gt.astype(bool)
    pred = pred.astype(bool)
    inter = np.count_nonzero(gt & pred, axis=(-2, -1))
    union = np.count_nonzero(gt | pred, axis=(-2, -1))
    j = np.where(union > 0, inter / np.maximum(union, 1), 1.0)

    def boundary(m):
        pad = np.pad(
            m,
            [(0, 0)] * (m.ndim - 2) + [(1, 1), (1, 1)],
            mode="constant",
        )
        core = pad[..., 1:-1, 1:-1]
        eroded = (
            core
            & pad[..., :-2, 1:-1]
            & pad[..., 2:, 1:-1]
            & pad[..., 1:-1, :-2]
            & pad[..., 1:-1, 2:]
        )
        return core & ~eroded

    def dilate(m):
        pad = np.pad(
            m,
            [(0, 0)] * (m.ndim - 2) + [(1, 1), (1, 1)],
            mode="constant",
        )
        out = np.zeros_like(m)
        h, w = m.shape[-2:]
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
    return 50.0 * (j + f)


def _compose(masks: np.ndarray, code: int) -> np.ndarray:
    if code < 4:
        return masks[code]
    if code == 4:
        return masks[0] | masks[1]
    if code == 6:
        return masks.any(axis=0)
    raise ValueError(code)


def _unpack(packed: np.ndarray) -> np.ndarray:
    return np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1)[..., :96].astype(bool)


def _gt96(mask_dict: dict, annos: list[str], pos: int) -> np.ndarray:
    gt = np.zeros((96, 96), dtype=bool)
    for aid in annos:
        seq = mask_dict.get(str(aid))
        if isinstance(seq, list) and pos < len(seq) and seq[pos] is not None:
            m = coco.decode(seq[pos]).astype(bool)
            gt |= cv2.resize(
                m.astype(np.uint8), (96, 96), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
    return gt


def _standardize(z, stats):
    traj = np.clip(
        (z["traj"].astype(np.float32) - stats["traj_mean"]) / stats["traj_std"],
        -5,
        5,
    )
    text = np.clip(
        (z["text"].astype(np.float32) - stats["text_mean"]) / stats["text_std"],
        -5,
        5,
    )
    return traj, text


def _policy_stats(rows, threshold: float, mode: str):
    """rows: list with margin, current_jf, selected_jf, task_frames, task, split."""
    selected = []
    for row in rows:
        if mode == "top1":
            act = True
        elif mode == "margin":
            act = row["margin"] >= threshold
        elif mode == "base_only":
            act = row["current_all_base"] and row["margin"] >= threshold
        else:
            raise ValueError(mode)
        act = act and not row["current_same"]
        selected.append(act)
    delta = np.asarray(
        [r["delta"] if a else 0.0 for r, a in zip(rows, selected)]
    )
    task_contrib = defaultdict(float)
    for r, d in zip(rows, delta):
        task_contrib[int(r["task"])] += float(d) / max(int(r["task_frames"]), 1)
    # Only groups in the manifest are changed; denominator is all train529 tasks.
    macro = float(sum(task_contrib.values()) / 529.0)
    abs_cases = np.asarray(
        [r["delta"] for r, a in zip(rows, selected) if a], dtype=float
    )
    return {
        "triggered": int(np.sum(selected)),
        "trigger_rate": float(np.mean(selected)) if rows else 0.0,
        "net_full_train529_macro": macro,
        "triggered_mean_delta": float(abs_cases.mean()) if len(abs_cases) else 0.0,
        "triggered_wins_gt_0_5": int(np.sum(abs_cases > 0.5)),
        "triggered_losses_lt_minus_0_5": int(np.sum(abs_cases < -0.5)),
        "triggered_gain_sum": float(np.maximum(abs_cases, 0).sum()),
        "triggered_loss_sum": float(np.minimum(abs_cases, 0).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--legal-features",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p1_generalization_v2/features/legal_branches_v1/features.npz"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p3_ctvc_v1/query_local_v1/manifest.json"),
    )
    parser.add_argument(
        "--packed",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p1_rgle_v11/out/d17_baseline/packed.npz"),
    )
    parser.add_argument(
        "--decisions",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p1_rgle_v11/out/d17_baseline/replay_decisions.npz"),
    )
    parser.add_argument(
        "--tasks",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p1_rgle_v11/out/d17_baseline/tasks.json"),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    root = args.root
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train_identity_verifier_v1 import IdentityScorer

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = dict(ckpt["config"])
    cfg.setdefault("d", 32)
    cfg.setdefault("use_kin", False)
    stats = ckpt["stats"]
    legal = np.load(args.legal_features, allow_pickle=True)
    x, text = _standardize(legal, stats)
    if cfg["use_kin"]:
        kin = np.clip(
            (legal["kin"].astype(np.float32) - stats["kin_mean"]) / stats["kin_std"],
            -5,
            5,
        )
        x = np.concatenate([x, kin], axis=-1)
    model = IdentityScorer(x.shape[-1], text.shape[-1], cfg["d"], cfg["drop"]).cuda()
    model.load_state_dict(ckpt["model"])
    model.eval()
    device = torch.device("cuda")
    logits = np.zeros((len(x), 4), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(x), 32):
            end = min(len(x), start + 32)
            xb = torch.from_numpy(x[start:end].astype(np.float32)).to(device)
            tb = torch.from_numpy(text[start:end].astype(np.float32)).to(device)
            logits[start:end] = model(xb, tb)[:, 0].cpu().numpy()
    probs = torch.softmax(torch.from_numpy(logits), dim=-1).numpy()
    order = np.argsort(-logits, axis=1)
    pred = order[:, 0]
    margin = logits[np.arange(len(logits)), order[:, 0]] - logits[np.arange(len(logits)), order[:, 1]]

    groups = json.loads(args.manifest.read_text())["groups"]
    group_by_id = {int(g["group_id"]): g for g in groups}
    tasks = json.loads(args.tasks.read_text())
    task_by_key = {
        (str(t["video"]), str(t["exp_id"])): i for i, t in enumerate(tasks)
    }
    task_frames = np.asarray([int(t["frames"]) for t in tasks], dtype=np.int32)
    meta = np.load(args.packed, allow_pickle=True)["meta"]
    row_by_pos = {}
    for row, (tid, block, count) in enumerate(meta):
        for h in range(int(count)):
            row_by_pos[(int(tid), int(block) * 8 + h)] = (row, h)
    packed_masks = np.load(args.packed, allow_pickle=True)["masks"]
    decisions = np.load(args.decisions, allow_pickle=True)["combined"]
    meta_expr = json.loads(
        (root / "data/MeViS_v1/train/meta_expressions.json").read_text()
    )["videos"]
    mask_dict = json.loads(
        (root / "data/MeViS_v1/train/mask_dict.json").read_text()
    )
    rows = []
    skipped_not_in_train529 = 0
    skipped_missing_position = 0
    # The feature file contains exactly the mixed manifest rows, in manifest order.
    for i, gid in enumerate(legal["group_id"].astype(int).tolist()):
        group = group_by_id[int(gid)]
        video = str(group["video"])
        exp_id = str(group["eid"])
        if (video, exp_id) not in task_by_key:
            skipped_not_in_train529 += 1
            continue
        tid = task_by_key[(video, exp_id)]
        positions = [int(p) for p in group["positions"]]
        if any((tid, p) not in row_by_pos for p in positions):
            skipped_missing_position += 1
            continue
        annos = [str(x) for x in meta_expr[video]["expressions"][exp_id].get("anno_id", [])]
        base_jf = np.zeros(len(positions), dtype=np.float32)
        candidate_jf = np.zeros((4, len(positions)), dtype=np.float32)
        codes = []
        base_nonempty = []
        for frame_idx, pos in enumerate(positions):
            row, h = row_by_pos[(tid, pos)]
            branch = _unpack(packed_masks[row, h])  # [4,96,96]
            gt = _gt96(mask_dict, annos, pos)
            code = int(decisions[row, h])
            codes.append(code)
            baseline_mask = _compose(branch, code)
            base_nonempty.append(bool(baseline_mask.any()))
            # Fast 96x96 J&F for baseline and each branch.
            base_jf[frame_idx] = _fast_jf(gt[None], baseline_mask[None])[0]
            candidate_jf[:, frame_idx] = _fast_jf(
                np.broadcast_to(gt[None], (4, 96, 96)),
                branch,
            )
        # Map feature branch order to packed branch order using the first frame.
        row0, h0 = row_by_pos[(tid, positions[0])]
        packed0 = _unpack(packed_masks[row0, h0])
        feature0 = np.unpackbits(
            np.load(group["feature_path"], allow_pickle=True)["masks"][positions[0]].astype(np.uint8),
            axis=-1,
        )[..., :96].astype(bool)
        perm = []
        for k in range(4):
            inter = (feature0[k][None] & packed0).sum((-1, -2))
            union = (feature0[k][None] | packed0).sum((-1, -2))
            perm.append(int(np.argmax(inter / np.maximum(union, 1))))
        packed_pred = int(perm[int(pred[i])])
        packed_quality_top = int(perm[int(np.argmax(legal["quality_scores"][i]))])
        delta = float(
            (candidate_jf[packed_pred] - base_jf).mean()
        )
        task = int(tid)
        rows.append(
            {
                "group_id": int(gid),
                "video": video,
                "exp_id": exp_id,
                "task": task,
                "task_frames": int(task_frames[tid]),
                "split": str(group["split"]),
                "fold": int(group["fold"]),
                "pred_branch": int(pred[i]),
                "packed_pred_branch": packed_pred,
                "margin": float(margin[i]),
                "identity_prob": float(probs[i, pred[i]]),
                "current_codes": codes,
                "current_all_base": bool(all(c == 0 for c in codes)),
                "current_same": bool(all(c == packed_pred for c in codes)),
                "base_jf": float(base_jf.mean()),
                "selected_branch_jf": float(candidate_jf[packed_pred].mean()),
                "delta": delta,
                "quality_top1_delta": float(
                    (candidate_jf[packed_quality_top] - base_jf).mean()
                ),
            }
        )
    # Select threshold only on val; test is evaluated once after freezing it.
    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in rows if r["split"] == "test"]
    thresholds = np.unique(
        np.r_[-np.inf, np.quantile(margin, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]), np.inf]
    )
    sweep = []
    for t in thresholds:
        stats_v = _policy_stats(val_rows, float(t), "margin")
        sweep.append({"threshold": float(t), **stats_v})
    # Conservative requirement on val: positive net and at least 5 triggers.
    viable = [
        x for x in sweep
        if x["triggered"] >= 5 and x["net_full_train529_macro"] > 0
    ]
    best = max(
        viable,
        key=lambda x: (x["net_full_train529_macro"], x["triggered"]),
    ) if viable else None
    chosen_t = float(best["threshold"]) if best is not None else float("inf")
    result = {
        "version": "p1_generalization_v2_identity_jf_replay",
        "threshold_selection": "val only; test never used",
        "skipped_not_in_train529": skipped_not_in_train529,
        "skipped_missing_position": skipped_missing_position,
        "val_sweep": sweep,
        "selected_threshold": chosen_t,
        "all_mixed": _policy_stats(rows, 0.0, "top1"),
        "all_mixed_val": _policy_stats(val_rows, 0.0, "top1"),
        "all_mixed_test": _policy_stats(test_rows, 0.0, "top1"),
        "margin_val": _policy_stats(val_rows, chosen_t, "margin"),
        "margin_test": _policy_stats(test_rows, chosen_t, "margin"),
        "base_only_val": _policy_stats(val_rows, 0.0, "base_only"),
        "base_only_test": _policy_stats(test_rows, 0.0, "base_only"),
    }
    (args.out_dir / "identity_jf_replay.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
