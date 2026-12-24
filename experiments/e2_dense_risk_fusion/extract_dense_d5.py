"""Extract E2 Dense and D5-action evidence from raw frozen model logits."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = ROOT / "reports"
R4 = REPORTS / "p3_r4_audit_v1/out/r4_train529_action_dataset.npz"
TASKS = (
    REPORTS
    / "p2_identity_metric_v1/k8_always_train529_v1/tasks/"
    "cache249_plus_extra200_plus_v3/tasks.json"
)
sys.path[:0] = [
    str(REPORTS / "f1_feature_diagnostic_v1/code"),
    str(REPORTS / "f1_stage_cplus_v1/code"),
    str(REPORTS / "p2_identity_metric_v1/code"),
]
import f1_stage_ab as ab  # noqa: E402


def unpack96(packed):
    return np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1)[
        ..., :96
    ].astype(bool)


def ring(mask: np.ndarray, k: int = 3) -> np.ndarray:
    kernel = np.ones((k, k), np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel) > 0


def region_stats_tensor(
    logits: torch.Tensor,
    region96: np.ndarray,
    p1_96: np.ndarray,
):
    """Dense (44), D5-action (44), and evidence-validity flags."""
    # logits: [4, H, W]
    _, h, w = logits.shape
    region = (
        F.interpolate(
            torch.from_numpy(region96.astype(np.float32))[None, None].cuda(),
            size=(h, w),
            mode="area",
        )[0, 0]
        > 0.5
    )
    p1 = (
        F.interpolate(
            torch.from_numpy(p1_96.astype(np.float32))[None, None].cuda(),
            size=(h, w),
            mode="area",
        )[0, 0]
        > 0.5
    )
    rg = torch.from_numpy(
        ring(region.cpu().numpy().astype(np.uint8), 3)
    ).cuda() & ~region & ~p1
    region_np = region.cpu().numpy().astype(np.uint8)
    boundary_np = (
        (region_np > 0)
        & ~(cv2.erode(region_np, np.ones((3, 3), np.uint8)) > 0)
    )
    boundary = torch.from_numpy(boundary_np).cuda()

    dense = []
    dense_valid = []
    d5 = []
    d5_valid = []
    for branch in range(4):
        lg = logits[branch].float()
        vals = lg[region]
        bg_vals = lg[rg]
        p1_vals = lg[p1]
        dense_valid.extend(
            [
                float(vals.numel() > 0),
                float(bg_vals.numel() > 0),
                float(p1_vals.numel() > 0),
            ]
        )
        if vals.numel() == 0:
            dense.extend([np.nan] * 11)
            d5.extend([np.nan] * 11)
            d5_valid.extend([0.0] * 11)
            continue
        sig = vals.sigmoid()
        ent = -(
            sig * sig.clamp_min(1e-6).log()
            + (1 - sig) * (1 - sig).clamp_min(1e-6).log()
        )
        probs = sig.cpu().numpy()
        p10, p50, p90 = np.quantile(probs, [0.1, 0.5, 0.9])
        topk = max(1, int(math.ceil(0.1 * len(probs))))
        top10 = float(np.sort(probs)[-topk:].mean())
        dense.extend(
            [
                float(sig.mean()),
                float(sig.std(unbiased=False)),
                float(p10),
                float(p50),
                float(p90),
                float(vals.mean()),
                float(ent.mean()),
                top10,
                float((sig > 0.3).float().mean()),
                float((sig > 0.5).float().mean()),
                float((sig > 0.7).float().mean()),
            ]
        )

        q_action = float(sig.mean())
        ent_action = float(ent.mean())
        if bg_vals.numel():
            bg_sig = bg_vals.sigmoid()
            q_bg = float(bg_sig.mean())
            ent_bg = float(
                (-(
                    bg_sig * bg_sig.clamp_min(1e-6).log()
                    + (1 - bg_sig) * (1 - bg_sig).clamp_min(1e-6).log()
                )).mean()
            )
        else:
            q_bg = np.nan
            ent_bg = np.nan
        if p1_vals.numel():
            q_ref = float(p1_vals.sigmoid().mean())
        else:
            q_ref = np.nan
        ref_valid = (
            np.isfinite(q_ref)
            and np.isfinite(q_bg)
            and abs(q_ref - q_bg) >= 1e-3
        )
        relative = (
            (q_action - q_bg) / (abs(q_ref - q_bg) + 1e-6)
            if ref_valid
            else np.nan
        )
        if boundary.any() and rg.any():
            boundary_contrast = float(
                lg[boundary].sigmoid().mean()
                - lg[rg].sigmoid().mean()
            )
        else:
            boundary_contrast = np.nan
        row = [
            q_action,
            q_bg,
            q_action - q_bg if np.isfinite(q_bg) else np.nan,
            relative,
            q_ref,
            q_action - q_ref if np.isfinite(q_ref) else np.nan,
            float(vals.mean()),
            ent_action - ent_bg if np.isfinite(ent_bg) else np.nan,
            float((sig < 0.3).float().mean()),
            float(sig.std(unbiased=False)),
            boundary_contrast,
        ]
        d5.extend(row)
        d5_valid.extend([float(np.isfinite(x)) for x in row])
    return (
        np.asarray(dense, np.float32),
        np.asarray(dense_valid, np.float32),
        np.asarray(d5, np.float32),
        np.asarray(d5_valid, np.float32),
    )


def dummy_stats():
    """Run one branch through the same kernel to avoid first-batch skew."""
    x = torch.zeros((4, 32, 32), device="cuda")
    m = np.zeros((96, 96), bool)
    m[32:64, 32:64] = True
    region_stats_tensor(x, m, np.zeros_like(m))


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents")
    )
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, default=2)
    args = ap.parse_args()
    physical = torch.cuda.current_device()
    import os

    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible not in {"2", "3"}:
        raise RuntimeError("use physical GPU2 or GPU3")

    tasks_all = json.loads(TASKS.read_text())
    manifest = json.loads(args.manifest.read_text())
    selected = [
        int(x["task_index"])
        for i, x in enumerate(manifest["tasks"])
        if i % args.shards == args.shard
    ]
    r4 = np.load(R4, allow_pickle=True)
    task_col = r4["task"].astype(np.int64)
    pos_col = r4["frame_pos"].astype(np.int64)
    action_by_task = {}
    for row in range(len(task_col)):
        ti = int(task_col[row])
        if ti in set(selected):
            action_by_task.setdefault(ti, {})[int(pos_col[row])] = row

    from collect_p1_lite_v2 import load_model

    with torch.serialization.safe_globals([argparse.Namespace]):
        model = load_model(ab.CHECKPOINT, "cuda")
    dummy_stats()
    out_rows = []
    dense_rows = []
    dense_valid_rows = []
    d5_rows = []
    d5_valid_rows = []
    started = time.monotonic()
    import collect

    for order, ti in enumerate(selected, start=1):
        task = dict(tasks_all[ti])
        clips, full, frames, dataset = ab.prepare_video_clips(model, task, 0)
        wanted = action_by_task.get(ti, {})
        if not wanted:
            continue
        for ci, clip in enumerate(clips):
            ids = list(range(ci * 8, ci * 8 + len(clip)))
            local_hits = [
                t for t, gid in enumerate(ids) if int(gid) in wanted
            ]
            target = dict(
                vid=str(task["video"]),
                eid=str(task["exp_id"]),
                frame_ids=ids,
                size=torch.as_tensor(clip.shape[-2:], device="cuda"),
            )
            if not local_hits:
                model([clip.cuda()], [str(task["expression"])], [target])
                continue
            collector = ab.FeatureHooks(model)
            collector.reset()
            collector.install()
            with collect.capture_backbone(model) as held:
                out = model([clip.cuda()], [str(task["expression"])], [target])
            backbone, = held
            boxes = ab.clip_boxes(full, ci * 8, len(clip))
            logits, _, _, _ = ab.decode_branches(
                model,
                backbone,
                out,
                boxes,
                collector,
                len(clip),
            )
            collector.remove()
            for local in local_hits:
                pos = int(ids[local])
                row = wanted[pos]
                p1 = unpack96(r4["original_p1_mask_packed"][row])
                post = unpack96(r4["post_action_mask_packed"][row])
                residual = post & ~p1
                if not residual.any():
                    raise RuntimeError(("empty actual action residual", ti, pos))
                lg = logits[local].cuda().float()
                if lg.ndim == 4:
                    lg = lg[:, 0]
                dense, dense_valid, d5, d5_valid = region_stats_tensor(
                    lg, residual, p1
                )
                out_rows.append(row)
                dense_rows.append(dense)
                dense_valid_rows.append(dense_valid)
                d5_rows.append(d5)
                d5_valid_rows.append(d5_valid)
        print(
            args.shard,
            order,
            len(selected),
            "rows",
            len(out_rows),
            "sec",
            round(time.monotonic() - started, 1),
            flush=True,
        )

    rows = np.asarray(out_rows, np.int32)
    dense = np.asarray(dense_rows, np.float32)
    dense_valid = np.asarray(dense_valid_rows, np.float32)
    d5 = np.asarray(d5_rows, np.float32)
    d5_valid = np.asarray(d5_valid_rows, np.float32)
    dense_names = [
        f"dense_b{b}:{name}"
        for b in range(4)
        for name in (
            "sig_mean",
            "sig_std",
            "sig_p10",
            "sig_p50",
            "sig_p90",
            "logit_mean",
            "entropy_mean",
            "sig_top10_mean",
            "frac_gt03",
            "frac_gt05",
            "frac_gt07",
        )
    ]
    dense_valid_names = [
        f"dense_valid_b{b}:{name}"
        for b in range(4)
        for name in ("action", "local_bg", "p1_ref")
    ]
    d5_names = [
        f"d5_b{b}:{name}"
        for b in range(4)
        for name in (
            "q_action",
            "q_bg",
            "action_minus_bg",
            "relative_action_bg_vs_ref",
            "q_ref",
            "action_minus_ref",
            "logit_action_mean",
            "entropy_action_minus_bg",
            "action_low_response_frac",
            "action_sig_std",
            "boundary_contrast",
        )
    ]
    d5_valid_names = [
        f"d5_valid_b{b}:{name}"
        for b in range(4)
        for name in (
            "q_action",
            "q_bg",
            "action_minus_bg",
            "relative",
            "q_ref",
            "action_minus_ref",
            "logit_mean",
            "entropy_diff",
            "low_response",
            "sig_std",
            "boundary_contrast",
        )
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        action_index=rows,
        task=r4["task"][rows].astype(np.int32),
        frame_pos=r4["frame_pos"][rows].astype(np.int32),
        video=r4["video"][rows].astype(str),
        category=r4["category"][rows].astype(np.int8),
        gain_apply=r4["gain_apply"][rows].astype(np.float32),
        gain_undo=r4["gain_undo"][rows].astype(np.float32),
        old_x=r4["features_before_action"][rows].astype(np.float32),
        old_names=r4["feature_names"].astype(str),
        dense=dense,
        dense_names=np.asarray(dense_names),
        dense_valid=dense_valid,
        dense_valid_names=np.asarray(dense_valid_names),
        d5=d5,
        d5_names=np.asarray(d5_names),
        d5_valid=d5_valid,
        d5_valid_names=np.asarray(d5_valid_names),
    )
    print(
        json.dumps(
            {
                "shard": args.shard,
                "tasks": len(selected),
                "rows": len(rows),
                "A": int((r4["category"][rows] == 0).sum()),
                "B": int((r4["category"][rows] == 1).sum()),
                "seconds": time.monotonic() - started,
                "peak_bytes": int(torch.cuda.max_memory_allocated()),
                "out": str(args.out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
