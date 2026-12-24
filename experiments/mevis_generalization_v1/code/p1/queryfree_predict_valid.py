#!/usr/bin/env python3
"""Run frozen Query-free P1 inference (student anchors; no online Qwen)."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import joblib
import numpy as np
import torch

from common.gpu2 import assert_not_valid_u_or_train
from common.paths import P1_D17_FINAL_ROOT, add_frozen_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--guard-dir", type=Path, default=P1_D17_FINAL_ROOT
    )
    args = parser.parse_args()
    assert_not_valid_u_or_train(args.data_root)
    os.environ["OFFICIAL_WORK_DIR"] = str(args.work_dir)
    os.environ["OFFICIAL_DATA_ROOT"] = str(args.data_root)
    os.environ["OFFICIAL_REPORTS_ROOT"] = str(
        Path("/mnt/data0/qiaomai/Documents/reports")
    )
    add_frozen_paths()
    import runtime as rt

    torch.set_num_threads(4)
    x = dict(np.load(args.work_dir / "packed.npz"))
    tasks = json.loads(
        (args.work_dir / "tasks.json").read_text()
    )
    models = joblib.load(args.models)

    # Query-free ablation: replace Qwen verification and instance marking.
    x["X"][:, :, 162:165] = 0
    e = rt.evidence(x)
    edge = np.load(args.work_dir / "edge.npz")["edge"]
    desc = rt.descriptor(e, x, edge)
    i, c = np.where((e.ids >= 0).any(1))
    pred = np.zeros((*e.ids.shape[::2], 2))
    pred[i, c] = models["quality"].predict(desc[i, c])

    @torch.no_grad()
    def run(key):
        mu, sd, nets = models[key]
        u = ((x["X"] - mu) / sd).clip(-5, 5)
        bias = np.broadcast_to(u[:, :1], u.shape)
        tensor = torch.tensor(
            np.concatenate([u, bias, u - bias], 2),
            dtype=torch.float32,
        )
        probabilities = np.stack(
            [
                net(tensor).squeeze(-1).sigmoid().numpy()
                for net in nets
            ]
        )
        top, scores, comp = rt.competition(x, probabilities)
        risk = models[key + "_robust"].predict(comp)
        eligible = (
            x["fraction"][np.arange(len(top)), top] > 0
        )
        if key == "ctrl":
            return top, eligible & (
                (risk[:, 0] - risk[:, 1]) > models["threshold"]
            )
        b2 = models["b2"].predict(comp)
        y = rt.d4desc(x, probabilities, b2, risk)
        return top, (
            eligible
            & (b2[:, 0] > b2[:, 1])
            & (risk[:, 0] > risk[:, 1])
            & (models["A"].predict(y) < 0.5)
            & (models["B"].predict(y)[:, 0] < 0.5)
        )

    old, orig = run("ctrl")
    top, d4 = run("JF0")
    acts = rt.upstream(
        e, old, top, orig, d4 & ~orig, pred
    )

    valid = (x["rep"] >= 0).any(1)
    raw = np.where(
        valid[None],
        np.zeros((2, *valid.shape), dtype=np.float32),
        -100.0,
    )
    center = raw - raw.max(-1, keepdims=True)
    feat = np.zeros((*valid.shape, 8))
    feat[..., 2] = center.mean(0).clip(-6, 0) / 3
    feat[..., 3] = np.abs(center[0] - center[1]).clip(0, 6) / 3
    for base_index in range(0, len(valid), 32):
        sl = slice(base_index, base_index + 32)
        masks = np.unpackbits(
            x["masks"][sl], axis=-1
        ).astype(bool)
        feat[sl, :, 0], feat[sl, :, 1] = rt.spatial(
            masks, x["rep"][sl], x["loc"][sl], masks[:, :, 1]
        )
        for local, (task_idx, _k, _n) in enumerate(
            x["meta"][sl]
        ):
            if valid[base_index + local].sum() >= 2 and not rt.group(
                tasks[task_idx]
            ):
                feat[base_index + local, :, 4:] = rt.relation(
                    tasks[task_idx]["expression"],
                    masks[local],
                    x["rep"][base_index + local],
                )
    scores = {
        "first": np.where(valid, raw[0], -1e4),
        "rotated": np.where(valid, raw[1], -1e4),
        "symmetric": np.where(
            valid,
            feat
            @ np.load(args.work_dir / "weights.npz")["symmetric"],
            -1e4,
        ),
    }
    acts = rt.downstream(x, tasks, acts, pred, scores)
    from identity_support_guard import apply_identity_support_guard

    identity_support = apply_identity_support_guard(
        acts,
        x["meta"],
        x["order"],
        pred,
        x["quality"],
        e.win,
        active=os.environ.get("P1_IDENTITY_SUPPORT_ACTIVE") == "1",
    )
    acts["combined"] = identity_support["actions"]
    identity_support_veto = identity_support["veto"]

    spec = importlib.util.spec_from_file_location(
        "motion_guard_official",
        args.guard_dir / "motion_guard.py",
    )
    guard_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard_module)
    mz = np.load(args.motion, allow_pickle=True)
    flow = mz["flow"]
    if flow.shape[:2] != (len(x["meta"]), 4):
        raise ValueError(("flow shape mismatch", flow.shape))
    from motion_calibration import calibrate_motion_flow

    if (
        os.environ.get("P1_FLOW_STEP_CALIBRATION") == "1"
        and not bool(mz.get("frame_step_calibrated", False))
    ):
        video_meta = json.loads(
            (args.data_root / "meta_expressions.json").read_text()
        )["videos"]
        flow, _motion_calibration = calibrate_motion_flow(
            flow, x["meta"], tasks, video_meta
        )
    areas = guard_module.branch_area_mean(
        x["masks"], x["meta"]
    )
    guarded, _bad = guard_module.apply_d16_guard(
        acts,
        flow,
        x["meta"],
        tasks,
        areas=areas,
    )
    acts["D16_unguarded"] = acts["combined"].copy()
    acts["combined"] = guarded
    final = acts["combined"]
    acts["raw_frame"] = np.where(
        acts["frame"] < 4,
        rt.gather(x["order"], np.minimum(acts["frame"], 3)),
        acts["frame"],
    )
    acts["identity_support_veto"] = identity_support_veto.astype(np.uint8)
    raw_final = np.where(
        final < 4,
        rt.gather(x["order"], np.minimum(final, 3)),
        final,
    )
    if not np.array_equal(raw_final > 0, final > 0):
        raise ValueError("raw-code support mismatch")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            **acts,
            raw=raw_final,
            keys=x["keys"],
            meta=x["meta"],
        )
    tmp.replace(args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.out.with_suffix(".sha256").write_text(
        f"{digest}  {args.out.name}\n"
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "sha256": digest,
                "ablate": ["mark", "verify"],
                "d17_windows": int((final > 0).any(1).sum()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
