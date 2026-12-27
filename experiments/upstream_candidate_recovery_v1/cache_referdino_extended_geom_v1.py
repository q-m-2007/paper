#!/usr/bin/env python3
"""Extract extended temporal/boundary/box geometry for cached utility frames."""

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


REMOTE_RECOVERY = Path(
    "/mnt/data0/qiaomai/Documents/reports/upstream_candidate_recovery_v1"
)
sys.path.insert(0, str(REMOTE_RECOVERY))

import evaluate_referdino_p1_reference_joint_v1 as ev  # noqa: E402
import train_referdino_causal_finetune_v1 as base  # noqa: E402
import train_referdino_p1_reference_joint_v1 as joint  # noqa: E402


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=288)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    device = torch.device("cuda")
    tasks = json.loads(base.TASKS.read_text())
    meta = json.loads(base.META.read_text())["videos"]
    mask_dict = json.loads(base.MASK_DICT_PATH.read_text())
    p1_lookup = joint.build_p1_lookup()
    dataset = joint.P1CausalClipDataset(
        tasks, meta, mask_dict, args.resolution, p1_lookup
    )
    selected = [
        index
        for index, (tid, _) in enumerate(dataset.samples)
        if tid % args.shard_count == args.shard_index
    ]
    if args.limit > 0:
        selected = selected[: args.limit]
    runner = ev.build_model_and_runner(
        args.checkpoint, device, load_utility=False
    )
    geoms, tids, positions, folds = [], [], [], []
    seen = set()
    started = time.monotonic()
    for order, index in enumerate(selected, 1):
        images, target = dataset[index]
        tid, start = dataset.samples[index]
        task = tasks[tid]
        video = str(task["video"])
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
        inputs = runner.utility.build_inputs(
            runner.captured["mask_embeds"],
            runner.captured["mask_features"],
            outputs["pred_masks"][0],
            outputs["pred_logits"][0],
            outputs["pred_boxes"][0],
            target["p1_masks"].to(device),
            target["p1_valid"].to(device),
        )
        geom = inputs["query_geom"].detach().cpu().numpy()
        if geom.shape[-1] != 29:
            raise RuntimeError(("unexpected geom dim", geom.shape))
        for offset in range(8):
            pos = int(start + offset)
            key = (int(tid), pos)
            if key in seen:
                continue
            seen.add(key)
            geoms.append(geom[offset])
            tids.append(tid)
            positions.append(pos)
            folds.append(base.video_fold(video))
        if order == 1 or order % 20 == 0 or order == len(selected):
            print(
                json.dumps(
                    {
                        "stage": "geometry",
                        "clips_done": order,
                        "clips_total": len(selected),
                        "frames": len(tids),
                        "elapsed_s": round(
                            time.monotonic() - started, 1
                        ),
                    }
                ),
                flush=True,
            )
        del outputs, inputs
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"geom_{args.shard_index:02d}.npz"
    np.savez(
        output,
        query_geom=np.asarray(geoms, dtype=np.float32),
        global_tid=np.asarray(tids, dtype=np.int32),
        pos=np.asarray(positions, dtype=np.int32),
        fold=np.asarray(folds, dtype=np.int8),
    )
    print(
        json.dumps(
            {
                "stage": "geometry_done",
                "rows": len(tids),
                "output": str(output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
