#!/usr/bin/env python3
"""Extract language-free multi-instance SAM3 point-prompted tracks."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
import types
import uuid
from pathlib import Path

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import numpy as np
import torch
from PIL import Image


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
DATA_ROOT = DOC_ROOT / "data/MeViS_v1/train"
DEFAULT_TASKS = (
    DOC_ROOT / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
)
DEFAULT_SAM3_REPO = DOC_ROOT / "third_party/SAM3-DMS"
DEFAULT_CHECKPOINT = DOC_ROOT / "pretrained/sam3/sam3.pt"
DEFAULT_SAM2_WEIGHTS = DOC_ROOT / "pretrain/sam2_hiera_base_plus.pt"
TILE_FRACS = (
    (0.0, 0.0, 0.55, 0.55),
    (0.45, 0.0, 1.0, 0.55),
    (0.0, 0.45, 0.55, 1.0),
    (0.45, 0.45, 1.0, 1.0),
)


def install_legacy_import_shims(repo: Path) -> None:
    if importlib.util.find_spec("pkg_resources") is None:
        shim = types.ModuleType("pkg_resources")
        shim.resource_filename = (
            lambda package, relative: str(repo / package / relative)
        )
        sys.modules["pkg_resources"] = shim
    if importlib.util.find_spec("psutil") is None:
        shim = types.ModuleType("psutil")
        shim.pid_exists = lambda _pid: True
        sys.modules["psutil"] = shim


def unpack96(packed: np.ndarray) -> np.ndarray:
    packed = np.asarray(packed, dtype=np.uint8)
    if packed.shape[-2:] == (96, 12):
        reshaped = packed
    elif packed.shape[-1] == 1152:
        reshaped = packed.reshape(*packed.shape[:-1], 96, 12)
    else:
        raise ValueError(("unexpected packed shape", packed.shape))
    return np.unpackbits(
        reshaped, axis=-1, bitorder="big"
    )[..., :96].astype(bool)


def mask_to_96(mask) -> np.ndarray:
    if torch.is_tensor(mask):
        mask = mask.detach().cpu().numpy()
    mask = np.asarray(mask)
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask[0]
    return (
        cv2.resize(
            (mask > 0).astype(np.uint8),
            (96, 96),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
    )


def scalar(value, default: float = float("nan")) -> float:
    if value is None:
        return default
    if torch.is_tensor(value):
        value = value.detach().cpu().float().reshape(-1)
        return float(value[0].item()) if value.numel() else default
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    return float(array[0]) if array.size else default


def vector(value, dim: int) -> np.ndarray | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu().float().numpy()
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    return array if array.size == dim else None


def pooled_mask_memory(value) -> np.ndarray | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().float().cpu()
    else:
        value = torch.as_tensor(value, dtype=torch.float32)
    if value.ndim == 4:
        value = value.mean(dim=(-2, -1))
    elif value.ndim < 2:
        return None
    return value.reshape(-1).numpy().astype(np.float32)


def current_object_tokens(state: dict, frame_idx: int) -> dict:
    tokens = {}
    for tracker_state in state.get("tracker_inference_states", []):
        idx_to_id = tracker_state.get("obj_idx_to_id", {})
        per_object = tracker_state.get("output_dict_per_obj", {})
        for obj_idx, obj_id in idx_to_id.items():
            obj_output = per_object.get(
                obj_idx, per_object.get(int(obj_idx))
            )
            if obj_output is None:
                continue
            item = obj_output.get(
                "non_cond_frame_outputs", {}
            ).get(frame_idx)
            if item is None:
                item = obj_output.get(
                    "cond_frame_outputs", {}
                ).get(frame_idx)
            if item is None:
                continue
            pointer = vector(item.get("obj_ptr"), 256)
            if pointer is None:
                continue
            tokens[int(obj_id)] = {
                "obj_ptr": pointer,
                "maskmem_mean": pooled_mask_memory(
                    item.get("maskmem_features")
                ),
                "object_score_logit": scalar(
                    item.get("object_score_logits")
                ),
            }
    return tokens


def seed_points(
    task: dict,
    grid_per_side: int,
    max_objects: int,
    amg_points: list[list[float]] | None = None,
    amg_limit: int = 0,
    include_p1: bool = True,
) -> tuple[list[list[float]], list[str]]:
    points = []
    sources = []
    if include_p1:
        full = np.load(task["full_path"], allow_pickle=False)
        masks = unpack96(full["masks"][0])
        del full
        for branch in range(masks.shape[0]):
            mask = masks[branch]
            if not mask.any():
                continue
            distance = cv2.distanceTransform(
                mask.astype(np.uint8), cv2.DIST_L2, 5
            )
            y, x = np.unravel_index(
                int(np.argmax(distance)), distance.shape
            )
            point = [
                float((x + 0.5) / 96.0),
                float((y + 0.5) / 96.0),
            ]
            if all(
                (point[0] - existing[0]) ** 2
                + (point[1] - existing[1]) ** 2
                > 0.01 ** 2
                for existing in points
            ):
                points.append(point)
                sources.append(f"p1_branch_{branch}")

    if amg_points:
        for point in amg_points[:amg_limit]:
            if all(
                (point[0] - existing[0]) ** 2
                + (point[1] - existing[1]) ** 2
                > 0.01 ** 2
                for existing in points
            ):
                points.append(point)
                sources.append("sam2_amg")

    grid = np.linspace(0.12, 0.88, grid_per_side)
    for y in grid:
        for x in grid:
            point = [float(x), float(y)]
            if all(
                (point[0] - existing[0]) ** 2
                + (point[1] - existing[1]) ** 2
                > 0.03 ** 2
                for existing in points
            ):
                points.append(point)
                sources.append("grid")
    return points[:max_objects], sources[:max_objects]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument(
        "--video-root",
        type=Path,
        default=DATA_ROOT / "JPEGImages",
    )
    parser.add_argument("--sam3-repo", type=Path, default=DEFAULT_SAM3_REPO)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--task-indices", type=int, nargs="*")
    parser.add_argument(
        "--skip-task-indices",
        type=int,
        nargs="*",
        default=[],
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--max-objects", type=int, default=32)
    parser.add_argument("--grid-per-side", type=int, default=5)
    parser.add_argument("--amg-seeds", type=int, default=0)
    parser.add_argument(
        "--seed-mode",
        choices=("mixed", "pure_amg_grid"),
        default="mixed",
    )
    parser.add_argument(
        "--sam2-weights", type=Path, default=DEFAULT_SAM2_WEIGHTS
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)
    script_sha256 = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(args.tasks.read_text())
    if args.task_indices:
        selected_tasks = list(args.task_indices)
    else:
        selected_tasks = [
            index
            for index, task in enumerate(tasks)
            if task.get("fold") in {1, 2, 3, 4}
            and index not in set(args.skip_task_indices)
            and index % args.shard_count == args.shard_index
        ]
    install_legacy_import_shims(args.sam3_repo)
    sys.path.insert(0, str(args.sam3_repo))
    if os.environ.get("SAM3_CPU_CONNECTED_COMPONENTS", "0") == "1":
        from sam3.perflib import connected_components as cc_module

        cc_module.connected_components = (
            cc_module.connected_components_cpu
        )
    from sam3.model_builder import build_sam3_video_predictor

    predictor = build_sam3_video_predictor(
        gpus_to_use=[0],
        checkpoint_path=str(args.checkpoint),
        bpe_path=str(
            args.sam3_repo / "sam3/assets/bpe_simple_vocab_16e6.txt.gz"
        ),
    )
    predictor.async_loading_frames = True
    predictor.video_loader_type = "cv2"
    predictor.offload_video_to_cpu = True
    tracker = getattr(predictor.model, "tracker", None)
    if tracker is not None:
        max_obj_ptrs = int(
            os.environ.get("SAM3_MAX_OBJ_PTRS", "16")
        )
        tracker.max_obj_ptrs_in_encoder = max_obj_ptrs
        tracker.offload_output_to_cpu_for_eval = True
        tracker.trim_past_non_cond_mem_for_eval = (
            os.environ.get("SAM3_TRIM_MEMORY", "0") == "1"
        )
    original_max_objects = getattr(
        predictor.model, "max_num_objects", None
    )
    amg_generator = None
    if args.amg_seeds > 0:
        from sam2.automatic_mask_generator import (
            SAM2AutomaticMaskGenerator,
        )
        from sam2.build_sam import build_sam2

        sam2_model = build_sam2(
            "sam2_hiera_b+.yaml",
            str(args.sam2_weights),
            device="cuda:0",
        )
        amg_generator = SAM2AutomaticMaskGenerator(
            sam2_model,
            points_per_side=8,
            points_per_batch=64,
            pred_iou_thresh=0.5,
            stability_score_thresh=0.7,
            box_nms_thresh=0.7,
            output_mode="binary_mask",
            multimask_output=True,
        )
    meta_view = (
        json.loads(
            (DATA_ROOT / "meta_expressions.json").read_text()
        )["videos"]
        if amg_generator is not None
        else None
    )
    started = time.monotonic()
    for order, task_index in enumerate(selected_tasks, 1):
        task = tasks[task_index]
        video = str(task["video"])
        video_path = args.video_root / video
        output_path = args.out_dir / (
            f"task_{task_index:04d}_sam3_points.npz"
        )
        if output_path.exists():
            print(
                json.dumps(
                    {
                        "order": order,
                        "total": len(selected_tasks),
                        "task": task_index,
                        "skipped_existing": True,
                    }
                ),
                flush=True,
            )
            continue
        amg_points = []
        if amg_generator is not None:
            first_name = str(meta_view[video]["frames"][0])
            image = np.asarray(
                Image.open(
                    video_path / f"{first_name}.jpg"
                ).convert("RGB")
            )
            height, width = image.shape[:2]
            candidates = []
            for x0f, y0f, x1f, y1f in TILE_FRACS:
                x0 = int(round(x0f * width))
                y0 = int(round(y0f * height))
                x1 = int(round(x1f * width))
                y1 = int(round(y1f * height))
                crop = image[y0:y1, x0:x1]
                for row in amg_generator.generate(crop):
                    segmentation = row["segmentation"].astype(np.uint8)
                    if not segmentation.any():
                        continue
                    distance = cv2.distanceTransform(
                        segmentation, cv2.DIST_L2, 5
                    )
                    y, x = np.unravel_index(
                        int(np.argmax(distance)), distance.shape
                    )
                    point = [
                        float(
                            (
                                x0
                                + (x + 0.5)
                                * (x1 - x0)
                                / segmentation.shape[1]
                            )
                            / width
                        ),
                        float(
                            (
                                y0
                                + (y + 0.5)
                                * (y1 - y0)
                                / segmentation.shape[0]
                            )
                            / height
                        ),
                    ]
                    area_fraction = float(row["area"]) / (
                        height * width
                    )
                    candidates.append(
                        (
                            float(row["predicted_iou"]),
                            area_fraction,
                            point,
                        )
                    )
            small = sorted(
                [
                    row for row in candidates
                    if row[1] <= 0.03
                ],
                key=lambda row: (-row[0], row[1]),
            )
            large = sorted(
                candidates, key=lambda row: -row[0]
            )
            selected_amg_centers = []
            for _, area_fraction, point in (
                small[: args.amg_seeds // 2] + large
            ):
                if area_fraction > 0.5:
                    continue
                if all(
                    (point[0] - other[0]) ** 2
                    + (point[1] - other[1]) ** 2
                    > 0.01 ** 2
                    for other in selected_amg_centers
                ):
                    selected_amg_centers.append(point)
                    amg_points.append(point)
                if len(amg_points) >= args.amg_seeds:
                    break
        points, point_sources = seed_points(
            task,
            args.grid_per_side,
            args.max_objects,
            amg_points,
            args.amg_seeds,
            include_p1=args.seed_mode == "mixed",
        )
        session_id = f"point_gate0_{uuid.uuid4().hex}"
        started_session = False
        packed_masks = []
        frame_positions = []
        object_ids = []
        native_scores = []
        obj_ptrs = []
        maskmem_means = []
        object_score_logits = []
        emitted_records = 0
        missing_mask_frame_events = 0
        missing_token_events = 0
        try:
            predictor.handle_request(
                dict(
                    type="start_session",
                    resource_path=str(video_path),
                    session_id=session_id,
                    offload_video_to_cpu=True,
                )
            )
            started_session = True
            predictor.model.max_num_objects = int(args.max_objects)
            for obj_id, point in enumerate(points):
                predictor.handle_request(
                    dict(
                        type="add_prompt",
                        session_id=session_id,
                        frame_index=0,
                        points=[point],
                        point_labels=[1],
                        obj_id=obj_id,
                    )
                )
            request = dict(
                type="propagate_in_video",
                session_id=session_id,
                propagation_direction="forward",
                start_frame_index=0,
            )
            for response in predictor.handle_stream_request(request):
                frame_idx = int(response["frame_index"])
                outputs = response.get("outputs", {}) or {}
                ids = outputs.get("out_obj_ids", [])
                masks = outputs.get("out_binary_masks")
                scores = outputs.get("out_probs")
                if masks is None or len(ids) == 0:
                    missing_mask_frame_events += 1
                    continue
                state = predictor._get_session(session_id)["state"]
                tokens = current_object_tokens(state, frame_idx)
                if torch.is_tensor(ids):
                    ids = ids.detach().cpu().numpy()
                if torch.is_tensor(scores):
                    scores = scores.detach().cpu().numpy()
                ids = [
                    int(value)
                    for value in np.asarray(ids).reshape(-1).tolist()
                ]
                emitted_records += len(ids)
                if scores is None:
                    scores = [float("nan")] * len(ids)
                else:
                    scores = [
                        float(value)
                        for value in np.asarray(scores).reshape(-1).tolist()
                    ]
                for index, obj_id in enumerate(ids):
                    token = tokens.get(obj_id)
                    if token is None:
                        missing_token_events += 1
                        continue
                    mask96 = mask_to_96(masks[index])
                    memory = token["maskmem_mean"]
                    if memory is None or memory.size != 64:
                        memory = np.zeros(64, dtype=np.float32)
                    packed_masks.append(
                        np.packbits(mask96.reshape(-1))
                    )
                    frame_positions.append(frame_idx)
                    object_ids.append(obj_id)
                    native_scores.append(scores[index])
                    obj_ptrs.append(token["obj_ptr"])
                    maskmem_means.append(memory)
                    object_score_logits.append(
                        token["object_score_logit"]
                    )
        finally:
            if original_max_objects is not None:
                predictor.model.max_num_objects = original_max_objects
            if started_session:
                try:
                    predictor.handle_request(
                        dict(type="close_session", session_id=session_id)
                    )
                except Exception:
                    pass
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        tmp_path = output_path.with_name(
            "." + output_path.name + ".tmp.npz"
        )
        np.savez_compressed(
            tmp_path,
            packed_masks=np.stack(packed_masks, axis=0)
            if packed_masks
            else np.zeros((0, 1152), dtype=np.uint8),
            frame_pos=np.asarray(frame_positions, dtype=np.int16),
            obj_id=np.asarray(object_ids, dtype=np.int32),
            score=np.asarray(native_scores, dtype=np.float32),
            obj_ptr=np.stack(obj_ptrs, axis=0).astype(np.float16)
            if obj_ptrs
            else np.zeros((0, 256), dtype=np.float16),
            maskmem_mean=np.stack(
                maskmem_means, axis=0
            ).astype(np.float16)
            if maskmem_means
            else np.zeros((0, 64), dtype=np.float16),
            object_score_logit=np.asarray(
                object_score_logits, dtype=np.float32
            ),
            seed_points=np.asarray(points, dtype=np.float32),
            point_sources=np.asarray(point_sources),
            task=np.asarray(task_index, dtype=np.int32),
            config_seed_mode=np.asarray(args.seed_mode),
            config_max_objects=np.asarray(
                args.max_objects, dtype=np.int32
            ),
            config_grid_per_side=np.asarray(
                args.grid_per_side, dtype=np.int32
            ),
            config_amg_seeds=np.asarray(
                args.amg_seeds, dtype=np.int32
            ),
            config_max_obj_ptrs=np.asarray(
                tracker.max_obj_ptrs_in_encoder
                if tracker is not None
                else -1,
                dtype=np.int32,
            ),
            config_cuda_visible_devices=np.asarray(
                os.environ.get("CUDA_VISIBLE_DEVICES", "")
            ),
            config_cpu_connected_components=np.asarray(
                os.environ.get(
                    "SAM3_CPU_CONNECTED_COMPONENTS", "0"
                )
                == "1"
            ),
            config_trim_memory=np.asarray(
                os.environ.get("SAM3_TRIM_MEMORY", "0")
                == "1"
            ),
            config_expandable_segments=np.asarray(
                "expandable_segments:True"
                in os.environ.get(
                    "PYTORCH_CUDA_ALLOC_CONF", ""
                )
            ),
            config_script_sha256=np.asarray(script_sha256),
            audit_emitted_records=np.asarray(
                emitted_records, dtype=np.int64
            ),
            audit_saved_records=np.asarray(
                len(frame_positions), dtype=np.int64
            ),
            audit_missing_mask_frame_events=np.asarray(
                missing_mask_frame_events, dtype=np.int64
            ),
            audit_missing_token_events=np.asarray(
                missing_token_events, dtype=np.int64
            ),
        )
        os.replace(tmp_path, output_path)
        print(
            json.dumps(
                {
                    "order": order,
                    "total": len(selected_tasks),
                    "task": task_index,
                    "video": video,
                    "seed_points": len(points),
                    "records": len(frame_positions),
                    "objects": len(set(object_ids)),
                    "elapsed_s": time.monotonic() - started,
                }
            ),
            flush=True,
        )
    print(
        json.dumps(
            {
                "stage": "done",
                "tasks": len(selected_tasks),
                "out_dir": str(args.out_dir),
                "elapsed_s": time.monotonic() - started,
            }
        )
    )


if __name__ == "__main__":
    main()
