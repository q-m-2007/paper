#!/usr/bin/env python3
"""Strictly causal clip-local AMG reseed with SAM3 point propagation.

Each task is partitioned into non-overlapping clips of at most eight frames.
SAM2 AMG is run only on the first frame of each clip. A fresh SAM3 session is
created over a temporary directory containing symlinks to that clip's frames
only, and propagation is forward-only within the session. Thus no frame from a
future clip is visible to the tracker.

The output uses global frame positions and globally unique tracklet ids.
``seed_points`` and ``point_sources`` are track-level arrays indexed directly
by ``obj_id``; ``clip_id`` and ``seed_frame_global`` are record-level arrays so
every emitted mask can be audited back to its clip and reseed frame.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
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
DEFAULT_TASKS = DOC_ROOT / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
DEFAULT_META = DATA_ROOT / "meta_expressions.json"
DEFAULT_SAM3_REPO = DOC_ROOT / "third_party/SAM3-DMS"
DEFAULT_CHECKPOINT = DOC_ROOT / "pretrained/sam3/sam3.pt"
DEFAULT_SAM2_WEIGHTS = DOC_ROOT / "pretrain/sam2_hiera_base_plus.pt"

TILE_FRACS = (
    (0.0, 0.0, 0.55, 0.55),
    (0.45, 0.0, 1.0, 0.55),
    (0.0, 0.45, 0.55, 1.0),
    (0.45, 0.45, 1.0, 1.0),
)
TILE_FRACS_9 = tuple(
    (x0, y0, min(1.0, x0 + 0.42), min(1.0, y0 + 0.42))
    for y0 in (0.0, 0.29, 0.58)
    for x0 in (0.0, 0.29, 0.58)
)

CLIP_SIZE = 8
MAX_OBJECTS = 48
AMG_SEEDS = 32
AMG_POINTS_PER_SIDE = 8
GRID_PER_SIDE = 3
MAX_OBJ_PTRS = 8
SEED_MODE = "pure_amg_grid_clip_reseed"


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


def validate_visible_gpu() -> str:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw:
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must be set by the outer launcher "
            "to exactly one authorized GPU among 1, 2, 3"
        )
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if len(parts) != 1:
        raise RuntimeError(
            "Expected exactly one visible GPU so logical cuda:0 maps "
            f"unambiguously; got CUDA_VISIBLE_DEVICES={raw!r}"
        )
    token = parts[0]
    if token.isdigit() and int(token) not in {1, 2, 3}:
        raise RuntimeError(
            "Only physical GPUs 1-3 are authorized; "
            f"got CUDA_VISIBLE_DEVICES={token!r}"
        )
    if token == "0":
        raise RuntimeError("GPU0 is reserved and is not authorized")
    return token


def select_amg_centers(
    amg_generator,
    image: np.ndarray,
    tile_fracs: tuple[tuple[float, float, float, float], ...],
    limit: int = AMG_SEEDS,
) -> tuple[list[list[float]], int]:
    """Select small-target-first AMG centers from the fixed tile layout."""
    height, width = image.shape[:2]
    candidates = []
    for x0f, y0f, x1f, y1f in tile_fracs:
        x0 = int(round(x0f * width))
        y0 = int(round(y0f * height))
        x1 = int(round(x1f * width))
        y1 = int(round(y1f * height))
        crop = image[y0:y1, x0:x1]
        for row in amg_generator.generate(crop):
            segmentation = np.asarray(
                row["segmentation"], dtype=np.uint8
            )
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
            # Kept identical to the existing point-track extractor for
            # comparability of the clip-reseed intervention.
            area_fraction = float(row["area"]) / (height * width)
            candidates.append(
                (
                    float(row["predicted_iou"]),
                    area_fraction,
                    point,
                )
            )
    small = sorted(
        [row for row in candidates if row[1] <= 0.03],
        key=lambda row: (-row[0], row[1]),
    )
    large = sorted(candidates, key=lambda row: -row[0])
    selected: list[list[float]] = []
    for _, area_fraction, point in small[: limit // 2] + large:
        if area_fraction > 0.5:
            continue
        if all(
            (point[0] - other[0]) ** 2
            + (point[1] - other[1]) ** 2
            > 0.01 ** 2
            for other in selected
        ):
            selected.append(point)
        if len(selected) >= limit:
            break
    return selected, len(candidates)


def make_seed_points(
    amg_points: list[list[float]],
) -> tuple[list[list[float]], list[str]]:
    points: list[list[float]] = []
    sources: list[str] = []
    for point in amg_points[:AMG_SEEDS]:
        if all(
            (point[0] - existing[0]) ** 2
            + (point[1] - existing[1]) ** 2
            > 0.01 ** 2
            for existing in points
        ):
            points.append(point)
            sources.append("sam2_amg")

    grid = np.linspace(0.12, 0.88, GRID_PER_SIDE)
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
    return points[:MAX_OBJECTS], sources[:MAX_OBJECTS]


def clip_plans(n_frames: int) -> list[tuple[int, int, int]]:
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")
    return [
        (start // CLIP_SIZE, start, min(start + CLIP_SIZE, n_frames))
        for start in range(0, n_frames, CLIP_SIZE)
    ]


def make_clip_symlink_dir(
    source_paths: list[Path],
    parent: Path | None = None,
) -> Path:
    if not 1 <= len(source_paths) <= CLIP_SIZE:
        raise ValueError(
            f"clip must contain 1..{CLIP_SIZE} frames, got {len(source_paths)}"
        )
    temp_dir = Path(
        tempfile.mkdtemp(
            prefix="sam3_clip_reseed_v1_",
            dir=str(parent) if parent is not None else None,
        )
    )
    try:
        for local_index, source in enumerate(source_paths):
            if not source.is_file():
                raise FileNotFoundError(source)
            target = temp_dir / f"{local_index:08d}.jpg"
            target.symlink_to(source.resolve())
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return temp_dir


def select_task_indices(
    tasks: list[dict],
    task_indices: list[int] | None,
    skip_task_indices: list[int],
    shard_index: int,
    shard_count: int,
) -> list[int]:
    if shard_count <= 0:
        raise ValueError("shard-count must be positive")
    if not 0 <= shard_index < shard_count:
        raise ValueError("shard-index must be in [0, shard-count)")
    if task_indices:
        selected = []
        for index in task_indices:
            if not 0 <= index < len(tasks):
                raise IndexError(
                    f"task index {index} outside [0, {len(tasks)})"
                )
            selected.append(index)
        return [
            index
            for position, index in enumerate(selected)
            if position % shard_count == shard_index
        ]
    skipped = set(skip_task_indices)
    return [
        index
        for index, task in enumerate(tasks)
        if task.get("fold") in {1, 2, 3, 4}
        and index not in skipped
        and index % shard_count == shard_index
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META)
    parser.add_argument(
        "--video-root",
        type=Path,
        default=DATA_ROOT / "JPEGImages",
    )
    parser.add_argument("--sam3-repo", type=Path, default=DEFAULT_SAM3_REPO)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--sam2-weights",
        type=Path,
        default=DEFAULT_SAM2_WEIGHTS,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-indices", type=int, nargs="*")
    parser.add_argument(
        "--skip-task-indices",
        type=int,
        nargs="*",
        default=[],
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Causal prefix audit only: truncate each video to this prefix.",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument(
        "--tile-layout",
        choices=("4", "9"),
        default="4",
    )
    args = parser.parse_args()

    visible_gpu = validate_visible_gpu()
    if os.environ.get("SAM3_MAX_OBJ_PTRS") not in {None, "", "8"}:
        raise RuntimeError(
            "This strict K=8 extractor requires SAM3_MAX_OBJ_PTRS unset or 8; "
            f"got {os.environ.get('SAM3_MAX_OBJ_PTRS')!r}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")

    # CUDA_VISIBLE_DEVICES is validated to contain exactly one authorized GPU,
    # so logical cuda:0 maps to that outer-selected physical device.
    torch.cuda.set_device(0)
    script_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(args.meta.read_text())["videos"]
    selected_tasks = select_task_indices(
        tasks,
        args.task_indices,
        args.skip_task_indices,
        args.shard_index,
        args.shard_count,
    )

    install_legacy_import_shims(args.sam3_repo)
    sys.path.insert(0, str(args.sam3_repo))
    if os.environ.get("SAM3_CPU_CONNECTED_COMPONENTS", "0") == "1":
        from sam3.perflib import connected_components as cc_module

        cc_module.connected_components = cc_module.connected_components_cpu

    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2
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
    if tracker is None:
        raise RuntimeError(
            "SAM3 tracker is unavailable; cannot enforce K=8 object pointers"
        )
    tracker.max_obj_ptrs_in_encoder = MAX_OBJ_PTRS
    if int(tracker.max_obj_ptrs_in_encoder) != MAX_OBJ_PTRS:
        raise RuntimeError(
            "Failed to enforce SAM3_MAX_OBJ_PTRS=8: "
            f"got {tracker.max_obj_ptrs_in_encoder!r}"
        )
    tracker.offload_output_to_cpu_for_eval = True
    tracker.trim_past_non_cond_mem_for_eval = (
        os.environ.get("SAM3_TRIM_MEMORY", "0") == "1"
    )
    original_max_objects = getattr(predictor.model, "max_num_objects", None)
    tile_fracs = TILE_FRACS if args.tile_layout == "4" else TILE_FRACS_9

    sam2_model = build_sam2(
        "sam2_hiera_b+.yaml",
        str(args.sam2_weights),
        device="cuda:0",
    )
    amg_generator = SAM2AutomaticMaskGenerator(
        sam2_model,
        points_per_side=AMG_POINTS_PER_SIDE,
        points_per_batch=64,
        pred_iou_thresh=0.5,
        stability_score_thresh=0.7,
        box_nms_thresh=0.7,
        output_mode="binary_mask",
        multimask_output=True,
    )

    started = time.monotonic()
    for order, task_index in enumerate(selected_tasks, 1):
        task = tasks[task_index]
        video = str(task["video"])
        n_frames = int(task["frames"])
        frame_names = [str(name) for name in meta[video]["frames"]]
        if len(frame_names) != n_frames:
            raise RuntimeError(
                f"task {task_index}: task frames={n_frames} but "
                f"meta has {len(frame_names)}"
            )
        if args.max_frames > 0:
            n_frames = min(n_frames, int(args.max_frames))
            frame_names = frame_names[:n_frames]
        if not frame_names:
            raise RuntimeError(f"task {task_index}: no frames")

        output_path = args.output_dir / (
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

        video_path = args.video_root / video
        source_paths = [
            video_path / f"{name}.jpg" for name in frame_names
        ]
        missing_sources = [
            str(path) for path in source_paths if not path.is_file()
        ]
        if missing_sources:
            raise FileNotFoundError(
                f"task {task_index}: missing {len(missing_sources)} / "
                f"{len(source_paths)} source frames; first={missing_sources[0]}"
            )

        plans = clip_plans(n_frames)
        packed_masks: list[np.ndarray] = []
        frame_positions: list[int] = []
        object_ids: list[int] = []
        record_clip_ids: list[int] = []
        record_seed_frames: list[int] = []
        native_scores: list[float] = []
        obj_ptrs: list[np.ndarray] = []
        maskmem_means: list[np.ndarray] = []
        object_score_logits: list[float] = []

        track_seed_points: list[list[float]] = []
        track_point_sources: list[str] = []
        track_clip_ids: list[int] = []
        track_seed_frames_global: list[int] = []

        clip_starts: list[int] = []
        clip_ends: list[int] = []
        clip_seed_counts: list[int] = []
        clip_amg_raw_counts: list[int] = []
        clip_amg_selected_counts: list[int] = []

        emitted_records = 0
        missing_mask_frame_events = 0
        missing_token_events = 0
        missing_maskmem_events = 0
        zero_mask_records = 0
        future_clip_violations = 0
        seen_record_keys: set[tuple[int, int]] = set()

        for clip_id, clip_start, clip_end in plans:
            local_source_paths = source_paths[clip_start:clip_end]
            clip_len = clip_end - clip_start
            with Image.open(local_source_paths[0]) as clip_image_handle:
                clip_image = np.asarray(
                    clip_image_handle.convert("RGB")
                )
            amg_centers, amg_raw_count = select_amg_centers(
                amg_generator, clip_image, tile_fracs
            )
            local_points, local_sources = make_seed_points(amg_centers)
            if not local_points:
                raise RuntimeError(
                    f"task {task_index} clip {clip_id}: no seed points"
                )

            track_base = len(track_seed_points)
            track_seed_points.extend(local_points)
            track_point_sources.extend(local_sources)
            track_clip_ids.extend([clip_id] * len(local_points))
            track_seed_frames_global.extend(
                [clip_start] * len(local_points)
            )
            clip_starts.append(clip_start)
            clip_ends.append(clip_end)
            clip_seed_counts.append(len(local_points))
            clip_amg_raw_counts.append(amg_raw_count)
            clip_amg_selected_counts.append(len(amg_centers))

            clip_dir = make_clip_symlink_dir(local_source_paths)
            session_id = f"clip_reseed_{uuid.uuid4().hex}"
            started_session = False
            try:
                predictor.handle_request(
                    dict(
                        type="start_session",
                        resource_path=str(clip_dir),
                        session_id=session_id,
                        offload_video_to_cpu=True,
                    )
                )
                started_session = True
                predictor.model.max_num_objects = MAX_OBJECTS
                for local_obj_id, point in enumerate(local_points):
                    predictor.handle_request(
                        dict(
                            type="add_prompt",
                            session_id=session_id,
                            frame_index=0,
                            points=[point],
                            point_labels=[1],
                            obj_id=local_obj_id,
                        )
                    )
                request = dict(
                    type="propagate_in_video",
                    session_id=session_id,
                    propagation_direction="forward",
                    start_frame_index=0,
                )
                for response in predictor.handle_stream_request(request):
                    local_frame_idx = int(response["frame_index"])
                    if not 0 <= local_frame_idx < clip_len:
                        future_clip_violations += 1
                        raise RuntimeError(
                            f"task {task_index} clip {clip_id}: SAM3 emitted "
                            f"out-of-clip frame {local_frame_idx} for clip "
                            f"length {clip_len}"
                        )
                    global_frame_idx = clip_start + local_frame_idx
                    outputs = response.get("outputs", {}) or {}
                    ids = outputs.get("out_obj_ids", [])
                    masks = outputs.get("out_binary_masks")
                    scores = outputs.get("out_probs")
                    if masks is None or len(ids) == 0:
                        missing_mask_frame_events += 1
                        continue
                    state = predictor._get_session(session_id)["state"]
                    tokens = current_object_tokens(
                        state, local_frame_idx
                    )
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
                    for index, local_obj_id in enumerate(ids):
                        if not 0 <= local_obj_id < len(local_points):
                            raise RuntimeError(
                                f"task {task_index} clip {clip_id}: unexpected "
                                f"local obj_id={local_obj_id}"
                            )
                        token = tokens.get(local_obj_id)
                        if token is None:
                            missing_token_events += 1
                            continue
                        global_obj_id = track_base + local_obj_id
                        record_key = (global_frame_idx, global_obj_id)
                        if record_key in seen_record_keys:
                            raise RuntimeError(
                                f"task {task_index}: duplicate record key "
                                f"{record_key}"
                            )
                        seen_record_keys.add(record_key)
                        mask96 = mask_to_96(masks[index])
                        if not mask96.any():
                            zero_mask_records += 1
                        memory = token["maskmem_mean"]
                        if memory is None or memory.size != 64:
                            missing_maskmem_events += 1
                            memory = np.zeros(64, dtype=np.float32)
                        packed_masks.append(
                            np.packbits(mask96.reshape(-1))
                        )
                        frame_positions.append(global_frame_idx)
                        object_ids.append(global_obj_id)
                        record_clip_ids.append(clip_id)
                        record_seed_frames.append(clip_start)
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
                            dict(
                                type="close_session",
                                session_id=session_id,
                            )
                        )
                    except Exception:
                        pass
                shutil.rmtree(clip_dir, ignore_errors=True)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if future_clip_violations != 0:
            raise RuntimeError(
                f"task {task_index}: future_clip_violations="
                f"{future_clip_violations}"
            )
        expected_seed_frame_slots = int(
            sum(
                seed_count * (end - start)
                for seed_count, start, end in zip(
                    clip_seed_counts, clip_starts, clip_ends
                )
            )
        )
        tmp_path = output_path.with_name(
            "." + output_path.name + ".tmp.npz"
        )
        np.savez_compressed(
            tmp_path,
            packed_masks=np.stack(packed_masks, axis=0)
            if packed_masks
            else np.zeros((0, 1152), dtype=np.uint8),
            frame_pos=np.asarray(frame_positions, dtype=np.int32),
            obj_id=np.asarray(object_ids, dtype=np.int32),
            clip_id=np.asarray(record_clip_ids, dtype=np.int32),
            seed_frame_global=np.asarray(
                record_seed_frames, dtype=np.int32
            ),
            score=np.asarray(native_scores, dtype=np.float32),
            obj_ptr=np.stack(obj_ptrs, axis=0).astype(np.float16)
            if obj_ptrs
            else np.zeros((0, 256), dtype=np.float16),
            maskmem_mean=np.stack(maskmem_means, axis=0).astype(np.float16)
            if maskmem_means
            else np.zeros((0, 64), dtype=np.float16),
            object_score_logit=np.asarray(
                object_score_logits, dtype=np.float32
            ),
            seed_points=np.asarray(
                track_seed_points, dtype=np.float32
            ).reshape(-1, 2),
            point_sources=np.asarray(track_point_sources),
            track_clip_id=np.asarray(track_clip_ids, dtype=np.int32),
            track_seed_frame_global=np.asarray(
                track_seed_frames_global, dtype=np.int32
            ),
            clip_starts=np.asarray(clip_starts, dtype=np.int32),
            clip_ends=np.asarray(clip_ends, dtype=np.int32),
            clip_seed_counts=np.asarray(
                clip_seed_counts, dtype=np.int32
            ),
            clip_amg_raw_counts=np.asarray(
                clip_amg_raw_counts, dtype=np.int32
            ),
            clip_amg_selected_counts=np.asarray(
                clip_amg_selected_counts, dtype=np.int32
            ),
            task=np.asarray(task_index, dtype=np.int32),
            config_seed_mode=np.asarray(SEED_MODE),
            config_clip_size=np.asarray(CLIP_SIZE, dtype=np.int32),
            config_max_objects=np.asarray(
                MAX_OBJECTS, dtype=np.int32
            ),
            config_amg_seeds=np.asarray(AMG_SEEDS, dtype=np.int32),
            config_amg_points_per_side=np.asarray(
                AMG_POINTS_PER_SIDE, dtype=np.int32
            ),
            config_amg_tiles=np.asarray(
                len(tile_fracs), dtype=np.int32
            ),
            config_grid_per_side=np.asarray(
                GRID_PER_SIDE, dtype=np.int32
            ),
            config_max_obj_ptrs=np.asarray(
                tracker.max_obj_ptrs_in_encoder,
                dtype=np.int32,
            ),
            config_cuda_visible_devices=np.asarray(visible_gpu),
            config_cpu_connected_components=np.asarray(
                os.environ.get(
                    "SAM3_CPU_CONNECTED_COMPONENTS", "0"
                )
                == "1"
            ),
            config_trim_memory=np.asarray(
                os.environ.get("SAM3_TRIM_MEMORY", "0") == "1"
            ),
            config_expandable_segments=np.asarray(
                "expandable_segments:True"
                in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
            ),
            config_script_sha256=np.asarray(script_sha256),
            audit_num_frames=np.asarray(n_frames, dtype=np.int32),
            audit_clip_count=np.asarray(len(plans), dtype=np.int32),
            audit_tracklet_count=np.asarray(
                len(track_seed_points), dtype=np.int32
            ),
            audit_expected_seed_frame_slots=np.asarray(
                expected_seed_frame_slots, dtype=np.int64
            ),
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
            audit_missing_maskmem_events=np.asarray(
                missing_maskmem_events, dtype=np.int64
            ),
            audit_zero_mask_records=np.asarray(
                zero_mask_records, dtype=np.int64
            ),
            audit_future_clip_violations=np.asarray(
                future_clip_violations, dtype=np.int64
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
                    "clips": len(plans),
                    "tracklets": len(track_seed_points),
                    "records": len(frame_positions),
                    "objects": len(set(object_ids)),
                    "future_clip_violations": future_clip_violations,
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
                "output_dir": str(args.output_dir),
                "elapsed_s": time.monotonic() - started,
            }
        )
    )


if __name__ == "__main__":
    main()
