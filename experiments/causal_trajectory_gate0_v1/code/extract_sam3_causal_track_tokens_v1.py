#!/usr/bin/env python3
"""Extract strictly forward SAM3 masks and trained track identity tokens.

This is a Gate-0 data-construction script, not an online inference module.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import types
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch


DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
DATA_ROOT = DOC_ROOT / "data/MeViS_v1/train"
DEFAULT_TASKS = (
    DOC_ROOT / "reports/p1_rgle_v11/out/d17_baseline/tasks.json"
)
DEFAULT_SAM3_REPO = DOC_ROOT / "third_party/SAM3-DMS"
DEFAULT_CHECKPOINT = DOC_ROOT / "pretrained/sam3/sam3.pt"


def install_legacy_import_shims(repo: Path) -> None:
    """Bridge the existing samwise env to SAM3's legacy utility imports."""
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
    resized = cv2.resize(
        (mask > 0).astype(np.uint8),
        (96, 96),
        interpolation=cv2.INTER_NEAREST,
    )
    return resized > 0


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
    if array.size != dim:
        return None
    return array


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


def current_object_tokens(state: dict, frame_idx: int):
    tokens = {}
    for tracker_state in state.get("tracker_inference_states", []):
        idx_to_id = tracker_state.get("obj_idx_to_id", {})
        per_object = tracker_state.get("output_dict_per_obj", {})
        for obj_idx, obj_id in idx_to_id.items():
            obj_output = per_object.get(obj_idx)
            if obj_output is None:
                obj_output = per_object.get(int(obj_idx))
            if obj_output is None:
                continue
            item = obj_output.get("non_cond_frame_outputs", {}).get(
                frame_idx
            )
            if item is None:
                item = obj_output.get("cond_frame_outputs", {}).get(
                    frame_idx
                )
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--sam3-repo", type=Path, default=DEFAULT_SAM3_REPO)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, nargs="*", default=[1, 2, 3, 4])
    parser.add_argument("--task-indices", type=int, nargs="*")
    parser.add_argument("--max-tasks", type=int, default=0)
    parser.add_argument("--max-num-objects", type=int, default=24)
    args = parser.parse_args()

    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"2", "3"}:
        raise RuntimeError("CUDA_VISIBLE_DEVICES must be physical GPU 2 or 3")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.cuda.set_device(0)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks = json.loads(args.tasks.read_text())
    if args.task_indices:
        indices = sorted(set(int(x) for x in args.task_indices))
    else:
        selected_folds = set(int(x) for x in args.folds)
        indices = [
            index
            for index, task in enumerate(tasks)
            if task.get("fold") in selected_folds
        ]
    if args.max_tasks:
        indices = indices[: args.max_tasks]

    install_legacy_import_shims(args.sam3_repo)
    sys.path.insert(0, str(args.sam3_repo))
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
        tracker.offload_output_to_cpu_for_eval = True
        tracker.trim_past_non_cond_mem_for_eval = False
    original_max_objects = getattr(
        predictor.model, "max_num_objects", None
    )

    progress_path = args.out_dir / "extraction_progress.jsonl"
    summary_path = args.out_dir / "extraction_summary.json"
    completed = 0
    errors = []
    started = time.monotonic()

    for order, task_index in enumerate(indices, start=1):
        output_path = args.out_dir / f"task_{task_index:04d}_sam3_masks.npz"
        if output_path.exists():
            completed += 1
            continue
        task = tasks[task_index]
        video = str(task["video"])
        video_path = DATA_ROOT / "JPEGImages" / video
        category = str(
            task.get("target_prompt")
            or task.get("prompt")
            or task.get("exp")
            or ""
        ).strip()
        if not category:
            errors.append(
                {
                    "task": task_index,
                    "video": video,
                    "error": "empty_category",
                }
            )
            continue

        session_id = f"gate0_{uuid.uuid4().hex}"
        started_session = False
        packed_masks = []
        frame_positions = []
        object_ids = []
        native_scores = []
        obj_ptrs = []
        maskmem_means = []
        object_score_logits = []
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
            predictor.model.max_num_objects = int(args.max_num_objects)
            predictor.handle_request(
                dict(
                    type="add_prompt",
                    session_id=session_id,
                    frame_index=0,
                    text=category,
                )
            )
            request = dict(
                type="propagate_in_video",
                session_id=session_id,
                propagation_direction="forward",
            )
            for response in predictor.handle_stream_request(request):
                frame_idx = int(response["frame_index"])
                outputs = response.get("outputs", {}) or {}
                obj_ids = outputs.get("out_obj_ids", [])
                masks = outputs.get("out_binary_masks")
                scores = outputs.get("out_probs")
                if masks is None or len(obj_ids) == 0:
                    continue
                state = predictor._get_session(session_id)["state"]
                tokens = current_object_tokens(state, frame_idx)
                if torch.is_tensor(obj_ids):
                    obj_ids = obj_ids.detach().cpu().numpy()
                if torch.is_tensor(scores):
                    scores = scores.detach().cpu().numpy()
                obj_ids = [
                    int(x)
                    for x in np.asarray(obj_ids).reshape(-1).tolist()
                ]
                if scores is None:
                    scores = [float("nan")] * len(obj_ids)
                else:
                    scores = [
                        float(x)
                        for x in np.asarray(scores).reshape(-1).tolist()
                    ]
                for index, obj_id in enumerate(obj_ids):
                    token = tokens.get(obj_id)
                    if token is None:
                        continue
                    mask96 = mask_to_96(masks[index])
                    mem = token["maskmem_mean"]
                    if mem is None or mem.size != 64:
                        mem = np.zeros(64, dtype=np.float32)
                    packed_masks.append(
                        np.packbits(mask96.reshape(-1))
                    )
                    frame_positions.append(frame_idx)
                    object_ids.append(obj_id)
                    native_scores.append(scores[index])
                    obj_ptrs.append(token["obj_ptr"])
                    maskmem_means.append(mem)
                    object_score_logits.append(
                        token["object_score_logit"]
                    )
        except Exception as exc:
            errors.append(
                {
                    "task": task_index,
                    "video": video,
                    "error": f"{type(exc).__name__}: {exc}",
                }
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
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if packed_masks:
            tmp_path = args.out_dir / (
                f".task_{task_index:04d}_sam3_masks.tmp.npz"
            )
            np.savez_compressed(
                tmp_path,
                packed_masks=np.stack(packed_masks, axis=0),
                frame_pos=np.asarray(
                    frame_positions, dtype=np.int16
                ),
                obj_id=np.asarray(object_ids, dtype=np.int32),
                score=np.asarray(native_scores, dtype=np.float32),
                obj_ptr=np.stack(obj_ptrs, axis=0).astype(np.float16),
                maskmem_mean=np.stack(
                    maskmem_means, axis=0
                ).astype(np.float16),
                object_score_logit=np.asarray(
                    object_score_logits, dtype=np.float32
                ),
            )
            os.replace(tmp_path, output_path)
            completed += 1

        row = {
            "order": order,
            "total_selected": len(indices),
            "task": task_index,
            "video": video,
            "fold": task.get("fold"),
            "records": len(packed_masks),
            "elapsed_s": time.monotonic() - started,
        }
        with progress_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        summary = {
            "version": "sam3_causal_track_tokens_v1",
            "selected_tasks": len(indices),
            "completed_tasks": completed,
            "errors": errors[-50:],
            "error_count": len(errors),
            "elapsed_s": time.monotonic() - started,
            "protocol": {
                "prompt_frame": 0,
                "propagation": "forward_only",
                "max_num_objects": args.max_num_objects,
                "mask_resolution": 96,
                "obj_ptr_dim": 256,
                "maskmem_mean_dim": 64,
            },
        }
        summary_path.write_text(
            json.dumps(summary, indent=2) + "\n"
        )

    print(json.dumps({"stage": "done", **summary}, indent=2))


if __name__ == "__main__":
    main()
