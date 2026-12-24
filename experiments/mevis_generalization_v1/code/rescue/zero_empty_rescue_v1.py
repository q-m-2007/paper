"""Frozen P3 Zero-Empty-Rescue-v1 inference rule.

This module is deterministic, training-free, and does not search thresholds.
It only acts when the upstream Final-v2 mask is empty; nonempty masks are
returned unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np


VERSION = "p3-zero-empty-rescue-v1"
IOU_THRESHOLD = 0.5
MIN_AREA_FRACTION = 0.001
BRANCH_ORDER = ("Base", "Fresh", "Box1", "Box2")


def _validate_branches(branches: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(branches, dtype=bool)
    if array.ndim != 3 or array.shape[0] != 4:
        raise ValueError(
            f"{name} branches must have shape (4, H, W), got {array.shape}"
        )
    return array


def _mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    union = int(np.count_nonzero(first | second))
    if union == 0:
        return 1.0
    inter = int(np.count_nonzero(first & second))
    return float(inter) / float(union)


def _box_pair_candidate(branches: np.ndarray) -> np.ndarray | None:
    box1 = branches[2]
    box2 = branches[3]
    if not bool(box1.any()) or not bool(box2.any()):
        return None
    if _mask_iou(box1, box2) < IOU_THRESHOLD:
        return None
    return box1 | box2


def _fresh_candidate(branches: np.ndarray) -> np.ndarray | None:
    fresh = branches[1]
    if not bool(fresh.any()):
        return None
    matched = []
    for box in (branches[2], branches[3]):
        if bool(box.any()) and _mask_iou(fresh, box) >= IOU_THRESHOLD:
            matched.append(box)
    if not matched:
        return None
    candidate = fresh.copy()
    for box in matched:
        candidate |= box
    return candidate


def _union_nonempty(
    first: np.ndarray | None,
    second: np.ndarray | None,
) -> np.ndarray | None:
    if first is None:
        return None if second is None else second.copy()
    if second is None:
        return first.copy()
    return first | second


def rescue_empty_frame(
    final_mask: np.ndarray,
    swint_branches: np.ndarray,
    swinb_branches: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply the frozen rescue rule to one native-resolution frame.

    Args:
        final_mask: Frozen upstream Final-v2 binary mask, shape (H, W).
        swint_branches: Swin-T native binary branches in order
            Base, Fresh, Box1, Box2.
        swinb_branches: Swin-B native binary branches in the same order.

    Returns:
        ``(output_mask, decision)``. Nonempty Final-v2 frames are always
        returned unchanged.
    """
    final = np.asarray(final_mask, dtype=bool)
    if final.ndim != 2:
        raise ValueError(f"final_mask must have shape (H, W), got {final.shape}")
    swint = _validate_branches(swint_branches, "Swin-T")
    swinb = _validate_branches(swinb_branches, "Swin-B")
    if swint.shape != swinb.shape or swint.shape[1:] != final.shape:
        raise ValueError(
            "final_mask, Swin-T, and Swin-B shapes must match"
        )

    if bool(final.any()):
        return final.copy(), {
            "version": VERSION,
            "rescued": False,
            "layer": None,
            "reason": "nonempty_final_untouched",
            "area_fraction": float(final.sum()) / float(final.size),
        }

    pair_t = _box_pair_candidate(swint)
    pair_b = _box_pair_candidate(swinb)
    pair = _union_nonempty(pair_t, pair_b)
    if pair is not None:
        area_fraction = float(pair.sum()) / float(pair.size)
        if area_fraction < MIN_AREA_FRACTION:
            return np.zeros_like(final), {
                "version": VERSION,
                "rescued": False,
                "layer": "cross_model_box_pair",
                "reason": "pair_rejected_tiny_area",
                "area_fraction": area_fraction,
            }
        return pair, {
            "version": VERSION,
            "rescued": True,
            "layer": "cross_model_box_pair",
            "reason": "cross_model_or_pair_consensus",
            "area_fraction": area_fraction,
        }

    fresh_t = _fresh_candidate(swint)
    fresh_b = _fresh_candidate(swinb)
    fresh = _union_nonempty(fresh_t, fresh_b)
    if fresh is None:
        return np.zeros_like(final), {
            "version": VERSION,
            "rescued": False,
            "layer": None,
            "reason": "no_consensus",
            "area_fraction": 0.0,
        }

    area_fraction = float(fresh.sum()) / float(fresh.size)
    if area_fraction < MIN_AREA_FRACTION:
        return np.zeros_like(final), {
            "version": VERSION,
            "rescued": False,
            "layer": "fresh_consensus",
            "reason": "fresh_rejected_tiny_area",
            "area_fraction": area_fraction,
        }
    return fresh, {
        "version": VERSION,
        "rescued": True,
        "layer": "fresh_consensus",
        "reason": "fresh_matches_at_least_one_box",
        "area_fraction": area_fraction,
    }


def rescue_from_rle(
    final_rle,
    swint_rle_row,
    swinb_rle_row,
    shape: tuple[int, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    """RLE convenience wrapper for the same frozen rule."""
    from pycocotools import mask as coco_mask

    def decode(row) -> np.ndarray:
        return np.asarray(
            coco_mask.decode(
                {
                    "size": (int(shape[0]), int(shape[1])),
                    "counts": bytes(row),
                }
            ),
            dtype=bool,
        )

    final_mask = decode(final_rle)
    swint = np.stack([decode(swint_rle_row[i]) for i in range(4)])
    swinb = np.stack([decode(swinb_rle_row[i]) for i in range(4)])
    return rescue_empty_frame(final_mask, swint, swinb)
