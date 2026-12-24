from __future__ import annotations

import os
from pathlib import Path


DOC_ROOT = Path(os.environ.get("SAMWISE_DOC_ROOT", "/mnt/data0/qiaomai/Documents"))
REPORTS_ROOT = DOC_ROOT / "reports"
DATASET = os.environ.get("SAMWISE_DATASET", "official_valid")
DATA_ROOT = Path(
    os.environ.get("SAMWISE_DATA_ROOT", str(DOC_ROOT / "data/MeViS_v1/valid"))
)
VALID_U_ROOT = DOC_ROOT / "data/MeViS_v1/valid_u"
TRAIN_ROOT = DOC_ROOT / "data/MeViS_v1/train"
SAMWISE_ROOT = DOC_ROOT / "code/SAMWISE"
PYTHON = DOC_ROOT / "envs/samwise/bin/python"
WEIGHTS = Path(
    os.environ.get(
        "SAMWISE_WEIGHTS", str(DOC_ROOT / "weights/samwise_mevis.pth")
    )
)
DINO_WEIGHTS = DOC_ROOT / "weights/dinov2_vits14_pretrain.pth"

OFFICIAL_ROOT = Path(
    os.environ.get(
        "OFFICIAL_VALID_ROOT",
        str(REPORTS_ROOT / "p1p2p3_official_valid_gpu3_v1"),
    )
)
CODE_ROOT = Path(__file__).resolve().parents[1]

P1_D16_ROOT = REPORTS_ROOT / "p1_d16_full793_v1"
P1_D17_FINAL_ROOT = REPORTS_ROOT / "p1_d17_final_v1"
P1_D17_FULL_ROOT = REPORTS_ROOT / "p1_d17_motion_guard_full793_v1"
P1_GENERALIZATION_ROOT = REPORTS_ROOT / "p1_generalization_guard_v1"
P1_SUPPORT_ROOT = REPORTS_ROOT / "p1_lite_v2_review"
P1_MULTI_ROOT = REPORTS_ROOT / "p1_k8_multi_v3"
P1_JOINT_ROOT = REPORTS_ROOT / "p1_k8_joint_v1"

P1_DISTILL_ROOT = REPORTS_ROOT / "p1_qwen_distill_v1"
P2_ROOT = REPORTS_ROOT / "p2_identity_metric_v1"
P2_CODE_ROOT = P2_ROOT / "code"

GPU_UUIDS = {
    2: "GPU-86cd7695-4b23-a223-3c35-81fd86531995",
    3: "GPU-9d3f20e4-686e-2b1b-399e-6277903fee92",
}
GPU_INDEX = int(os.environ.get("SAMWISE_GPU_INDEX", "2"))
if GPU_INDEX not in GPU_UUIDS:
    raise ValueError(f"unsupported GPU index: {GPU_INDEX}")
GPU_UUID = os.environ.get("SAMWISE_GPU_UUID", GPU_UUIDS[GPU_INDEX])

# Kept as aliases for the legacy import sites in this pipeline.
GPU2_UUID = GPU_UUID

EXPECTED_BY_DATASET = {
    "fresh70": {
        "videos": 70,
        "expressions": 70,
        "frames": 9583,
        "windows": 1227,
        "anchor_jobs": 3662,
    },
    "official_valid": {
        "videos": 140,
        "expressions": 2236,
        "frames": 138719,
        "windows": 18228,
        "anchor_jobs": 54176,
    },
    "davis": {
        "videos": 30,
        "expressions": 244,
        "frames": 15936,
        "windows": 2096,
        "anchor_jobs": 6184,
    },
    "ytvos": {
        "videos": 202,
        "expressions": 834,
        "frames": 22046,
        "windows": 3160,
        "anchor_jobs": 9442,
    },
}
EXPECTED = EXPECTED_BY_DATASET[DATASET]


def official_paths(version: str) -> dict[str, Path]:
    if version not in {"main", "queryfree"}:
        raise ValueError(version)
    root = OFFICIAL_ROOT / version
    return {
        "root": root,
        "p1": root / "p1",
        "p2": root / "p2",
        "submission": root / "submission",
        "logs": root / "logs",
    }


def add_frozen_paths(*extra: Path) -> None:
    import sys

    candidates = [
        *extra,
        CODE_ROOT,
        CODE_ROOT / "p1",
        P1_D16_ROOT,
        P1_D17_FINAL_ROOT,
        P1_GENERALIZATION_ROOT,
        P1_SUPPORT_ROOT,
        P1_MULTI_ROOT,
        P1_JOINT_ROOT,
        P1_DISTILL_ROOT,
        P2_ROOT,
        P2_CODE_ROOT,
        SAMWISE_ROOT,
        # Last resort only: top-level legacy files in Documents (for example
        # p1_lite.py) must not shadow the frozen report module versions.
        DOC_ROOT,
    ]
    for path in reversed(candidates):
        value = str(path)
        # PYTHONPATH may already contain these entries in the wrong order.
        # Move them so frozen report modules win over legacy Documents files.
        while value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)

