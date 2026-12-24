from __future__ import annotations

import os
import subprocess
from pathlib import Path

from common.paths import GPU_INDEX, GPU_UUID


def nvidia_uuid(index: int = 2) -> str:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    return out


def require_gpu2() -> None:
    """Require the selected GPU (legacy name used by frozen stage wrappers)."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if env not in {str(GPU_INDEX), GPU_UUID}:
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES must be '{GPU_INDEX}' or '{GPU_UUID}', "
            f"got {env!r}"
        )
    actual = nvidia_uuid(GPU_INDEX)
    if actual != GPU_UUID:
        raise RuntimeError(
            f"physical GPU{GPU_INDEX} UUID mismatch: {actual} != {GPU_UUID}"
        )


def should_require_gpu2(flag: bool = True) -> None:
    if flag:
        require_gpu2()


def assert_not_valid_u_or_train(path: Path) -> None:
    resolved = Path(path).resolve()
    if resolved.name in {"valid_u", "train"}:
        raise ValueError(f"official valid pipeline refuses dataset root {resolved}")

