"""Frozen cross-dataset P1 policy selected without changing P1 itself."""
from __future__ import annotations

import numpy as np


VERSION = "p1-code2-only-v1"
ALLOWED_RAW_CODES = (2,)


def filter_raw_actions(raw: np.ndarray) -> np.ndarray:
    """Keep only Box1 raw actions and revert every other frame to Base."""
    raw = np.asarray(raw, dtype=np.int16)
    return np.where(
        np.isin(raw, ALLOWED_RAW_CODES), raw, np.int16(0)
    ).astype(np.int16)


def metadata() -> dict[str, object]:
    return {
        "version": VERSION,
        "allowed_raw_codes": list(ALLOWED_RAW_CODES),
        "p2_enabled": False,
        "zero_empty_rescue_enabled": False,
        "retraining": False,
        "model_or_weight_changes": False,
    }
