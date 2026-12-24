#!/usr/bin/env python3
"""Frozen proposal builder redirected from valid_u metadata to official valid."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common.gpu2 import assert_not_valid_u_or_train
from common.paths import DATA_ROOT, DOC_ROOT, add_frozen_paths


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    wrapper, remaining = parser.parse_known_args()
    assert_not_valid_u_or_train(wrapper.data_root)
    add_frozen_paths()
    import qwen_distill_proposals_build_v2 as builder

    redirect = (
        DOC_ROOT
        / "data/MeViS_v1/valid_u/meta_expressions.json"
    )
    original_read_text = Path.read_text
    target_text = (
        wrapper.data_root / "meta_expressions.json"
    ).read_text()

    def redirected_read_text(self: Path, *args, **kwargs):
        if self == redirect:
            return target_text
        return original_read_text(self, *args, **kwargs)

    Path.read_text = redirected_read_text
    sys.argv = [sys.argv[0], *remaining]
    try:
        builder.main()
    finally:
        Path.read_text = original_read_text


if __name__ == "__main__":
    main()
