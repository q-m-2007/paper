#!/usr/bin/env python3
"""Compatibility wrapper: frozen CLIP extractor with an official valid split."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from common.gpu2 import assert_not_valid_u_or_train, require_gpu2
from common.paths import DATA_ROOT, add_frozen_paths


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    wrapper, remaining = parser.parse_known_args()
    assert_not_valid_u_or_train(wrapper.data_root)
    require_gpu2()
    add_frozen_paths()
    import qwen_distill_extract as extractor

    extractor.SPLITS["valid"] = wrapper.data_root
    sys.argv = [sys.argv[0], *remaining]
    extractor.main()


if __name__ == "__main__":
    main()

