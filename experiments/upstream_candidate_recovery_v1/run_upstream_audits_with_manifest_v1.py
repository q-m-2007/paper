#!/usr/bin/env python3
"""Run upstream audit modules against an explicit fold-completed manifest."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("full_audit_v2", "selectability_with_empty"),
        required=True,
    )
    known, passthrough = parser.parse_known_args()
    sys.argv = [sys.argv[0], *passthrough]

    if known.mode == "full_audit_v2":
        module = importlib.import_module(
            "audit_point_track_gate0_full_v2"
        )
        module.TASKS = known.manifest
        module.EXPECTED_TASK_COUNT = 529
        module.FOLDS = (0, 1, 2, 3, 4)
        module.main()
        return

    module = importlib.import_module(
        "audit_point_track_selectability_with_empty_v1"
    )
    module.TASKS = known.manifest
    module.EXPECTED_TASK_COUNT = 529
    module.FOLDS = (0, 1, 2, 3, 4)
    module.main()


if __name__ == "__main__":
    main()
