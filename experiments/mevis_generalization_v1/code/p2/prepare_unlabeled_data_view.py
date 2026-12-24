#!/usr/bin/env python3
"""Create a minimal unlabeled data view for frozen feature extractors.

Some frozen P2 feature scripts optionally log GT-derived diagnostic arrays.
For official valid there is no GT. This view links only RGB images and
expression metadata, plus an explicitly empty mask_dict.json, so those
diagnostic arrays are empty and cannot affect model inputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common.gpu2 import assert_not_valid_u_or_train
from common.paths import DATA_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert_not_valid_u_or_train(args.data_root)
    if (args.data_root / "mask_dict.json").exists():
        raise RuntimeError("source official valid unexpectedly has GT")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in ("JPEGImages", "meta_expressions.json"):
        target = args.out / name
        source = (args.data_root / name).resolve()
        if target.is_symlink() or target.exists():
            if target.resolve() != source:
                raise RuntimeError(("path already exists", target))
        else:
            target.symlink_to(source)
    mask_path = args.out / "mask_dict.json"
    mask_path.write_text("{}\n")
    print(args.out)


if __name__ == "__main__":
    main()

