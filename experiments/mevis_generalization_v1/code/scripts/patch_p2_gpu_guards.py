#!/usr/bin/env python3
"""Allow the frozen P2 feature extractors to use physical GPU2 or GPU3.

Only the legacy CUDA_VISIBLE_DEVICES environment guard is generalized.  No
model, feature, threshold, or data-processing code is changed.
"""
from __future__ import annotations

import argparse
from pathlib import Path


FILES = (
    "extract_branch_dino_features.py",
    "code/extract_k8_always_dino_raw_v1.py",
    "code/extract_k8_always_patch_memory_v1.py",
    "code/extract_k8_always_region_quality_v1.py",
    "code/extract_k8_always_clip_patch_features_v3.py",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/mnt/data0/qiaomai/Documents/reports/p2_identity_metric_v1"),
    )
    args = parser.parse_args()
    changed = []
    for rel in FILES:
        path = args.root / rel
        text = path.read_text()
        if 'os.environ.get("CUDA_VISIBLE_DEVICES") != "2"':
            patched = text.replace(
                'os.environ.get("CUDA_VISIBLE_DEVICES") != "2"',
                'os.environ.get("CUDA_VISIBLE_DEVICES") not in {"2", "3"}',
                1,
            )
            patched = patched.replace(
                'CUDA_VISIBLE_DEVICES must be \'2\'',
                "CUDA_VISIBLE_DEVICES must be '2' or '3'",
                1,
            )
        elif 'not in {"2", "3"}' in text:
            patched = text
        else:
            raise RuntimeError(f"unexpected GPU guard: {path}")
        if patched != text:
            backup = path.with_suffix(path.suffix + ".pre_cross_dataset_s3_v1")
            if not backup.exists():
                backup.write_text(text)
            path.write_text(patched)
            changed.append(str(path))
    print({"root": str(args.root), "changed": changed, "files": len(FILES)})


if __name__ == "__main__":
    main()
