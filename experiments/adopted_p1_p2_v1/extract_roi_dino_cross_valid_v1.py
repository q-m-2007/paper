#!/usr/bin/env python3
"""Run the frozen ROI-DINO extractor on DAVIS/YTVOS validation views."""
from __future__ import annotations

import sys
from pathlib import Path

DOC_ROOT = Path("/mnt/data0/qiaomai/Documents")
SELECTOR_CODE = DOC_ROOT / "reports/p1_candidate_selector_v1/code"
if str(SELECTOR_CODE) not in sys.path:
    sys.path.insert(0, str(SELECTOR_CODE))

import extract_roi_dino_v1 as roi  # noqa: E402

roi.METAS["davis_valid"] = (
    DOC_ROOT
    / "data/ref-davis/meta_expressions/valid/meta_expressions.json"
)
roi.JPEG_ROOTS["davis_valid"] = (
    DOC_ROOT / "data/ref-davis/valid/JPEGImages"
)
roi.METAS["ytvos_valid"] = (
    DOC_ROOT
    / "data/ref-youtube-vos-1fps/meta_expressions/valid/"
    "meta_expressions.json"
)
roi.JPEG_ROOTS["ytvos_valid"] = (
    DOC_ROOT / "data/ref-youtube-vos-1fps/valid/JPEGImages"
)

if __name__ == "__main__":
    roi.main()
