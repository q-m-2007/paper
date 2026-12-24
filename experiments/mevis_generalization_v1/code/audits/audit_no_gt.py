#!/usr/bin/env python3
"""Static and input audit for the official valid inference entrypoints."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from common.paths import (
    CODE_ROOT,
    DATA_ROOT,
    P2_ROOT,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--official-root", type=Path, required=True)
    args = parser.parse_args()

    if (args.data_root / "mask_dict.json").exists():
        raise RuntimeError("official valid unexpectedly has mask_dict.json")
    view = args.official_root / "unlabeled_data_view"
    if view.exists():
        text = (view / "mask_dict.json").read_text().strip()
        if text != "{}":
            raise RuntimeError("unlabeled data view must contain empty JSON")

    # The active pipeline must not call the frozen GT-leaking Track-Bank
    # selector or the GT-dependent evaluation scripts.
    forbidden = (
        "track_bank_selector_v1_model.joblib",
        "valid793",
        "valid_u/mask_dict.json",
        "run_p3_residual.sh",
        "infer_v8_valid.py",
        "predict_ccmf_valid.py",
        "build_ccmf_candidates_valid.py",
        "track_bank_actions.npz",
        "feature_views_ccmf",
        "--ccmf",
    )
    allowed_diagnostic_files = {
        path.resolve()
        for path in (CODE_ROOT / "audits").glob("*.py")
    }
    hits = []
    for path in CODE_ROOT.rglob("*"):
        if not path.is_file() or path.suffix not in {".py", ".sh"}:
            continue
        if path.resolve() in allowed_diagnostic_files:
            continue
        text = path.read_text(errors="ignore")
        for needle in forbidden:
            if needle in text:
                hits.append((str(path.relative_to(CODE_ROOT)), needle))
    if hits:
        raise RuntimeError(
            f"forbidden frozen valid_u/GT reference in active code: {hits}"
        )
    if (CODE_ROOT / "p3").exists() or (
        CODE_ROOT / "scripts/run_p3_residual.sh"
    ).exists():
        raise RuntimeError("P3 execution files must not exist in P1+P2-only copy")
    rescue_module = CODE_ROOT / "rescue/zero_empty_rescue_v1.py"
    rescue_sha = hashlib.sha256(rescue_module.read_bytes()).hexdigest()
    expected_rescue_sha = (
        "ad7de429c68c1c0d2ce09a22e200e0741874ae2296faea6c15e375a54261bffc"
    )
    if rescue_sha != expected_rescue_sha:
        raise RuntimeError(("frozen rescue module hash mismatch", rescue_sha))

    print(
        json.dumps(
            {
                "official_valid_mask_dict_exists": False,
                "active_code_gt_references": 0,
                "active_pipeline_scope": (
                    "Main P1+P2 + Zero-Empty-Rescue-v1; "
                    "Query-free P1+P2 only"
                ),
                "p3_execution_paths_present": False,
                "zero_empty_rescue_version": "p3-zero-empty-rescue-v1",
                "zero_empty_rescue_sha256": rescue_sha,
                "zero_empty_rescue_versions": ["main"],
                "official_data_root": str(args.data_root),
                "frozen_p2_root": str(P2_ROOT),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
