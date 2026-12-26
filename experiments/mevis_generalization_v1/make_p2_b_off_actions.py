"""Create an auditable action archive with the retained P2-B frames removed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with np.load(args.source, allow_pickle=True) as archive:
        source = {key: archive[key] for key in archive.files}

    a_selected = source["a_selected"].astype(bool)
    b_selected = source["b_selected"].astype(bool)
    overlap = int((a_selected & b_selected).sum())
    if overlap:
        raise ValueError(
            f"A/B actions overlap on {overlap} frames; cannot remove B alone"
        )

    output = dict(source)
    output["ab_gated_a_selected_original"] = source[
        "a_selected_original"
    ]
    output["ab_gated_b_selected_original"] = source[
        "b_selected_original"
    ]
    output["removed_b_frames_mask"] = b_selected

    # Keep P2-A exactly as frozen. The existing builder treats
    # b_selected_original & ~b_selected as the frames to revert to P1.
    output["a_selected_original"] = a_selected
    output["a_selected"] = a_selected
    output["b_selected_original"] = b_selected
    output["b_selected"] = np.zeros_like(b_selected)
    output["p2_action"] = np.where(a_selected, 1, 0).astype(
        source["p2_action"].dtype
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **output)
    report = {
        "source": str(args.source),
        "out": str(args.out),
        "frames": int(a_selected.size),
        "a_kept": int(a_selected.sum()),
        "b_removed": int(b_selected.sum()),
        "b_old_original": int(
            source["b_selected_original"].astype(bool).sum()
        ),
        "b_rejected_before_b_off": int(
            (
                source["b_selected_original"].astype(bool)
                & ~b_selected
            ).sum()
        ),
        "a_b_overlap": overlap,
        "final_p2_actions": int(a_selected.sum()),
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
