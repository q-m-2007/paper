"""Apply the frozen train529 P2-A gate to an aligned feature/action cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", type=Path, required=True)
    ap.add_argument("--feature-views", type=Path, required=True)
    ap.add_argument("--actions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    bundle = joblib.load(args.gate)
    fv = np.load(args.feature_views, allow_pickle=True)
    names = [str(x) for x in fv["feature_names_semantic_b_clip"]]
    index = [names.index(x) for x in bundle["common_features"]]
    p2 = np.load(args.actions, allow_pickle=True)
    arrays = {k: p2[k].copy() for k in p2.files}
    a_original = arrays["a_selected"].astype(bool)
    b_selected = arrays["b_selected"].astype(bool)
    rows = np.flatnonzero(a_original)
    x = fv["x_semantic_b_clip"][rows][:, index].astype(np.float32)
    pred = bundle["model"].predict(x).astype(np.float32)
    keep = pred >= float(bundle["threshold"])
    a_selected = np.zeros_like(a_original, dtype=bool)
    a_selected[rows[keep]] = True
    action = np.where(a_selected, 1, np.where(b_selected, 2, 0)).astype(np.int8)
    arrays["a_selected_original"] = a_original
    arrays["a_selected"] = a_selected
    arrays["a_gate_score"] = np.full(len(action), np.nan, dtype=np.float32)
    arrays["a_gate_score"][rows] = pred
    arrays["p2_action"] = action
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    summary = {
        "frames": int(len(action)),
        "a_original": int(a_original.sum()),
        "a_kept": int(a_selected.sum()),
        "a_rejected": int((a_original & ~a_selected).sum()),
        "b_selected": int(b_selected.sum()),
        "p2_actions": int((action > 0).sum()),
        "threshold": float(bundle["threshold"]),
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
