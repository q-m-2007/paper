"""Apply frozen A and B gates to an aligned official-valid action cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np


def predict(bundle, fv, selected):
    names = [str(x) for x in fv["feature_names_semantic_b_clip"]]
    index = [names.index(x) for x in bundle["common_features"]]
    rows = np.flatnonzero(selected)
    pred = bundle["model"].predict(
        fv["x_semantic_b_clip"][rows][:, index].astype(np.float32)
    )
    keep = np.zeros(len(selected), dtype=bool)
    keep[rows[pred >= float(bundle["threshold"])]] = True
    return keep, rows, pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-gate", type=Path, required=True)
    ap.add_argument("--b-gate", type=Path, required=True)
    ap.add_argument("--feature-views", type=Path, required=True)
    ap.add_argument("--actions", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    fv = np.load(args.feature_views, allow_pickle=True)
    p2 = np.load(args.actions, allow_pickle=True)
    arrays = {k: p2[k].copy() for k in p2.files}
    a_original = arrays["a_selected"].astype(bool)
    b_original = arrays["b_selected"].astype(bool)
    a_keep, a_rows, a_pred = predict(
        joblib.load(args.a_gate), fv, a_original
    )
    b_keep, b_rows, b_pred = predict(
        joblib.load(args.b_gate), fv, b_original
    )
    action = np.where(a_keep, 1, np.where(b_keep, 2, 0)).astype(np.int8)
    arrays["a_selected_original"] = a_original
    arrays["b_selected_original"] = b_original
    arrays["a_selected"] = a_keep
    arrays["b_selected"] = b_keep
    arrays["a_gate_score"] = np.full(len(action), np.nan, dtype=np.float32)
    arrays["b_gate_score"] = np.full(len(action), np.nan, dtype=np.float32)
    arrays["a_gate_score"][a_rows] = a_pred
    arrays["b_gate_score"][b_rows] = b_pred
    arrays["p2_action"] = action
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    summary = {
        "frames": int(len(action)),
        "a_original": int(a_original.sum()),
        "a_kept": int(a_keep.sum()),
        "a_rejected": int((a_original & ~a_keep).sum()),
        "b_original": int(b_original.sum()),
        "b_kept": int(b_keep.sum()),
        "b_rejected": int((b_original & ~b_keep).sum()),
        "p2_actions": int((action > 0).sum()),
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
