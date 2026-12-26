#!/usr/bin/env python3
"""Apply a frozen P2 gate bundle to official-valid frame features."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np


def _predict(model, kind: str, features: np.ndarray) -> np.ndarray:
    if kind in {"reg", "hgb_reg"}:
        return model.predict(features)
    return model.predict_proba(features)[:, 1]


def _effective(features: np.ndarray, names: list[str]) -> np.ndarray:
    index = {name: i for i, name in enumerate(names)}
    al = features[:, index["always_area_frac"]]
    inter = features[:, index["inter_area_frac"]]
    return (al > 0.0) & (inter < al - 1e-7)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    bundle = joblib.load(args.bundle)
    model_names = [str(x) for x in bundle["feature_names"]]
    kind = str(bundle["model_kind"])
    threshold = float(bundle["threshold"])
    with np.load(args.features, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    features = data["features"].astype(np.float32)
    file_names = [str(x) for x in data["feature_names"].astype(str)]
    index = {name: i for i, name in enumerate(file_names)}
    missing = [name for name in model_names if name not in index]
    if missing:
        raise RuntimeError(("missing features", missing))
    X = features[:, [index[name] for name in model_names]]
    scores = np.mean(
        [
            _predict(model, kind, X)
            for model in bundle["fold_models"]
        ],
        axis=0,
    ).astype(np.float64)
    effective = _effective(features, file_names)
    selected = effective & (scores >= threshold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        task_id=data["task_id"].astype(np.int32),
        frame_pos=data["frame_pos"].astype(np.int32),
        task_video=data["task_video"].astype(str),
        task_exp_id=data["task_exp_id"].astype(str),
        new_raw=data["new_raw"].astype(np.int16),
        p1_nonempty=data["p1_nonempty"].astype(bool),
        always_nonempty=data["always_nonempty"].astype(bool),
        effective=effective,
        score=scores.astype(np.float32),
        selected=selected,
    )
    per_video = {}
    videos = data["task_video"].astype(str)
    for video in sorted(set(videos.tolist())):
        rows = videos == video
        per_video[video] = {
            "frames": int(rows.sum()),
            "effective": int((rows & effective).sum()),
            "selected": int((rows & selected).sum()),
        }
    report = {
        "bundle": str(args.bundle),
        "model": bundle["model_name"],
        "threshold": threshold,
        "frames": int(len(selected)),
        "effective_frames": int(effective.sum()),
        "selected_frames": int(selected.sum()),
        "selected_rate": float(selected.mean()),
        "selected_rate_effective": float(
            selected.sum() / max(int(effective.sum()), 1)
        ),
        "selected_videos": int(
            sum(v["selected"] > 0 for v in per_video.values())
        ),
        "per_video": per_video,
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
