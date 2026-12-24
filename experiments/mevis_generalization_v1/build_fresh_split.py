"""Build a 300-video fresh MeViS train split for P1/P2 generalization."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read_json(path: Path):
    return json.loads(path.read_text())


def array_videos(path: Path, keys=("task_video", "video")) -> set[str]:
    if not path.exists():
        return set()
    import numpy as np

    found: set[str] = set()
    with np.load(path, allow_pickle=True) as archive:
        for key in keys:
            if key in archive.files:
                found |= {str(x) for x in archive[key].tolist()}
    return found


def json_videos(path: Path) -> set[str]:
    if not path.exists():
        return set()
    data = read_json(path)
    found: set[str] = set()
    if isinstance(data, dict):
        for key in ("tasks", "train", "val"):
            rows = data.get(key)
            if isinstance(rows, list):
                found |= {
                    str(x["video"])
                    for x in rows
                    if isinstance(x, dict) and "video" in x
                }
        for key in ("independent_dev100",):
            if isinstance(data.get(key), list):
                found |= {str(x) for x in data[key]}
        if "videos" in data and isinstance(data["videos"], dict):
            found |= {str(x) for x in data["videos"]}
    elif isinstance(data, list):
        found |= {
            str(x["video"])
            for x in data
            if isinstance(x, dict) and "video" in x
        }
    return found


def hash_rank(seed: int, text: str) -> str:
    return hashlib.sha256(f"{seed}:{text}".encode()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents")
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--videos", type=int, default=72)
    ap.add_argument("--expressions-per-video", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    reports = args.root / "reports"
    data_root = args.root / "data/MeViS_v1/train"
    meta = read_json(data_root / "meta_expressions.json")["videos"]

    used: set[str] = set()
    task_jsons = [
        reports / "p1_d38_cache249_v1/tasks.json",
        reports / "p1_d38_val80_v1/tasks.json",
        reports / "p1_d36_mine_v1/tasks.json",
        reports / "p1_d23_transfer_v1/tasks.json",
        reports / "p2_identity_metric_v1/random_dev100_v2/tasks.json",
        reports
        / "p2_identity_metric_v1/k8_always_holdout_v4/tasks/extra_val80_v4/tasks.json",
        reports / "p3_r9_p1_redesign/out/split.json",
        reports / "p3_r9_p1_redesign/out/split300.json",
    ]
    for path in task_jsons:
        used |= json_videos(path)
    task_arrays = [
        reports / "p2_identity_metric_v1/expanded_train1531_v1/pool.npz",
        reports / "p2_identity_metric_v1/expanded_train1231_v1/pool.npz",
        reports / "p2_identity_metric_v1/expanded_train951_v1/pool.npz",
        reports
        / "p2_identity_metric_v1/k8_always_train529_v1/tasks/cache249_plus_extra200_plus_v3/pool.npz",
        reports
        / "p2_identity_metric_v1/k8_always_holdout_v4/tasks/extra_val80_v4/pool.npz",
    ]
    for path in task_arrays:
        used |= array_videos(path)

    candidates = []
    for video, info in meta.items():
        if str(video) in used:
            continue
        if not info["expressions"]:
            continue
        candidates.append(str(video))
    candidates.sort(key=lambda v: hash_rank(args.seed, v))
    if len(candidates) < args.videos:
        raise RuntimeError((len(candidates), args.videos))
    chosen = candidates[: args.videos]

    rows = []
    for video in chosen:
        info = meta[video]
        expressions = sorted(info["expressions"].items())
        expressions.sort(
            key=lambda item: hash_rank(
                args.seed + 17, f"{video}:{item[0]}:{item[1]['exp']}"
            )
        )
        for exp_id, rec in expressions[: args.expressions_per_video]:
            rows.append(
                {
                    "video": video,
                    "exp_id": str(exp_id),
                    "expression": rec["exp"],
                    "anno_id": rec["anno_id"],
                    "frames": len(info["frames"]),
                }
            )

    payload = {
        "version": "mevis_p1p2_fresh300_v1",
        "seed": args.seed,
        "selection": "hash-random videos and expressions; no GT-difficulty selection",
        "videos": len(chosen),
        "expressions": len(rows),
        "expression_frames": sum(x["frames"] for x in rows),
        "used_video_count": len(used),
        "candidate_video_count": len(candidates),
        "video_overlap_with_used": 0,
        "valid_u_used": False,
        "official_valid_used": False,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "videos",
                    "expressions",
                    "expression_frames",
                    "used_video_count",
                    "candidate_video_count",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
