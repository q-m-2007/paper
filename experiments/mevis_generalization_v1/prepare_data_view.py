"""Create a read-only inference view for the fresh MeViS split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--root", type=Path, default=Path("/mnt/data0/qiaomai/Documents")
    )
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    source = args.root / "data/MeViS_v1/train"
    meta = json.loads((source / "meta_expressions.json").read_text())["videos"]
    split = json.loads(args.split.read_text())
    by_video: dict[str, dict] = {}
    for row in split["rows"]:
        video = row["video"]
        by_video.setdefault(video, {})[row["exp_id"]] = {
            "exp": row["expression"],
            "anno_id": row["anno_id"],
        }
    view_videos = {}
    for video, expressions in by_video.items():
        view_videos[video] = {
            "frames": meta[video]["frames"],
            "expressions": expressions,
        }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "meta_expressions.json").write_text(
        json.dumps({"videos": view_videos}, indent=2) + "\n"
    )
    image_link = args.out / "JPEGImages"
    target = (source / "JPEGImages").resolve()
    if image_link.is_symlink():
        if image_link.resolve() != target:
            raise RuntimeError((image_link.resolve(), target))
    elif image_link.exists():
        raise RuntimeError(f"refusing to replace {image_link}")
    else:
        image_link.symlink_to(target)
    if (args.out / "mask_dict.json").exists():
        raise RuntimeError("inference view must not contain GT masks")
    print(
        json.dumps(
            {
                "out": str(args.out.resolve()),
                "videos": len(view_videos),
                "expressions": sum(
                    len(x["expressions"]) for x in view_videos.values()
                ),
                "jpgs": str(image_link.resolve()),
                "mask_dict_present": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
