#!/usr/bin/env python3
"""Prepare frozen P1 packed inputs for official MeViS valid."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from common.gpu2 import assert_not_valid_u_or_train
from common.paths import DATA_ROOT, REPORTS_ROOT, add_frozen_paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--reports-root", type=Path, default=REPORTS_ROOT)
    args = parser.parse_args()
    if args.work_dir is None:
        if "OFFICIAL_WORK_DIR" not in os.environ:
            parser.error("--work-dir or OFFICIAL_WORK_DIR is required")
        args.work_dir = Path(os.environ["OFFICIAL_WORK_DIR"])

    assert_not_valid_u_or_train(args.data_root)
    os.environ["OFFICIAL_WORK_DIR"] = str(args.work_dir)
    os.environ["OFFICIAL_DATA_ROOT"] = str(args.data_root)
    add_frozen_paths()
    from build_p1_bc import extract
    from build_p1_d7 import associate, iou
    from ground_p1_multi import similarity
    from p1_d8 import geometry
    from p1_multi import (
        WindowState,
        descriptor_inputs,
        expand_masks,
        link_proposals,
    )
    from verify import fingerprint

    D = args.work_dir
    R = args.reports_root
    read = lambda path: json.loads(path.read_text())
    tasks = read(D / "tasks.json")
    info = read(args.data_root / "meta_expressions.json")["videos"]

    def pad(x, fill=0):
        return np.pad(
            x,
            [(0, 8 - len(x))] + [(0, 0)] * (x.ndim - 1),
            constant_values=fill,
        )

    def row(j, task):
        video, exp_id = task["video"], task["exp_id"]
        src = D
        stem = f"{video}_{exp_id}"
        with np.load(src / "full" / f"{stem}.npz") as z:
            raw = descriptor_inputs(z)
        vlm = np.load(src / "vlm" / f"{stem}.npy")
        hashes = (src / "vlm" / f"{stem}.txt").read_text().splitlines()
        frames = info[video]["frames"]
        if len(frames) != len(raw["masks"]):
            raise ValueError(("frame mismatch", video, exp_id))
        native, _ = extract(raw)
        state = WindowState(task)
        for k, start in enumerate(range(0, len(frames), 8)):
            sl = slice(start, start + 8)
            data = {
                key: value[sl] for key, value in raw.items()
            }
            if (
                fingerprint(
                    data,
                    [Path(frame + ".jpg") for frame in frames[sl]],
                    task["expression"],
                )
                != hashes[k]
            ):
                raise ValueError(
                    ("vlm cache fingerprint mismatch", video, exp_id, k)
                )
            z, order = link_proposals(data)
            feat, use = state.step(z, start)
            n = len(order)
            loc = np.zeros((n, 4), dtype=np.float32)
            mid = n // 2
            keybox = None
            for local in {0, mid, n - 1}:
                path = (
                    src
                    / "anchors"
                    / f"{stem}_{start + local}.json"
                )
                anchor = read(path)
                if (
                    anchor["expression"].strip()
                    != task["expression"].strip()
                    or anchor["frame"] != frames[start + local]
                    or int(anchor["t"]) != start + local
                ):
                    raise ValueError(("anchor mismatch", path))
                if anchor["box"]:
                    loc[local] = anchor["box"]
                if local == mid:
                    keybox = anchor["box"]
            masks_raw = np.unpackbits(
                z["masks"], axis=-1
            ).astype(bool)
            score = similarity(
                expand_masks(
                    masks_raw, z["boxes"][..., 4] > 0
                )[mid],
                keybox,
            )
            anchor_features = np.stack(
                [
                    score,
                    score - score[0],
                    score - score.max(),
                    np.repeat(keybox is not None, len(score)),
                ],
                axis=1,
            )
            X = np.c_[
                np.c_[feat, anchor_features, vlm[k]].astype(
                    np.float32
                ),
                use.mean(0),
            ].astype(np.float32)
            a = native[sl]
            B = np.r_[
                a.mean(0),
                a.std(0),
                a.min(0),
                a.max(0),
                a[-1] - a[0],
            ]
            active = (
                use[:, :4]
                & masks_raw.any((2, 3))
                & masks_raw[:, :1].any((2, 3))
            )
            ids, rep = associate(masks_raw, geometry(masks_raw), active)
            rep = rep[:, (rep >= 0).sum(0) >= 3]
            if rep.shape[1] > 8:
                raise ValueError(("too many proposals", video, exp_id))
            sims = pad(
                np.stack([iou(x, x) for x in masks_raw])
            )
            yield {
                "meta": [j, k, n],
                "X": X[:4],
                "V": use[:, 1:4].any(0),
                "B": B,
                "fraction": active.sum(0) / n,
                "ids": ids,
                "sims": sims,
                "order": pad(order),
                "loc": pad(loc),
                "rep": np.pad(
                    rep,
                    [(0, 0), (0, 8 - rep.shape[1])],
                    constant_values=-1,
                ),
                **{key: pad(value) for key, value in z.items()},
            }

    rows = []
    for j, task in enumerate(tasks):
        rows.extend(row(j, task))
        if j % 25 == 0 or j + 1 == len(tasks):
            print(j, len(rows), flush=True)

    x = {
        key: np.stack([item[key] for item in rows])
        for key in rows[0]
    }
    x["keys"] = np.asarray(
        [
            (str(task["video"]), str(task["exp_id"]))
            for task in tasks
        ]
    )
    expected_frames = sum(
        int(
            task.get(
                "frames",
                len(info[str(task["video"])]["frames"]),
            )
        )
        for task in tasks
    )
    if int(x["meta"][:, 2].sum()) != expected_frames:
        raise ValueError(
            (int(x["meta"][:, 2].sum()), expected_frames)
        )

    jobs = []
    for i, (j, k, n) in enumerate(x["meta"]):
        if (x["rep"][i] >= 0).any(0).sum() < 2:
            continue
        task = tasks[j]
        jobs.append(
            {
                "key": "new",
                "i": int(i),
                "video": str(task["video"]),
                "block": int(k),
                "n": int(n),
                "texts": [str(task["expression"])],
            }
        )
    D.joinpath("jobs.json").write_text(json.dumps(jobs))
    np.savez_compressed(D / "reps.npz", new=x["rep"])
    np.savez_compressed(
        D / "features.npz",
        meta=x["meta"],
        masks=np.concatenate(
            [
                mask[: int(n)]
                for mask, n in zip(x["masks"], x["meta"][:, 2])
            ]
        ),
    )
    np.savez_compressed(D / "packed.npz", **x)
    print(
        "ready",
        len(rows),
        "jobs",
        len(jobs),
        "frames",
        int(x["meta"][:, 2].sum()),
        flush=True,
    )


if __name__ == "__main__":
    main()

