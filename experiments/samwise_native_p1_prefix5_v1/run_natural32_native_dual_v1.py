#!/usr/bin/env python3
"""Fixed natural-32 same-history SAMWISE dual-path extraction (no training)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import run_prefix5_native_dual_v1 as p5  # noqa: E402


ROOT = p5.ROOT
UP = p5.UP
TASK_MANIFEST = p5.TASK_MANIFEST
META = p5.META
NATURAL_MANIFEST = (
    UP / "DOT_NATIVE_P1_NATURAL32_MANIFEST_2026-12-28.json"
)
NATURAL_SHA = (
    "a2bfde54e019660061ff51f552c9e9665b2d2f6ea2c2cad06400ae9e975bdada"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return 1.0 if union == 0 else float(inter / union)


def _gt_union(mask_dict: dict, anno_ids: list, n_frames: int) -> np.ndarray:
    union = np.zeros((n_frames, 96, 96), dtype=bool)
    for anno_id in anno_ids:
        for pos in range(n_frames):
            union[pos] |= p5.m1.decode_gt96(
                mask_dict, str(anno_id), pos
            )
    return union


def _load_candidate_records(task_index: int, n_frames: int) -> tuple[dict, dict, dict]:
    path = p5.TRACK_DIR / f"task_{task_index:04d}_sam3_points.npz"
    with np.load(path, allow_pickle=False) as archive:
        positions = archive["frame_pos"].astype(np.int64)
        object_ids = archive["obj_id"].astype(np.int64)
        packed = archive["packed_masks"]
        clip_ids = (
            archive["clip_id"].astype(np.int64)
            if "clip_id" in archive.files
            else positions // 8
        )
    online_clips = np.where(
        clip_ids >= 100000, clip_ids - 100000, positions // 8
    ).astype(np.int64)
    masks = p5.m0.unpack96(packed)
    keep = (positions >= 0) & (positions < n_frames)
    positions = positions[keep]
    object_ids = object_ids[keep]
    online_clips = online_clips[keep]
    masks = masks[keep]
    # Merge duplicate records for the same clip/frame/object id.
    merged = {}
    for pos, clip, oid, mask in zip(
        positions.tolist(),
        online_clips.tolist(),
        object_ids.tolist(),
        masks,
    ):
        key = (int(pos), int(clip), int(oid))
        merged[key] = merged.get(key, np.zeros_like(mask)) | mask
    by_frame = {}
    for (pos, clip, oid), mask in sorted(merged.items()):
        by_frame.setdefault(pos, []).append((f"{clip}:{oid}", mask))
    raw = {
        "candidate_frame_pos": np.asarray(
            [key[0] for key in sorted(merged)], dtype=np.int64
        ),
        "candidate_clip_id": np.asarray(
            [key[1] for key in sorted(merged)], dtype=np.int64
        ),
        "candidate_obj_id": np.asarray(
            [key[2] for key in sorted(merged)], dtype=np.int64
        ),
        "candidate_masks": np.stack(
            [merged[key] for key in sorted(merged)]
        ).astype(bool),
    }
    meta = {
        "path": str(path),
        "raw_records": int(len(positions)),
        "deduplicated_records": int(len(merged)),
        "online_clips": sorted(set(online_clips.tolist())),
    }
    return by_frame, raw, meta


def _branch_metrics(
    prob96: np.ndarray,
    binary96: np.ndarray,
    gt: np.ndarray,
    candidates: list[tuple[str, np.ndarray]],
) -> dict:
    j, f, jf = p5.score_masks_fast(gt, binary96[None])
    valid = [(oid, mask) for oid, mask in candidates if mask.any()]
    out = {
        "j": float(j[0]),
        "f": float(f[0]),
        "jf": float(jf[0]),
        "nonempty": bool(binary96.any()),
        "candidate_count": len(valid),
        "top1_candidate_key": None,
        "top1_support": None,
        "support_margin_top1_top2": None,
        "top1_iou_with_gt": None,
        "top1_identity_correct": None,
        "output_best_candidate_iou": None,
    }
    if not valid:
        return out
    supports = []
    for object_id, mask in valid:
        supports.append(float(prob96[mask].mean()))
    order = sorted(range(len(valid)), key=lambda i: supports[i], reverse=True)
    top = order[0]
    top_key, top_mask = valid[top]
    out["top1_candidate_key"] = str(top_key)
    out["top1_support"] = supports[top]
    if len(order) > 1:
        out["support_margin_top1_top2"] = (
            supports[top] - supports[order[1]]
        )
    top_iou_gt = _binary_iou(top_mask, gt) if gt.any() else 0.0
    out["top1_iou_with_gt"] = top_iou_gt
    out["top1_identity_correct"] = bool(gt.any() and top_iou_gt >= 0.5)
    out["output_best_candidate_iou"] = max(
        _binary_iou(binary96, mask) for _, mask in valid
    )
    return out


def _frame_rows(
    *,
    task_index: int,
    video: str,
    exp_id: str,
    fold: int,
    role: str,
    captured: dict,
    n_frames: int,
    gt_union: np.ndarray,
    records_by_frame: dict,
) -> list[dict]:
    rows = []
    for frame in range(n_frames):
        candidates = records_by_frame.get(frame, [])
        present = [item for item in candidates if item[1].any()]
        candidate_iou_gt = [
            _binary_iou(mask, gt_union[frame])
            for _, mask in present
        ]
        good = [
            iou for iou in candidate_iou_gt if iou >= 0.5
        ]
        row = {
            "task": task_index,
            "video": video,
            "exp_id": exp_id,
            "fold": fold,
            "caption_role": role,
            "frame_pos": frame,
            "is_target_clip": True,
            "gt_present": bool(gt_union[frame].any()),
            "gt_area": int(gt_union[frame].sum()),
            "candidate_count": len(present),
            "candidate_coverage_good": bool(good),
            "candidate_best_iou_with_gt": (
                max(candidate_iou_gt) if candidate_iou_gt else 0.0
            ),
            "candidate_good_count": len(good),
            "cme_applied": bool(
                captured["frames"][frame].get("cme_applied", False)
            ),
        }
        rec = captured["frames"][frame]
        native_prob = rec["final_prob96"]
        native_binary = rec["final_binary96"]
        branch_values = {
            "native": (native_prob, native_binary),
            "memory": (
                rec["capture"]["memory"]["prob96"],
                rec["capture"]["memory"]["binary96"],
            ),
            "nomem": (
                rec["capture"]["nomem"]["prob96"],
                rec["capture"]["nomem"]["binary96"],
            ),
        }
        for branch, (prob, binary) in branch_values.items():
            metrics = _branch_metrics(
                prob, binary, gt_union[frame], candidates
            )
            for key, value in metrics.items():
                row[f"{branch}_{key}"] = value
        row["native_nomem_mask_iou"] = _binary_iou(
            native_binary,
            rec["capture"]["nomem"]["binary96"],
        )
        rows.append(row)
    return rows


def _save_raw(
    path: Path,
    *,
    captured: dict,
    plain: dict | None,
    n_frames: int,
    gt_union: np.ndarray,
    raw_candidates: dict,
) -> None:
    arrays = {
        "gt_union": np.asarray(gt_union, dtype=bool),
    }
    arrays.update(raw_candidates)
    for frame in range(n_frames):
        rec = captured["frames"][frame]
        for branch in ("memory", "nomem"):
            value = rec.get("capture", {}).get(branch)
            if value is None:
                continue
            for key in (
                "prob96",
                "binary96",
                "raw_logits",
                "high_logits",
                "low_logits",
                "obj_ptr",
                "early_obj_ptr",
                "feature_f0",
                "feature_fm",
                "state",
            ):
                item = value.get(key)
                if item is None:
                    continue
                if torch.is_tensor(item):
                    item = item.detach().float().cpu().numpy()
                arrays[f"f{frame}_{branch}_{key}"] = np.asarray(item)
        if "cme_logits" in rec:
            arrays[f"f{frame}_cme_logits"] = np.asarray(
                rec["cme_logits"]
            )
        if rec.get("full_tokens") is not None:
            arrays[f"f{frame}_full_tokens"] = np.asarray(
                rec["full_tokens"]
            )
        if rec.get("valid_tokens") is not None:
            arrays[f"f{frame}_valid_tokens"] = np.asarray(
                rec["valid_tokens"]
            )
        native_source = (
            plain["frames"][frame]
            if plain is not None
            else captured["frames"][frame]
        )
        arrays[f"f{frame}_native_prob96"] = np.asarray(
            native_source["final_prob96"], dtype=np.float32
        )
        arrays[f"f{frame}_native_binary96"] = np.asarray(
            native_source["final_binary96"], dtype=bool
        )
        raw_source = plain if plain is not None else captured
        if frame in raw_source.get("raw_final", {}):
            arrays[f"f{frame}_native_raw_logits"] = np.asarray(
                raw_source["raw_final"][frame], dtype=np.float32
            )
        bank_source = plain if plain is not None else captured
        entry = bank_source.get("bank_raw", {}).get(frame)
        if entry is None:
            entry = captured.get("capture").cmb_entries.get(frame)
        if entry is not None:
            for key, value in p5._flatten_entry(entry).items():
                arrays[f"bank_f{frame}_{key}"] = value
    np.savez(path, **arrays)


def _role_summary(rows: list[dict]) -> dict:
    out = {}
    n = len(rows)
    for branch in ("native", "memory", "nomem"):
        gt_present_rows = [r for r in rows if r["gt_present"]]
        gt_empty_rows = [r for r in rows if not r["gt_present"]]
        identity_rows = [
            r
            for r in gt_present_rows
            if r[f"{branch}_top1_identity_correct"] is not None
        ]
        native_correct_rows = [
            r for r in rows if float(r["native_j"]) >= 0.5
        ]
        out[branch] = {
            "j": float(np.mean([r[f"{branch}_j"] for r in rows]))
            if n
            else 0.0,
            "f": float(np.mean([r[f"{branch}_f"] for r in rows]))
            if n
            else 0.0,
            "jf": float(np.mean([r[f"{branch}_jf"] for r in rows]))
            if n
            else 0.0,
            "gt_present_frames": len(gt_present_rows),
            "present_nonempty_rate": float(
                np.mean([r[f"{branch}_nonempty"] for r in gt_present_rows])
            )
            if gt_present_rows
            else 0.0,
            "gt_empty_frames": len(gt_empty_rows),
            "gt_empty_false_fill": float(
                np.mean([r[f"{branch}_nonempty"] for r in gt_empty_rows])
            )
            if gt_empty_rows
            else 0.0,
            "top1_identity_accuracy": float(
                np.mean(
                    [
                        r[f"{branch}_top1_identity_correct"]
                        for r in identity_rows
                    ]
                )
            )
            if identity_rows
            else None,
            "top1_identity_n": len(identity_rows),
            "native_correct_frames": len(native_correct_rows),
            "nomem_correct_on_native_correct": (
                float(
                    np.mean(
                        [
                            float(r["nomem_j"]) >= 0.5
                            for r in native_correct_rows
                        ]
                    )
                )
                if native_correct_rows
                else None
            ),
            "switch_harm_on_native_correct": (
                float(
                    np.mean(
                        [
                            float(r["nomem_j"]) < 0.5
                            for r in native_correct_rows
                        ]
                    )
                )
                if native_correct_rows
                else None
            ),
        }
    gt_present_rows = [r for r in rows if r["gt_present"]]
    out["coverage"] = {
        "frames": n,
        "gt_present_frames": len(gt_present_rows),
        "gt_empty_frames": n - len(gt_present_rows),
        "mean_candidates": float(
            np.mean([r["candidate_count"] for r in rows])
        )
        if n
        else 0.0,
        "good_candidate_frame_rate": float(
            np.mean(
                [r["candidate_coverage_good"] for r in gt_present_rows]
            )
        )
        if gt_present_rows
        else 0.0,
        "gt_empty_any_candidate_rate": float(
            np.mean(
                [
                    r["candidate_count"] > 0
                    for r in rows
                    if not r["gt_present"]
                ]
            )
        )
        if len(rows) > len(gt_present_rows)
        else 0.0,
    }
    frame_oracle = [
        max(float(r["native_jf"]), float(r["nomem_jf"]))
        for r in rows
    ]
    clip_native = {}
    clip_nomem = {}
    for row in rows:
        clip = int(row["frame_pos"]) // 8
        clip_native.setdefault(clip, []).append(float(row["native_jf"]))
        clip_nomem.setdefault(clip, []).append(float(row["nomem_jf"]))
    clip_choice = {
        clip: (
            "native"
            if np.mean(clip_native[clip]) >= np.mean(clip_nomem[clip])
            else "nomem"
        )
        for clip in clip_native
    }
    out["diagnostic_oracles"] = {
        "frame_oracle_jf": float(np.mean(frame_oracle)) if n else 0.0,
        "clip_oracle_jf": float(
            np.mean(
                [
                    float(r[f"{clip_choice[int(r['frame_pos']) // 8]}_jf"])
                    for r in rows
                ]
            )
        )
        if n
        else 0.0,
        "clip_choices": {
            str(k): v for k, v in sorted(clip_choice.items())
        },
    }
    out["native_nomem_mask_iou_mean"] = (
        float(np.mean([r["native_nomem_mask_iou"] for r in rows]))
        if n
        else 0.0
    )
    return out


def _feature_availability(
    captured: dict, n_frames: int, gt_union: np.ndarray
) -> dict:
    f0_frames = 0
    fm_frames = 0
    token_frames = 0
    valid_token_frames = 0
    patch_frames = 0
    gt_present_frames = int(sum(bool(gt_union[i].any()) for i in range(n_frames)))
    f0_shapes = set()
    token_shapes = set()
    for frame in range(n_frames):
        rec = captured["frames"][frame]
        capture = rec.get("capture", {})
        for branch in ("memory", "nomem"):
            value = capture.get(branch, {})
            f0 = value.get("feature_f0")
            if f0 is not None:
                f0_frames += 1
                shaped = tuple(f0.shape) if hasattr(f0, "shape") else ()
                f0_shapes.add(str(shaped))
            fm = value.get("feature_fm")
            if fm is not None:
                fm_frames += 1
        if rec.get("full_tokens") is not None:
            token_frames += 1
            token_shapes.add(str(tuple(rec["full_tokens"].shape)))
        if rec.get("valid_tokens") is not None:
            valid_token_frames += 1
        if gt_union[frame].any() and capture.get("memory", {}).get(
            "feature_f0"
        ) is not None:
            gt64 = torch.nn.functional.interpolate(
                torch.from_numpy(gt_union[frame].astype(np.float32))[
                    None, None
                ],
                size=(64, 64),
                mode="nearest",
            )[0, 0].numpy() > 0.5
            if gt64.any():
                patch_frames += 1
    return {
        "frames": n_frames,
        "f0_present_branch_frames": f0_frames,
        "f0_present_frame_coverage": (
            f0_frames / (2.0 * n_frames) if n_frames else 0.0
        ),
        "f0_shapes": sorted(f0_shapes),
        "fm_present_branch_frames": fm_frames,
        "full_tokens_present_frames": token_frames,
        "full_tokens_frame_coverage": (
            token_frames / n_frames if n_frames else 0.0
        ),
        "full_tokens_shapes": sorted(token_shapes),
        "valid_tokens_present_frames": valid_token_frames,
        "gt_present_frames": gt_present_frames,
        "mask_region_patch_frames_at_64": patch_frames,
        "mask_region_patch_coverage_on_gt_present": (
            patch_frames / gt_present_frames if gt_present_frames else 0.0
        ),
        "mask_region_patch_supported": bool(
            gt_present_frames > 0 and patch_frames == gt_present_frames
        ),
        "full_cmt_tokens_supported": bool(
            n_frames > 0 and token_frames == n_frames
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-tasks", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=p5.m0.DEFAULT_CKPT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "raw").mkdir(exist_ok=True)

    if _sha256(NATURAL_MANIFEST) != NATURAL_SHA:
        raise RuntimeError("natural32 manifest sha256 mismatch")
    visible = [
        x.strip()
        for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if x.strip()
    ]
    if not visible or any(x not in {"1", "2", "3"} for x in visible):
        raise RuntimeError("use only physical GPU 1/2/3")
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    torch.manual_seed(20261228)
    np.random.seed(20261228)
    os.chdir(str(ROOT / "code/SAMWISE"))
    sys.path.insert(0, str(ROOT / "code/SAMWISE"))

    manifest = json.loads(NATURAL_MANIFEST.read_text())
    tasks = list(manifest["tasks"])
    selected = list(enumerate(tasks))[
        args.shard_index :: args.shard_count
    ]
    if args.limit_tasks:
        selected = selected[: args.limit_tasks]
    task_specs = json.loads(TASK_MANIFEST.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(p5.MASK_DICT.read_text())
    model = p5.m0.load_samwise(args.checkpoint, "cuda")
    model._dump_conf = False
    started = time.monotonic()
    reports = {}

    for order, (manifest_index, item) in enumerate(selected):
        task_index = int(item["task"])
        video = str(item["video"])
        exp_id = str(item["exp_id"])
        fold = int(item["fold"])
        n_frames = int(item["frames"])
        info = meta[video]
        if len(info["frames"]) < n_frames:
            raise RuntimeError(("frame count mismatch", task_index))
        task_spec = task_specs[task_index]
        expression = str(
            task_spec.get("expression")
            or info["expressions"][exp_id]["exp"]
        )
        shuffle_index = (manifest_index + 17) % len(tasks)
        if tasks[shuffle_index]["video"] == video:
            shuffle_index = (shuffle_index + 1) % len(tasks)
        shuffled_item = tasks[shuffle_index]
        shuffled_expression = str(
            task_specs[int(shuffled_item["task"])].get("expression")
            or meta[str(shuffled_item["video"])]["expressions"][
                str(shuffled_item["exp_id"])
            ]["exp"]
        )
        anno_ids = info["expressions"][exp_id]["anno_id"]
        gt_union = _gt_union(mask_dict, anno_ids, n_frames)
        records_by_frame, raw_candidates, mask_meta = (
            _load_candidate_records(task_index, n_frames)
        )
        ref_path = Path(task_spec["full_path"])
        with np.load(ref_path, allow_pickle=True) as ref:
            ref_masks = np.unpackbits(
                np.asarray(ref["masks"], dtype=np.uint8), axis=-1
            ).reshape(-1, 4, 96, 96).astype(bool)[:n_frames]
        captions = {
            "real": expression,
            "neutral": "object",
            "shuffled": shuffled_expression,
        }
        task_report = {
            "task": task_index,
            "video": video,
            "exp_id": exp_id,
            "fold": fold,
            "frames": n_frames,
            "anno_ids": anno_ids,
            "captions": captions,
            "shuffled_source": shuffled_item,
            "candidate_meta": mask_meta,
            "roles": {},
        }
        for role, caption in captions.items():
            full_path = args.output_dir / "raw" / (
                f"task{task_index:04d}_{role}.npz"
            )
            captured = p5._run_sequence(
                model,
                video=video,
                exp_id=exp_id,
                caption=caption,
                prefix_end=n_frames,
                target_start=0,
                target_end=n_frames,
                capture=True,
                store_raw=True,
            )
            plain = None
            parity = {"harness_checked": False}
            if role == "real":
                plain = p5._run_sequence(
                    model,
                    video=video,
                    exp_id=exp_id,
                    caption=caption,
                    prefix_end=n_frames,
                    target_start=0,
                    target_end=n_frames,
                    capture=False,
                    store_raw=True,
                )
                bin_equal = all(
                    np.array_equal(
                        captured["frames"][f]["final_binary96"],
                        plain["frames"][f]["final_binary96"],
                    )
                    for f in range(n_frames)
                )
                raw_diff = 0.0
                for frame in range(n_frames):
                    raw_diff = max(
                        raw_diff,
                        float(
                            np.max(
                                np.abs(
                                    captured["raw_final"][frame]
                                    - plain["raw_final"][frame]
                                )
                            )
                        ),
                    )
                bank_equal = all(
                    captured["bank"].get(f, {}).get("digest")
                    == plain["bank"].get(f, {}).get("digest")
                    for f in range(n_frames)
                )
                ours = np.stack(
                    [
                        plain["frames"][f]["final_binary96"]
                        for f in range(n_frames)
                    ]
                )
                cache_equal = ours == ref_masks[:, 0]
                parity = {
                    "harness_checked": True,
                    "hook_vs_plain_binary_exact": bool(bin_equal),
                    "hook_vs_plain_raw_max_abs_diff": raw_diff,
                    "hook_vs_plain_bank_digest_match": bool(bank_equal),
                    "hook_vs_plain_gate_stats_match": (
                        captured["gate_stats"] == plain["gate_stats"]
                    ),
                    "cme_decisions_equal": bool(
                        list(captured["gate_stats"].values())[-1][1]
                        == list(plain["gate_stats"].values())[-1][1]
                    ),
                    "native_cache_reference": str(ref_path),
                    "native_cache_reference_exp_id": str(
                        task_spec.get("exp_id", "")
                    ),
                    "native_cache_reference_match": (
                        str(task_spec.get("exp_id", "")) == exp_id
                    ),
                    "native_cache_exact_pixels": int(cache_equal.sum()),
                    "native_cache_total_pixels": int(cache_equal.size),
                    "native_cache_equal_frames": int(
                        np.sum(np.all(cache_equal, axis=(1, 2)))
                    ),
                    "native_cache_mismatch_frames": int(
                        np.sum(np.any(~cache_equal, axis=(1, 2)))
                    ),
                }
                if not bin_equal or not bank_equal or raw_diff > 1e-5:
                    raise RuntimeError(("natural32 hook parity", task_index))
            rows = _frame_rows(
                task_index=task_index,
                video=video,
                exp_id=exp_id,
                fold=fold,
                role=role,
                captured=captured,
                n_frames=n_frames,
                gt_union=gt_union,
                records_by_frame=records_by_frame,
            )
            availability = _feature_availability(
                captured, n_frames, gt_union
            )
            _save_raw(
                full_path,
                captured=captured,
                plain=plain,
                n_frames=n_frames,
                gt_union=gt_union,
                raw_candidates=raw_candidates,
            )
            task_report["roles"][role] = {
                "caption": caption,
                "parity": parity,
                "rows": rows,
                "summary": _role_summary(rows),
                "feature_availability": availability,
                "raw_file": str(full_path),
            }
            del captured, plain
            torch.cuda.empty_cache()
        reports[str(task_index)] = task_report
        print(
            json.dumps(
                {
                    "task": task_index,
                    "done": order + 1,
                    "total": len(selected),
                    "elapsed_s": round(time.monotonic() - started, 2),
                }
            ),
            flush=True,
        )

    suffix = f"shard{args.shard_index}"
    (args.output_dir / f"natural32_{suffix}.json").write_text(
        json.dumps(
            {
                "shard": args.shard_index,
                "tasks": reports,
                "elapsed_s": round(time.monotonic() - started, 2),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "shard": args.shard_index,
                "tasks": len(reports),
                "output": str(
                    args.output_dir / f"natural32_{suffix}.json"
                ),
                "elapsed_s": round(time.monotonic() - started, 2),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
