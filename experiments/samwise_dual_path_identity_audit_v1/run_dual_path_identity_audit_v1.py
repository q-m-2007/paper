#!/usr/bin/env python3
"""Audit SAMWISE memory vs no-memory internal identity evidence.

Read-only development diagnostic on the fixed train-side counterfactual
pairs. No model training, threshold selection, candidate generation, or
sealed split access.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SAMWISE_ANCHOR_MODE", "clip")
os.environ.setdefault("SAMWISE_CAUSAL_HSA", "0")
os.environ.setdefault("SAMWISE_TEXT_AGG", "mean")
os.environ.setdefault("SAMWISE_TEXT_TOKENS", "1")
os.environ.setdefault("SAMWISE_TEXT_SKIP_CLS", "0")
os.environ.setdefault("SAMWISE_TEXT_POOL", "0")
os.environ.setdefault("HF_HOME", "/mnt/data0/qiaomai/Documents/cache/hf")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault(
    "GPT2_BPE_DIR",
    "/mnt/data0/qiaomai/Documents/assets/gpt2_bpe",
)

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = ROOT / "reports/upstream_candidate_recovery_v1"
M0_DIR = REPORTS / "samwise_multisem_prompt_v1"
sys.path.insert(0, str(M0_DIR))

import run_m0_multisem_prompt_probe_v1 as m0  # noqa: E402
import run_m1_multisem_prompt_train_v2 as m1  # noqa: E402


MANIFEST = REPORTS / "text_counterfactual_pair_mvp_v1/pair_manifest.json"
TRACK_DIR = REPORTS / "clip_reseed_full529_sorted_union_v1"
META = ROOT / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT = ROOT / "data/MeViS_v1/train/mask_dict.json"


def _logits96(out) -> torch.Tensor:
    logits = out.masks if out.masks is not None else out.low_res_masks
    if logits is None:
        raise RuntimeError("decoder output missing postprocessed masks")
    logits = logits.detach().float()
    if logits.ndim == 4:
        logits = logits[0]
    if logits.ndim == 3:
        logits = logits[0]
    if logits.ndim != 2:
        raise RuntimeError(("unexpected mask logits", tuple(logits.shape)))
    probs = F.interpolate(
        logits[None, None],
        size=(96, 96),
        mode="bilinear",
        align_corners=False,
    )
    return probs[0, 0]


def _norm_ptr(value: torch.Tensor) -> torch.Tensor:
    value = value.detach().float().reshape(-1)
    return F.normalize(value, dim=0, eps=1e-8)


def _iou_binary(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return 1.0 if union == 0 else float(inter / union)


def _candidate_stats(prob: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    if not mask.any():
        return 0.0, 0.0
    binary = prob >= 0.5
    return float(prob[mask].mean()), _iou_binary(binary, mask)


def _branch_frame_stats(
    outputs,
    *,
    start: int,
    end: int,
    masks_a: np.ndarray,
    masks_b: np.ndarray,
    valid: np.ndarray,
) -> dict[str, np.ndarray]:
    if len(outputs) != end - start:
        raise RuntimeError(
            ("captured frame count", len(outputs), end - start)
        )
    n = end - start
    out = {
        "support_a": np.zeros(n, dtype=np.float64),
        "support_b": np.zeros(n, dtype=np.float64),
        "iou_a": np.zeros(n, dtype=np.float64),
        "iou_b": np.zeros(n, dtype=np.float64),
        "binary": np.zeros((n, 96, 96), dtype=bool),
        "area": np.zeros(n, dtype=np.float32),
        "obj_score": np.zeros(n, dtype=np.float32),
        "obj_ptr": [],
        "early_ptr": [],
        "pix_feat": [],
    }
    for local in range(n):
        if not bool(valid[local]):
            continue
        output = outputs[local]
        logits = _logits96(output)
        prob = torch.sigmoid(logits).cpu().numpy()
        binary = prob >= 0.5
        pos = start + local
        a = masks_a[pos]
        b = masks_b[pos]
        out["support_a"][local], out["iou_a"][local] = _candidate_stats(prob, a)
        out["support_b"][local], out["iou_b"][local] = _candidate_stats(prob, b)
        out["binary"][local] = binary
        out["area"][local] = float(binary.mean())
        if output.object_score_logits is not None:
            out["obj_score"][local] = float(
                torch.sigmoid(output.object_score_logits.detach().float()).mean()
            )
        if output.obj_ptr is not None:
            out["obj_ptr"].append(_norm_ptr(output.obj_ptr).cpu())
        else:
            out["obj_ptr"].append(torch.zeros(256))
        if output.early_obj_ptr is not None:
            out["early_ptr"].append(_norm_ptr(output.early_obj_ptr).cpu())
        else:
            out["early_ptr"].append(torch.zeros(256))
        if output.pix_feat_with_mem is not None:
            feat = output.pix_feat_with_mem.detach().float().cpu()
            if feat.ndim == 4:
                feat = feat[0]
            out["pix_feat"].append(feat)
    return out


def _final_p1_frame_stats(
    output: dict,
    *,
    start: int,
    end: int,
    masks_a: np.ndarray,
    masks_b: np.ndarray,
    valid: np.ndarray,
) -> dict[str, np.ndarray]:
    raw = output["pred_masks"].detach().float()
    if raw.ndim == 4:
        raw = raw[:, 0]
    if raw.shape[0] != end - start:
        raise RuntimeError(("p1 frame count", tuple(raw.shape)))
    raw96 = F.interpolate(
        raw[:, None],
        size=(96, 96),
        mode="bilinear",
        align_corners=False,
    )[:, 0]
    probs = torch.sigmoid(raw96).cpu().numpy()
    out = {
        "support_a": np.zeros(end - start, dtype=np.float64),
        "support_b": np.zeros(end - start, dtype=np.float64),
        "iou_a": np.zeros(end - start, dtype=np.float64),
        "iou_b": np.zeros(end - start, dtype=np.float64),
    }
    for local in range(end - start):
        if not bool(valid[local]):
            continue
        pos = start + local
        out["support_a"][local], out["iou_a"][local] = (
            _candidate_stats(probs[local], masks_a[pos])
        )
        out["support_b"][local], out["iou_b"][local] = (
            _candidate_stats(probs[local], masks_b[pos])
        )
    return out


def _masked_mean(values: np.ndarray, valid: np.ndarray) -> float:
    return float(values[valid].mean()) if bool(valid.any()) else 0.0


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() != b.numel():
        return 0.0
    return float(F.cosine_similarity(a.reshape(-1), b.reshape(-1), dim=0))


def _run_captured_branch(
    model,
    *,
    images: torch.Tensor,
    caption: str,
    target: dict,
    branch: str,
):
    original_w = model.compute_decoder_out_w_mem
    original_n = model.compute_decoder_out_no_mem
    captured = []
    if branch == "memory":
        def wrapper(backbone_out, idx, memory_idx, memory_bank, motion=None):
            out = original_w(
                backbone_out,
                idx,
                memory_idx,
                memory_bank,
                motion=motion,
            )
            captured.append(out)
            return out
    elif branch == "nomem":
        def wrapper(backbone_out, idx, memory_idx, memory_bank, motion=None):
            out = original_n(backbone_out, idx, motion=motion)
            captured.append(out)
            return out
    else:
        raise RuntimeError(("branch", branch))
    model.compute_decoder_out_w_mem = wrapper
    model.use_cme_head = False
    m0.reset_state(model)
    with torch.inference_mode():
        model([images], [caption], [target])
    model.compute_decoder_out_w_mem = original_w
    return captured


def _run_p1_final(
    model,
    *,
    images: torch.Tensor,
    caption: str,
    target: dict,
):
    original_w = model.compute_decoder_out_w_mem
    model.compute_decoder_out_w_mem = original_w
    model.use_cme_head = True
    m0.reset_state(model)
    with torch.inference_mode():
        output = model([images], [caption], [target])
    return output


def _summarize_one(
    model,
    *,
    images: torch.Tensor,
    caption: str,
    target: dict,
    start: int,
    end: int,
    masks_a: np.ndarray,
    masks_b: np.ndarray,
    valid: np.ndarray,
) -> dict[str, float]:
    mem_outputs = _run_captured_branch(
        model,
        images=images,
        caption=caption,
        target=target,
        branch="memory",
    )
    nomem_outputs = _run_captured_branch(
        model,
        images=images,
        caption=caption,
        target=target,
        branch="nomem",
    )
    final = _run_p1_final(
        model,
        images=images,
        caption=caption,
        target=target,
    )
    mem = _branch_frame_stats(
        mem_outputs,
        start=start,
        end=end,
        masks_a=masks_a,
        masks_b=masks_b,
        valid=valid,
    )
    nomem = _branch_frame_stats(
        nomem_outputs,
        start=start,
        end=end,
        masks_a=masks_a,
        masks_b=masks_b,
        valid=valid,
    )
    final_stats = _final_p1_frame_stats(
        final,
        start=start,
        end=end,
        masks_a=masks_a,
        masks_b=masks_b,
        valid=valid,
    )
    n = end - start
    cme_p = np.zeros(n, dtype=np.float32)
    cme_margin = np.zeros(n, dtype=np.float32)
    branch_iou = np.zeros(n, dtype=np.float32)
    obj_cos = np.zeros(n, dtype=np.float32)
    pix_cos = np.zeros(n, dtype=np.float32)
    for local in range(n):
        if not bool(valid[local]):
            continue
        a_mem = mem_outputs[local].obj_ptr.detach().float().reshape(1, -1)
        a_nomem = (
            nomem_outputs[local]
            .early_obj_ptr.detach()
            .float()
            .reshape(1, -1)
        )
        with torch.inference_mode():
            cme_logits = model.conditional_memory_encoder(a_mem, a_nomem)
        cme_prob = torch.softmax(cme_logits.float(), dim=-1)[0]
        cme_p[local] = float(cme_prob[1])
        cme_margin[local] = float(
            cme_logits[0, 1] - cme_logits[0, 0]
        )
        branch_iou[local] = _iou_binary(
            mem["binary"][local].astype(bool),
            nomem["binary"][local].astype(bool),
        )
        obj_cos[local] = _cosine(a_mem, a_nomem)
        if (
            local < len(mem["pix_feat"])
            and local < len(nomem["pix_feat"])
        ):
            pix_cos[local] = _cosine(
                mem["pix_feat"][local],
                nomem["pix_feat"][local],
            )

    def mean(x: np.ndarray) -> float:
        return _masked_mean(x, valid)

    mem_sa, mem_sb = mean(mem["support_a"]), mean(mem["support_b"])
    nomem_sa, nomem_sb = mean(nomem["support_a"]), mean(nomem["support_b"])
    dual_sa = 0.5 * (mem_sa + nomem_sa)
    dual_sb = 0.5 * (mem_sb + nomem_sb)
    dual_min_sa = min(mem_sa, nomem_sa)
    dual_min_sb = min(mem_sb, nomem_sb)
    dual_max_sa = max(mem_sa, nomem_sa)
    dual_max_sb = max(mem_sb, nomem_sb)
    # Per-frame CME-weighted evidence.
    cme_w_a = []
    cme_w_b = []
    for local in np.flatnonzero(valid).tolist():
        p = float(cme_p[local])
        cme_w_a.append(
            (1.0 - p) * mem["support_a"][local]
            + p * nomem["support_a"][local]
        )
        cme_w_b.append(
            (1.0 - p) * mem["support_b"][local]
            + p * nomem["support_b"][local]
        )
    cme_w_a = float(np.mean(cme_w_a)) if cme_w_a else 0.0
    cme_w_b = float(np.mean(cme_w_b)) if cme_w_b else 0.0
    return {
        "valid_frames": int(valid.sum()),
        "mem_support_a": mem_sa,
        "mem_support_b": mem_sb,
        "nomem_support_a": nomem_sa,
        "nomem_support_b": nomem_sb,
        "dual_mean_a": dual_sa,
        "dual_mean_b": dual_sb,
        "dual_min_a": dual_min_sa,
        "dual_min_b": dual_min_sb,
        "dual_max_a": dual_max_sa,
        "dual_max_b": dual_max_sb,
        "cme_weighted_a": cme_w_a,
        "cme_weighted_b": cme_w_b,
        "mem_iou_a": mean(mem["iou_a"]),
        "mem_iou_b": mean(mem["iou_b"]),
        "nomem_iou_a": mean(nomem["iou_a"]),
        "nomem_iou_b": mean(nomem["iou_b"]),
        "dual_iou_a": 0.5 * (
            mean(mem["iou_a"]) + mean(nomem["iou_a"])
        ),
        "dual_iou_b": 0.5 * (
            mean(mem["iou_b"]) + mean(nomem["iou_b"])
        ),
        "p1_support_a": mean(final_stats["support_a"]),
        "p1_support_b": mean(final_stats["support_b"]),
        "p1_iou_a": mean(final_stats["iou_a"]),
        "p1_iou_b": mean(final_stats["iou_b"]),
        "branch_mask_iou": mean(branch_iou),
        "branch_obj_cos": mean(obj_cos),
        "branch_pix_cos": mean(pix_cos),
        "cme_p_nomem": mean(cme_p),
        "cme_margin": mean(cme_margin),
        "mem_obj_score": mean(mem["obj_score"]),
        "nomem_obj_score": mean(nomem["obj_score"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=m0.DEFAULT_CKPT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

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
    from datasets.transform_utils import VideoEvalDataset

    manifest = json.loads(MANIFEST.read_text())
    all_pairs = list(manifest["pairs"])
    for index, pair in enumerate(all_pairs):
        pair["manifest_index"] = index
    selected = list(enumerate(all_pairs))
    selected = selected[args.shard_index :: args.shard_count]
    if args.limit > 0:
        selected = selected[: args.limit]
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    model = m0.load_samwise(args.checkpoint, "cuda")
    model._dump_conf = False
    started = time.monotonic()
    rows = []
    output_path = args.output_dir / f"rows_shard{args.shard_index}.jsonl"
    if output_path.exists():
        output_path.unlink()

    for order, (manifest_index, pair) in enumerate(selected):
        video = str(pair["video"])
        task_index = int(pair["task"])
        info = meta[video]
        n_frames = len(info["frames"])
        clip = pair["clip"]
        start, end = int(clip["start"]), int(clip["end"])
        task_masks, mask_meta = m0.load_task_masks(
            TRACK_DIR,
            task_index,
            n_frames,
            online_clip=int(clip.get("clip"))
            if clip.get("clip") is not None
            else None,
        )
        obj_a = int(clip["candidate_a_object_id"])
        obj_b = int(clip["candidate_b_object_id"])
        if obj_a not in task_masks or obj_b not in task_masks:
            raise RuntimeError(("missing tracks", pair["pair_id"]))
        masks_a = task_masks[obj_a]
        masks_b = task_masks[obj_b]
        gt_a = np.stack(
            [
                m1.decode_gt96(
                    mask_dict, str(pair["primary"]["anno_id"]), pos
                )
                for pos in range(n_frames)
            ],
            axis=0,
        )
        gt_b = np.stack(
            [
                m1.decode_gt96(
                    mask_dict, str(pair["alternate"]["anno_id"]), pos
                )
                for pos in range(n_frames)
            ],
            axis=0,
        )
        valid_masks = (
            masks_a[start:end].reshape(end - start, -1).any(axis=1)
            & masks_b[start:end].reshape(end - start, -1).any(axis=1)
        )
        valid_identity = (
            valid_masks
            & gt_a[start:end].reshape(end - start, -1).any(axis=1)
            & gt_b[start:end].reshape(end - start, -1).any(axis=1)
        )
        if not valid_masks.any():
            raise RuntimeError(("no co-present frame", pair["pair_id"]))
        dataset = VideoEvalDataset(
            str(m0.DATA_ROOT / "JPEGImages" / video),
            info["frames"],
            max_size=1024,
        )
        images = torch.stack(
            [dataset[pos][0] for pos in range(start, end)]
        ).cuda()
        target = {
            "vid": video,
            "eid": str(pair["primary"]["exp_id"]),
            "frame_ids": list(range(start, end)),
            "size": torch.as_tensor(
                images.shape[-2:], device=images.device
            ),
        }
        # Keep the actual global index for deterministic shuffled pairing.
        shuffled_pair = all_pairs[
            (manifest_index + 1) % len(all_pairs)
        ]
        captions = {
            "primary": (
                str(pair["primary"]["expression"]),
                pair["pair_id"],
            ),
            "alternate": (
                str(pair["alternate"]["expression"]),
                pair["pair_id"],
            ),
            "neutral": ("object", "neutral"),
            "shuffled": (
                str(shuffled_pair["primary"]["expression"]),
                shuffled_pair["pair_id"],
            ),
        }
        for role, (caption, source_id) in captions.items():
            stats = _summarize_one(
                model,
                images=images,
                caption=caption,
                target=target,
                start=start,
                end=end,
                masks_a=masks_a,
                masks_b=masks_b,
                valid=valid_masks,
            )
            rows.append(
                {
                    "pair_id": pair["pair_id"],
                    "manifest_index": int(manifest_index),
                    "task": task_index,
                    "fold": int(pair["fold"]),
                    "video": video,
                    "caption_role": role,
                    "caption": caption,
                    "caption_source_pair": source_id,
                    "clip_start": start,
                    "clip_end": end,
                    "valid_identity_frames": int(valid_identity.sum()),
                    **stats,
                }
            )
        with output_path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
        if (order + 1) % 4 == 0 or order + 1 == len(selected):
            print(
                json.dumps(
                    {
                        "shard": args.shard_index,
                        "done": order + 1,
                        "total": len(selected),
                        "elapsed_s": round(
                            time.monotonic() - started, 2
                        ),
                    }
                ),
                flush=True,
            )
        del images
        torch.cuda.empty_cache()

    print(
        json.dumps(
            {
                "shard": args.shard_index,
                "rows": len(rows),
                "output": str(output_path),
                "elapsed_s": round(time.monotonic() - started, 2),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
