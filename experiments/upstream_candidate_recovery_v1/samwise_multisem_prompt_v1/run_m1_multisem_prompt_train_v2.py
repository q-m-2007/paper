#!/usr/bin/env python3
"""M1b: stabilized role-query multi-semantic prompt interface for SAMWISE.

Development-only fold probe on the fixed 100-pair MeViS train529
counterfactual manifest.  The original SAMWISE backbone, CMT adapters,
text encoder, prompt projection, and mask decoder parameters are frozen.
Only the new role-query interaction layer is trained.  The full current
K8 SAMWISE clip path (including its memory/CME branch) is retained, with
the adapter replacing only the decoder text prompt.

This is the engineering stabilization of the first M1 run: the output
projection is zero-initialized and a final layer norm is added so the
learned slots cannot explode through the frozen decoder.  No learning
rate, data, split, epoch budget, or evaluation rule is changed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pycocotools import mask as coco


ROOT = Path("/mnt/data0/qiaomai/Documents")
os.environ.setdefault("GPT2_BPE_DIR", str(ROOT / "assets/gpt2_bpe"))
os.environ.setdefault("HF_HOME", str(ROOT / "cache/hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
REPORTS = ROOT / "reports/upstream_candidate_recovery_v1"
EXP_DIR = REPORTS / "samwise_multisem_prompt_v1"
MANIFEST = REPORTS / "text_counterfactual_pair_mvp_v1/pair_manifest.json"
TRACK_DIR = REPORTS / "clip_reseed_full529_sorted_union_v1"
CHECKPOINT = ROOT / "weights/samwise_mevis.pth"
DATA_ROOT = ROOT / "data/MeViS_v1/train"
META = DATA_ROOT / "meta_expressions.json"
MASK_DICT = DATA_ROOT / "mask_dict.json"

sys.path.insert(0, str(EXP_DIR))
import run_m0_multisem_prompt_probe_v1 as m0


class MultiSemanticPromptAdapter(nn.Module):
    """Three learned slot queries + role mixer -> four 768-d prompts."""

    def __init__(
        self,
        hidden: int = 128,
        heads: int = 4,
        mode: str = "semantic",
    ):
        super().__init__()
        if mode not in {"semantic", "repeat_cls4"}:
            raise ValueError(mode)
        self.hidden = hidden
        self.mode = mode
        self.text_proj = nn.Linear(768, hidden)
        self.role_queries = nn.Parameter(
            torch.randn(3, hidden) * 0.02
        )
        self.role_embeddings = nn.Parameter(
            torch.randn(3, hidden) * 0.02
        )
        self.cross = nn.MultiheadAttention(
            hidden, heads, dropout=0.0, batch_first=True
        )
        self.mixer = nn.MultiheadAttention(
            hidden, heads, dropout=0.0, batch_first=True
        )
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.norm3 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.GELU(),
            nn.Linear(hidden * 2, hidden),
        )
        self.out_proj = nn.Linear(hidden, 768)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        full_tokens: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        # full_tokens [B,L,768], valid_mask [B,L], true for valid words.
        bsize, length, dim = full_tokens.shape
        if dim != 768:
            raise RuntimeError((dim, 768))
        cls_full = full_tokens[:, 0:1, :]
        tokens = self.text_proj(full_tokens)
        cls = tokens[:, 0:1, :]
        if self.mode == "repeat_cls4":
            queries = cls.expand(-1, 3, -1)
        else:
            queries = (
                self.role_queries + self.role_embeddings
            )[None, :, :].expand(bsize, -1, -1)
            queries = queries + cls
        cross_out, _ = self.cross(
            queries,
            tokens,
            tokens,
            key_padding_mask=~valid_mask.bool(),
            need_weights=False,
        )
        slots = self.norm1(queries + cross_out)
        mixed, _ = self.mixer(
            slots, slots, slots, need_weights=False
        )
        slots = self.norm2(slots + mixed)
        slots = slots + self.ffn(slots)
        slots = self.out_proj(self.norm3(slots))
        return torch.cat([cls_full, slots], dim=1)


def install_runtime(model):
    """Capture full adapted text and optionally inject an adapter prompt.

    The frozen backbone runs under no_grad; the adapter runs outside that
    context so its parameters receive gradients through the frozen decoder.
    """
    original_early = model._early_fusion_stage
    original_backbone = model.compute_backbone_output
    original_heads = model.sam._forward_sam_heads
    state = {
        "adapter": None,
        "prompt_applied": False,
        "last_full_shape": None,
        "last_valid_shape": None,
    }

    def early_wrapper(T, samples, txt, attention_mask):
        vis_outs, text_state, full_tokens = original_early(
            T, samples, txt, attention_mask
        )
        model._exp_full_tokens = full_tokens.detach()
        model._exp_valid_mask = (
            ~attention_mask.detach().bool()
        )
        return vis_outs, text_state, full_tokens

    def backbone_wrapper(samples, captions):
        model._exp_prompt_override = None
        state["prompt_applied"] = False
        with torch.no_grad():
            backbone = original_backbone(samples, captions)
        full = getattr(model, "_exp_full_tokens", None)
        valid = getattr(model, "_exp_valid_mask", None)
        if full is None or valid is None:
            raise RuntimeError(
                "full adapted text tokens were not captured"
            )
        state["last_full_shape"] = list(full.shape)
        state["last_valid_shape"] = list(valid.shape)
        if state["adapter"] is not None:
            prompt = state["adapter"](full, valid)
            model._exp_prompt_override = prompt
            state["prompt_applied"] = True
        return backbone

    def heads_wrapper(*args, **kwargs):
        override = getattr(model, "_exp_prompt_override", None)
        if override is not None:
            if "text_inputs" in kwargs:
                kwargs["text_inputs"] = override
            else:
                args = list(args)
                if len(args) < 2:
                    raise RuntimeError(
                        "unexpected _forward_sam_heads call"
                    )
                args[1] = override
                args = tuple(args)
        return original_heads(*args, **kwargs)

    model._early_fusion_stage = early_wrapper
    model.compute_backbone_output = backbone_wrapper
    model.sam._forward_sam_heads = heads_wrapper
    return state


def decode_gt96(mask_dict, anno_id: str, pos: int) -> np.ndarray:
    seq = mask_dict.get(str(anno_id))
    if not seq or pos >= len(seq) or seq[pos] is None:
        return np.zeros((96, 96), dtype=bool)
    native = np.asarray(coco.decode(seq[pos]), dtype=np.uint8)
    return cv2.resize(
        native, (96, 96), interpolation=cv2.INTER_NEAREST
    ) > 0


def resize_pred96(pred_masks):
    if pred_masks.ndim == 2:
        pred_masks = pred_masks[None, None]
    elif pred_masks.ndim == 3:
        pred_masks = pred_masks[:, None]
    return F.interpolate(
        pred_masks.float(),
        size=(96, 96),
        mode="bilinear",
        align_corners=False,
    )[:, 0]


def mask_losses(logits, target, other):
    if logits.ndim == 2:
        logits = logits[None, None]
    elif logits.ndim == 3:
        logits = logits[:, None]
    target = target.float()
    other = other.float()
    if target.ndim == 2:
        target = target[None, None]
    elif target.ndim == 3:
        target = target[:, None]
    if other.ndim == 2:
        other = other[None, None]
    elif other.ndim == 3:
        other = other[:, None]
    bce = F.binary_cross_entropy_with_logits(logits, target)
    prob = logits.sigmoid()
    inter = (prob * target).sum()
    denom = prob.sum() + target.sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
    # Pairwise identity margin against the other target in the same frame.
    other_only = other * (1.0 - target)
    p_t = (prob * target).sum() / target.sum().clamp_min(1.0)
    p_o = (prob * other_only).sum() / other_only.sum().clamp_min(1.0)
    rank = F.softplus(0.5 - (p_t - p_o))
    return bce + 0.5 * dice + 0.5 * rank


def clip_mask_losses(logits, target, other):
    """Mask and identity margin loss over present frames of a K8 clip."""
    if logits.ndim == 2:
        logits = logits[None]
    if target.ndim == 2:
        target = target[None]
    if other.ndim == 2:
        other = other[None]
    values = []
    for index in range(logits.shape[0]):
        t = target[index]
        o = other[index]
        t_bool = t > 0.5
        o_bool = o > 0.5
        if not bool(t_bool.any()):
            continue
        o_only = o_bool & ~t_bool
        values.append(
            mask_losses(
                logits[index][None],
                t.float()[None],
                o_only.float()[None],
            )
        )
    if not values:
        return logits.sum() * 0.0
    return torch.stack(values).mean()


def load_pair_records(
    manifest: dict,
    meta: dict,
    mask_dict: dict,
    track_dir: Path,
):
    records = []
    skipped = []
    for pair in manifest["pairs"]:
        task = int(pair["task"])
        video = str(pair["video"])
        info = meta[video]
        n_frames = len(info["frames"])
        clip = pair["clip"]
        start, end = int(clip["start"]), int(clip["end"])
        anno_a = str(pair["primary"]["anno_id"])
        anno_b = str(pair["alternate"]["anno_id"])
        gt_a_all = [
            decode_gt96(mask_dict, anno_a, pos)
            for pos in range(n_frames)
        ]
        gt_b_all = [
            decode_gt96(mask_dict, anno_b, pos)
            for pos in range(n_frames)
        ]
        task_masks, mask_meta = m0.load_task_masks(
            track_dir,
            task,
            n_frames,
            online_clip=int(clip.get("clip"))
            if clip.get("clip") is not None
            else None,
        )
        obj_a = int(clip["candidate_a_object_id"])
        obj_b = int(clip["candidate_b_object_id"])
        if obj_a not in task_masks or obj_b not in task_masks:
            skipped.append((pair["pair_id"], "missing_track"))
            continue
        chosen = None
        for pos in range(start, end):
            ca = task_masks[obj_a][pos]
            cb = task_masks[obj_b][pos]
            if (
                ca.any()
                and cb.any()
                and gt_a_all[pos].any()
                and gt_b_all[pos].any()
            ):
                chosen = pos
                break
        if chosen is None:
            skipped.append((pair["pair_id"], "no_co_present_frame"))
            continue
        pos = int(chosen)
        gt_a_clip = np.stack(gt_a_all[start:end], axis=0)
        gt_b_clip = np.stack(gt_b_all[start:end], axis=0)
        records.append(
            {
                "pair_id": pair["pair_id"],
                "task": task,
                "fold": int(pair["fold"]),
                "video": video,
                "pos": pos,
                "clip_start": start,
                "clip_end": end,
                "primary": {
                    "expression": str(
                        pair["primary"]["expression"]
                    ),
                    "anno_id": anno_a,
                    "target": gt_a_all[pos],
                    "other": gt_b_all[pos],
                    "candidate": task_masks[obj_a][pos],
                    "candidate_other": task_masks[obj_b][pos],
                    "target_clip": gt_a_clip,
                    "other_clip": gt_b_clip,
                },
                "alternate": {
                    "expression": str(
                        pair["alternate"]["expression"]
                    ),
                    "anno_id": anno_b,
                    "target": gt_b_all[pos],
                    "other": gt_a_all[pos],
                    "candidate": task_masks[obj_b][pos],
                    "candidate_other": task_masks[obj_a][pos],
                    "target_clip": gt_b_clip,
                    "other_clip": gt_a_clip,
                },
                "meta": info,
                "mask_meta": mask_meta,
            }
        )
    return records, skipped


def load_clip_tensor(record, dataset_cache):
    video = record["video"]
    if video not in dataset_cache:
        from datasets.transform_utils import VideoEvalDataset

        dataset_cache[video] = VideoEvalDataset(
            str(DATA_ROOT / "JPEGImages" / video),
            record["meta"]["frames"],
            max_size=1024,
        )
    dataset = dataset_cache[video]
    frames = [
        dataset[pos][0]
        for pos in range(
            int(record["clip_start"]),
            int(record["clip_end"]),
        )
    ]
    return torch.stack(frames, dim=0)


def run_clip(model, clip, record, role):
    m0.reset_state(model)
    item = record[role]
    target = {
        "vid": record["video"],
        "eid": str(record.get("exp_id", role)),
        "frame_ids": list(
            range(
                int(record["clip_start"]),
                int(record["clip_end"]),
            )
        ),
        "size": torch.as_tensor(
            clip.shape[-2:], device=clip.device
        ),
    }
    return model([clip], [item["expression"]], [target])


def support_at_local(
    pred_masks,
    local_index: int,
    candidate_mask: np.ndarray,
    other_mask: np.ndarray,
) -> tuple[float, float]:
    if pred_masks.ndim == 4:
        local = pred_masks[local_index : local_index + 1, :1]
    elif pred_masks.ndim == 3:
        local = pred_masks[
            local_index : local_index + 1, None
        ]
    else:
        raise RuntimeError(
            f"unexpected pred_masks shape: {tuple(pred_masks.shape)}"
        )
    pred = F.interpolate(
        local.float(),
        size=(96, 96),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    prob = torch.sigmoid(pred).cpu().numpy()
    a = float(prob[candidate_mask].mean()) if candidate_mask.any() else 0.0
    b = float(prob[other_mask].mean()) if other_mask.any() else 0.0
    return a, b


def evaluate_adapter(
    model,
    adapter,
    runtime,
    records,
    dataset_cache,
    held_fold: int,
):
    model.eval()
    if adapter is not None:
        adapter.eval()
    runtime["adapter"] = adapter
    pos_margins = []
    neg_margins = []
    query_scores = []
    query_labels = []
    pred_iou = []
    raw_rows = []
    for rec in records:
        if int(rec["fold"]) != held_fold:
            continue
        clip = load_clip_tensor(rec, dataset_cache).cuda()
        local = int(rec["pos"]) - int(rec["clip_start"])
        for role in ("primary", "alternate"):
            item = rec[role]
            with torch.no_grad():
                out = run_clip(model, clip, rec, role)
            support_candidate, support_other = support_at_local(
                out["pred_masks"],
                local,
                item["candidate"],
                item["candidate_other"],
            )
            margin = support_candidate - support_other
            query_scores.extend([support_candidate, support_other])
            query_labels.extend([1, 0])
            if role == "primary":
                pos_margins.append(margin)
            else:
                # support_at_local already uses the alternate candidate B
                # as the positive candidate, so its margin is B - A.
                neg_margins.append(margin)
            logits = resize_pred96(out["pred_masks"])
            local_logits = logits[local]
            target = torch.from_numpy(item["target"]).to(
                local_logits.device, dtype=torch.bool
            )
            pred = local_logits > 0
            inter = (pred & target).sum().item()
            union = (pred | target).sum().item()
            target_iou = inter / max(union, 1)
            pred_iou.append(target_iou)
            raw_rows.append(
                {
                    "pair_id": rec["pair_id"],
                    "fold": int(rec["fold"]),
                    "role": role,
                    "candidate_support": float(support_candidate),
                    "other_support": float(support_other),
                    "margin": float(margin),
                    "correct": bool(margin > 0),
                    "target_iou": float(target_iou),
                }
            )
        del clip
    oriented = np.asarray(pos_margins + neg_margins, dtype=np.float64)
    auroc = None
    if len(query_scores) and len(set(query_labels)) == 2:
        from sklearn.metrics import roc_auc_score

        auroc = float(roc_auc_score(query_labels, query_scores))
    return {
        "pairs": len(pos_margins),
        "queries": len(oriented),
        "correct_primary_A": float(
            np.mean(np.asarray(pos_margins) > 0)
        )
        if pos_margins
        else 0.0,
        "correct_alternate_B": float(
            np.mean(np.asarray(neg_margins) > 0)
        )
        if neg_margins
        else 0.0,
        "paired_both_correct": float(
            np.mean(
                (np.asarray(pos_margins) > 0)
                & (np.asarray(neg_margins) > 0)
            )
        )
        if pos_margins
        else 0.0,
        "correct_margin_mean": (
            float(
                (
                    np.asarray(pos_margins).mean()
                    + np.asarray(neg_margins).mean()
                )
                / 2.0
            )
        )
        if pos_margins and neg_margins
        else 0.0,
        "identity_auroc": auroc,
        "target_mask_iou": float(np.mean(pred_iou))
        if pred_iou
        else 0.0,
        "adapter_prompt_applied": bool(runtime["prompt_applied"]),
        "rows": raw_rows,
    }


def load_adapter_checkpoint(path: Path, mode: str):
    adapter = MultiSemanticPromptAdapter(mode=mode).cuda()
    state = torch.load(path, map_location="cpu", weights_only=True)
    adapter.load_state_dict(state)
    adapter.eval()
    return adapter


def train_one_mode(
    model,
    runtime,
    records,
    dataset_cache,
    held_fold: int,
    mode: str,
    epochs: int,
    lr: float,
    seed: int,
):
    torch.manual_seed(seed)
    adapter = MultiSemanticPromptAdapter(mode=mode).cuda()
    runtime["adapter"] = adapter
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=lr, weight_decay=0.01
    )
    train_records = [
        rec for rec in records if int(rec["fold"]) != held_fold
    ]
    rng = np.random.default_rng(seed)
    losses = []
    started = time.monotonic()
    model.eval()
    for epoch in range(epochs):
        adapter.train()
        order = rng.permutation(len(train_records))
        epoch_losses = []
        for index in order.tolist():
            rec = train_records[index]
            clip = load_clip_tensor(rec, dataset_cache).cuda()
            optimizer.zero_grad(set_to_none=True)
            role = (
                "primary"
                if float(rng.random()) < 0.5
                else "alternate"
            )
            item = rec[role]
            out = run_clip(model, clip, rec, role)
            logits = resize_pred96(out["pred_masks"])
            target = torch.from_numpy(item["target_clip"]).to(
                logits.device, dtype=torch.float32
            )
            other = torch.from_numpy(item["other_clip"]).to(
                logits.device, dtype=torch.float32
            )
            loss = clip_mask_losses(logits, target, other)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                adapter.parameters(), 1.0
            )
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
            del clip, out
        mean_loss = float(np.mean(epoch_losses))
        losses.append(
            {
                "epoch": epoch + 1,
                "loss": mean_loss,
                "elapsed_s": float(time.monotonic() - started),
            }
        )
        print(
            json.dumps(
                {
                    "mode": mode,
                    "epoch": epoch + 1,
                    "loss": mean_loss,
                }
            ),
            flush=True,
        )
    metrics = evaluate_adapter(
        model, adapter, runtime, records, dataset_cache, held_fold
    )
    return adapter, {
        "mode": mode,
        "epochs": epochs,
        "learning_rate": lr,
        "train_pairs": len(train_records),
        "role_sampling": "one random primary/alternate caption per pair per epoch",
        "trainable_parameters": int(
            sum(p.numel() for p in adapter.parameters())
        ),
        "losses": losses,
        "heldout": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--track-dir", type=Path, default=TRACK_DIR)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--held-fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--records-per-fold", type=int, default=0)
    parser.add_argument(
        "--only-mode",
        choices=("repeat_cls4", "semantic"),
        default=None,
    )
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    args = parser.parse_args()
    args.manifest = args.manifest.resolve()
    args.track_dir = args.track_dir.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.output_dir = args.output_dir.resolve()
    if args.adapter_dir is not None:
        args.adapter_dir = args.adapter_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    visible = [
        x.strip()
        for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if x.strip()
    ]
    if not visible or any(x not in {"1", "2", "3"} for x in visible):
        raise RuntimeError(
            "M1 must use only physical GPU 1/2/3 via CUDA_VISIBLE_DEVICES"
        )
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    import sys

    sys.path.insert(0, str(ROOT / "code/SAMWISE"))
    os.chdir(str(ROOT / "code/SAMWISE"))
    from datasets.transform_utils import VideoEvalDataset

    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    manifest = json.loads(args.manifest.read_text())
    records, skipped = load_pair_records(
        manifest, meta, mask_dict, args.track_dir
    )
    if args.records_per_fold > 0:
        limited = []
        per_fold = defaultdict(int)
        for record in records:
            fold = int(record["fold"])
            if per_fold[fold] < args.records_per_fold:
                limited.append(record)
                per_fold[fold] += 1
        records = limited
    print(
        json.dumps(
            {
                "loaded_pairs": len(records),
                "skipped_pairs": len(skipped),
                "skip_examples": skipped[:10],
                "held_fold": args.held_fold,
            }
        ),
        flush=True,
    )
    model = m0.load_samwise(args.checkpoint, "cuda")
    model.requires_grad_(False)
    model.eval()
    runtime = install_runtime(model)
    dataset_cache = {}

    report = {
        "protocol": {
            "scope": (
                "development-only full current-K8 SAMWISE probe on "
                "MeViS train529 fixed 100 counterfactual pairs; "
                "not a deployable online result"
            ),
            "held_fold": args.held_fold,
            "epochs": args.epochs,
            "learning_rate": args.lr,
            "seed": args.seed,
            "loss": (
                "mask BCE + 0.5 Dice + 0.5 same-frame "
                "different-target margin ranking; no gain labels"
            ),
            "train_scope": "folds != held_fold; video-disjoint",
            "baseline": "frozen original [CLS]",
            "matched_control": "same adapter class with repeat_cls4",
            "artifact_warning": (
                "GT masks and pair construction are diagnostic only; "
                "this cannot establish deployment J&F gain"
            ),
        },
        "results": {},
        "skipped_pairs": skipped,
    }
    baseline = evaluate_adapter(
        model, None, runtime, records, dataset_cache, args.held_fold
    )
    report["results"]["baseline_frozen_cls"] = {
        "heldout": baseline
    }
    if args.eval_only:
        if args.adapter_dir is None:
            raise RuntimeError("--adapter-dir is required with --eval-only")
        for mode in ("repeat_cls4", "semantic"):
            adapter = load_adapter_checkpoint(
                args.adapter_dir / f"adapter_{mode}.pt", mode
            )
            report["results"][mode] = {
                "heldout": evaluate_adapter(
                    model,
                    adapter,
                    runtime,
                    records,
                    dataset_cache,
                    args.held_fold,
                )
            }
        (args.output_dir / "report.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        print(json.dumps(report, indent=2), flush=True)
        return
    train_modes = (
        [args.only_mode]
        if args.only_mode
        else ["repeat_cls4", "semantic"]
    )
    for mode in train_modes:
        adapter, result = train_one_mode(
            model,
            runtime,
            records,
            dataset_cache,
            args.held_fold,
            mode,
            args.epochs,
            args.lr,
            args.seed,
        )
        report["results"][mode] = result
        torch.save(
            adapter.state_dict(),
            args.output_dir / f"adapter_{mode}.pt",
        )
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
