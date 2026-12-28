#!/usr/bin/env python3
"""M0 interface probe for SAMWISE multi-semantic decoder prompts.

This is a development-only, no-training diagnostic on MeViS train529 fixed
counterfactual pairs.  It leaves the original SAMWISE state/CME/memory path
unchanged unless a mode explicitly replaces only the text_inputs passed to
SAM2's mask decoder:

    baseline       original single [CLS] state
    repeat_cls4    four copies of the original [CLS]
    semantic       [CLS, entity mean, action mean, relation mean]
    role_permute   the same three semantic vectors in a cyclically wrong order

The hook is process-local.  No checkpoint, source file, or shared cache is
modified.  The rule-based role split is intentionally a diagnostic control;
the trained slot queries are the next, separate M1 experiment.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

os.environ.setdefault("SAMWISE_ANCHOR_MODE", "clip")
os.environ.setdefault("SAMWISE_CAUSAL_HSA", "0")
os.environ.setdefault("SAMWISE_TEXT_AGG", "mean")
os.environ.setdefault("SAMWISE_TEXT_TOKENS", "1")
os.environ.setdefault("SAMWISE_TEXT_SKIP_CLS", "0")
os.environ.setdefault("SAMWISE_TEXT_POOL", "0")

import torch
import torch.nn.functional as F


ROOT = Path("/mnt/data0/qiaomai/Documents")
REPORTS = ROOT / "reports/upstream_candidate_recovery_v1"
DEFAULT_MANIFEST = REPORTS / "text_counterfactual_pair_mvp_v1/pair_manifest.json"
DEFAULT_TRACKS = REPORTS / "clip_reseed_full529_sorted_union_v1"
DEFAULT_CKPT = ROOT / "weights/samwise_mevis.pth"
DATA_ROOT = ROOT / "data/MeViS_v1/train"
META = DATA_ROOT / "meta_expressions.json"
CLIP_SIZE = 8


def unpack96(packed: np.ndarray) -> np.ndarray:
    bits = np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=-1)
    if bits.shape[-1] != 96 * 96:
        raise RuntimeError(f"unexpected packed mask width: {bits.shape}")
    return bits.reshape(len(bits), 96, 96).astype(bool)


def load_task_masks(
    track_dir: Path,
    task_index: int,
    n_frames: int,
    online_clip: int | None = None,
) -> tuple[dict[int, np.ndarray], dict]:
    path = track_dir / f"task_{task_index:04d}_sam3_points.npz"
    with np.load(path, allow_pickle=False) as archive:
        positions = archive["frame_pos"].astype(np.int64)
        object_ids = archive["obj_id"].astype(np.int64)
        packed = archive["packed_masks"]
        clip_ids = (
            archive["clip_id"].astype(np.int64)
            if "clip_id" in archive.files
            else positions // CLIP_SIZE
        )
    masks = unpack96(packed)
    online_clips = np.where(
        clip_ids >= 100000,
        clip_ids - 100000,
        positions // CLIP_SIZE,
    ).astype(np.int64)
    if online_clip is not None:
        keep = online_clips == int(online_clip)
        positions = positions[keep]
        object_ids = object_ids[keep]
        masks = masks[keep]
        online_clips = online_clips[keep]
    result: dict[int, np.ndarray] = {}
    for object_id in sorted(np.unique(object_ids).tolist()):
        selected = object_ids == int(object_id)
        sequence = np.zeros((n_frames, 96, 96), dtype=bool)
        for i in np.flatnonzero(selected).tolist():
            pos = int(positions[i])
            if 0 <= pos < n_frames:
                sequence[pos] |= masks[i]
        result[int(object_id)] = sequence
    return result, {
        "path": str(path),
        "records": int(len(positions)),
        "online_clips": sorted(set(online_clips.tolist())),
    }


def candidate_support(
    pred_masks: torch.Tensor,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    start: int,
    end: int,
) -> tuple[float, float, float, int]:
    """Return mean foreground probability inside A/B candidates."""
    raw = pred_masks.detach().float()
    if raw.ndim == 4:
        raw = raw[:, 0]
    if raw.shape[0] != end - start:
        raise RuntimeError(
            f"prediction frame mismatch: {tuple(raw.shape)} vs {end-start}"
        )
    raw96 = F.interpolate(
        raw[:, None], size=(96, 96), mode="bilinear", align_corners=False
    )[:, 0]
    probs = torch.sigmoid(raw96).cpu().numpy()
    a_values: list[float] = []
    b_values: list[float] = []
    for local, pos in enumerate(range(start, end)):
        ma = mask_a[pos]
        mb = mask_b[pos]
        if ma.any() and mb.any():
            a_values.append(float(probs[local][ma].mean()))
            b_values.append(float(probs[local][mb].mean()))
    if not a_values:
        return 0.0, 0.0, 0.0, 0
    sa = float(np.mean(a_values))
    sb = float(np.mean(b_values))
    return sa, sb, sa - sb, len(a_values)


def build_role_masks(
    caption: str,
    tokenizer,
    nlp,
    expected_length: int,
) -> tuple[np.ndarray, dict]:
    """Map entity/action/relation spans to token positions for M0 only."""
    encoded = tokenizer(
        caption,
        add_special_tokens=True,
        return_offsets_mapping=True,
    )
    offsets = encoded["offset_mapping"]
    length = min(len(offsets), int(expected_length))
    masks = np.zeros((3, int(expected_length)), dtype=bool)
    doc = nlp(caption)

    def overlap(indices: set[int]) -> np.ndarray:
        spans = [
            (int(tok.idx), int(tok.idx + len(tok.text)))
            for tok in doc
            if int(tok.i) in indices
        ]
        out = np.zeros(int(expected_length), dtype=bool)
        for i, (start, end) in enumerate(offsets[:length]):
            if end <= start:
                continue
            if any(max(start, lo) < min(end, hi) for lo, hi in spans):
                out[i] = True
        out[0] = False
        if length > 1:
            out[length - 1] = False
        return out

    # Identify the main verb and its subject/object subtrees.
    verbs = [tok for tok in doc if tok.pos_ in {"VERB", "AUX"}]
    verb = None
    for tok in verbs:
        if tok.dep_ == "ROOT":
            verb = tok
            break
    if verb is None and verbs:
        verb = verbs[0]

    entity_ids: set[int] = set()
    action_ids: set[int] = set()
    relation_ids: set[int] = set()
    if verb is not None:
        subjects = [
            tok
            for tok in verb.children
            if tok.dep_ in {"nsubj", "nsubjpass", "csubj", "csubjpass"}
        ]
        if not subjects:
            subjects = [
                tok
                for tok in doc
                if tok.dep_ in {"nsubj", "nsubjpass"}
            ]
        for tok in subjects:
            entity_ids.update(int(t.i) for t in tok.subtree)
        for tok in doc:
            if tok.pos_ in {"VERB", "AUX", "ADV", "PART"}:
                if tok.i == verb.i or verb.is_ancestor(tok) or tok.is_ancestor(verb):
                    action_ids.add(int(tok.i))
        for tok in doc:
            if tok.dep_ in {
                "obj",
                "dobj",
                "iobj",
                "obl",
                "pobj",
                "attr",
                "acomp",
                "xcomp",
                "conj",
            } or tok.pos_ in {"PRON", "ADP", "SCONJ", "CCONJ"}:
                relation_ids.update(int(t.i) for t in tok.subtree)
    else:
        chunks = list(doc.noun_chunks)
        if chunks:
            entity_ids.update(int(t.i) for t in chunks[0])
            for chunk in chunks[1:]:
                relation_ids.update(int(t.i) for t in chunk)
        for tok in doc:
            if tok.pos_ in {"NOUN", "PROPN", "PRON"} and tok.i not in entity_ids:
                relation_ids.add(int(tok.i))
            if tok.pos_ in {"ADJ"} and tok.i not in entity_ids:
                entity_ids.add(int(tok.i))

    # Make role masks disjoint and retain a deterministic fallback.
    entity = overlap(entity_ids)
    action = overlap(action_ids) & ~entity
    relation = overlap(relation_ids) & ~entity & ~action
    masks[0] = entity
    masks[1] = action
    masks[2] = relation
    return masks, {
        "entity_tokens": int(entity.sum()),
        "action_tokens": int(action.sum()),
        "relation_tokens": int(relation.sum()),
        "verb": str(verb) if verb is not None else None,
    }


def role_prompt(
    full_tokens: torch.Tensor,
    valid_mask: torch.Tensor,
    role_masks: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    """Create [B,4,768] from full adapted tokens and role masks."""
    bsize, length, dim = full_tokens.shape
    cls = full_tokens[:, 0:1, :]
    means = []
    missing = []
    for role in range(3):
        mask = role_masks[:, role, :].bool()
        mask = mask & valid_mask.bool()
        mask[:, 0] = False
        count = mask.sum(dim=1)
        vector = (
            (full_tokens * mask.unsqueeze(-1)).sum(dim=1)
            / count.clamp_min(1).unsqueeze(-1)
        )
        missing.append(int((count == 0).sum().item()))
        vector = torch.where(
            (count > 0).unsqueeze(-1), vector, cls[:, 0, :]
        )
        means.append(vector)
    prompts = torch.stack(
        [cls[:, 0, :]] + means, dim=1
    )
    return prompts, {
        "role_missing_counts": {
            "entity": missing[0],
            "action": missing[1],
            "relation": missing[2],
        }
    }


def load_samwise(
    checkpoint: Path,
    device: str,
):
    import argparse as _argparse
    import sys

    sys.path.insert(0, str(ROOT / "code/SAMWISE"))
    import opts
    from models.samwise import build_samwise
    from util.misc import on_load_checkpoint

    parser = opts.get_args_parser()
    parser.set_defaults(
        resume=str(checkpoint),
        device=device,
        max_size=1024,
        eval_clip_window=8,
        HSA=True,
        HSA_patch_size=[8, 4, 2],
        use_cme_head=True,
        gate_bias=0.0,
        switch_mem="reweight",
        reweight_scale=10.0,
        motion_prompt=False,
    )
    with torch.serialization.safe_globals([_argparse.Namespace]):
        model = build_samwise(parser.parse_args([])).to(device)
        state = torch.load(
            str(checkpoint), map_location="cpu", weights_only=False
        )
    state["model"] = {
        k.removeprefix("module."): v
        for k, v in state["model"].items()
    }
    model.load_state_dict(
        on_load_checkpoint(model, state)["model"], strict=False
    )
    model.eval()
    model._dump_conf = True
    return model


def reset_state(model) -> None:
    model.memory_bank = {}
    model.last_frame_cme_applied = 0
    if hasattr(model, "cmt_adapters"):
        for adapter in model.cmt_adapters:
            if hasattr(adapter, "reset_frozen"):
                adapter.reset_frozen()
            if hasattr(adapter, "reset_anchor"):
                adapter.reset_anchor()
    for name in (
        "_gate_ema_state",
        "_stc_prev",
        "_ssa_prev",
        "_move_score_buf",
        "_last_text_state_payload",
        "_last_no_mem_feat",
        "_last_pix_feat",
    ):
        if hasattr(model, name):
            setattr(model, name, None)


def install_prompt_hooks(model, tokenizer, nlp):
    """Capture adapted tokens and optionally replace decoder text inputs."""
    original_early = model._early_fusion_stage
    original_heads = model.sam._forward_sam_heads
    model._exp_mode = "baseline"
    model._exp_role_masks = None
    model._exp_prompt_override = None
    model._exp_full_tokens = None
    model._exp_valid_mask = None
    model._exp_role_debug = {}

    def early_wrapper(T, samples, txt, attention_mask):
        vis_outs, state, full_tokens = original_early(
            T, samples, txt, attention_mask
        )
        model._exp_full_tokens = full_tokens.detach()
        model._exp_role_debug = {}
        # SAMWISE uses attention_mask == 1 for padding.
        valid = ~attention_mask.detach().bool()
        if valid.ndim == 2 and full_tokens.ndim == 3:
            if valid.shape[0] != full_tokens.shape[0]:
                if full_tokens.shape[0] % valid.shape[0] == 0:
                    valid = valid.repeat_interleave(
                        full_tokens.shape[0] // valid.shape[0], dim=0
                    )
        model._exp_valid_mask = valid
        mode = getattr(model, "_exp_mode", "baseline")
        if mode == "baseline":
            model._exp_prompt_override = None
            return vis_outs, state, full_tokens
        if full_tokens.ndim != 3:
            raise RuntimeError(
                f"expected full adapted tokens [B,L,C], got {tuple(full_tokens.shape)}"
            )
        bsize, length, dim = full_tokens.shape
        if mode == "repeat_cls4":
            cls = full_tokens[:, 0:1, :]
            model._exp_prompt_override = cls.repeat(1, 4, 1)
        elif mode in {"semantic", "role_permute"}:
            role_masks = model._exp_role_masks
            if role_masks is None:
                raise RuntimeError("role masks were not set")
            if role_masks.ndim != 3 or role_masks.shape[1] != 3:
                raise RuntimeError(
                    f"role masks must be [B,3,L], got {tuple(role_masks.shape)}"
                )
            if role_masks.shape[2] < length:
                role_masks = F.pad(
                    role_masks,
                    (0, length - role_masks.shape[2]),
                )
            role_masks = role_masks[:, :, :length]
            if model._exp_mode == "role_permute":
                role_masks = role_masks[:, [1, 2, 0], :]
            prompt, debug = role_prompt(
                full_tokens.detach(),
                model._exp_valid_mask,
                role_masks.to(full_tokens.device),
            )
            model._exp_prompt_override = prompt.detach()
            model._exp_role_debug = debug
        else:
            raise ValueError(f"unknown prompt mode: {mode}")
        return vis_outs, state, full_tokens

    def heads_wrapper(*args, **kwargs):
        override = getattr(model, "_exp_prompt_override", None)
        if override is not None:
            if "text_inputs" in kwargs:
                kwargs["text_inputs"] = override
            else:
                args = list(args)
                if len(args) < 2:
                    raise RuntimeError("unexpected _forward_sam_heads call")
                args[1] = override
                args = tuple(args)
        return original_heads(*args, **kwargs)

    model._early_fusion_stage = early_wrapper
    model.sam._forward_sam_heads = heads_wrapper
    return original_early, original_heads


def select_pairs(manifest: dict, per_fold: int) -> list[dict]:
    by_fold: dict[int, list[dict]] = defaultdict(list)
    for pair in manifest["pairs"]:
        by_fold[int(pair["fold"])].append(pair)
    selected = []
    for fold in sorted(by_fold):
        selected.extend(by_fold[fold][:per_fold])
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--track-dir", type=Path, default=DEFAULT_TRACKS)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pairs-per-fold", type=int, default=4)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument(
        "--modes",
        default="baseline,repeat_cls4,semantic,role_permute",
    )
    args = parser.parse_args()
    args.manifest = args.manifest.resolve()
    args.track_dir = args.track_dir.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    visible = [
        x.strip()
        for x in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if x.strip()
    ]
    if not visible or any(x not in {"1", "2", "3"} for x in visible):
        raise RuntimeError(
            "M0 probe must use only physical GPU 1/2/3 via CUDA_VISIBLE_DEVICES"
        )
    torch.cuda.set_device(0)
    torch.set_num_threads(3)
    torch.manual_seed(20261228)
    np.random.seed(20261228)

    import sys
    sys.path.insert(0, str(ROOT / "code/SAMWISE"))
    # fairseq resolves pretrain/roberta.base relative to its model path.
    os.chdir(str(ROOT / "code/SAMWISE"))
    import spacy
    from datasets.transform_utils import VideoEvalDataset

    manifest = json.loads(args.manifest.read_text())
    pairs = select_pairs(manifest, args.pairs_per_fold)
    if args.max_pairs:
        pairs = pairs[: args.max_pairs]
    meta = json.loads(META.read_text())["videos"]
    model = load_samwise(args.checkpoint, "cuda")
    tokenizer = model.tokenizer
    nlp = spacy.load("en_core_web_sm")
    install_prompt_hooks(model, tokenizer, nlp)
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    score_path = args.output_dir / "scores.jsonl"
    completed = set()
    if score_path.exists():
        for line in score_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            completed.add(
                (
                    row["pair_id"],
                    row["caption_role"],
                    row["mode"],
                )
            )

    started = time.monotonic()
    rows = []
    with score_path.open("a") as sink:
        for pair_index, pair in enumerate(pairs):
            task_index = int(pair["task"])
            video = str(pair["video"])
            info = meta[video]
            n_frames = len(info["frames"])
            clip = pair["clip"]
            start, end = int(clip["start"]), int(clip["end"])
            task_masks, mask_meta = load_task_masks(
                args.track_dir,
                task_index,
                n_frames,
                online_clip=int(clip.get("clip"))
                if clip.get("clip") is not None
                else None,
            )
            obj_a = int(clip["candidate_a_object_id"])
            obj_b = int(clip["candidate_b_object_id"])
            if obj_a not in task_masks or obj_b not in task_masks:
                raise RuntimeError(
                    f"missing candidate tracks: {video} {obj_a}/{obj_b}"
                )
            mask_a = task_masks[obj_a]
            mask_b = task_masks[obj_b]
            frame_names = info["frames"][start:end]
            dataset = VideoEvalDataset(
                str(DATA_ROOT / "JPEGImages" / video),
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
            captions = {
                "primary": str(pair["primary"]["expression"]),
                "alternate": str(pair["alternate"]["expression"]),
            }
            for caption_role, caption in captions.items():
                role_masks, role_debug = build_role_masks(
                    caption,
                    tokenizer,
                    nlp,
                    expected_length=64,
                )
                role_tensor = torch.from_numpy(role_masks).bool().unsqueeze(0)
                for mode in modes:
                    key = (pair["pair_id"], caption_role, mode)
                    if key in completed:
                        continue
                    reset_state(model)
                    model._exp_mode = mode
                    model._exp_role_masks = role_tensor
                    model._exp_prompt_override = None
                    with torch.inference_mode():
                        output = model(
                            [images], [caption], [target]
                        )
                    support_a, support_b, margin, frames = (
                        candidate_support(
                            output["pred_masks"],
                            mask_a,
                            mask_b,
                            start,
                            end,
                        )
                    )
                    row = {
                        "pair_id": pair["pair_id"],
                        "task": task_index,
                        "fold": int(pair["fold"]),
                        "video": video,
                        "caption_role": caption_role,
                        "expression": caption,
                        "mode": mode,
                        "support_a": support_a,
                        "support_b": support_b,
                        "margin_a_minus_b": margin,
                        "support_frames": frames,
                        "role_counts": {
                            k: int(v)
                            for k, v in role_debug.items()
                            if k.endswith("_tokens")
                        },
                        "role_missing": model._exp_role_debug.get(
                            "role_missing_counts", {}
                        ),
                        "candidate_meta": mask_meta,
                    }
                    rows.append(row)
                    sink.write(json.dumps(row) + "\n")
                    sink.flush()
            if (pair_index + 1) % 2 == 0 or pair_index == 0:
                print(
                    json.dumps(
                        {
                            "pair": pair_index + 1,
                            "total": len(pairs),
                            "elapsed_s": round(
                                time.monotonic() - started, 2
                            ),
                        }
                    ),
                    flush=True,
                )

    # Summarize all completed rows by mode.  The paired metrics use the
    # same clip and candidate masks under primary/alternate captions.
    all_rows = [
        json.loads(line)
        for line in score_path.read_text().splitlines()
        if line.strip()
    ]
    lookup = {
        (
            row["pair_id"],
            row["caption_role"],
            row["mode"],
        ): row
        for row in all_rows
    }
    report = {
        "protocol": {
            "pairs_requested": len(pairs),
            "pairs_per_fold": args.pairs_per_fold,
            "modes": modes,
            "scope": "current K8 clip only; no future frames",
            "training": False,
            "model": str(args.checkpoint),
            "anchor_mode": os.environ.get("SAMWISE_ANCHOR_MODE"),
            "text_agg": os.environ.get("SAMWISE_TEXT_AGG"),
            "role_parser": "spaCy en_core_web_sm, diagnostic only",
            "warning": (
                "rule-based role prompts are not the trained slot module; "
                "a negative M0 does not refute the learnable M1 interface"
            ),
        },
        "modes": {},
    }
    for mode in modes:
        correct_primary = []
        correct_alternate = []
        margins = []
        oriented_margins = []
        pair_both = []
        support_frames = []
        missing = defaultdict(int)
        for pair_id in sorted({row["pair_id"] for row in all_rows}):
            p = lookup.get((pair_id, "primary", mode))
            a = lookup.get((pair_id, "alternate", mode))
            if p is None or a is None:
                continue
            mp = float(p["margin_a_minus_b"])
            ma = float(a["margin_a_minus_b"])
            cp = float(mp > 0)
            ca = float(ma < 0)
            correct_primary.append(cp)
            correct_alternate.append(ca)
            pair_both.append(float(cp and ca))
            margins.extend([mp, ma])
            oriented_margins.extend([mp, -ma])
            support_frames.extend(
                [int(p["support_frames"]), int(a["support_frames"])]
            )
            for k, v in p.get("role_missing", {}).items():
                missing[k] += int(v)
            for k, v in a.get("role_missing", {}).items():
                missing[k] += int(v)
        if not pair_both:
            continue
        report["modes"][mode] = {
            "pairs": len(pair_both),
            "correct_primary_A": float(np.mean(correct_primary)),
            "correct_alternate_B": float(np.mean(correct_alternate)),
            "paired_both_correct": float(np.mean(pair_both)),
            "oriented_margin_mean": float(np.mean(oriented_margins)),
            "oriented_margin_median": float(
                np.median(oriented_margins)
            ),
            "mean_support_frames": float(np.mean(support_frames)),
            "role_missing_total": dict(missing),
        }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
