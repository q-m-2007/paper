"""GroundingDINO Swin-B detection with causal per-video visual-feature reuse.

For each video, the Swin-B image tower is run once per frame.  All prompts
for that video reuse the frozen visual feature maps, while text encoding and
the grounding transformer are evaluated exactly as in the official model.
This changes no detector semantics and only removes redundant image-tower
work across multiple expressions on the same video.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image


ROOT = Path("/mnt/data0/qiaomai/Documents")


def _setup_imports():
    for extra in (ROOT / "GroundingDINO", ROOT):
        if str(extra) not in sys.path:
            sys.path.insert(0, str(extra))

    import groundingdino.datasets.transforms as T
    import GroundingDINO.groundingdino.models.GroundingDINO.ms_deform_attn as mda
    from GroundingDINO.groundingdino.models.GroundingDINO.bertwarper import (
        generate_masks_with_special_tokens_and_transfer_map,
    )
    from GroundingDINO.groundingdino.util.misc import (
        inverse_sigmoid,
        nested_tensor_from_tensor_list,
    )
    from GroundingDINO.groundingdino.util.inference import load_model

    # The official CUDA extension is not built in this environment. The
    # reference PyTorch implementation is already shipped by GroundingDINO.
    mda.MultiScaleDeformableAttnFunction.apply = staticmethod(
        lambda value, spatial_shapes, level_start_index, sampling_locations,
        attention_weights, im2col_step: mda.multi_scale_deformable_attn_pytorch(
            value, spatial_shapes, sampling_locations, attention_weights
        )
    )
    return (
        T,
        generate_masks_with_special_tokens_and_transfer_map,
        inverse_sigmoid,
        nested_tensor_from_tensor_list,
        load_model,
    )


def encode_text(
    model,
    caption,
    generate_masks_fn,
    device,
):
    tokenized = model.tokenizer(
        [caption], padding="longest", return_tensors="pt"
    ).to(device)
    (
        text_self_attention_masks,
        position_ids,
        _,
    ) = generate_masks_fn(
        tokenized, model.specical_tokens, model.tokenizer
    )
    if text_self_attention_masks.shape[1] > model.max_text_len:
        text_self_attention_masks = text_self_attention_masks[
            :, : model.max_text_len, : model.max_text_len
        ]
        position_ids = position_ids[:, : model.max_text_len]
        tokenized["input_ids"] = tokenized["input_ids"][:, : model.max_text_len]
        tokenized["attention_mask"] = tokenized["attention_mask"][
            :, : model.max_text_len
        ]
        tokenized["token_type_ids"] = tokenized["token_type_ids"][
            :, : model.max_text_len
        ]

    if model.sub_sentence_present:
        tokenized_for_encoder = {
            k: v for k, v in tokenized.items() if k != "attention_mask"
        }
        tokenized_for_encoder["attention_mask"] = text_self_attention_masks
        tokenized_for_encoder["position_ids"] = position_ids
    else:
        tokenized_for_encoder = tokenized

    bert_output = model.bert(**tokenized_for_encoder)
    encoded_text = model.feat_map(bert_output["last_hidden_state"])
    text_token_mask = tokenized.attention_mask.bool()

    if encoded_text.shape[1] > model.max_text_len:
        encoded_text = encoded_text[:, : model.max_text_len]
        text_token_mask = text_token_mask[:, : model.max_text_len]
        position_ids = position_ids[:, : model.max_text_len]
        text_self_attention_masks = text_self_attention_masks[
            :, : model.max_text_len, : model.max_text_len
        ]

    return {
        "encoded_text": encoded_text,
        "text_token_mask": text_token_mask,
        "position_ids": position_ids,
        "text_self_attention_masks": text_self_attention_masks,
    }


def tile_text(text, batch_size: int):
    return {
        k: v.expand(batch_size, *v.shape[1:]).clone()
        for k, v in text.items()
    }


@torch.inference_mode()
def encode_visual_chunk(
    model,
    xs,
    nested_tensor_fn,
    device,
):
    samples = nested_tensor_fn([x.to(device) for x in xs])
    features, poss = model.backbone(samples)
    srcs, masks, out_pos = [], [], list(poss)
    for level, feat in enumerate(features):
        src, mask = feat.decompose()
        srcs.append(model.input_proj[level](src))
        masks.append(mask)
    if model.num_feature_levels > len(srcs):
        base_len = len(srcs)
        for level in range(base_len, model.num_feature_levels):
            if level == base_len:
                src = model.input_proj[level](features[-1].tensors)
            else:
                src = model.input_proj[level](srcs[-1])
            mask = F.interpolate(
                samples.mask[None].float(), size=src.shape[-2:]
            ).to(torch.bool)[0]
            pos_level = model.backbone[1](
                type(features[-1])(src, mask)
            ).to(src.dtype)
            srcs.append(src)
            masks.append(mask)
            out_pos.append(pos_level)
    return srcs, masks, out_pos


@torch.inference_mode()
def detect_from_visual(
    model,
    visual,
    text_one,
    inverse_sigmoid_fn,
    threshold: float,
):
    srcs0, masks0, poss0 = visual
    batch = int(srcs0[0].shape[0])
    text = tile_text(text_one, batch)
    hs, reference, _, _, _ = model.transformer(
        srcs0,
        masks0,
        None,
        poss0,
        None,
        None,
        text,
    )
    pred_boxes = []
    for ref, embed, layer_hs in zip(
        reference[:-1], model.bbox_embed, hs
    ):
        delta = embed(layer_hs)
        pred_boxes.append(
            (delta + inverse_sigmoid_fn(ref)).sigmoid()
        )
    boxes = torch.stack(pred_boxes)[-1]
    logits = torch.stack(
        [
            embed(layer_hs, text)
            for embed, layer_hs in zip(model.class_embed, hs)
        ]
    )[-1]

    scores_all = logits.sigmoid().amax(-1)
    scores, idx = torch.topk(scores_all, 5, dim=1)
    selected = boxes.gather(
        1, idx[..., None].expand(-1, -1, 4)
    )
    rows = torch.cat([selected, scores[..., None]], -1).cpu().numpy()
    result = []
    for row in rows:
        result.append(row[row[:, 4] > threshold].tolist())
    return result


def write_payload(dest: Path, video, exp_id, prompt, trusted, frames, boxes, seconds):
    payload = {
        "video": video,
        "exp_id": exp_id,
        "prompt": prompt,
        "trusted": bool(trusted),
        "frames": frames,
        "boxes": boxes,
        "seconds": float(seconds),
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False))
    tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "GroundingDINO_SwinB_local.py",
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=ROOT / "weights/groundingdino_swinb_cogcoor.pth",
    )
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.15)
    parser.add_argument("--max-videos", type=int, default=0)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args()

    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError((args.shard_index, args.num_shards))
    torch.set_num_threads(3)
    torch.manual_seed(0)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if torch.cuda.is_available() and visible not in {"2", "3"}:
        raise ValueError("Swin-B detector only permits GPU2 or GPU3")

    (
        transforms,
        generate_masks_fn,
        inverse_sigmoid_fn,
        nested_tensor_fn,
        load_model,
    ) = _setup_imports()
    device = torch.device("cuda")

    model = load_model(
        str(args.config), str(args.ckpt), "cuda"
    ).to(device).eval()
    transform = transforms.Compose(
        [
            transforms.RandomResize([800], max_size=1333),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225],
            ),
        ]
    )

    tasks = json.loads(args.tasks.read_text())
    meta = json.loads(
        (args.root / "meta_expressions.json").read_text()
    )["videos"]
    args.out.mkdir(parents=True, exist_ok=True)

    by_video = defaultdict(lambda: defaultdict(list))
    for ordinal, task in enumerate(tasks):
        video = str(task["video"])
        prompt = str(task["target_prompt"]).strip().lower().rstrip(".") + "."
        trusted = (
            bool(task["parser_ok"])
            and task["target_source"] == "parsed_target"
        )
        by_video[video][(prompt, trusted)].append((ordinal, task))

    started = time.monotonic()
    video_list = [v for v in meta if v in by_video]
    video_list = [
        v
        for i, v in enumerate(video_list)
        if i % args.num_shards == args.shard_index
    ]
    if args.max_videos:
        video_list = video_list[: args.max_videos]
    shard_tasks = sum(
        len(items)
        for video in video_list
        for items in by_video[video].values()
    )
    text_cache = {}
    processed = 0

    for vi, video in enumerate(video_list):
        groups = by_video[video]
        pending = {}
        for key, items in groups.items():
            prompt, trusted = key
            missing = [
                (ordinal, task)
                for ordinal, task in items
                if not (
                    args.out / f"{video}_{task['exp_id']}.json"
                ).exists()
            ]
            if missing:
                pending[key] = (items, missing)
        if not pending:
            continue

        frames = list(meta[video]["frames"])
        for (prompt, trusted), (items, missing) in list(pending.items()):
            if not trusted:
                for _, task in missing:
                    dest = args.out / f"{video}_{task['exp_id']}.json"
                    write_payload(
                        dest, video, task["exp_id"], prompt, False,
                        frames, [[] for _ in frames], 0.0,
                    )
                processed += len(missing)
                del pending[(prompt, trusted)]
        if not pending:
            print(
                vi + 1, len(video_list), video, processed, shard_tasks,
                round(time.monotonic() - started, 1),
                flush=True,
            )
            continue

        print(
            "visual", vi + 1, len(video_list), video, len(frames),
            "groups", len(pending), flush=True,
        )
        frame_tensors = []
        for name in frames:
            with Image.open(
                args.root / "JPEGImages" / video / (name + ".jpg")
            ) as image:
                x, _ = transform(image.convert("RGB"), None)
            frame_tensors.append(x)

        visual_chunks = []
        for start in range(0, len(frame_tensors), args.batch):
            chunk = frame_tensors[start : start + args.batch]
            visual_chunks.append(
                encode_visual_chunk(
                    model, chunk, nested_tensor_fn, device
                )
            )
        del frame_tensors

        for (prompt, trusted), (items, missing) in pending.items():
            tick = time.monotonic()
            caption = prompt
            if caption not in text_cache:
                text_cache[caption] = encode_text(
                    model, caption, generate_masks_fn, device
                )
            text_one = text_cache[caption]
            detections = []
            for visual in visual_chunks:
                detections.extend(
                    detect_from_visual(
                        model,
                        visual,
                        text_one,
                        inverse_sigmoid_fn,
                        args.threshold,
                    )
                )
            elapsed = time.monotonic() - tick
            if len(detections) != len(frames):
                raise ValueError((video, len(detections), len(frames)))
            for _, task in missing:
                dest = args.out / f"{video}_{task['exp_id']}.json"
                write_payload(
                    dest, video, task["exp_id"], prompt, True,
                    frames, detections, elapsed,
                )
            processed += len(missing)
            print(
                "detect", processed, shard_tasks, video, prompt,
                round(elapsed, 3), round(time.monotonic() - started, 1),
                flush=True,
            )
        del visual_chunks
        torch.cuda.empty_cache()

    print("DONE", processed, shard_tasks, round(time.monotonic() - started, 1))


if __name__ == "__main__":
    main()
