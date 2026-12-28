#!/usr/bin/env python3
"""Capture SAMWISE internal dual-branch text-instance representations."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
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
os.environ["SAMWISE_GATE_STATS"] = "1"

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path("/mnt/data0/qiaomai/Documents")
UP = ROOT / "reports/upstream_candidate_recovery_v1"
EXP_DIR = UP / "samwise_native_identity_binding_small_v1"
PREFIX_DIR = UP / "samwise_native_p1_prefix5_v1"
TRACK_DIR = UP / "clip_reseed_full529_sorted_union_v1"
TASK_MANIFEST = (
    ROOT
    / "reports/p2_identity_metric_v1/k8_always_train529_v1"
    / "tasks/cache249_plus_extra200_plus_v3/tasks.json"
)
META = ROOT / "data/MeViS_v1/train/meta_expressions.json"
MASK_DICT = ROOT / "data/MeViS_v1/train/mask_dict.json"
MANIFEST = EXP_DIR / "identity_binding_small20_manifest.json"
MANIFEST_SHA = "d0f10a14907dcf5ef23d135e1998a4dcd73488879744620cf04bed1463c6cd60"

sys.path.insert(0, str(PREFIX_DIR))
import run_prefix5_native_dual_v1 as p5  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clip_groups(
    track_path: Path, n_frames: int, target_clip: int, start: int, end: int
) -> tuple[list[int], np.ndarray]:
    with np.load(track_path, allow_pickle=False) as archive:
        positions = archive["frame_pos"].astype(np.int64)
        object_ids = archive["obj_id"].astype(np.int64)
        raw_clips = (
            archive["clip_id"].astype(np.int64)
            if "clip_id" in archive.files
            else positions // 8
        )
        packed = archive["packed_masks"]
    online_clips = np.where(
        raw_clips >= 100000, raw_clips - 100000, positions // 8
    ).astype(np.int64)
    masks = p5.m0.unpack96(packed)
    nonempty = masks.reshape(len(masks), -1).any(axis=1)
    keep = (
        nonempty
        & (online_clips == int(target_clip))
        & (positions >= int(start))
        & (positions < int(end))
    )
    positions = positions[keep]
    object_ids = object_ids[keep]
    masks = masks[keep]
    grouped: dict[int, np.ndarray] = {}
    for pos, oid, mask in zip(
        positions.tolist(), object_ids.tolist(), masks
    ):
        local = int(pos) - int(start)
        if not (0 <= local < int(end - start)):
            continue
        if oid not in grouped:
            grouped[oid] = np.zeros(
                (int(end - start), 96, 96), dtype=bool
            )
        grouped[oid][local] |= mask
    object_ids_sorted = sorted(grouped)
    if not object_ids_sorted:
        raise RuntimeError(("empty clip candidate pool", track_path, target_clip))
    stacked = np.stack([grouped[oid] for oid in object_ids_sorted], axis=0)
    return object_ids_sorted, stacked.astype(bool)


def _bank_state(model) -> dict:
    return {
        "keys": sorted(int(k) for k in model.memory_bank),
        "entries": {
            str(k): p5._entry_summary(model.memory_bank[k])
            for k in sorted(model.memory_bank)
        },
    }


class BindingCapture:
    """Read-only observation of the two decoder branches and CMT responses."""

    def __init__(self, model, target_start: int, target_end: int):
        self.model = model
        self.target_start = int(target_start)
        self.target_end = int(target_end)
        self.frames: dict[int, dict] = {}
        self.cmt_text: dict[int, np.ndarray] = {}
        self.original = {}
        self.adapter_originals = {}
        self.hook = None
        self._in_observation = False
        self.native_cme_calls = 0
        self.clip_full_gpu = None
        self.clip_valid_cpu = None
        self.prompt_tokens = None
        self.full_tokens = None
        self.valid_tokens = None

    def _record(self, branch: str, frame: int, output) -> None:
        if not (self.target_start <= int(frame) < self.target_end):
            return
        raw = p5._raw_mask_logits(output)
        if raw is None:
            raise RuntimeError(("missing raw mask logits", branch, frame))
        prob96, binary96 = p5._logits_to_96(raw)
        pix = output.pix_feat_with_mem
        if pix is None:
            raise RuntimeError(("missing pix_feat_with_mem", branch, frame))
        row = self.frames.setdefault(int(frame), {})
        row[branch] = {
            "prob96": prob96.astype(np.float32),
            "mask_binary96": binary96.astype(bool),
            "pix_feat": pix.detach().float().cpu().half().numpy(),
            "obj_ptr": (
                output.obj_ptr.detach().float().cpu().numpy()
                if output.obj_ptr is not None
                else None
            ),
            "early_obj_ptr": (
                output.early_obj_ptr.detach().float().cpu().numpy()
                if output.early_obj_ptr is not None
                else None
            ),
            "object_score": (
                output.object_score_logits.detach().float().cpu().numpy()
                if output.object_score_logits is not None
                else None
            ),
        }

    def __enter__(self):
        model = self.model
        self.original = {
            "early": model._early_fusion_stage,
            "w": model.compute_decoder_out_w_mem,
            "n": model.compute_decoder_out_no_mem,
        }
        original_early = self.original["early"]
        original_w = self.original["w"]
        original_n = self.original["n"]

        def early_wrapper(T, samples, txt, attention_mask):
            vis, state, full = original_early(
                T, samples, txt, attention_mask
            )
            self.clip_full_gpu = (
                full.detach() if torch.is_tensor(full) else None
            )
            self.clip_valid_cpu = (
                (~attention_mask).detach().bool().cpu()
                if torch.is_tensor(attention_mask)
                else None
            )
            return vis, state, full

        def w_wrapper(
            backbone_out, idx, memory_idx, memory_bank, motion=None
        ):
            out = original_w(
                backbone_out,
                idx,
                memory_idx,
                memory_bank,
                motion=motion,
            )
            model._last_audit_frame = int(memory_idx)
            if self.target_start <= int(memory_idx) < self.target_end:
                self._record("memory", int(memory_idx), out)
                will_native = bool(
                    model.use_cme_head
                    and os.environ.get("SAMWISE_ORACLE_DISABLE_CME", "0")
                    != "1"
                    and memory_idx - model.last_frame_cme_applied
                    >= model.cme_decision_window - 1
                    and memory_idx > model.cme_decision_window
                )
                if not will_native:
                    snapshot = p5._snapshot_model_state(model)
                    self._in_observation = True
                    try:
                        with torch.inference_mode():
                            observed = original_n(
                                backbone_out, idx, motion=motion
                            )
                        self._record("nomem", int(memory_idx), observed)
                    finally:
                        self._in_observation = False
                    p5._restore_model_state(model, snapshot)
            return out

        def n_wrapper(backbone_out, idx, motion=None):
            out = original_n(backbone_out, idx, motion=motion)
            frame = getattr(model, "_last_audit_frame", None)
            if frame is not None:
                self._record("nomem", int(frame), out)
            return out

        model._early_fusion_stage = early_wrapper
        model.compute_decoder_out_w_mem = w_wrapper
        model.compute_decoder_out_no_mem = n_wrapper

        def cme_hook(_module, _inputs, _output):
            if not self._in_observation:
                self.native_cme_calls += 1

        self.hook = model.conditional_memory_encoder.register_forward_hook(
            cme_hook
        )

        for stage, adapter in enumerate(model.cmt_adapters):
            ca = adapter.ca_V2T
            original_forward = ca.forward
            self.adapter_originals[stage] = original_forward

            def make_wrapper(stage_index, fn):
                def wrapped(*args, **kwargs):
                    output = fn(*args, **kwargs)
                    tgt = args[0] if args else kwargs.get("tgt")
                    memory = (
                        args[1]
                        if len(args) > 1
                        else kwargs.get("memory")
                    )
                    if torch.is_tensor(tgt) and torch.is_tensor(memory):
                        clip_start = int(
                            getattr(model, "_binding_clip_start", 0)
                        )
                        clip_end = int(
                            getattr(model, "_binding_clip_end", clip_start + 1)
                        )
                        bt = int(tgt.shape[1])
                        if bt == clip_end - clip_start:
                            for local in range(bt):
                                frame = clip_start + local
                                if not (
                                    self.target_start
                                    <= frame
                                    < self.target_end
                                ):
                                    continue
                                row = self.frames.setdefault(frame, {})
                                row[f"cmt{stage_index}_pre"] = (
                                    tgt[:, local, :]
                                    .detach()
                                    .float()
                                    .cpu()
                                    .half()
                                    .numpy()
                                )
                                row[f"cmt{stage_index}_post"] = (
                                    output[:, local, :]
                                    .detach()
                                    .float()
                                    .cpu()
                                    .half()
                                    .numpy()
                                )
                                if stage_index not in self.cmt_text:
                                    self.cmt_text[stage_index] = (
                                        memory[:, local, :]
                                        .detach()
                                        .float()
                                        .cpu()
                                        .half()
                                        .numpy()
                                    )
                    return output
                return wrapped

            ca.forward = make_wrapper(stage, original_forward)
        return self

    def finalize_clip(self, model, clip_start: int, clip_end: int) -> None:
        if not (self.target_start < clip_end and self.target_end > clip_start):
            return
        if self.clip_full_gpu is None or self.clip_valid_cpu is None:
            raise RuntimeError(("missing text state", clip_start, clip_end))
        with torch.inference_mode():
            prompt = model.sam.sam_prompt_encoder._embed_text(
                self.clip_full_gpu.float()
            )
        if prompt.ndim != 3 or prompt.shape[-1] != 256:
            raise RuntimeError(("unexpected prompt shape", tuple(prompt.shape)))
        self.prompt_tokens = (
            prompt.detach().float().cpu().half()[0].numpy()
        )
        self.full_tokens = (
            self.clip_full_gpu.detach().float().cpu().half()[0].numpy()
        )
        self.valid_tokens = self.clip_valid_cpu[0].numpy()

    def __exit__(self, exc_type, exc, tb):
        model = self.model
        model._early_fusion_stage = self.original["early"]
        model.compute_decoder_out_w_mem = self.original["w"]
        model.compute_decoder_out_no_mem = self.original["n"]
        for stage, adapter in enumerate(model.cmt_adapters):
            adapter.ca_V2T.forward = self.adapter_originals[stage]
        if self.hook is not None:
            self.hook.remove()
            self.hook = None
        return False


def _run_sequence(
    model,
    *,
    video: str,
    exp_id: str,
    caption: str,
    prefix_end: int,
    target_start: int,
    target_end: int,
    capture: bool,
    image_cache: dict[int, torch.Tensor],
):
    from datasets.transform_utils import VideoEvalDataset

    # The first use of the video creates the exact same tensor transform as
    # prefix5; subsequent roles reuse the unchanged CPU tensors.
    if not image_cache:
        meta = json.loads(META.read_text())["videos"]
        info = meta[video]
        dataset = VideoEvalDataset(
            str(p5.m0.DATA_ROOT / "JPEGImages" / video),
            info["frames"],
            max_size=1024,
        )
        for pos in range(prefix_end):
            image_cache[pos] = dataset[pos][0]

    p5._reset(model)
    final_binary = {}
    final_prob_target = {}
    raw_final = {}
    gate_stats = {}
    bank_state = {}
    cm = (
        BindingCapture(model, target_start, target_end)
        if capture
        else contextlib.nullcontext()
    )
    target_final_binary = {}
    target_final_prob = {}
    with cm as cap:
        for start in range(0, int(prefix_end), 8):
            end = min(int(prefix_end), start + 8)
            images = torch.stack(
                [image_cache[pos] for pos in range(start, end)]
            ).cuda()
            model._binding_clip_start = start
            model._binding_clip_end = end
            target = {
                "vid": video,
                "eid": str(exp_id),
                "frame_ids": list(range(start, end)),
                "size": torch.as_tensor(
                    images.shape[-2:], device=images.device
                ),
            }
            with torch.inference_mode():
                output = model([images], [caption], [target])
            raw, probs, binaries = p5._normalize_image_output(output)
            for local, frame in enumerate(range(start, end)):
                final_binary[int(frame)] = binaries[local].copy()
                raw_final[int(frame)] = raw[local].copy()
                if target_start <= frame < target_end:
                    target_final_prob[int(frame)] = probs[local].copy()
                    target_final_binary[int(frame)] = (
                        binaries[local].copy()
                    )
            if capture:
                cap.finalize_clip(model, start, end)
            gate_stats[str(start)] = list(
                getattr(model, "_gate_stats", [0, 0])
            )
            del output, raw, probs, binaries, images
            torch.cuda.empty_cache()
        bank_state = _bank_state(model)
    return {
        "final_binary": final_binary,
        "raw_final": raw_final,
        "target_final_prob": target_final_prob,
        "target_final_binary": target_final_binary,
        "gate_stats": gate_stats,
        "bank_state": bank_state,
        "capture": cap if capture else None,
    }


def _save_role_npz(
    path: Path,
    *,
    cap: BindingCapture,
    captured: dict,
    start: int,
    end: int,
) -> None:
    arrays = {}
    if cap.prompt_tokens is not None:
        arrays["prompt_tokens"] = cap.prompt_tokens
    if cap.full_tokens is not None:
        arrays["full_tokens"] = cap.full_tokens
    if cap.valid_tokens is not None:
        arrays["valid_tokens"] = cap.valid_tokens
    for stage, value in sorted(cap.cmt_text.items()):
        arrays[f"cmt{stage}_text"] = value
    for frame in range(start, end):
        row = cap.frames.get(frame)
        if row is None:
            raise RuntimeError(("missing captured frame", frame))
        arrays[f"f{frame}_native_prob96"] = np.asarray(
            captured["target_final_prob"][frame], dtype=np.float32
        )
        arrays[f"f{frame}_native_binary96"] = np.asarray(
            captured["target_final_binary"][frame], dtype=bool
        )
        for branch in ("memory", "nomem"):
            branch_row = row.get(branch)
            if branch_row is None:
                raise RuntimeError(("missing branch", frame, branch))
            arrays[f"f{frame}_{branch}_prob96"] = branch_row["prob96"]
            arrays[f"f{frame}_{branch}_binary96"] = branch_row[
                "mask_binary96"
            ]
            arrays[f"f{frame}_{branch}_pix_feat"] = branch_row["pix_feat"]
            for key in ("obj_ptr", "early_obj_ptr", "object_score"):
                value = branch_row[key]
                if value is not None:
                    arrays[f"f{frame}_{branch}_{key}"] = value
        for stage in range(3):
            for suffix in ("pre", "post"):
                key = f"cmt{stage}_{suffix}"
                if key in row:
                    arrays[f"f{frame}_{key}"] = row[key]
    np.savez(path, **arrays)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-pairs", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=p5.m0.DEFAULT_CKPT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "raw").mkdir(exist_ok=True)
    (args.output_dir / "candidates").mkdir(exist_ok=True)

    if _sha256(MANIFEST) != MANIFEST_SHA:
        raise RuntimeError("identity binding manifest sha256 mismatch")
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

    manifest = json.loads(MANIFEST.read_text())
    pairs = list(manifest["pairs"])
    selected = list(enumerate(pairs))[args.shard_index :: args.shard_count]
    if args.limit_pairs:
        selected = selected[: args.limit_pairs]
    task_specs = json.loads(TASK_MANIFEST.read_text())
    meta = json.loads(META.read_text())["videos"]
    mask_dict = json.loads(MASK_DICT.read_text())
    model = p5.m0.load_samwise(args.checkpoint, "cuda")
    model._dump_conf = False
    started = time.monotonic()
    pair_reports = {}
    parity = {}

    for order, (manifest_index, pair) in enumerate(selected):
        task_index = int(pair["task"])
        video = str(pair["video"])
        fold = int(pair["fold"])
        clip = pair["clip"]
        start, end = int(clip["start"]), int(clip["end"])
        n_frames = int(task_specs[task_index]["frames"])
        if end > n_frames:
            raise RuntimeError(("clip exceeds cache frames", pair["pair_id"]))
        primary = pair["primary"]
        alternate = pair["alternate"]
        alt_index = (manifest_index + 7) % len(pairs)
        while pairs[alt_index]["video"] == video:
            alt_index = (alt_index + 1) % len(pairs)
        shuffled_pair = pairs[alt_index]
        shuffled_caption = str(
            shuffled_pair["primary"]["expression"]
        )
        captions = {
            "primary": str(primary["expression"]),
            "alternate": str(alternate["expression"]),
            "neutral": "object",
            "shuffled": shuffled_caption,
        }
        exp_ids = {
            "primary": str(primary["exp_id"]),
            "alternate": str(alternate["exp_id"]),
            "neutral": str(primary["exp_id"]),
            "shuffled": str(primary["exp_id"]),
        }

        track_path = TRACK_DIR / f"task_{task_index:04d}_sam3_points.npz"
        object_ids, candidate_masks = _clip_groups(
            track_path, n_frames, int(clip["clip"]), start, end
        )
        if int(clip["candidate_a_object_id"]) not in object_ids:
            raise RuntimeError(("missing candidate A", pair["pair_id"]))
        if int(clip["candidate_b_object_id"]) not in object_ids:
            raise RuntimeError(("missing candidate B", pair["pair_id"]))
        gt_primary = np.stack(
            [
                p5.m1.decode_gt96(
                    mask_dict, str(primary["anno_id"]), pos
                )
                for pos in range(start, end)
            ],
            axis=0,
        )
        gt_alternate = np.stack(
            [
                p5.m1.decode_gt96(
                    mask_dict, str(alternate["anno_id"]), pos
                )
                for pos in range(start, end)
            ],
            axis=0,
        )
        candidate_path = args.output_dir / "candidates" / (
            f"task{task_index:04d}_clip{int(clip['clip'])}.npz"
        )
        np.savez(
            candidate_path,
            candidate_ids=np.asarray(object_ids, dtype=np.int64),
            candidate_masks=candidate_masks.astype(bool),
            frame_positions=np.asarray(
                list(range(start, end)), dtype=np.int64
            ),
            gt_primary=gt_primary.astype(bool),
            gt_alternate=gt_alternate.astype(bool),
        )
        image_cache = {}
        pair_report = {
            "pair_id": pair["pair_id"],
            "task": task_index,
            "fold": fold,
            "video": video,
            "clip": clip,
            "primary": primary,
            "alternate": alternate,
            "captions": captions,
            "candidate_ids": object_ids,
            "candidate_pool_count": len(object_ids),
            "candidate_npz": str(candidate_path),
            "roles": {},
        }

        for role, caption in captions.items():
            captured = _run_sequence(
                model,
                video=video,
                exp_id=exp_ids[role],
                caption=caption,
                prefix_end=end,
                target_start=start,
                target_end=end,
                capture=True,
                image_cache=image_cache,
            )
            plain = _run_sequence(
                model,
                video=video,
                exp_id=exp_ids[role],
                caption=caption,
                prefix_end=end,
                target_start=start,
                target_end=end,
                capture=False,
                image_cache=image_cache,
            )
            frame_set = set(captured["final_binary"]) | set(
                plain["final_binary"]
            )
            binary_equal = all(
                np.array_equal(
                    captured["final_binary"][f],
                    plain["final_binary"][f],
                )
                for f in frame_set
            )
            raw_diff = max(
                float(
                    np.max(
                        np.abs(
                            captured["raw_final"][f]
                            - plain["raw_final"][f]
                        )
                    )
                )
                for f in frame_set
            )
            bank_equal = captured["bank_state"] == plain["bank_state"]
            gate_equal = captured["gate_stats"] == plain["gate_stats"]
            role_parity = {
                "binary_exact_all_frames": bool(binary_equal),
                "raw_max_abs_diff_all_frames": raw_diff,
                "bank_state_digest_exact_all_clips": bool(bank_equal),
                "gate_stats_exact_all_clips": bool(gate_equal),
                "captured_native_cme_calls": int(
                    captured["capture"].native_cme_calls
                ),
                "target_frames_captured": int(
                    len(captured["capture"].frames)
                ),
                "expected_target_frames": int(end - start),
                "pass": bool(
                    binary_equal
                    and raw_diff <= 1e-5
                    and bank_equal
                    and gate_equal
                    and len(captured["capture"].frames) == end - start
                ),
            }
            if not role_parity["pass"]:
                raise RuntimeError(
                    ("parity failure", pair["pair_id"], role, role_parity)
                )
            parity[f"{pair['pair_id']}:{role}"] = role_parity
            role_path = args.output_dir / "raw" / (
                f"task{task_index:04d}_{role}.npz"
            )
            _save_role_npz(
                role_path,
                cap=captured["capture"],
                captured=captured,
                start=start,
                end=end,
            )
            pair_report["roles"][role] = {
                "caption": caption,
                "exp_id": exp_ids[role],
                "parity": role_parity,
                "raw_path": str(role_path),
                "gate_stats": captured["gate_stats"],
            }
            del captured, plain
            torch.cuda.empty_cache()

        pair_reports[pair["pair_id"]] = pair_report
        print(
            json.dumps(
                {
                    "pair": pair["pair_id"],
                    "done": order + 1,
                    "total": len(selected),
                    "elapsed_s": round(time.monotonic() - started, 2),
                }
            ),
            flush=True,
        )

    suffix = f"shard{args.shard_index}"
    output = {
        "shard": args.shard_index,
        "shard_count": args.shard_count,
        "pairs": pair_reports,
        "parity": parity,
        "elapsed_s": round(time.monotonic() - started, 2),
    }
    (args.output_dir / f"extract_{suffix}.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "shard": args.shard_index,
                "pairs": len(pair_reports),
                "elapsed_s": output["elapsed_s"],
                "output": str(args.output_dir / f"extract_{suffix}.json"),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
