"""Workdir-aware copy of the frozen P1 runtime.

All algorithm functions are byte-for-byte equivalent in behavior to
p1_d16_full793_v1/runtime.py. Only D and R are redirected through environment
variables so official valid artifacts never touch the valid_u outputs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from guard_p1_stage15 import guard
from p1_d9 import repair
from p1_d11 import Evidence, execute, gather, stack
from p1_stage13 import group
from qfeatures import features
from relation import relation
from route_p1_d10 import boxfit
from stream_p1_stage13 import Block as Block13
from stream_p1_stage13 import Stream as Stream13
from stream_p1_stage14 import Block as Block14
from stream_p1_stage14 import Stream as Stream14
from stream_p1_stage14 import mask_iou as stage14_mask_iou
from stream_p1_stage15 import Evidence as Extra
from swap_p1_d10 import spatial


D = Path(os.environ["OFFICIAL_WORK_DIR"])
R = Path(os.environ.get("OFFICIAL_REPORTS_ROOT", D.parents[1]))


def evidence(x):
    e = Evidence.__new__(Evidence)
    e.m, e.q, e.meta, e.ids = (
        x["masks"],
        x["quality"],
        x["meta"],
        x["ids"],
    )
    e.ok = e.ids >= 0
    e.ok[:, :, 0] = False
    e.sim = x["sims"][:, :, 0]
    e.fit = boxfit(e.m, x["loc"])
    a, b = e.fit, e.fit[:, :, :1]
    e.win = (a >= 0.5) & (a > b) & e.ok
    e.excl = e.win & (b <= 0.2)
    e.against = (b >= 0.5) & (b > a) & e.ok
    e.next = {
        i - 1: i
        for i, (j, k, _n) in enumerate(e.meta)
        if i > 0 and tuple(e.meta[i - 1, :2]) == (j, k - 1)
    }
    e.repair = np.stack(
        [
            repair(
                ids[..., None]
                == np.flatnonzero((rep >= 0).sum(0) >= 3),
                sim,
                q,
                ids >= 0,
            )
            for ids, rep, sim, q in zip(
                e.ids, x["allrep"], x["sims"], e.q
            )
        ]
    ) if "allrep" in x else np.stack(
        [
            repair(
                ids[..., None]
                == np.array(
                    [
                        h
                        for h in np.unique(ids)
                        if h >= 0 and (ids == h).any(1).sum() >= 3
                    ],
                    int,
                ),
                sim,
                q,
                ids >= 0,
            )
            for ids, sim, q in zip(e.ids, x["sims"], e.q)
        ]
    )
    return e


def descriptor(e, x, edge):
    return features(
        e,
        x["loc"],
        x["clip"].astype(np.float32),
        edge[..., [0, 1, 2, 3, 5, 8]],
        x["sims"],
    )


def upstream(e, old, top, orig, d4, pred):
    bc = execute(np.where(orig, old, 0), e.ok)
    d9 = stack(bc, e.repair)
    add = execute(np.where(d4, top, 0), e.ok)
    add *= gather(e.win, add).any(1)[:, None]
    base = stack(d9, add)
    extended = stack(base, e.extend(base))
    past = np.zeros(len(base), bool)
    for i, j in e.next.items():
        past[j] = base[i].any()
    prior = past.copy()
    for i, j in e.next.items():
        prior[j] |= past[i]
    diff = pred - pred[:, :1]
    good = (diff > 0).all(2)
    n = e.win.sum(1)
    conf = ((e.q - e.q[:, :, :1]) * e.ok).sum(1) > 0

    def pick(mask):
        ok = good & mask
        choice = np.where(
            ok.any(1),
            np.where(ok, diff[..., 0], -np.inf).argmax(1),
            0,
        )
        return stack(extended, execute(choice, e.ok))

    extra = stack(
        pick((n > 0) & prior[:, None]),
        pick((n >= 2) & conf),
    )
    frame = stack(
        base, extra * (gather(e.sim, extra) < 0.5)
    )
    return dict(BC=bc, D9=d9, D10=base, frame=frame)


def choices(x, tasks):
    logits = np.stack(
        [np.load(D / f"logits{t}.npy") for t in range(2)]
    )
    rep = x["rep"]
    valid = (rep >= 0).any(1)
    raw = np.zeros((2, *valid.shape))
    for j, job in enumerate(
        json.loads((D / "jobs.json").read_text())
    ):
        raw[:, job["i"]] = logits[:, j, 0]
    raw = np.where(valid[None], raw, -100.0)
    center = raw - raw.max(-1, keepdims=True)
    feat = np.zeros((*valid.shape, 8))
    feat[..., 2] = center.mean(0).clip(-6, 0) / 3
    feat[..., 3] = np.abs(center[0] - center[1]).clip(0, 6) / 3
    for a in range(0, len(valid), 32):
        sl = slice(a, a + 32)
        masks = np.unpackbits(
            x["masks"][sl], axis=-1
        ).astype(bool)
        feat[sl, :, 0], feat[sl, :, 1] = spatial(
            masks, rep[sl], x["loc"][sl], masks[:, :, 1]
        )
        for local, (task_idx, _k, _n) in enumerate(
            x["meta"][sl]
        ):
            if valid[a + local].sum() >= 2 and not group(
                tasks[task_idx]
            ):
                feat[a + local, :, 4:] = relation(
                    tasks[task_idx]["expression"],
                    masks[local],
                    rep[a + local],
                )
    return {
        "first": np.where(valid, raw[0], -1e4),
        "rotated": np.where(valid, raw[1], -1e4),
        "symmetric": np.where(
            valid,
            feat
            @ np.load(D / "weights.npz")["symmetric"],
            -1e4,
        ),
    }


def downstream(x, tasks, acts, pred, scores):
    last = None
    d10 = acts["D10"]
    nd = np.zeros_like(d10)
    confirm = nd.copy()
    family = nd.copy()
    for i, (j, k, n) in enumerate(x["meta"]):
        task = tasks[j]
        if last != j:
            last = j
            state13 = Stream13(task, "noun")
            state14 = Stream14()
            state15 = Extra()
        linked = {
            key: x[key][i, :n]
            for key in ("masks", "boxes", "identity", "quality")
        }
        loc = x["loc"][i, :n]
        pre = state13.step(
            k,
            Block13(linked, loc),
            d10[i, :n],
            acts["frame"][i, :n],
            pred[i],
        )
        block = Block14(task, linked, loc)
        nd[i, :n] = state14.step(k, block, pre)
        confirm[i, :n] = guard(
            linked,
            state15.step(k, task, linked, loc, block),
        )["confirm"]
        rep = x["rep"][i, :n]
        if group(task) or (rep >= 0).any(0).sum() < 2:
            continue
        choice = scores["symmetric"][i].argmax()
        if any(
            value[i, choice]
            <= np.delete(value[i], choice).max()
            for value in scores.values()
        ):
            continue
        branch = rep[:, choice]
        masks = np.unpackbits(
            linked["masks"], axis=-1
        ).astype(bool)
        ok = (
            (branch > 0)
            & masks[:, 0].any((1, 2))
            & (
                stage14_mask_iou(
                    masks[np.arange(n), branch], masks[:, 0]
                )
                <= 0.2
            )
        )
        if ok.sum() >= max(3, (n + 1) // 2) and not (
            (branch[ok] == 1).any()
            and (branch[ok] > 1).any()
        ):
            family[i, :n] = branch * ok
    acts.update(
        G=nd, D15=stack(nd, confirm), combined=stack(nd, confirm, family)
    )
    return acts


def competition(x, pred):
    X, V, B = x["X"], x["V"], x["B"]
    idx = np.arange(len(X))
    sc = pred.astype(float).mean(0)
    ordered = np.sort(np.where(V, sc[:, 1:], -1), axis=1)
    top = np.where(V, sc[:, 1:], -1).argmax(1) + 1
    alt = X[idx, top]
    avg = (X[:, 1:] * V[:, :, None]).sum(1) / V.sum(1).clip(1)[:, None]
    comp = np.c_[
        B,
        alt,
        alt - X[:, 0],
        alt - avg,
        (sc[idx, top] - sc[:, 0]) * 100,
        sc[:, 0],
        sc[idx, top],
        ordered[:, -1] - ordered[:, -2],
        V.sum(1),
        pred.astype(float).std(0)[idx, top],
        np.eye(4)[top],
    ]
    return top, sc, comp


def d4desc(x, pred, b2, b3):
    X, V, B = x["X"], x["V"], x["B"]
    top, sc, _ = competition(x, pred)
    alt = X[np.arange(len(X)), top]
    avg = (X[:, 1:] * V[:, :, None]).sum(1) / V.sum(1).clip(1)[:, None]
    ordered = np.sort(np.where(V, sc[:, 1:], -1), axis=1)
    opp = b2[:, 0] - b2[:, 1]
    net = b3[:, 0] - b3[:, 1]
    return np.c_[
        B,
        X[:, 0],
        alt,
        avg,
        alt - X[:, 0],
        alt - avg,
        (X[:, 1:] * V[..., None]).reshape(len(X), -1),
        np.where(V, sc[:, 1:] - sc[:, :1], 0),
        V,
        x["fraction"],
        sc,
        pred.std(0),
        ordered,
        b2,
        b3,
        opp,
        net,
        ordered[:, -1] - ordered[:, -2],
        np.eye(4)[top],
    ]

