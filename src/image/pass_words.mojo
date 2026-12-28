# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What the resampling operations decide of a call's orders and lengths before a pass, once a call, for the device
(image/resample_device.mojo) and the CPU column (image/host/resample_host.mojo). No state, no launch."""
from image.resample_body import IMG_MAX_RANK, IW_IN, IW_LEN, IW_OUT, IW_RANK


def img_orders(p: List[Int], at: Int, rank: Int) -> List[Int]:
    """The spline order of each axis (request words at `at`), -1 on an unused axis."""
    var o = List[Int](length=IMG_MAX_RANK, fill=-1)
    for a in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        o[a] = p[at + a]
    return o^


def img_pass_plan(rank: Int, in_d: List[Int], out_d: List[Int]) -> List[Int32]:
    var pi = List[Int32](length=IW_LEN, fill=Int32(1))
    pi[IW_RANK] = Int32(rank)
    for ax in range(IMG_MAX_RANK):  # small-loop(IMG_MAX_RANK words)
        pi[IW_IN + ax] = Int32(in_d[ax])
        pi[IW_OUT + ax] = Int32(out_d[ax])
    return pi^


def img_pass_words(axis: Int, rank: Int, in_d: List[Int], out_d: List[Int]) -> Int:
    """The words the pass over `axis` writes (the last axis first: the axes from `axis` on have their output length)."""
    var n = 1
    for b in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        n *= out_d[b] if b >= axis else in_d[b]
    return n


def img_top_order(o: List[Int], rank: Int) -> Int:
    var t = -1
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if o[ax] > t:
            t = o[ax]
    return t


def img_any_order(o: List[Int], rank: Int, want: Int) -> Bool:
    for ax in range(rank):  # small-loop(rank <= IMG_MAX_RANK)
        if o[ax] == want:
            return True
    return False
