# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A BROWNIAN PATH AS A FUNCTION of (seed, path, interval, time): asked at any times, in any order, by any steps, on any
device, it answers the same words, and nothing of it is stored between two passes.

THE INTERVAL [t0, t1] is cut into 2^24 ticks, float32's own resolution, and a time is its nearest tick. The path over the
whole interval is two normals a channel, its increment W and its SPACE-TIME AREA H = (1 / h) int (W_s - (s / h) W) ds, which is
independent of W with variance h / 12. A dyadic interval's halves follow from it by Brownian motion's own law given (W, H)
(Levy's construction with the area kept: J. Foster, T. Lyons, H. Oberhauser, SIAM J. Numer. Anal. 58 (2020) 1393; the
arithmetic is written out in docs/families/sde.md):

    Q = (3 / 2) H + Z,  Z ~ N(0, h / 16),  N ~ N(0, h / 12)
    left   W / 2 + Q,  H / 4 - Z / 2 + N / 2          right  W / 2 - Q,  H / 4 - Z / 2 - N / 2

THE DRAWS (randstreams/stream.mojo): one stream a path, (purpose BM_PURPOSE, the path's number). The interval `index` of level
`level` reads for its split, channel j, block ((2^level + index) m + j): words 0 and 1 give Z's normal, 2 and 3 N's. The whole
interval's own two are block j. So a normal belongs to a place of the tree and to nothing else.

AN INTERVAL BETWEEN TWO TICKS is the sum of its largest dyadic pieces from left to right, W = Wa + Wb and
U = Ua + hb Wa + Ub with U = int (W_s - W_start) ds = h (W / 2 + H): no small number is the difference of two large ones.

WHAT A STEP PAYS. The halves on the way to the last piece asked for are kept (4 m words a level): a step beside the last one
makes about two splits for each halving between its length and its largest dyadic piece, one or two in all where the steps are
a power of two of the interval, up to about 2 log2(ticks a step) otherwise. Which halves are kept changes no word.

One thread a path; no allocation, no state but the caller's words."""
from randstreams.stream import rs_block, rs_normal_words, rs_stream_words
from sde.words import IPtr, IS_BRIDGE, PC_TICK, SP_BRIDGE, SP_HEAD, SP_M, SP_NT, SP_PATHS, SP_SEED_HI, SP_SEED_LO, sp
from std.memory import bitcast
from usermodel.arith import UF32P, uadd, umul, usqrt, usub, udiv

comptime BM_DEPTH = 24
comptime BM_TICKS = 1 << BM_DEPTH
#: the counter's fourth word: the purposes 1 to 4 are mcrisk/streams.mojo's
comptime BM_PURPOSE = UInt32(5)


@always_inline
def bm_tree_words(m: Int) -> Int:
    """The words a path keeps: the whole interval's (W, H), then both halves' of each level on the way to the last piece."""
    return (2 + 4 * BM_DEPTH) * m


def bm_table(span: Float32) -> List[Float32]:
    """The standard deviations of W and H over the whole interval, then of Z and N at each level: once a call, on the host,
    so that every column reads the same words."""
    var words = List[Float32](capacity=2 + 2 * BM_DEPTH)
    words.append(usqrt(span))
    words.append(usqrt(udiv(span, Float32(12))))
    var length = span
    for _ in range(BM_DEPTH):  # small-loop(the levels)
        words.append(umul(Float32(0.25), usqrt(length)))
        words.append(usqrt(udiv(length, Float32(12))))
        length = umul(length, Float32(0.5))
    return words^


@fieldwise_init
struct BmPath(Copyable, Movable):
    """One path: its stream, its channels and where its words are."""

    var lo: UInt32
    var hi: UInt32
    var path: UInt32
    var m: Int
    var table: Int
    var tree: Int


@always_inline
def bm_path(spec: IPtr, tree: Int, path: Int) -> BmPath:
    """Path `path` of the call's seed, its words from ws[tree] on."""
    return BmPath(bitcast[DType.uint32](spec[unsafe_offset=SP_SEED_LO]), bitcast[DType.uint32](spec[unsafe_offset=SP_SEED_HI]),
                  UInt32(path), sp(spec, SP_M), sp(spec, SP_BRIDGE), tree)


@always_inline
def _pair(b: BmPath, block: Int) -> SIMD[DType.float32, 2]:
    var w = rs_block(rs_stream_words(b.lo, b.hi, b.path, BM_PURPOSE), UInt64(block))
    return SIMD[DType.float32, 2](rs_normal_words(w[0], w[1]), rs_normal_words(w[2], w[3]))


def bm_open(b: BmPath, prm: UF32P, ws: UF32P, iw: IPtr):
    """The whole interval's (W, H); no half is known."""
    for j in range(b.m):
        var z = _pair(b, j)
        ws[unsafe_offset=b.tree + j] = umul(prm[unsafe_offset=b.table], z[0])
        ws[unsafe_offset=b.tree + b.m + j] = umul(prm[unsafe_offset=b.table + 1], z[1])
    iw[unsafe_offset=IS_BRIDGE] = Int32(0)
    iw[unsafe_offset=IS_BRIDGE + 1] = Int32(0)


@always_inline
def _node(b: BmPath, level: Int, index: Int) -> Int:
    """Where a known interval's (W, H) are."""
    if level == 0:
        return b.tree
    return b.tree + 2 * b.m + (level - 1) * 4 * b.m + (index & 1) * 2 * b.m


def _split(b: BmPath, prm: UF32P, ws: UF32P, level: Int, index: Int):
    """Both halves of interval `index` of level `level`, which is known."""
    var at = _node(b, level, index)
    var left = _node(b, level + 1, 0)
    var right = left + 2 * b.m
    var first = ((1 << level) + index) * b.m
    for j in range(b.m):
        var z = _pair(b, first + j)
        var w = umul(Float32(0.5), ws[unsafe_offset=at + j])
        var h = ws[unsafe_offset=at + b.m + j]
        var own = umul(prm[unsafe_offset=b.table + 2 + 2 * level], z[0])
        var turn = umul(Float32(0.5), umul(prm[unsafe_offset=b.table + 3 + 2 * level], z[1]))
        var q = uadd(umul(Float32(1.5), h), own)
        var mean = usub(umul(Float32(0.25), h), umul(Float32(0.5), own))
        ws[unsafe_offset=left + j] = uadd(w, q)
        ws[unsafe_offset=right + j] = usub(w, q)
        ws[unsafe_offset=left + b.m + j] = uadd(mean, turn)
        ws[unsafe_offset=right + b.m + j] = usub(mean, turn)


def _reach(b: BmPath, prm: UF32P, ws: UF32P, iw: IPtr, level: Int, index: Int) -> Int:
    """Where interval `index` of level `level` stands, made if it is not known. The path's two ints: the interval of level
    (second int) - 1 whose halves were made last, and that count of levels."""
    if level == 0:
        return b.tree
    var last = Int(iw[unsafe_offset=IS_BRIDGE])
    var deep = Int(iw[unsafe_offset=IS_BRIDGE + 1])
    var same = min(deep, level)
    while same > 0 and (last >> (deep - same)) != (index >> (level - same + 1)):  # small-loop(the levels)
        same -= 1
    if same < level:
        for up in range(same, level):  # small-loop(the levels)
            _split(b, prm, ws, up, index >> (level - up))
        iw[unsafe_offset=IS_BRIDGE] = Int32(index >> 1)
        iw[unsafe_offset=IS_BRIDGE + 1] = Int32(level)
    return _node(b, level, index)


def bm_interval(b: BmPath, prm: UF32P, ws: UF32P, iw: IPtr, first: Int, last: Int, w_at: Int, u_at: Int):
    """The path's increment over the ticks first .. last into ws[w_at ..], and the integral of what it has moved since
    `first` into ws[u_at ..], m words each."""
    for j in range(b.m):
        ws[unsafe_offset=w_at + j] = Float32(0)
        ws[unsafe_offset=u_at + j] = Float32(0)
    var at = first
    while at < last:  # small-loop(the largest dyadic pieces: at most two a level)
        var size = BM_TICKS if at == 0 else at & (0 - at)
        while size > last - at:  # small-loop(the levels)
            size = size >> 1
        var level = BM_DEPTH
        var whole = size
        while whole > 1:  # small-loop(the levels)
            whole = whole >> 1
            level -= 1
        var node = _reach(b, prm, ws, iw, level, at >> (BM_DEPTH - level))
        var length = umul(prm[unsafe_offset=PC_TICK], Float32(Int32(size)))
        for j in range(b.m):
            var w = ws[unsafe_offset=node + j]
            var moved = uadd(umul(Float32(0.5), w), ws[unsafe_offset=node + b.m + j])
            var before = ws[unsafe_offset=w_at + j]
            ws[unsafe_offset=u_at + j] = uadd(uadd(ws[unsafe_offset=u_at + j], umul(length, before)), umul(length, moved))
            ws[unsafe_offset=w_at + j] = uadd(before, w)
        at += size


@always_inline
def bm_query_words(m: Int) -> Int:
    """The words of one path asked for its own sake (`bm_query`)."""
    return bm_tree_words(m) + 2 * m


def bm_query(prm: UF32P, spec: IPtr, ws: UF32P, iw: IPtr, w_all: UF32P, u_all: UF32P, path: Int, first: Int, count: Int):
    """sde.brownian_interval for one path: its increments and integrals over the intervals first .. first + count - 1 of the
    call's SP_NT, whose ends stand behind the call's ints (the starts, then the ends), into (intervals, paths, m)."""
    var m = sp(spec, SP_M)
    var paths = sp(spec, SP_PATHS)
    var asked = sp(spec, SP_NT)
    var b = bm_path(spec, 0, path)
    var w_at = bm_tree_words(m)
    if first == 0:
        bm_open(b, prm, ws, iw)
    for q in range(first, min(first + count, asked)):  # driver-loop: over the intervals of one launch
        bm_interval(b, prm, ws, iw, sp(spec, SP_HEAD + q), sp(spec, SP_HEAD + asked + q), w_at, w_at + m)
        for j in range(m):
            w_all[unsafe_offset=(q * paths + path) * m + j] = ws[unsafe_offset=w_at + j]
            u_all[unsafe_offset=(q * paths + path) * m + j] = ws[unsafe_offset=w_at + m + j]
