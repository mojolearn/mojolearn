# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPECTRAL NORM BY POWER ITERATION (lane w1236, 2026-12-31): of A, or of A - B, m x n matrices or linear operators of which
nothing but products is asked. From a vector v of normal numbers (x_decomp/cells.mojo `rand_cell`, stream _START_STREAM of the seed),
each iteration makes u = A v and v = A^H u, each to length 1; the last length |A^H u| is the answer. It is never above the norm
but for rounding, and closes in on it the faster the further the second singular value is below the first.

A vector is divided by its largest entry before its squares are summed, so neither a small nor a large matrix leaves float32's
range. An iteration's words are its own kit's, given back when it ends, so `its` iterations hold no more than one; the vector goes
from one to the next where it lies, and one word comes home, after the last (of a complex matrix also a flag an iteration: whether
the vector has an imaginary part). CARE: once a call; the loop is over the iterations. State: none."""
from std.math import isfinite
from decomposition.planar_kit import KitPair, MxIntPtr, mx_ew, mx_keep, mx_lend, mx_mul, mx_over, mx_rows
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import _kit
from interpolative.decompose import IpSource, IpTimes, ip_normals, ip_refused
from x_decomp.cells import OP_SQRT
from x_decomp.linalg_ops_kit_run import LinKit, OP_ABS, OP_DIV, OP_MUL, OP_SUB

comptime _START_STREAM = 119


struct _Side[DEVICE: Bool](Movable):
    """One of the matrices: on the kit that `ip_spectral_norm` was given, or an operator's two products, laid out once."""
    var rows: Int
    var cols: Int
    var x: KitPair
    var forward: List[IpTimes[Self.DEVICE]]
    var back: List[IpTimes[Self.DEVICE]]

    def __init__(out self, src: IpSource[Self.DEVICE]) raises:
        self.rows = src.rows
        self.cols = src.cols
        self.x = src.x.copy()
        self.forward = List[IpTimes[Self.DEVICE]]()
        self.back = List[IpTimes[Self.DEVICE]]()
        if not src.laid():
            # (two vectors: the parts of a complex one, beside a complex matrix)
            self.forward.append(IpTimes[Self.DEVICE](src.view[0], False, 2, src.who))
            self.back.append(IpTimes[Self.DEVICE](src.view[0], True, 2, src.who))

    def times(mut self, mut home: LinKit, mut kit: LinKit, v: KitPair, turned: Bool) raises -> KitPair:
        """A v, or A^H v, of a column v of `kit`; the matrix stays `home`'s."""
        if self.x.re >= 0:
            var x = KitPair(_seen(home, kit, self.x.re), _seen(home, kit, self.x.im) if self.x.im >= 0 else -1)
            return mx_mul(kit, x, v, hx=turned)
        var n = kit.r(v.re)
        var row = kit.reshape(v.re, 1, n)
        if v.im >= 0:
            row = mx_over(kit, row, kit.reshape(v.im, 1, n))
        var made = self.back[0].rows(kit, row) if turned else self.forward[0].rows(kit, row)
        var m = kit.c(made)
        if v.im < 0:
            return KitPair(kit.reshape(made, m, 1), -1)
        var re = mx_rows(kit, made, 0, 1)
        var im = mx_rows(kit, made, 1, 2)
        return KitPair(kit.reshape(re, m, 1), kit.reshape(im, m, 1))


def _seen(mut home: LinKit, mut kit: LinKit, x: Int) raises -> Int:
    """`home`'s matrix x read by `kit` where it lies: no copy, and `kit` does not give it back."""
    if home.resident:
        return kit.add(-1, home.r(x), home.c(x), home.device(x))
    return kit.borrow(home.addr(x), home.r(x), home.c(x))


def _unit(mut kit: LinKit, x: KitPair, mut length: Int) raises -> KitPair:
    """The column x to length 1, and that length, 1 x 1; a column of zeros stays one (the kit's x / 0 is 0)."""
    var n = kit.r(x.re)
    var line = x.re if x.im < 0 else mx_over(kit, x.re, x.im)
    var top = kit.max_of(kit.ew(OP_ABS, line))
    var small = kit.ew(OP_DIV, line, top)
    var square = kit.mm(small, small, ta=True)
    var rest = kit.ew(OP_SQRT, square)
    length = kit.ew(OP_MUL, top, rest)
    var made = kit.ew(OP_DIV, small, rest)
    if x.im < 0:
        return KitPair(made, -1)
    return KitPair(mx_rows(kit, made, 0, n), mx_rows(kit, made, n, 2 * n))


def ip_spectral_norm[DEVICE: Bool](a: MxIntPtr, mut home: LinKit, first: IpSource[DEVICE], second: List[IpSource[DEVICE]],
                                   its: Int, seed: UInt64, who: String) raises -> Float32:
    """The estimate for `first`, less second[0] where there is one (module note)."""
    var one = _Side[DEVICE](first)
    var two = List[_Side[DEVICE]]()
    for k in range(len(second)):  # small-loop(at most one)
        two.append(_Side[DEVICE](second[k]))
    var length = 0
    var start = KitPair(ip_normals(home, one.cols, 1, seed, _START_STREAM), -1)
    var v = mx_keep(home, _unit(home, start, length))
    var answer = Float32(0.0)
    for turn in range(its):  # driver-loop: over the iterations, each from the vector the one before left
        var kit = _kit(a)
        try:
            var vk = mx_lend(kit, v)
            var u = one.times(home, kit, vk, False)
            if len(two) > 0:
                u = mx_ew(kit, OP_SUB, u, two[0].times(home, kit, vk, False))
            var uk = _unit(kit, u, length)
            var w = one.times(home, kit, uk, True)
            if len(two) > 0:
                w = mx_ew(kit, OP_SUB, w, two[0].times(home, kit, uk, True))
            var wk = _unit(kit, w, length)
            if turn == its - 1:
                answer = kit.word(length)
            else:
                var after = mx_keep(kit, wk)
                swap(v, after)  # (the words lent above live to here)
        finally:
            kit.close()
    _ = len(v.re)  # lent to the last iteration's kit
    if not isfinite(answer):
        raise ip_refused(who, "the products with the matrix are not finite float32 numbers")
    return answer
