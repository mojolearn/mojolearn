# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TENSOR TRAINS AND RINGS (lane w1362, 2026-12-31), and the low rank part of a tensor.

  tt_fit     X[i, j, ..] = G_1[i] G_2[j] .., a product of matrices, core k of shape (r_k, I_k, r_{k+1}) with r_0 = r_N = 1: the singular
             value decompositions of Oseledets (2011), one mode after another, U the core and S V' what the next one splits. At full
             ranks exact; else within sqrt(N - 1) of the best train of those ranks
  tr_fit     the same with r_0 = r_N > 1 and the trace of the product (Zhao et al. 2016): the first split gives the two ranks of the first
             core at once
  rpca_fit   X = D + E, D of low rank in every unfolding and E with few entries (Goldfarb and Qin 2014, as Lu et al. 2013 and TensorLy
             iterate it): D's copies J_n by singular value thresholding, E by soft thresholding, multipliers whose weight grows

Each column of a U has its largest entry positive. A mode is split after the one before it: that loop is the algorithm, and the matrix it
splits is smaller each time. CARE: the loops are over modes and iterations. No state."""
from decomposition.planar_kit import MxIntPtr, mx_rows
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import _kit, _svd_flip, _svd_own
from tensordec.cp import cp_kept, cp_lent
from tensordec.steps import (
    TnArray, tn_count, tn_first, tn_fits, tn_folded, tn_length, tn_permuted, tn_refused, tn_unfolded,
)
from x_decomp.cells import OP_SOFT
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_AXPY, OP_MUL, OP_SCALE, OP_SUB


struct TrMade(Movable):
    """The cores, each (r I, r') on the host or the device, and the ranks r_0 .. r_N."""
    var cores: List[Planar]
    var ranks: List[Int]

    def __init__(out self, var cores: List[Planar], var ranks: List[Int]):
        self.cores = cores^
        self.ranks = ranks^


def _split(mut kit: LinKit, x: Int, k: Int, mut rest: Int) raises -> Int:
    """x ~ U R at rank k: U (rows, k) answered, R = S V' (k, cols)."""
    var rows = kit.r(x)
    var cols = kit.c(x)
    var u = 0
    var s = 0
    var vt = 0
    _svd_own(kit, x, rows, cols, u, s, vt)
    _svd_flip(kit, u, vt, min(rows, cols))
    var some = mx_rows(kit, vt, 0, k)
    var values = tn_first(kit, s, k)
    var column = kit.reshape(values, k, 1)
    rest = kit.ew(OP_MUL, some, column)
    return tn_first(kit, u, k)


def tt_fit(a: MxIntPtr, x: TnArray, order: List[Int], dims: List[Int], ranks: List[Int]) raises -> TrMade:
    """The train of x with its axes in `order`, as a tensor of extents `dims` (tensor_train_matrix: the axes in pairs, `dims` their
    products). ranks: N + 1, the ends 1; a rank larger than a split has is that one's."""
    var kit = _kit(a)
    try:
        var all = tn_count(dims)
        var given = x.on(kit, 1, all)
        var left = tn_permuted(kit, given, x.dims, order, 1, all)
        return _train(kit, left, dims, ranks)
    finally:
        kit.close()


def _train(mut kit: LinKit, x: Int, dims: List[Int], ranks: List[Int]) raises -> TrMade:
    var n = len(dims)
    var cores = List[Planar]()
    var made: List[Int] = [1]
    var left = x
    var r = 1
    for k in range(n - 1):  # driver-loop: over the modes
        var rows = r * dims[k]
        var cols = kit.n(left) // rows
        var flat = kit.reshape(left, rows, cols)
        var next = min(ranks[k + 1], min(rows, cols))
        var rest = 0
        var u = _split(kit, flat, next, rest)
        cores.append(cp_kept(kit, u))
        made.append(next)
        left = rest
        r = next
    var last = kit.reshape(left, r * dims[n - 1], 1)
    cores.append(cp_kept(kit, last))
    made.append(1)
    return TrMade(cores^, made^)


def tr_fit(a: MxIntPtr, x: TnArray, ranks: List[Int], mode: Int, who: String) raises -> TrMade:
    """The ring of x; ranks: N + 1, the two ends equal. mode: the one that is split first, where the rank in front of it and the one
    behind it must fit into it together."""
    var n = len(x.dims)
    var dims = List[Int]()  # from `mode` on, and round
    var at = List[Int]()
    var order = List[Int]()
    for k in range(n):  # small-loop(the modes)
        var j = (mode + k) % n
        order.append(j)
        dims.append(x.dims[j])
        at.append(ranks[j])
    at.append(ranks[mode])
    var all = tn_count(dims)
    var kit = _kit(a)
    try:
        var given = x.on(kit, 1, all)
        var turned = tn_permuted(kit, given, x.dims, order, dims[0], all // dims[0])
        var both = at[0] * at[1]
        if both > min(dims[0], all // dims[0]):
            raise tn_refused(who, "the ranks " + String(at[0]) + " and " + String(at[1]) + " beside mode " + String(mode) + " need "
                + String(both) + " singular vectors of an unfolding that has " + String(min(dims[0], all // dims[0]))
                + ": take smaller ones, or another mode")
        var rest = 0
        var u = _split(kit, turned, both, rest)  # (I, r0 r1)
        var blocks: List[Int] = [dims[0], at[0], at[1]]
        var first_back: List[Int] = [1, 0, 2]
        var cores = List[Planar]()
        var core = tn_permuted(kit, u, blocks, first_back, at[0] * dims[0], at[1])
        cores.append(cp_kept(kit, core))
        # R (r0 r1, rest) as (r1, rest, r0): the ring's other end goes round behind the last mode
        var wide = all // dims[0]
        var ends: List[Int] = [at[0], at[1], wide]
        var round: List[Int] = [1, 2, 0]
        var left = tn_permuted(kit, rest, ends, round, at[1], wide * at[0])
        var r = at[1]
        var made: List[Int] = [at[0], r]
        for k in range(1, n - 1):  # driver-loop: over the modes
            var rows = r * dims[k]
            var cols = kit.n(left) // rows
            var flat = kit.reshape(left, rows, cols)
            var next = min(at[k + 1], min(rows, cols))
            var behind = 0
            var v = _split(kit, flat, next, behind)
            cores.append(cp_kept(kit, v))
            made.append(next)
            left = behind
            r = next
        var last = kit.reshape(left, r * dims[n - 1], at[0])
        cores.append(cp_kept(kit, last))
        made.append(at[0])
        if mode == 0:
            return TrMade(cores^, made^)
        # back to the order of the modes
        var in_order = List[Planar]()
        var ranks_made = List[Int]()
        for j in range(n):  # small-loop(the modes)
            var k = (j - mode + n) % n
            in_order.append(cores[k].copy())
            ranks_made.append(made[k])
        ranks_made.append(ranks_made[0])
        return TrMade(in_order^, ranks_made^)
    finally:
        kit.close()


def tr_whole(mut kit: LinKit, cores: List[TnArray], who: String) raises -> Int:
    """The tensor of a train or a ring, (1, all): the cores (r, I, r') multiplied from the first to the last, and, of a ring, the trace
    over its ends."""
    var r0 = cores[0].dims[0]
    var size: List[Int] = [r0]
    for k in range(len(cores)):  # small-loop(the modes)
        size.append(cores[k].dims[1])
    size.append(cores[len(cores) - 1].dims[2])
    tn_fits(size, who)
    var t = cores[0].on(kit, r0 * cores[0].dims[1], cores[0].dims[2])
    for k in range(1, len(cores)):  # driver-loop: over the modes
        ref c = cores[k]
        var m = c.on(kit, c.dims[0], c.dims[1] * c.dims[2])
        var made = kit.mm(t, m)
        t = kit.reshape(made, kit.n(made) // c.dims[2], c.dims[2])
    if r0 == 1:
        return kit.reshape(t, 1, kit.n(t))
    var middle = kit.n(t) // (r0 * r0)
    var blocks: List[Int] = [r0, middle, r0]
    var order: List[Int] = [1, 0, 2]
    var lines = tn_permuted(kit, t, blocks, order, middle, r0 * r0)
    var one = kit.eye(r0, r0)
    var ends = kit.reshape(one, r0 * r0, 1)
    var traced = kit.mm(lines, ends)
    return kit.reshape(traced, 1, middle)


# ---------------------------------------------------------------- the low rank part


struct RpAsk(Copyable, Movable):
    """robust_pca's settings."""
    var tol: Float64
    var reg_e: Float64
    var reg_j: Float64
    var mu: Float64
    var mu_most: Float64
    var rate: Float64
    var most: Int

    def __init__(out self, tol: Float64, reg_e: Float64, reg_j: Float64, mu: Float64, mu_most: Float64, rate: Float64, most: Int):
        self.tol = tol
        self.reg_e = reg_e
        self.reg_j = reg_j
        self.mu = mu
        self.mu_most = mu_most
        self.rate = rate
        self.most = most


struct RpMade(Movable):
    var low: Planar
    var sparse: Planar
    var errors: List[Float32]

    def __init__(out self, var low: Planar, var sparse: Planar, var errors: List[Float32]):
        self.low = low^
        self.sparse = sparse^
        self.errors = errors^


def _thresholded(mut kit: LinKit, x: Int, by: Float64) raises -> Int:
    """U soft(S, by) V' of x."""
    var rows = kit.r(x)
    var cols = kit.c(x)
    var u = 0
    var s = 0
    var vt = 0
    _svd_own(kit, x, rows, cols, u, s, vt)
    var less = kit.ew(OP_SOFT, s, scalar=by)
    var scaled = kit.ew(OP_MUL, u, less)
    return kit.mm(scaled, vt)


def rpca_fit(a: MxIntPtr, x: TnArray, mask: List[TnArray], ask: RpAsk, who: String) raises -> RpMade:
    """The two parts of x (module note). `mask`, 1 where a value is known: E is not held down where none is."""
    var dims = x.dims.copy()
    var n = len(dims)
    var all = tn_count(dims)
    var low = Planar(0, 0, False)
    var few = Planar(0, 0, False)
    var along = Planar(0, 0, False)  # the multiplier of X = D + E
    var kept = List[Planar]()  # those of D = J_n
    var home = _kit(a)
    try:
        var none = home.zeros(1, all)
        low = cp_kept(home, none)
        few = cp_kept(home, none)
        along = cp_kept(home, none)
        for _ in range(n):  # driver-loop: over the modes
            kept.append(cp_kept(home, none))
    finally:
        home.close()
    var errors = List[Float32]()
    var mu = ask.mu
    var step = 0
    while step < ask.most:  # driver-loop: over the iterations
        var kit = _kit(a)
        try:
            var xk = x.on(kit, 1, all)
            var d = cp_lent(kit, low)
            var e = cp_lent(kit, few)
            var l = cp_lent(kit, along)
            var over = 1.0 / mu
            var gone = kit.ew(OP_SUB, xk, e)
            var sum = kit.ew(OP_AXPY, gone, l, scalar=over)
            var copies = List[Int]()
            var holds = List[Int]()
            for k in range(n):  # driver-loop: over the modes
                var hold = cp_lent(kit, kept[k])
                var aim = kit.ew(OP_AXPY, d, hold, scalar=-over)
                var wide = tn_unfolded(kit, aim, dims, k)
                var cut = _thresholded(kit, wide, ask.reg_j * over)
                var j = tn_folded(kit, cut, dims, k)
                var with_hold = kit.ew(OP_AXPY, j, hold, scalar=over)
                sum = kit.ew(OP_ADD, sum, with_hold)
                copies.append(j)
                holds.append(hold)
            d = kit.ew(OP_SCALE, sum, scalar=1.0 / Float64(n + 1))
            var left = kit.ew(OP_SUB, xk, d)
            var raw = kit.ew(OP_AXPY, left, l, scalar=over)
            e = kit.ew(OP_SOFT, raw, scalar=ask.reg_e * over)
            if len(mask) > 0:
                # (a value nobody knows: E takes whatever is there)
                var known = mask[0].on(kit, 1, all)
                var ones = kit.constant(Float32(1.0))
                var less = kit.ew(OP_SCALE, known, scalar=-1.0)
                var unknown = kit.ew(OP_ADD, less, ones)
                var one = kit.ew(OP_MUL, e, known)
                var two = kit.ew(OP_MUL, raw, unknown)
                e = kit.ew(OP_ADD, one, two)
            var apart = kit.ew(OP_SUB, left, e)
            l = kit.ew(OP_AXPY, l, apart, scalar=mu)
            var gaps: List[Int] = [tn_length(kit, apart)]
            var next = List[Planar]()
            for k in range(n):  # driver-loop: over the modes
                var off = kit.ew(OP_SUB, copies[k], d)
                var hold = kit.ew(OP_AXPY, holds[k], off, scalar=mu)
                gaps.append(tn_length(kit, off))
                next.append(cp_kept(kit, hold))
            var words = kit.words_of(gaps)
            var worst = words[0]
            for k in range(1, len(words)):  # small-loop(a number a mode)
                worst = max(worst, words[k])
            if not (worst < Float32(3.0e38)):
                raise tn_refused(who, "the iteration left float32: scale the tensor")
            errors.append(worst)
            mu = min(mu * ask.rate, ask.mu_most)
            step += 1
            if Float64(worst) < ask.tol:
                step = ask.most
            var next_low = cp_kept(kit, d)
            var next_few = cp_kept(kit, e)
            var next_along = cp_kept(kit, l)
            swap(low, next_low)  # (the words lent above live to the kit's end)
            swap(few, next_few)
            swap(along, next_along)
            swap(kept, next)
            _ = next_low.rows
            _ = next_few.rows
            _ = next_along.rows
            _ = len(next)
        finally:
            kit.close()
    return RpMade(low^, few^, errors^)
