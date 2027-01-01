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
splits is smaller each time. CARE: the loops are over modes and iterations; rpca_fit's tensor and mask go to the column once, and its
distances come home in one copy every RP_LOOK iterations, where it decides whether to end. No state."""
from decomposition.planar_kit import MxIntPtr, mx_rows
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import _kit, _svd_flip, _svd_own
from interpolative.norm_estimate import _seen
from tensordec.cp import cp_kept, cp_lent
from tensordec.steps import (
    TN_TRUNCATED, TnArray, tn_count, tn_first, tn_fits, tn_folded, tn_length, tn_permuted, tn_refused, tn_right, tn_unfolded,
)
from x_decomp.cells import OP_FMA, OP_MAX, OP_SOFT
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_ADDS, OP_AXPY, OP_MUL, OP_SCALE, OP_SUB

#: the iterations of rpca_fit between two looks at its distances
comptime RP_LOOK = 8


struct TrWay(ImplicitlyCopyable, Movable):
    """How a split's singular vectors are found (steps.mojo `tn_right`), and the seed of the numbers a range is drawn by."""
    var svd: Int
    var seed: UInt64

    def __init__(out self, svd: Int, seed: UInt64):
        self.svd = svd
        self.seed = seed


struct TrMade(Movable):
    """The cores, each (r I, r') on the host or the device, and the ranks r_0 .. r_N."""
    var cores: List[Planar]
    var ranks: List[Int]

    def __init__(out self, var cores: List[Planar], var ranks: List[Int]):
        self.cores = cores^
        self.ranks = ranks^


def _split(mut kit: LinKit, x: Int, k: Int, by: TrWay, place: Int, mut rest: Int) raises -> Int:
    """x ~ U R at rank k: U (rows, k) answered, R = S V' (k, cols). By the other two ways R = U' x, the same. `place`: of the split, whose drawn
    columns are its own."""
    var rows = kit.r(x)
    var cols = kit.c(x)
    if by.svd != TN_TRUNCATED:
        var turned = kit.transpose(x)
        var found = tn_right(kit, turned, k, by.svd, by.seed, place)
        rest = kit.mm(found, x, ta=True)
        return found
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


def tt_fit(a: MxIntPtr, x: TnArray, order: List[Int], dims: List[Int], ranks: List[Int], by: TrWay) raises -> TrMade:
    """The train of x with its axes in `order`, as a tensor of extents `dims` (tensor_train_matrix: the axes in pairs, `dims` their
    products). ranks: N + 1, the ends 1; a rank larger than a split has is that one's."""
    var kit = _kit(a)
    try:
        var all = tn_count(dims)
        var given = x.on(kit, 1, all)
        var left = tn_permuted(kit, given, x.dims, order, 1, all)
        var cores = List[Planar]()
        var made: List[Int] = [1]
        _train(kit, left, dims, ranks, 0, 1, by, cores, made)
        return TrMade(cores^, made^)
    finally:
        kit.close()


def _train(mut kit: LinKit, x: Int, dims: List[Int], ranks: List[Int], first: Int, end: Int, by: TrWay,
           mut cores: List[Planar], mut made: List[Int]) raises:
    """The cores of the modes from `first` on, and the rank behind each, added to those there are; x begins with the last rank of `made`
    and ends with the rank `end`."""
    var n = len(dims)
    var left = x
    var r = made[len(made) - 1]
    for k in range(first, n - 1):  # driver-loop: over the modes
        var rows = r * dims[k]
        var cols = kit.n(left) // rows
        var flat = kit.reshape(left, rows, cols)
        var next = min(ranks[k + 1], min(rows, cols))
        var rest = 0
        var u = _split(kit, flat, next, by, k, rest)
        cores.append(cp_kept(kit, u))
        made.append(next)
        left = rest
        r = next
    var last = kit.reshape(left, r * dims[n - 1], end)
    cores.append(cp_kept(kit, last))
    made.append(end)


def tr_fit(a: MxIntPtr, x: TnArray, ranks: List[Int], mode: Int, by: TrWay, who: String) raises -> TrMade:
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
        var u = _split(kit, turned, both, by, 0, rest)  # (I, r0 r1)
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
        var made: List[Int] = [at[0], at[1]]
        _train(kit, left, dims, at, 1, at[0], by, cores, made)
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


struct RpPath(Movable):
    """What the gradient of a fit goes back along (lane w1432; tensordec/unrolled.mojo), kept where `keeps`: the parts and the multipliers each
    look began with, its iterations and the weight of its first one."""
    var keeps: Bool
    var states: List[List[Planar]]
    var turns: List[Int]
    var weights: List[Float64]

    def __init__(out self, keeps: Bool):
        self.keeps = keeps
        self.states = List[List[Planar]]()
        self.turns = List[Int]()
        self.weights = List[Float64]()


def _thresholded(mut kit: LinKit, x: Int, by: Float64, mut u: Int, mut s: Int, mut vt: Int) raises -> Int:
    """U soft(S, by) V' of x, and its singular value decomposition."""
    var rows = kit.r(x)
    var cols = kit.c(x)
    _svd_own(kit, x, rows, cols, u, s, vt)
    var less = kit.ew(OP_SOFT, s, scalar=by)
    var scaled = kit.ew(OP_MUL, u, less)
    return kit.mm(scaled, vt)


def rpca_fit(a: MxIntPtr, x: TnArray, mask: List[TnArray], ask: RpAsk, who: String, mut path: RpPath) raises -> RpMade:
    """The two parts of x (module note). `mask`, 1 where a value is known: E is not held down where none is. `path`: what is kept of the way."""
    var dims = x.dims.copy()
    var n = len(dims)
    var all = tn_count(dims)
    # D, E, the multiplier of X = D + E, and those of D = J_n
    var kept = List[Planar]()
    var errors = List[Float32]()
    var home = _kit(a)
    try:
        var given = x.on(home, 1, all)
        var known = -1
        var unknown = -1
        if len(mask) > 0:
            known = mask[0].on(home, 1, all)
            var less = home.ew(OP_SCALE, known, scalar=-1.0)
            unknown = home.ew(OP_ADDS, less, scalar=1.0)
        var none = home.zeros(1, all)
        for _ in range(3 + n):  # driver-loop: over the parts and their multipliers
            kept.append(cp_kept(home, none))
        var mu = ask.mu
        var step = 0
        while step < ask.most:  # driver-loop: over the looks, RP_LOOK iterations each
            var kit = _kit(a)
            try:
                var xk = _seen(home, kit, given)
                var seen = _seen(home, kit, known) if known >= 0 else -1
                var unseen = _seen(home, kit, unknown) if unknown >= 0 else -1
                var state = List[Int]()
                for k in range(3 + n):  # driver-loop: over the parts and their multipliers
                    state.append(cp_lent(kit, kept[k]))
                var gaps = List[Int]()
                var trace = List[Int]()  # (not written by this fit's iterations)
                var turns = min(RP_LOOK, ask.most - step)
                if path.keeps:
                    path.turns.append(turns)
                    path.weights.append(mu)
                for _ in range(turns):  # driver-loop: over the iterations
                    gaps.append(rpca_iterated[False](kit, xk, seen, unseen, dims, ask, mu, state, trace))
                    mu = min(mu * ask.rate, ask.mu_most)
                var words = kit.words_of(gaps)
                for t in range(turns):  # small-loop(a number an iteration)
                    if not (words[t] < Float32(3.0e38)):
                        raise tn_refused(who, "the iteration left float32: scale the tensor")
                errors.extend(Span(words))
                step += turns
                if Float64(words[turns - 1]) < ask.tol:
                    step = ask.most
                var next = List[Planar]()
                for k in range(3 + n):  # driver-loop: over the parts and their multipliers
                    next.append(cp_kept(kit, state[k]))
                swap(kept, next)  # (the words lent above live to the kit's end)
                if path.keeps:
                    path.states.append(next^)
                else:
                    _ = len(next)
            finally:
                kit.close()
    finally:
        home.close()
    var few = kept.pop(1)
    var low = kept.pop(0)
    return RpMade(low^, few^, errors^)


def rpca_iterated[TRACED: Bool](
    mut kit: LinKit, x: Int, known: Int, unknown: Int, dims: List[Int], ask: RpAsk, mu: Float64, mut state: List[Int],
    mut trace: List[Int]) raises -> Int:
    """One iteration with the weight mu on `state` (D, E, the multiplier of X = D + E, one a mode of D = J_n); the largest distance of the
    parts from what they must add up to, 1 x 1. TRACED: into `trace` what its adjoint reads, the decomposition U, S, V' of every mode's
    unfolding, then what E is cut out of."""
    var n = len(dims)
    var over = 1.0 / mu
    var gone = kit.ew(OP_SUB, x, state[1])
    var sum = kit.ew(OP_AXPY, gone, state[2], scalar=over)
    var copies = List[Int]()
    for k in range(n):  # driver-loop: over the modes
        var aim = kit.ew(OP_AXPY, state[0], state[3 + k], scalar=-over)
        var wide = tn_unfolded(kit, aim, dims, k)
        var u = 0
        var s = 0
        var vt = 0
        var cut = _thresholded(kit, wide, ask.reg_j * over, u, s, vt)
        comptime if TRACED:
            trace.append(u)
            trace.append(s)
            trace.append(vt)
        var j = tn_folded(kit, cut, dims, k)
        var with_hold = kit.ew(OP_AXPY, j, state[3 + k], scalar=over)
        sum = kit.ew(OP_ADD, sum, with_hold)
        copies.append(j)
    var d = kit.ew(OP_SCALE, sum, scalar=1.0 / Float64(n + 1))
    var left = kit.ew(OP_SUB, x, d)
    var raw = kit.ew(OP_AXPY, left, state[2], scalar=over)
    var e = kit.ew(OP_SOFT, raw, scalar=ask.reg_e * over)
    if known >= 0:
        # (a value nobody knows: E takes whatever is there)
        var theirs = kit.ew(OP_MUL, raw, unknown)
        e = kit.ew(OP_FMA, e, known, theirs)
    comptime if TRACED:
        trace.append(raw)
    var apart = kit.ew(OP_SUB, left, e)
    state[2] = kit.ew(OP_AXPY, state[2], apart, scalar=mu)
    var worst = tn_length(kit, apart)
    for k in range(n):  # driver-loop: over the modes
        var off = kit.ew(OP_SUB, copies[k], d)
        state[3 + k] = kit.ew(OP_AXPY, state[3 + k], off, scalar=mu)
        var far = tn_length(kit, off)
        worst = kit.ew(OP_MAX, worst, far)
    state[0] = d
    state[1] = e
    return worst
