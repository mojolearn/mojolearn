# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""PARAFAC2 (lane w1391, 2026-12-31): slices X_i of J_i rows each and the same K columns, X_i ~ P_i B diag(a_i) C', the P_i (J_i, R) of
orthonormal columns, so that the slices' own second factors P_i B have one and the same Gram matrix B'B (Harshman 1972). By the direct
fitting of Kiers, ten Berge and Bro (1999), a sweep is

  P_i = U V' of the singular value decomposition U S V' of X_i C diag(a_i) B', the orthonormal columns nearest to it
  n_inner sweeps of alternating least squares (cp.mojo `cp_swept`) on the tensor of the slices P_i' X_i, (I, R, K)
      (a factor A or C that nn_modes names by nonnegative least squares, cp.mojo CP_HALS; B stands behind the turns P_i, which decide its
      signs, and can not be held)
  with linesearch, after every second sweep from CP_LINE_FROM on, `_ahead`: cp.mojo's `CpAhead`, taken where the slices are nearer with
  projections turned to the factors there. (With the P_i as they stand the sweeps inside have all but found the nearest factors.)

THE ANSWER'S ORDER, SIGNS AND TURN are fixed. P_i Q' and Q B fit as P_i and B do, for any orthogonal Q: B is upper triangular with no
negative number on its diagonal. The components stand by descending weight, in A and C the largest entry of every column is positive, and B
takes the signs that are left. The sizes are parafac's.

CARE: the slices go to the column once. A slice has an extent of its own, so a sweep has a product and a small factorization a slice; rows
of A are read through one index. S2_LOOK sweeps have a kit of their own; the errors of the last two (or of all, where they are asked for)
come home in one copy at their end. The loops are over sweeps, modes and slices. No state."""
from decomposition.factor_fn_run import fx_qr
from decomposition.planar_kit import MxIntPtr
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import _kit, _svd_own
from interpolative.decompose import IP_UNIFORM, ip_draws
from interpolative.norm_estimate import _seen
from tensordec.cp import (
    CP_LINE_FROM, CP_RANDOM, CP_START_STREAM, CpAhead, CpAsk, CpMade, CpSweep, cp_arranged, cp_ended, cp_filled_up, cp_keep, cp_kept,
    cp_lent, cp_swept, cp_words,
)
from tensordec.steps import (
    TN_SYMEIG, TnArray, tn_apart_squared, tn_column_lengths, tn_eigen_last, tn_laid, tn_over, tn_refused, tn_right, tn_room, tn_rows,
)
from x_decomp.cells import OP_SQ, OP_SQRT
from x_decomp.linalg_ops_kit_run import LinKit, OP_ABS, OP_ADD, OP_MUL, OP_SELECT

#: the sweeps between two looks at the error
comptime S2_LOOK = 8


struct S2Made(Movable):
    """A (I, R), B (R, R) and C (K, R) with their weights and the errors, and every slice's P_i (J_i, R)."""
    var parts: CpMade
    var projections: List[Planar]

    def __init__(out self, var parts: CpMade, var projections: List[Planar]):
        self.parts = parts^
        self.projections = projections^


def _start(mut kit: LinKit, slices: List[Int], count: Int, wide: Int, mode: Int, ask: CpAsk) raises -> Int:
    """Factor `mode` before the first sweep: uniform numbers, or ('svd') ones for A, the identity for B and for C the leading right
    singular vectors of the slices one above the other, from the sum of their Gram matrices, found as `svd` says."""
    if len(ask.given) > 0:
        return ask.given[mode].on(kit, ask.given[mode].dims[0], ask.rank)
    if ask.start == CP_RANDOM:
        var rows = count if mode == 0 else (ask.rank if mode == 1 else wide)
        return ip_draws(kit, rows, ask.rank, ask.seed, CP_START_STREAM + mode, IP_UNIFORM)
    if mode == 0:
        return kit.constant(Float32(1.0), count, ask.rank)
    if mode == 1:
        return kit.eye(ask.rank, ask.rank)
    var square = -1
    for i in range(count):  # driver-loop: over the slices
        var own = kit.mm(slices[i], slices[i], ta=True)
        square = own if square < 0 else kit.ew(OP_ADD, square, own)
    var k = min(ask.rank, wide)
    var made = tn_eigen_last(kit, square, k) if ask.svd == TN_SYMEIG else tn_right(kit, square, k, ask.svd, ask.seed, mode)
    made = cp_filled_up(kit, made, mode, ask)
    return kit.ew(OP_ABS, made) if ask.nonnegative(mode) else made


def _sides(mut kit: LinKit, factors: List[Int], lengths: Int, index: Int, i: Int) raises -> Int:
    """B diag(a_i) C', (R, K)."""
    var row = tn_rows(kit, factors[0], index, i, 1)
    var weighed = kit.ew(OP_MUL, row, lengths)
    var left = kit.ew(OP_MUL, factors[1], weighed)
    return kit.mm(left, factors[2], tb=True)


def _turn(mut kit: LinKit, x: Int, side: Int) raises -> Int:
    """The orthonormal columns P nearest to X side'."""
    var aim = kit.mm(x, side, tb=True)
    var u = 0
    var s = 0
    var vt = 0
    _svd_own(kit, aim, kit.r(aim), kit.c(aim), u, s, vt)
    return kit.mm(u, vt)


def _far(mut kit: LinKit, slices: List[Int], turns: List[Int], factors: List[Int], lengths: Int, index: Int) raises -> Int:
    """The sum over the slices of |X_i - P_i B diag(a_i) C'|^2, 1 x 1."""
    var apart = -1
    for i in range(len(slices)):  # driver-loop: over the slices
        var side = _sides(kit, factors, lengths, index, i)
        var model = kit.mm(turns[i], side)
        var far = tn_apart_squared(kit, slices[i], model)
        apart = far if apart < 0 else kit.ew(OP_ADD, apart, far)
    return apart


def _ahead(mut kit: LinKit, mut held: CpSweep, mut turns: List[Int], before: List[Int], before_lengths: Int, slices: List[Int],
           index: Int, sweep: Int, ask: CpAsk) raises:
    """`held` and the projections go on along the factors' way if the slices are nearer there (module note)."""
    var ahead = CpAhead(kit, held, before, before_lengths, sweep, ask)
    var there_turns = List[Int]()
    for i in range(len(slices)):  # driver-loop: over the slices
        var side = _sides(kit, ahead.factors, ahead.lengths, index, i)
        there_turns.append(_turn(kit, slices[i], side))
    var here = _far(kit, slices, turns, held.factors, held.lengths, index)
    var there = _far(kit, slices, there_turns, ahead.factors, ahead.lengths, index)
    var yes = ahead.taken(kit, held, here, there)
    for i in range(len(slices)):  # driver-loop: over the slices
        var ones = kit.constant(Float32(1.0), kit.r(turns[i]), kit.c(turns[i]))
        var asked = kit.ew(OP_MUL, ones, yes)
        turns[i] = kit.ew(OP_SELECT, asked, there_turns[i], turns[i])


def _index(mut kit: LinKit, count: Int) raises -> Int:
    """0, 1, .., count - 1 as the kit's index row."""
    var made = kit.zeros(1, count)
    var to = kit.ptr(made)
    for i in range(count):  # small-loop(a word a slice)
        to[unsafe_offset=i] = Float32(i)
    return made


def s2_fit(a: MxIntPtr, x: List[TnArray], ask: CpAsk, n_inner: Int) raises -> S2Made:
    """The decomposition of the slices x, each (J_i, K) with J_i no smaller than the rank."""
    var count = len(x)
    var wide = x[0].dims[1]
    var rank = ask.rank
    var dims: List[Int] = [count, rank, wide]
    var kept = List[Planar]()
    var lengths = Planar(0, 0, False)
    var projections = List[Planar]()
    var errors = List[Float32]()
    var home = _kit(a)
    try:
        var slices = List[Int]()
        var squares = -1
        for i in range(count):  # driver-loop: over the slices
            slices.append(x[i].on(home, x[i].dims[0], wide))
            var each = home.ew(OP_SQ, slices[i])
            var rows = home._sum(each, False)
            var own = home._sum(rows, True)
            squares = own if squares < 0 else home.ew(OP_ADD, squares, own)
        var long = home.ew(OP_SQRT, squares)
        var size = home.word(long)
        if size == Float32(0.0):
            raise tn_refused(ask.who, "the slices are zero: they have no components")
        var sizes = home.constant(Float32(1.0), 1, rank)
        for k in range(3):  # driver-loop: over the modes
            var first = _start(home, slices, count, wide, k, ask)
            var columns = tn_column_lengths(home, first)
            first = tn_over(home, first, columns)
            sizes = home.ew(OP_MUL, sizes, columns)
            kept.append(cp_kept(home, first))
        lengths = cp_kept(home, sizes)
        var places = _index(home, count)
        var step = 0
        while step < ask.most:  # driver-loop: over the looks, S2_LOOK sweeps each
            var sweeps = min(S2_LOOK, ask.most - step)
            var kit = _kit(a)
            try:
                var held = CpSweep(kit, kept, lengths, rank)
                var index = _seen(home, kit, places)
                var here = List[Int]()
                for i in range(count):  # driver-loop: over the slices
                    here.append(_seen(home, kit, slices[i]))
                var turns = List[Int]()
                var gaps = List[Int]()
                for t in range(sweeps):  # driver-loop: over the sweeps
                    turns.clear()
                    var sweep = step + t + 1
                    var goes_on = ask.line and sweep >= CP_LINE_FROM and sweep % 2 == 0
                    var before = held.factors.copy() if goes_on else List[Int]()
                    var before_lengths = held.lengths
                    var small = tn_room(kit, count * rank * wide)
                    for i in range(count):  # driver-loop: over the slices
                        var side = _sides(kit, held.factors, held.lengths, index, i)
                        turns.append(_turn(kit, here[i], side))
                        var own = kit.mm(turns[i], here[i], ta=True)
                        tn_laid(kit, small, own, i * rank * wide)
                    for _ in range(n_inner):  # driver-loop: over the sweeps inside one
                        cp_swept(kit, held, small, dims, ask)
                    if goes_on:
                        _ahead(kit, held, turns, before, before_lengths, here, index, sweep, ask)
                    if ask.want_errors or t >= sweeps - 2:
                        var apart = _far(kit, here, turns, held.factors, held.lengths, index)
                        gaps.append(kit.ew(OP_SQRT, apart))
                var words = cp_words(kit, gaps, held, size, ask.who)
                if ask.want_errors:
                    errors.extend(Span(words))
                step += sweeps
                if cp_ended(words, ask):
                    step = ask.most
                cp_keep(kit, held, kept, lengths)
                if step >= ask.most:
                    for i in range(count):  # driver-loop: over the slices
                        projections.append(cp_kept(kit, turns[i]))
            finally:
                kit.close()
    finally:
        home.close()
    var made = cp_arranged(a, kept^, lengths^, errors^, ask, 2)
    return _turned(a, made^, projections^)


def _turned(a: MxIntPtr, var made: CpMade, var projections: List[Planar]) raises -> S2Made:
    """The signs of A into B, and B triangular (module note)."""
    var kit = _kit(a)
    try:
        var first = cp_lent(kit, made.factors[0])
        var second = cp_lent(kit, made.factors[1])
        var signs = kit.absmax_signs(first, True)
        first = kit.ew(OP_MUL, first, signs)
        second = kit.ew(OP_MUL, second, signs)
        var rank = kit.r(second)
        var upper = 0
        var q = fx_qr(kit, second, rank, rank, upper)
        var next = List[Planar]()
        next.append(cp_kept(kit, first))
        next.append(cp_kept(kit, upper))
        next.append(made.factors.pop())
        var turned = List[Planar]()
        for i in range(len(projections)):  # driver-loop: over the slices
            var p = cp_lent(kit, projections[i])
            var own = kit.mm(p, q)
            turned.append(cp_kept(kit, own))
        swap(made.factors, next)  # (the words lent above live to the kit's end)
        _ = len(next)
        _ = len(projections)
        return S2Made(made^, turned^)
    finally:
        kit.close()
