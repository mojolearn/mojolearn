# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# THE KERNEL BODIES OF SEQUENTIAL'S LAYER quadratic_program (autograd/nn_quadratic.mojo): a quadratic program a thread. The solve and its gradient
# are mojolearn.cvxlayers' own bodies (cvxlayers/cone_body.mojo `cone_problem`, cvxlayers/adjoint_body.mojo `adjoint_problem`); here are the rows
# and the cost that the layer makes of its weights, and the chain from the program's data back to them. Sums are 64-bit, ascending from +0.
# Shared by HostExec and DeviceExec through sequence/dispatch.mojo. Codes OP_QPL_FIRST .. OP_QPL_LAST (7860 .. 7869).
#
#   the weights   L (n, n), rows (m, n): the q equations' then the others', z0 (n), s0 (m - q)
#   M = I + the lower triangle of L,   Q = M M' + f0 I,   sides = rows z0 + (0, s0^2)
from sequence.ops import FP, Args
from core.d64_words import D64, D64_ONE, D64_TWO, D64_ZERO, dadd, dfrom_f32, dmul, dto_f32
from cvxlayers.adjoint_body import CvPulled, adjoint_problem
from cvxlayers.cone_body import CvAnswer, cone_problem
from cvxlayers.system_cells import CvProgram
from optimize.simplex_body import VF, VI, VW

comptime OP_QPL_COST = 7860    # (n n) an entry of Q
comptime OP_QPL_SIDE = 7861    # (m) a row's right side
comptime OP_QPL_SOLVE = 7862   # (problems)
comptime OP_QPL_PULL = 7863    # (problems) the gradients in Q, p, the rows and the sides
comptime OP_QPL_FOLD = 7864    # (numbers) one number's sum over the problems
comptime OP_QPL_BACK_L = 7865  # (n n)
comptime OP_QPL_BACK_ROWS = 7866  # (rows n)
comptime OP_QPL_BACK_Z = 7867  # (n)
comptime OP_QPL_BACK_S = 7868  # (m - q)
comptime OP_QPL_FIRST = 7860
comptime OP_QPL_LAST = 7869

#: cvxlayers' own default of eps, 1e-8
comptime _EPS = UInt64(0x3E45798EE2308C3A)


@always_inline
def _singles(p: FP) -> VF:
    return VF(p.unsafe_origin_cast[MutAnyOrigin]())


@always_inline
def _wholes(p: FP) -> VI:
    return VI(p.unsafe_bitcast[Int32]().unsafe_origin_cast[MutAnyOrigin]())


@always_inline
def _words(p: FP, at: Int) -> VW:
    """The 64-bit words of a problem, from word `at` of a buffer that begins on one (an executor's every buffer does)."""
    return VW(p.unsafe_bitcast[UInt64]().unsafe_offset(at).unsafe_origin_cast[MutAnyOrigin]())


@always_inline
def _factor(l: FP, n: Int, i: Int, j: Int) -> D64:
    """Entry (i, j) of M, for j <= i."""
    var v = dfrom_f32(l.unsafe_load(i * n + j))
    return dadd(D64_ONE, v) if i == j else v


@always_inline
def apply_nn_quadratic[OP: Int](t: Int, a: Args):
    """Item t (the table above)."""
    comptime if OP == OP_QPL_COST:
        # p0 L, p1 Q; i0 n; f0 what the diagonal gains
        var n = a.i0
        var i = t // n
        var j = t - i * n
        var acc = dfrom_f32(a.f0) if i == j else D64_ZERO
        for k in range(min(i, j) + 1):  # native data loop (over the columns both rows of M have)
            acc = dadd(acc, dmul(_factor(a.p0, n, i, k), _factor(a.p0, n, j, k)))
        a.p1.unsafe_store(t, dto_f32(acc))
    elif OP == OP_QPL_SIDE:
        # p0 the rows, p1 z0, p2 s0, p3 the sides; i0 n, i1 q
        var acc = D64_ZERO
        for j in range(a.i0):  # native data loop (over the variables)
            acc = dadd(acc, dmul(dfrom_f32(a.p0.unsafe_load(t * a.i0 + j)), dfrom_f32(a.p1.unsafe_load(j))))
        if t >= a.i1:
            var s = dfrom_f32(a.p2.unsafe_load(t - a.i1))
            acc = dadd(acc, dmul(s, s))
        a.p3.unsafe_store(t, dto_f32(acc))
    elif OP == OP_QPL_SOLVE:
        # p0 Q, p1 p, p2 the rows, p3 the sides, p4 the plan, p5 the words, p6 x, p7 y, p8 s, p9 four words a problem; i2 problems, i3 words a
        # problem
        var C = CvProgram(_singles(a.p0), _singles(a.p1), _singles(a.p2), _singles(a.p3), _singles(a.p2), _singles(a.p3), D64_ZERO)
        var said = _wholes(a.p9)
        var R = CvAnswer(_singles(a.p6), _singles(a.p7), _singles(a.p7), _singles(a.p8), _singles(a.p9), said.words_from(a.i2),
                         said.words_from(2 * a.i2), said.words_from(3 * a.i2))
        cone_problem[False](t, C, R, _wholes(a.p4), _words(a.p5, t * a.i3), _EPS)
    elif OP == OP_QPL_PULL:
        # p0 Q, p1 the rows, p2 the plan, p3 x, p4 y, p5 s, p6 the gradient in x, p7 the words; the answers p8 in the rows, p9 in the sides and
        # behind them a status a problem, p10 in p, p11 in Q; i1 m, i2 problems, i3 words a problem
        var C = CvProgram(_singles(a.p0), _singles(a.p0), _singles(a.p1), _singles(a.p1), _singles(a.p1), _singles(a.p1), D64_ZERO)
        var R = CvPulled(_singles(a.p3), _singles(a.p4), _singles(a.p5), _singles(a.p6), _singles(a.p6), _singles(a.p6), _singles(a.p8),
                         _singles(a.p9), _singles(a.p10), _singles(a.p11), _wholes(a.p9).words_from(a.i2 * a.i1))
        adjoint_problem[False](t, C, R, _wholes(a.p2), _words(a.p7, t * a.i3))
    elif OP == OP_QPL_FOLD:
        # p0 i0 numbers a problem, p1 their sums; i1 problems
        var acc = D64_ZERO
        for b in range(a.i1):  # native data loop (over the problems)
            acc = dadd(acc, dfrom_f32(a.p0.unsafe_load(b * a.i0 + t)))
        a.p1.unsafe_store(t, dto_f32(acc))
    elif OP == OP_QPL_BACK_L:
        # p0 the gradient in Q (symmetric), p1 L, p2 the gradient in L: 2 (S M)'s lower triangle; i0 n
        var n = a.i0
        var i = t // n
        var j = t - i * n
        var acc = D64_ZERO
        if j <= i:
            for k in range(j, n):  # native data loop (over the rows of M that have column j)
                acc = dadd(acc, dmul(dfrom_f32(a.p0.unsafe_load(i * n + k)), _factor(a.p1, n, k, j)))
        a.p2.unsafe_store(t, dto_f32(dmul(D64_TWO, acc)))
    elif OP == OP_QPL_BACK_ROWS:
        # p0 the gradient in the rows, p1 in the sides, p2 z0, p3 the answer; i0 n, i1 the first row
        var i = t // a.i0
        var j = t - i * a.i0
        var moved = dmul(dfrom_f32(a.p1.unsafe_load(a.i1 + i)), dfrom_f32(a.p2.unsafe_load(j)))
        a.p3.unsafe_store(t, dto_f32(dadd(dfrom_f32(a.p0.unsafe_load((a.i1 + i) * a.i0 + j)), moved)))
    elif OP == OP_QPL_BACK_Z:
        # p0 the rows, p1 the gradient in the sides, p2 the answer; i0 n, i1 m
        var acc = D64_ZERO
        for i in range(a.i1):  # native data loop (over the rows)
            acc = dadd(acc, dmul(dfrom_f32(a.p0.unsafe_load(i * a.i0 + t)), dfrom_f32(a.p1.unsafe_load(i))))
        a.p2.unsafe_store(t, dto_f32(acc))
    elif OP == OP_QPL_BACK_S:
        # p0 s0, p1 the gradient in the sides, p2 the answer; i1 q
        var moved = dmul(dfrom_f32(a.p0.unsafe_load(t)), dfrom_f32(a.p1.unsafe_load(a.i1 + t)))
        a.p2.unsafe_store(t, dto_f32(dmul(D64_TWO, moved)))


@always_inline
def nn_quadratic_weight[OP: Int](a: Args) -> Int:
    """About the additions of one item: what sizes the host's tasks. No word depends on it."""
    comptime if OP == OP_QPL_SOLVE or OP == OP_QPL_PULL:
        # (i3: the words of a problem, of which its square matrices are most; an iteration reads each about order times)
        return max(a.i3, 1) * (16 if OP == OP_QPL_SOLVE else 4)
    elif OP == OP_QPL_FOLD or OP == OP_QPL_BACK_Z:
        return 4 * max(a.i1, 1)
    else:
        return 4 * max(a.i0, 1)
