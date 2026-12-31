# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF THE ADJOINT OF A PLAN (ot/adjoint.mojo states the system and its derivation): conjugate gradients on

    (D2 - P' D1^-1 P) y = C - P' D1^-1 R,        x = D1^-1 (R - P y)

with P the plan, D1 and D2 its rows' and columns' sums (times 1 + reg / reg_m where a marginal is relaxed), preconditioned by D2.
The products with P are the scalings' own runs (ot/scaling_cells.mojo OK_PARTS) over a description whose kernel is P. A line of no mass
has a diagonal of 0 and the unknown 0. The host queues the steps in batches; a system that is solved halts (SQ_HALT) and the steps
queued behind it change nothing.

No launch, no allocation, no state."""
from core.d64_words import D64_ZERO, dadd, ddiv, deq, dgt, dle, dmul, dsub
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from ot.scaling_cells import joined_runs, runs_of
from ot.words import (
    AS_ALPHA, AS_BETA, AS_FIRST, AS_RZ, AS_TOL, OK_AD_ALPHA, OK_AD_APPLY, OK_AD_BETA, OK_AD_COST, OK_AD_DOT, OK_AD_LEFT, OK_AD_OVER,
    OK_AD_RIGHT, OK_AD_STEP, OK_AD_SUM, OK_AD_TURN, OT_FOLD, OT_RUN, SQ_HALT, SQ_K, SQ_M, SQ_N, SQ_PARTS, SQ_REG,
)


@always_inline
def _sum(t: Int, across: Int, s: Int, i: StepInt32s, u: StepUInt64s) -> UInt64:
    """The sum of line t from the runs the step before made."""
    var runs = runs_of(across, OT_RUN)
    return joined_runs[False](u, Int(i.load(s + SQ_PARTS)) + 2 * t * runs, runs)


@always_inline
def _over(x: UInt64, d: UInt64) -> UInt64:
    return D64_ZERO if deq(d, D64_ZERO) else ddiv(x, d)


@always_inline
def adjoint_step[KIND: Int, BITS: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of a step: a0 the description, a1 the iteration; the others as each says."""
    var s = q.a0
    var m = Int(i.load(s + SQ_M))
    var n = Int(i.load(s + SQ_N))
    var halt = Int(i.load(s + SQ_HALT))
    if Int(i.load(halt)) < q.a1:
        return
    comptime if KIND == OK_AD_SUM:  # bit 1: of a column; to a2
        u.store(q.a2 + t, _sum(t, m if BITS == 1 else n, s, i, u))
    elif KIND == OK_AD_OVER:  # to a2, the diagonal at a3
        u.store(q.a2 + t, _over(_sum(t, n, s, i, u), u.load(q.a3 + t)))
    elif KIND == OK_AD_APPLY:  # to a2, the diagonal at a3, the direction at a4
        u.store(q.a2 + t, dsub(dmul(u.load(q.a3 + t), u.load(q.a4 + t)), _sum(t, m, s, i, u)))
    elif KIND == OK_AD_RIGHT:  # to a2, C at a3
        u.store(q.a2 + t, dsub(u.load(q.a3 + t), _sum(t, m, s, i, u)))
    elif KIND == OK_AD_LEFT:  # to a2, the diagonal at a3, R at a4
        u.store(q.a2 + t, _over(dsub(u.load(q.a4 + t), _sum(t, n, s, i, u)), u.load(q.a3 + t)))
    elif KIND == OK_AD_DOT:  # of the lists at a2 and a3, to a4; bit 1: over the diagonal at a5
        var acc = D64_ZERO
        for k in range(t * OT_FOLD, min((t + 1) * OT_FOLD, n)):  # the run's numbers
            var x = dmul(u.load(q.a2 + k), u.load(q.a3 + k))
            comptime if BITS == 1:
                x = _over(x, u.load(q.a5 + k))
            acc = dadd(acc, x)
        u.store(q.a4 + t, acc)
    elif KIND == OK_AD_ALPHA:  # the scalars at a2, the runs at a3
        var acc = D64_ZERO
        for r in range(runs_of(n, OT_FOLD)):  # the runs
            acc = dadd(acc, u.load(q.a3 + r))
        if not dgt(acc, D64_ZERO):  # (the direction carries nothing: the residual is in the null space's rounding)
            i.lower_to(halt, Int32(q.a1 - 1))
            return
        u.store(q.a2 + AS_ALPHA, ddiv(u.load(q.a2 + AS_RZ), acc))
    elif KIND == OK_AD_STEP:  # the scalars at a2; y at a3, the direction at a4, the residual at a5, the product at a6
        var by = u.load(q.a2 + AS_ALPHA)
        u.store(q.a3 + t, dadd(u.load(q.a3 + t), dmul(by, u.load(q.a4 + t))))
        u.store(q.a5 + t, dsub(u.load(q.a5 + t), dmul(by, u.load(q.a6 + t))))
    elif KIND == OK_AD_BETA:  # the scalars at a2, the runs at a3; bit 1: the first, which every later one is held against
        var acc = D64_ZERO
        for r in range(runs_of(n, OT_FOLD)):  # the runs
            acc = dadd(acc, u.load(q.a3 + r))
        comptime if BITS == 1:
            u.store(q.a2 + AS_FIRST, acc)
            u.store(q.a2 + AS_BETA, D64_ZERO)
        else:
            u.store(q.a2 + AS_BETA, ddiv(acc, u.load(q.a2 + AS_RZ)))
        u.store(q.a2 + AS_RZ, acc)
        if dle(acc, dmul(u.load(q.a2 + AS_TOL), u.load(q.a2 + AS_FIRST))):
            i.lower_to(halt, Int32(q.a1))
    elif KIND == OK_AD_TURN:  # the scalars at a2; the residual at a3 over the diagonal at a4 joins the direction at a5
        u.store(q.a5 + t, dadd(_over(u.load(q.a3 + t), u.load(q.a4 + t)), dmul(u.load(q.a2 + AS_BETA), u.load(q.a5 + t))))
    else:
        comptime assert KIND == OK_AD_COST  # cell t = i n + j to a5: P (x_i + y_j - the gradient at a2) / reg; x at a3, y at a4
        var row = t // n
        var x = dsub(dadd(u.load(q.a3 + row), u.load(q.a4 + t - row * n)), u.load(q.a2 + t))
        u.store(q.a5 + t, ddiv(dmul(u.load(Int(i.load(s + SQ_K)) + t), x), u.load(Int(i.load(s + SQ_REG)))))
