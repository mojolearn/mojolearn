# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ADJOINT OF A PLAN: from what reached the plan, G = dL/dP, what reaches the cost and the weights it was made from (ot.plan_vjp).

A REGULARIZED PLAN is P_ij = exp((f_i + g_j - M_ij) / reg) with f and g such that its sums are the weights. Differentiated,

    dP_ij = P_ij (df_i + dg_j - dM_ij) / reg,        dP 1 = da,  dP' 1 = db,

so with r and c the plan's own sums, and x, y the solution of

    r_i x_i + sum_j P_ij y_j = sum_j G_ij P_ij,      c_j y_j + sum_i P_ij x_i = sum_i G_ij P_ij,

the symmetric system of df, dg read the other way, the change of L is <x, da> + <y, db> + <P (x + y - G) / reg, dM>. The system is
singular by one direction (x + t, y - t), the masses that agree; x and y are given with means of 0, the gradient along the changes
that keep each side's total, as POT gives its duals.

AN UNBALANCED PLAN has r_i = a_i exp(-f_i / reg_m): the diagonals are r (1 + reg / reg_m) and c (1 + reg / reg_m), the system is
regular, and a_i gets x_i r_i / a_i (the caller's step: it holds a).

AN EXACT PLAN (reg = 0) sits at a vertex: its arcs form a forest, it does not move with M between two jumps, and with the weights it
moves along the forest, dL = <x, da> + <y, db> for the x, y with x_i + y_j = G_ij on every arc that carries mass. Those solve the same
system, which is asked of the arcs' masses, so one solve serves both.

Where the plan falls in groups that share no place, each group's x and y are known up to a number of its own, and the solve leaves the
columns' at 0: a weight's gradient is then one of those the plan's change allows.

THE SOLVE is conjugate gradients on the columns' unknowns (ot/adjoint_cells.mojo), binary64, to a squared residual of 1e-24 of the
greatest gradient's square times the mass, at most 4 (n + 50) steps. A solve that stops short answers no number: a gradient is right or refused.

CARE: ten launches a step, one wait in _QUEUE steps. No state."""
from ot.run import OtRun
from ot.scaling import parts
from ot.scaling_cells import runs_of
from ot.words import (
    AS_COUNT, AS_RZ, AS_SIZE, OK_AD_ALPHA, OK_AD_APPLY, OK_AD_BETA, OK_AD_COST, OK_AD_DOT, OK_AD_LEFT, OK_AD_OVER,
    OK_AD_RIGHT, OK_AD_STEP, OK_AD_SUM, OK_AD_TURN, OK_FILL, OT_FOLD, OT_NEVER, OT_RUN, OW_ADD, OW_DIV, OW_MUL, OW_ONE, SB_SIDE, SQ_H,
    SQ_HALT, SQ_K, SQ_M, SQ_N, SQ_PARTS, SQ_REG, SQ_WORDS,
)
from std.math import isinf, nan

comptime _QUEUE = 8


struct Pulled(ImplicitlyCopyable, Movable):
    """What reached the cost (m x n), a and b, by the words they stand at, and the plan's row and column sums."""
    var cost: Int
    var a: Int
    var b: Int
    var rows: Int
    var columns: Int

    def __init__(out self, cost: Int, a: Int, b: Int, rows: Int, columns: Int):
        self.cost = cost
        self.a = a
        self.b = b
        self.rows = rows
        self.columns = columns


def _told(mut r: OtRun, kernel: Int, m: Int, n: Int, halt: Int, scratch: Int, reg: Int) raises -> Int:
    """The description of a matrix whose lines are summed by the scalings' runs."""
    var q = List[Int](length=SQ_WORDS, fill=0)
    q[SQ_M] = m
    q[SQ_N] = n
    q[SQ_H] = 1
    q[SQ_K] = kernel
    q[SQ_HALT] = halt
    q[SQ_PARTS] = scratch
    q[SQ_REG] = reg
    return r.table(q)


def _line_sums(mut r: OtRun, s: Int, ones: Int, m: Int, n: Int, rows: Int, columns: Int) raises:
    """The sums of a matrix' rows and of its columns."""
    parts[0](r, s, 0, ones, m, n, 1)
    r.step[OK_AD_SUM](m, 2 * m, s, 0, rows)
    parts[SB_SIDE](r, s, 0, ones, m, n, 1)
    r.step[OK_AD_SUM, 1](n, 2 * n, s, 0, columns)


def _centred(mut r: OtRun, at: Int, count: Int) raises -> Int:
    """The numbers less their mean."""
    var total = r.folded(at, count)
    var share = r.number(-1.0 / Float64(count))
    var mean = r.joined[OW_MUL](total, share, 1)
    return r.joined[OW_ADD + OW_ONE](at, mean, count)


def plan_pulled(mut r: OtRun, plan: Int, grad: Int, m: Int, n: Int, reg: Float64, reg_m: List[Float64], relaxed: Bool,
                centred: Bool) raises -> Pulled:
    """The adjoint of the plan at word `plan` for the gradient at `grad` (module note). Not `centred`: x and y as they are, of which
    x_i + y_j alone is known."""
    var halt = r.filled_ints(1, OT_NEVER)
    var scratch = r.m.take_words(2 * max(m * runs_of(n, OT_RUN), n * runs_of(m, OT_RUN)))
    var reg_at = r.number(reg if reg > 0.0 else 1.0)
    var s = _told(r, plan, m, n, halt, scratch, reg_at)
    var weighed = r.joined[OW_MUL](plan, grad, m * n)
    var w = _told(r, weighed, m, n, halt, scratch, reg_at)  # (G P, whose line sums are the right side)
    var ones = r.filled(max(m, n), 1.0)
    var rows = r.m.take_words(m)
    var columns = r.m.take_words(n)
    _line_sums(r, s, ones, m, n, rows, columns)
    var right = r.m.take_words(m)
    var low = r.m.take_words(n)
    _line_sums(r, w, ones, m, n, right, low)
    var d1 = rows
    var d2 = columns
    if relaxed:
        var more: List[Float64] = [1.0, 1.0]
        for side in range(2):  # small-loop(the two sides)
            if not isinf(reg_m[side]):
                more[side] = 1.0 + reg / reg_m[side]
        var by = r.numbers(more)
        d1 = r.joined[OW_MUL + OW_ONE](rows, by, m)
        d2 = r.joined[OW_MUL + OW_ONE](columns, by + 1, n)
    # (D2 - P' D1^-1 P) y = C - P' D1^-1 R, by conjugate gradients
    var over = r.m.take_words(m)
    var residual = r.m.take_words(n)
    var product = r.m.take_words(n)
    var y = r.filled(n, 0.0)
    var direction = r.filled(n, 0.0)
    var runs = runs_of(n, OT_FOLD)
    var dots = r.m.take_words(runs)
    # what a squared residual is small beside: the greatest gradient's square times the mass. (Not the first residual: of a plan whose
    # arcs meet in no place, a permutation, that is the rounding of 0, and a step along it would be a quotient of two roundings.)
    var most_grad = r.greatest(grad, m * n)
    var mass_at = r.folded(d2, n)
    var steepest = r.read(most_grad, 1)[0]
    var mass = r.read(mass_at, 1)[0]
    var scalars = r.numbers([0.0, steepest * steepest * mass, 0.0, 0.0, 1e-24])  # (AS_*)
    var share = r.joined[OW_DIV](right, d1, m)
    parts[SB_SIDE](r, s, 0, share, m, n, 1)
    r.step[OK_AD_RIGHT](n, 2 * n, s, 0, residual, low)
    r.step[OK_AD_DOT, 1](runs, 4 * n, s, 0, residual, residual, dots, d2)
    r.step[OK_AD_BETA, 1](1, runs, s, 0, scalars, dots)
    r.step[OK_AD_TURN](n, 4 * n, s, 0, scalars, residual, d2, direction)
    var most = 4 * (n + 50)
    for it in range(1, most + 1):  # driver-loop: over the steps of the solve
        parts[0](r, s, it, direction, m, n, 1)
        r.step[OK_AD_OVER](m, 4 * m, s, it, over, d1)
        parts[SB_SIDE](r, s, it, over, m, n, 1)
        r.step[OK_AD_APPLY](n, 4 * n, s, it, product, d2, direction)
        r.step[OK_AD_DOT](runs, 2 * n, s, it, direction, product, dots)
        r.step[OK_AD_ALPHA](1, runs, s, it, scalars, dots)
        r.step[OK_AD_STEP](n, 4 * n, s, it, scalars, y, direction, residual, product)
        r.step[OK_AD_DOT, 1](runs, 4 * n, s, it, residual, residual, dots, d2)
        r.step[OK_AD_BETA](1, runs, s, it, scalars, dots)
        r.step[OK_AD_TURN](n, 4 * n, s, it, scalars, residual, d2, direction)
        if it % _QUEUE == 0 or it == most:
            if r.read_ints(halt, 1)[0] != OT_NEVER:
                break
    var ends = r.read(scalars, AS_COUNT)
    var x = r.m.take_words(m)
    parts[0](r, s, 0, y, m, n, 1)
    r.step[OK_AD_LEFT](m, 4 * m, s, 0, x, d1, right)
    if not (ends[AS_RZ] <= 1e-16 * ends[AS_SIZE]):  # (short of eight digits: no gradient)
        var none = r.number(nan[DType.float64]())
        r.step[OK_FILL](m, m, x, none)
        r.step[OK_FILL](n, n, y, none)
    var to_cost = r.filled(m * n, 0.0)
    if reg > 0.0:
        r.step[OK_AD_COST](m * n, 6 * m * n, s, 0, grad, x, y, to_cost)
    if relaxed or not centred:
        return Pulled(to_cost, x, y, rows, columns)
    var to_a = _centred(r, x, m)
    var to_b = _centred(r, y, n)
    return Pulled(to_cost, to_a, to_b, rows, columns)
