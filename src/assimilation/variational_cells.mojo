# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF A LAUNCH of variational assimilation, over the words of optimize/word_column.mojo: the family's own units (assimilation/cells.mojo) and, here,
a program's tangent and the derivative of its adjoint, the runs of an inner product, the numbers a window decides by and the conjugate gradients of many
systems in step. float64 in 64-bit words, sums ascending with one fused step a term, one body for the host's cores and a GPU's threads. A unit writes words
that no other unit of its launch reads or writes. No allocation, no state.

Each function names the integers of its launch (QuadArgs i0 ..)."""
from assimilation.cells import EnsembleBody
from assimilation.variational_chain_cells import variational_chain_unit
from assimilation.variational_words import (
    CS_BENT, CS_LEN, CS_LENGTH, CS_LIMIT, CS_ON, CS_RHO, CS_SHARE, CS_STEPS, DOT_RUN, VC_APART, VC_CG_ALONG, VC_CG_LENGTH, VC_CG_OPEN, VC_CG_SHARE,
    VC_CG_TURN, VC_CHAIN_CONTROL, VC_CHAIN_EYES, VC_COST, VC_CURVE, VC_DOT, VC_JUDGE, VC_LENGTH, VC_MOVE, VC_OPEN, VC_PUSH, VC_TAKE, VC_TRY, VS_LEVEL, VS_MOST, VS_SETTLED, WS_COST,
    WS_FIRST, WS_INNER, WS_LEFT, WS_LEN, WS_LENGTH, WS_ON, WS_PRIOR, WS_SLOPE, WS_STATUS, WS_STEPS, WS_TRIED, WS_TRIED_PRIOR,
)
from core.d64_words import D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dfma, dfrom_int, dgt, dle, dmax, dmul, dneg, dw
from optimize.quad_words import QuadArgs
from optimize.word_column import IntegerP, SingleP, TableP, WordBody, WordDevice, WordHost, WordP
from usermodel.eval import (
    um_adjoints_zeroed, um_backward, um_backward_tangent, um_forward, um_header, um_load_three, um_read_inputs, um_tangent,
)
from usermodel.words import UH_NIN, UH_OUT, UH_OUTN, UH_SLOTS, uh_in_size, uh_in_slot

comptime _W = DType.uint64
#: the cube root of single precision's spacing, the best step of a central difference of numbers that carry it
comptime _NUDGE = dw(0.005)
comptime _QUARTER = dw(0.25)


# ---------------------------------------------------------------- the caller's programs


@always_inline
def _directed(plan: WordP, tan: WordP, v: WordP, n: Int):
    """The tangents of a program's inputs along v, the state's n numbers; args stand still."""
    var at = 0
    for k in range(um_header[_W](plan, UH_NIN)):  # the program's inputs
        var slot = um_header[_W](plan, uh_in_slot(k))
        var size = um_header[_W](plan, uh_in_size(k))
        for e in range(size):  # the input's words
            tan[unsafe_offset=slot + e] = v[unsafe_offset=at + e] if at + e < n else D64_ZERO
        at += size


@always_inline
def variational_push(u: Int, a: QuadArgs, plans: WordP, w: WordP, own: WordP):
    """VC_PUSH. J v at member u: the tangent-linear model. i0 the plan, i1 the states, i2 from a run of them to the next, i3 the members of a run, i4 n,
    i5 args, i6 their count, i7 the directions, a row a member, i8 dst."""
    var plan = plans.unsafe_offset(a.i0)
    var b = u // a.i3
    var args = w.unsafe_offset(a.i5)
    um_load_three[_W](plan, own, w.unsafe_offset(a.i1 + b * a.i2 + (u - b * a.i3) * a.i4), a.i4, args, a.i6, args)
    um_forward[_W](plan, own)
    var tan = own.unsafe_offset(um_header[_W](plan, UH_SLOTS))
    _directed(plan, tan, w.unsafe_offset(a.i7 + u * a.i4), a.i4)
    um_tangent[_W](plan, own, tan)
    var m = um_header[_W](plan, UH_OUTN)
    var place = um_header[_W](plan, UH_OUT)
    for e in range(m):  # the program's values (a constant has no tangent)
        w[unsafe_offset=a.i8 + u * m + e] = tan[unsafe_offset=place + e] if place >= 0 else D64_ZERO


@always_inline
def variational_curve(u: Int, a: QuadArgs, plans: WordP, w: WordP, own: WordP):
    """VC_CURVE. The derivative of the pull J(x)' l along (dx, dl) at member u: J' dl + (the sum of l_i times f_i's second derivative) dx, by one sweep
    forward, one back and the derivatives of both. i0 the plan, i1 the states, i2 dx, i3 n, i4 args, i5 their count, i6 l, i7 dl, i8 where the state's
    part is added, i9 where args' part is written, a row a member (-1: nowhere)."""
    var plan = plans.unsafe_offset(a.i0)
    var args = w.unsafe_offset(a.i4)
    um_load_three[_W](plan, own, w.unsafe_offset(a.i1 + u * a.i3), a.i3, args, a.i5, args)
    um_forward[_W](plan, own)
    var slots = um_header[_W](plan, UH_SLOTS)
    var bars = um_adjoints_zeroed[_W](plan, own)
    var tan = own.unsafe_offset(2 * slots)
    var moved = own.unsafe_offset(3 * slots)
    for e in range(slots):  # the adjoints' tangents
        moved[unsafe_offset=e] = D64_ZERO
    var m = um_header[_W](plan, UH_OUTN)
    var place = um_header[_W](plan, UH_OUT)
    if place >= 0:  # (an answer that is a constant moves with nothing)
        for e in range(m):  # the program's values
            bars[unsafe_offset=place + e] = w[unsafe_offset=a.i6 + u * m + e]
            moved[unsafe_offset=place + e] = w[unsafe_offset=a.i7 + u * m + e]
        um_backward[_W](plan, own)
        _directed(plan, tan, w.unsafe_offset(a.i2 + u * a.i3), a.i3)
        um_tangent[_W](plan, own, tan)
        um_backward_tangent[_W](plan, own, tan, moved)
    var back = own.unsafe_offset(4 * slots)
    um_read_inputs[_W](plan, moved, back)
    for j in range(a.i3):  # the state
        w[unsafe_offset=a.i8 + u * a.i3 + j] = dadd(w[unsafe_offset=a.i8 + u * a.i3 + j], back[unsafe_offset=j])
    if a.i9 >= 0:
        for j in range(a.i5):  # args
            w[unsafe_offset=a.i9 + u * a.i5 + j] = back[unsafe_offset=a.i3 + j]


@always_inline
def variational_apart(u: Int, a: QuadArgs, w: WordP):
    """VC_APART. Member u's two points x + h d and x - h d, and the two cotangents l / 2 h and -l / 2 h, whose pulls add up to the central difference of
    J(x)' l along d. i0 x, i1 d, i2 n, i3 l, i4 m, i5 the points (those after, behind all of those before), i6 the cotangents alike, i7 the members."""
    var n = a.i2
    var size = D64_ONE
    var along = D64_ZERO
    for j in range(n):  # the state
        size = dmax(size, dabs(w[unsafe_offset=a.i0 + u * n + j]))
        along = dmax(along, dabs(w[unsafe_offset=a.i1 + u * n + j]))
    var h = ddiv(dmul(_NUDGE, size), along) if dgt(along, D64_ZERO) else D64_ONE
    for j in range(n):  # the state
        var x = w[unsafe_offset=a.i0 + u * n + j]
        var d = w[unsafe_offset=a.i1 + u * n + j]
        w[unsafe_offset=a.i5 + u * n + j] = dfma(h, d, x)
        w[unsafe_offset=a.i5 + (a.i7 + u) * n + j] = dfma(dneg(h), d, x)
    for e in range(a.i4):  # the program's values
        var l = ddiv(w[unsafe_offset=a.i3 + u * a.i4 + e], dmul(D64_TWO, h))
        w[unsafe_offset=a.i6 + u * a.i4 + e] = l
        w[unsafe_offset=a.i6 + (a.i7 + u) * a.i4 + e] = dneg(l)


# ---------------------------------------------------------------- inner products


@always_inline
def variational_dot(u: Int, a: QuadArgs, w: WordP):
    """VC_DOT. Run k of the inner product of row r of two arrays, u = r i3 + k. i0 and i1 the arrays, i2 a row's numbers, i3 its runs, i4 dst."""
    var r = u // a.i3
    var k = u - r * a.i3
    var total = D64_ZERO
    for j in range(k * DOT_RUN, min((k + 1) * DOT_RUN, a.i2)):  # the run
        total = dfma(w[unsafe_offset=a.i0 + r * a.i2 + j], w[unsafe_offset=a.i1 + r * a.i2 + j], total)
    w[unsafe_offset=a.i4 + u] = total


@always_inline
def _folded(w: WordP, at: Int, runs: Int) -> D64:
    """The runs of one inner product, in order."""
    var total = D64_ZERO
    for k in range(runs):  # one a run of 4,096 numbers
        total = dadd(total, w[unsafe_offset=at + k])
    return total


# ---------------------------------------------------------------- a window


@always_inline
def variational_cost(q: Int, a: QuadArgs, w: WordP):
    """VC_COST. Window q's cost where the control stands, half the control's square in the background's metric and half the whitened residuals', as the one
    that is tried. i0 the first's runs, i1 how many a window, i2 the second's, by step, window and run, i3 the steps, i4 the runs of a step, i5 the
    windows, i6 the windows' numbers."""
    var prior = dmul(D64_HALF, _folded(w, a.i0 + q * a.i1, a.i1))
    var seen = D64_ZERO
    for t in range(a.i3):  # the steps
        seen = dadd(seen, _folded(w, a.i2 + (t * a.i5 + q) * a.i4, a.i4))
    var own = a.i6 + q * WS_LEN
    w[unsafe_offset=own + WS_TRIED_PRIOR] = prior
    w[unsafe_offset=own + WS_TRIED] = dfma(D64_HALF, seen, prior)


@always_inline
def variational_open(q: Int, a: QuadArgs, w: WordP):
    """VC_OPEN. Window q before its first step, its cost the one just made. i0 the gradient's runs, i1 how many, i2 the windows' numbers."""
    var own = a.i2 + q * WS_LEN
    var slope = _folded(w, a.i0 + q * a.i1, a.i1)
    w[unsafe_offset=own + WS_COST] = w[unsafe_offset=own + WS_TRIED]
    w[unsafe_offset=own + WS_PRIOR] = w[unsafe_offset=own + WS_TRIED_PRIOR]
    w[unsafe_offset=own + WS_SLOPE] = slope
    w[unsafe_offset=own + WS_FIRST] = slope
    w[unsafe_offset=own + WS_LENGTH] = D64_ZERO
    w[unsafe_offset=own + WS_ON] = D64_ONE
    w[unsafe_offset=own + WS_LEFT] = D64_ZERO
    w[unsafe_offset=own + WS_STATUS] = dfrom_int(VS_MOST)
    w[unsafe_offset=own + WS_STEPS] = D64_ZERO
    w[unsafe_offset=own + WS_INNER] = D64_ZERO


@always_inline
def variational_judge(q: Int, a: QuadArgs, w: WordP):
    """VC_JUDGE. Window q ends where its gradient is at most tol of the first one, or none to speak of. i0 .. i2 as VC_OPEN's, i3 tol^2, i4 the floor."""
    var own = a.i2 + q * WS_LEN
    var slope = _folded(w, a.i0 + q * a.i1, a.i1)
    w[unsafe_offset=own + WS_SLOPE] = slope
    if w[unsafe_offset=own + WS_ON] == D64_ZERO:
        return
    if dle(slope, dmax(dmul(w[unsafe_offset=a.i3], w[unsafe_offset=own + WS_FIRST]), w[unsafe_offset=a.i4])):
        w[unsafe_offset=own + WS_ON] = D64_ZERO
        w[unsafe_offset=own + WS_STATUS] = dfrom_int(VS_SETTLED)


@always_inline
def variational_length(q: Int, a: QuadArgs, w: WordP):
    """VC_LENGTH. The length 1 of a step, 0 of a window that has ended; the steps its system took are counted. i0 the windows' numbers, i1 the systems'."""
    var own = a.i0 + q * WS_LEN
    var on = w[unsafe_offset=own + WS_ON]
    w[unsafe_offset=own + WS_LENGTH] = on
    w[unsafe_offset=own + WS_LEFT] = on
    w[unsafe_offset=own + WS_INNER] = dadd(w[unsafe_offset=own + WS_INNER], w[unsafe_offset=a.i1 + q * CS_LEN + CS_STEPS])


@always_inline
def variational_try[LAST: Bool](q: Int, a: QuadArgs, w: WordP):
    """VC_TRY. Whether the cost tried is no higher than the one the window has, but for rounding; else a quarter of the length is tried next, and after the
    LAST none. i0 the windows' numbers, i1 the rounding, a part of the cost."""
    var own = a.i0 + q * WS_LEN
    if w[unsafe_offset=own + WS_LEFT] == D64_ZERO:
        return
    var cost = w[unsafe_offset=own + WS_COST]
    if dle(w[unsafe_offset=own + WS_TRIED], dfma(w[unsafe_offset=a.i1], cost, cost)):
        w[unsafe_offset=own + WS_LEFT] = D64_ZERO
        return
    comptime if LAST:
        w[unsafe_offset=own + WS_LENGTH] = D64_ZERO
    else:
        w[unsafe_offset=own + WS_LENGTH] = dmul(_QUARTER, w[unsafe_offset=own + WS_LENGTH])


@always_inline
def variational_take(q: Int, a: QuadArgs, w: WordP):
    """VC_TAKE. Window q with the step that was taken; one of the length 0 ends it. i0 the windows' numbers."""
    var own = a.i0 + q * WS_LEN
    if w[unsafe_offset=own + WS_ON] == D64_ZERO:
        return
    w[unsafe_offset=own + WS_LEFT] = D64_ZERO
    if w[unsafe_offset=own + WS_LENGTH] == D64_ZERO:
        w[unsafe_offset=own + WS_ON] = D64_ZERO
        w[unsafe_offset=own + WS_STATUS] = dfrom_int(VS_LEVEL)
        return
    w[unsafe_offset=own + WS_COST] = w[unsafe_offset=own + WS_TRIED]
    w[unsafe_offset=own + WS_PRIOR] = w[unsafe_offset=own + WS_TRIED_PRIOR]
    w[unsafe_offset=own + WS_STEPS] = dadd(w[unsafe_offset=own + WS_STEPS], D64_ONE)


# ---------------------------------------------------------------- conjugate gradients, a system a row, in step


@always_inline
def variational_cg_open(q: Int, a: QuadArgs, w: WordP):
    """VC_CG_OPEN. System q before its first step: x = 0, r = p = b. i0 the runs of r . r, i1 how many, i2 the systems' numbers, i3 tol^2."""
    var own = a.i2 + q * CS_LEN
    var rho = _folded(w, a.i0 + q * a.i1, a.i1)
    w[unsafe_offset=own + CS_RHO] = rho
    w[unsafe_offset=own + CS_LIMIT] = dmul(w[unsafe_offset=a.i3], rho)
    w[unsafe_offset=own + CS_LENGTH] = D64_ZERO
    w[unsafe_offset=own + CS_SHARE] = D64_ZERO
    w[unsafe_offset=own + CS_ON] = D64_ONE if dgt(rho, D64_ZERO) else D64_ZERO
    w[unsafe_offset=own + CS_STEPS] = D64_ZERO
    w[unsafe_offset=own + CS_BENT] = D64_ZERO


@always_inline
def variational_cg_length(q: Int, a: QuadArgs, w: WordP):
    """VC_CG_LENGTH. How far system q goes along p: r . r / p . A p. Along a p with p . A p <= 0 the quadratic has no least value: the system ends where it
    is, or, before its first step, at b itself, which goes down. i0 the runs of p . A p, i1 how many, i2 the systems' numbers."""
    var own = a.i2 + q * CS_LEN
    if w[unsafe_offset=own + CS_ON] == D64_ZERO:
        w[unsafe_offset=own + CS_LENGTH] = D64_ZERO
        return
    var bend = _folded(w, a.i0 + q * a.i1, a.i1)
    if dgt(bend, D64_ZERO):
        w[unsafe_offset=own + CS_LENGTH] = ddiv(w[unsafe_offset=own + CS_RHO], bend)
        w[unsafe_offset=own + CS_STEPS] = dadd(w[unsafe_offset=own + CS_STEPS], D64_ONE)
        return
    w[unsafe_offset=own + CS_LENGTH] = D64_ONE if w[unsafe_offset=own + CS_STEPS] == D64_ZERO else D64_ZERO
    w[unsafe_offset=own + CS_ON] = D64_ZERO
    w[unsafe_offset=own + CS_BENT] = D64_ONE


@always_inline
def variational_cg_along(u: Int, a: QuadArgs, w: WordP):
    """VC_CG_ALONG. Number u of x and of r a length on. i0 x, i1 r, i2 p, i3 A p, i4 a system's numbers, i5 the systems' decisions."""
    var length = w[unsafe_offset=a.i5 + u // a.i4 * CS_LEN + CS_LENGTH]
    w[unsafe_offset=a.i0 + u] = dfma(length, w[unsafe_offset=a.i2 + u], w[unsafe_offset=a.i0 + u])
    w[unsafe_offset=a.i1 + u] = dfma(dneg(length), w[unsafe_offset=a.i3 + u], w[unsafe_offset=a.i1 + u])


@always_inline
def variational_cg_share(q: Int, a: QuadArgs, w: WordP):
    """VC_CG_SHARE. What of p stays in the next one, and whether system q ends: its residual is at most tol of b. i0 the runs of r . r, i1 how many, i2 the
    systems' numbers."""
    var own = a.i2 + q * CS_LEN
    if w[unsafe_offset=own + CS_ON] == D64_ZERO:
        return
    var rho = _folded(w, a.i0 + q * a.i1, a.i1)
    w[unsafe_offset=own + CS_SHARE] = ddiv(rho, w[unsafe_offset=own + CS_RHO])
    w[unsafe_offset=own + CS_RHO] = rho
    if not dgt(rho, w[unsafe_offset=own + CS_LIMIT]):
        w[unsafe_offset=own + CS_ON] = D64_ZERO


@always_inline
def variational_cg_turn(u: Int, a: QuadArgs, w: WordP):
    """VC_CG_TURN. Number u of the next p. i0 p, i1 r, i2 a system's numbers, i3 the systems' decisions."""
    w[unsafe_offset=a.i0 + u] = dfma(w[unsafe_offset=a.i3 + u // a.i2 * CS_LEN + CS_SHARE], w[unsafe_offset=a.i0 + u], w[unsafe_offset=a.i1 + u])


# ---------------------------------------------------------------- the launch's body


struct VariationalBody(WordBody):
    @staticmethod
    @always_inline
    def unit[CELL: Int, KIND: Int](u: Int, a: QuadArgs, plans: WordP, singles: SingleP, words: WordP, integers: IntegerP, table: TableP, own: WordP,
                                   own_singles: SingleP):
        """Unit u of the launch CELL: one of this file's, else the family's."""
        comptime if CELL == VC_PUSH:
            variational_push(u, a, plans, words, own)
        elif CELL == VC_CURVE:
            variational_curve(u, a, plans, words, own)
        elif CELL == VC_APART:
            variational_apart(u, a, words)
        elif CELL == VC_DOT:
            variational_dot(u, a, words)
        elif CELL == VC_COST:
            variational_cost(u, a, words)
        elif CELL == VC_OPEN:
            variational_open(u, a, words)
        elif CELL == VC_JUDGE:
            variational_judge(u, a, words)
        elif CELL == VC_LENGTH:
            variational_length(u, a, words)
        elif CELL == VC_MOVE:
            # i0 dst, i1 the control, i2 the step, i3 a window's numbers, i4 the windows' decisions
            words[unsafe_offset=a.i0 + u] = dfma(words[unsafe_offset=a.i4 + u // a.i3 * WS_LEN + WS_LENGTH], words[unsafe_offset=a.i2 + u],
                                                 words[unsafe_offset=a.i1 + u])
        elif CELL == VC_TRY:
            variational_try[KIND == 1](u, a, words)
        elif CELL == VC_TAKE:
            variational_take(u, a, words)
        elif CELL == VC_CG_OPEN:
            variational_cg_open(u, a, words)
        elif CELL == VC_CG_LENGTH:
            variational_cg_length(u, a, words)
        elif CELL == VC_CG_ALONG:
            variational_cg_along(u, a, words)
        elif CELL == VC_CG_SHARE:
            variational_cg_share(u, a, words)
        elif CELL == VC_CG_TURN:
            variational_cg_turn(u, a, words)
        elif CELL >= VC_CHAIN_EYES and CELL <= VC_CHAIN_CONTROL:
            variational_chain_unit[CELL](u, a, words)
        else:
            EnsembleBody.unit[CELL, KIND](u, a, plans, singles, words, integers, table, own, own_singles)


comptime VariationalHost = WordHost[VariationalBody]
comptime VariationalDevice = WordDevice[VariationalBody]
