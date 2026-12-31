# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""What minimize's two methods without derivatives share (lane w787: optimize/cobyla_body.mojo and
optimize/cobyqa_body.mojo): the request's words, the value of the objective and of the constraints at a point, and the
first interpolation points, which are one launch of their own (`free_point_unit`: a point a thread, every start's
together) before the solves (a start a thread: each later point depends on the one before it).

THE VARIABLES a solve moves are the free ones, nf of the caller's n: a variable whose two bounds are equal is held at
them, as in both reference methods. The solve's z is x = shift + scale z (COBYQA's option scale; else 0 and 1).

THE CONSTRAINTS. Rows g . z <= h (then, for COBYQA, rows g . z = h), and up to two programs of the variables: one whose
every value must be at least 0, one whose every value must be 0. `free_eval` gives the first's values negated, so that
every inequality is c <= 0. float32; no allocation, no module state."""
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from optimize.linalg_body import PF, PI, opt_abs, opt_max, opt_min
from optimize.asked_rules import (  # lane w1254: programs that call the library
    ASKED_EQ, ASKED_IQ, ASKED_OBJECTIVE, AskedPrograms, ask_rule_values,
)
from optimize.objective_body import opt_objective
from optimize.usermodel_objective import asked_objective
from usermodel.eval import um_outputs

# ---- the ints
comptime FQ_METHOD = 0       # FREE_COBYLA or FREE_COBYQA
comptime FQ_N = 1
comptime FQ_FREE = 2
comptime FQ_KIND = 3         # the objective (optimize/words.mojo OBJ_*, OBJ_USER)
comptime FQ_M = 4            # its data rows, or a program's 2 S scratch words
comptime FQ_A = 5            # where its data stand in `a`, and their words from one problem to the next
comptime FQ_B = 6
comptime FQ_SA = 7
comptime FQ_SB = 8
comptime FQ_HELD = 9         # x with the held variables' values (n words)
comptime FQ_SHIFT = 10       # shift and scale (nf words each)
comptime FQ_X0 = 11          # the starts, nf words each
comptime FQ_LO = 12          # the bounds of z (nf words each), infinite where there is none
comptime FQ_HI = 13
comptime FQ_ROWS = 14        # the linear rows, nf + 1 words each: g, h
comptime FQ_UNDER = 15       # how many are g . z <= h; COBYLA's hold the bounds too
comptime FQ_EQUAL = 16       # and g . z = h (0 for COBYLA, which has them as two rows)
comptime FQ_IQ = 17          # the programs and the values each answers
comptime FQ_IQ_COUNT = 18
comptime FQ_EQ = 19
comptime FQ_EQ_COUNT = 20
comptime FQ_RULE_SLOTS = 21  # the larger program's
comptime FQ_MAXFEV = 22
comptime FQ_MAXITER = 23
comptime FQ_POINTS = 24      # the first interpolation points of a start
comptime FQ_KEEP = 25        # the points kept to choose the answer from
comptime FQ_VALUES = 26      # where the first points' values stand in `s`: 1 + iq + eq words a point
comptime FQ_RAW = 27         # the caller's starts where they were lent on the device (`free_start_unit`): their place,
comptime FQ_RAW_STRIDE = 28  # their words from one problem to the next (0: one start for all),
comptime FQ_BAD = 29         # and the word of `s` that is 1 where one of them holds a number that is not finite
comptime FQ_LEN = 30         # then the nf free variables' places in x

comptime FREE_COBYLA = 0
comptime FREE_COBYQA = 1

# ---- the first floats of `a`
comptime FS_RHOBEG = 0       # the trust region's first and last radius
comptime FS_RHOEND = 1
comptime FS_CTOL = 2         # the violation of a constraint that is none
comptime FS_TARGET = 3       # f_target
comptime FS_ALPHA = 4        # the logistic objective's L2 weight
comptime FS_LEN = 5

# ---- a start's answer in `s`: x (n words), then these
comptime FI_STATUS = 0       # the method's own status word
comptime FI_FUN = 1
comptime FI_MAXCV = 2
comptime FI_NFEV = 3
comptime FI_NIT = 4
comptime FI_LEN = 5


@always_inline
def free_row(n: Int) -> Int:
    return n + FI_LEN


@always_inline
def free_eval_scratch(n: Int, m: Int, rule_slots: Int) -> Int:
    return n + max(m, rule_slots, 1)


@always_inline
def _all_variables(z: PF, a: PF, q: PI, x: PF):
    """The caller's variables at z: the held ones at their values, the free ones shift + scale z."""
    var n = Int(q[unsafe_offset=FQ_N])
    var held = a.unsafe_offset(Int(q[unsafe_offset=FQ_HELD]))
    for j in range(n):  # small-loop(over the variables)
        x[unsafe_offset=j] = held[unsafe_offset=j]
    var free = Int(q[unsafe_offset=FQ_FREE])
    var shift = a.unsafe_offset(Int(q[unsafe_offset=FQ_SHIFT]))
    for k in range(free):  # small-loop(over the free variables)
        x[unsafe_offset=Int(q[unsafe_offset=FQ_LEN + k])] = _nd_add(shift[unsafe_offset=k], _nd_mul(shift[unsafe_offset=free + k], z[unsafe_offset=k]))


@always_inline
def free_eval_of[ASKS: Bool](t: Int, z: PF, a: PF, q: PI, v: PF, scr: PF, asks: AskedPrograms, words: PF) -> Float32:
    """`free_eval`, or (ASKS) `free_eval_asked`: what the two methods' bodies call."""
    comptime if ASKS:
        return free_eval_asked(t, z, a, q, v, scr, asks, words)
    else:
        return free_eval(t, z, a, q, v, scr)


def free_eval_asked(t: Int, z: PF, a: PF, q: PI, v: PF, scr: PF, asks: AskedPrograms, words: PF) -> Float32:
    """`free_eval` where a program calls the library (lane w1254; usermodel/asked.mojo): each such program answers from its
    tape, a constraint's by its row table, which stands where its plan would (optimize/asked_rules.mojo); the others run
    here. Every program is asked before the caller leaves: the point is one. Zeros where an answer is pending."""
    var n = Int(q[unsafe_offset=FQ_N])
    var x = scr
    var tmp = scr.unsafe_offset(n)
    _all_variables(z, a, q, x)
    var f = Float32(0)
    if asks.asks(ASKED_OBJECTIVE):
        f = asked_objective(asks.tape_of(words, ASKED_OBJECTIVE), asks.state_of(words, ASKED_OBJECTIVE), x, tmp, False)
    else:
        f = opt_objective(Int(q[unsafe_offset=FQ_KIND]), x, n, a.unsafe_offset(Int(q[unsafe_offset=FQ_A]) + t * Int(q[unsafe_offset=FQ_SA])),
                          a.unsafe_offset(Int(q[unsafe_offset=FQ_B]) + t * Int(q[unsafe_offset=FQ_SB])), Int(q[unsafe_offset=FQ_M]),
                          a[unsafe_offset=FS_ALPHA], tmp, False, tmp)
    var under = Int(q[unsafe_offset=FQ_IQ_COUNT])
    if under > 0:
        var iq = a.unsafe_offset(Int(q[unsafe_offset=FQ_IQ]))
        if asks.asks(ASKED_IQ):
            ask_rule_values(asks.tape_of(words, ASKED_IQ), asks.state_of(words, ASKED_IQ), iq, under, x, n, v)
        else:
            um_outputs(iq, tmp, x, v)
        for i in range(under):  # small-loop(over the program's values)
            v[unsafe_offset=i] = -v[unsafe_offset=i]
    var equal = Int(q[unsafe_offset=FQ_EQ_COUNT])
    if equal > 0:
        var eq = a.unsafe_offset(Int(q[unsafe_offset=FQ_EQ]))
        if asks.asks(ASKED_EQ):
            ask_rule_values(asks.tape_of(words, ASKED_EQ), asks.state_of(words, ASKED_EQ), eq, equal, x, n, v.unsafe_offset(under))
        else:
            um_outputs(eq, tmp, x, v.unsafe_offset(under))
    return f


def free_eval(t: Int, z: PF, a: PF, q: PI, v: PF, scr: PF) -> Float32:
    """Problem t's objective at z; its programs' values into v: the first's negated, then the second's."""
    var n = Int(q[unsafe_offset=FQ_N])
    var x = scr
    var tmp = scr.unsafe_offset(n)
    _all_variables(z, a, q, x)
    var f = opt_objective(Int(q[unsafe_offset=FQ_KIND]), x, n, a.unsafe_offset(Int(q[unsafe_offset=FQ_A]) + t * Int(q[unsafe_offset=FQ_SA])),
                          a.unsafe_offset(Int(q[unsafe_offset=FQ_B]) + t * Int(q[unsafe_offset=FQ_SB])), Int(q[unsafe_offset=FQ_M]), a[unsafe_offset=FS_ALPHA], tmp, False, tmp)
    var under = Int(q[unsafe_offset=FQ_IQ_COUNT])
    if under > 0:
        um_outputs(a.unsafe_offset(Int(q[unsafe_offset=FQ_IQ])), tmp, x, v)
        for i in range(under):  # small-loop(over the program's values)
            v[unsafe_offset=i] = -v[unsafe_offset=i]
    if Int(q[unsafe_offset=FQ_EQ_COUNT]) > 0:
        um_outputs(a.unsafe_offset(Int(q[unsafe_offset=FQ_EQ])), tmp, x, v.unsafe_offset(under))
    return f


@always_inline
def free_moderate(v: Float32, most: Float32) -> Float32:
    """v inside [-most, most]; `most` for one that is not a number."""
    if v != v:
        return most
    return opt_max(opt_min(v, most), -most)


# ---------------------------------------------------------------- a start that lies on the device


@always_inline
def free_start_unit[BEHIND: Int](t: Int, a: PF, q: PI, s: PF, ws: PF):
    """Problem t's start made from the caller's own, lent on the device (lane w1318): the free variables' z, scaled and moved
    inside their bounds, by the operations optimize/free_fn_run.mojo `free_request` makes a host start with, in their
    order. A number that is not finite is said in word FQ_BAD of `s`, which every such unit writes alike. `BEHIND`: the
    ints before the FQ_* ones (a solve in rounds has its own first: optimize/asked_cells.mojo AK_LEN)."""
    var own = q.unsafe_offset(BEHIND)
    var nf = Int(own[unsafe_offset=FQ_FREE])
    var raw = a.unsafe_offset(Int(own[unsafe_offset=FQ_RAW]) + t * Int(own[unsafe_offset=FQ_RAW_STRIDE]))
    var shift = a.unsafe_offset(Int(own[unsafe_offset=FQ_SHIFT]))
    var lo = a.unsafe_offset(Int(own[unsafe_offset=FQ_LO]))
    var hi = a.unsafe_offset(Int(own[unsafe_offset=FQ_HI]))
    var z = a.unsafe_offset(Int(own[unsafe_offset=FQ_X0]) + t * nf)
    for k in range(nf):  # small-loop(over the free variables)
        var v = _nd_div(_nd_sub(raw[unsafe_offset=Int(own[unsafe_offset=FQ_LEN + k])], shift[unsafe_offset=k]), shift[unsafe_offset=nf + k])
        if not (opt_abs(v) < _nd_inf()):
            s[unsafe_offset=Int(own[unsafe_offset=FQ_BAD])] = Float32(1)
        z[unsafe_offset=k] = opt_max(opt_min(v, hi[unsafe_offset=k]), lo[unsafe_offset=k])


# ---------------------------------------------------------------- the first points


@always_inline
def cobyqa_base(x0: Float32, lo: Float32, hi: Float32, r: Float32, mut side: Int) -> Float32:
    """One variable of the start COBYQA's first points stand around: x0, moved onto a bound that is nearer than r / 2,
    or to the distance r from one that is nearer than r. `side`: -1 on the lower bound, 1 on the upper one, else 0."""
    var half = _nd_mul(Float32(0.5), r)
    var x = opt_max(opt_min(x0, hi), lo)
    side = 0
    if x <= _nd_add(lo, half):
        x = lo
        side = -1
    elif x <= _nd_add(lo, r):
        x = opt_min(_nd_add(lo, r), hi)
    if x >= _nd_sub(hi, half):
        x = hi
        side = 1
    elif x >= _nd_sub(hi, r):
        x = opt_max(_nd_sub(hi, r), lo)
    return x


@always_inline
def cobyqa_offset(k: Int, nf: Int, j: Int, side: Int, r: Float32) -> Float32:
    """Variable j of first point k less the base's: the base itself, then a step r along each variable, then one the
    other way (2 r the same way from a bound)."""
    if k == j + 1:
        return -r if side > 0 else r
    if k == nf + j + 1:
        if side == 0:
            return -r
        return _nd_mul(Float32(2) if side < 0 else Float32(-2), r)
    return Float32(0)


@always_inline
def free_point_unit(t: Int, a: PF, q: PI, s: PF, ws: PF):
    """The value of first point t % FQ_POINTS of start t // FQ_POINTS. COBYLA's points are the start and a step rhobeg
    from it along each variable, COBYQA's 2 nf + 1 those of `cobyqa_offset`."""
    var points = Int(q[unsafe_offset=FQ_POINTS])
    var p = t // points
    free_point(p, t % points, a.unsafe_offset(Int(q[unsafe_offset=FQ_X0]) + p * Int(q[unsafe_offset=FQ_FREE])), a, q,
               s.unsafe_offset(Int(q[unsafe_offset=FQ_VALUES]) + t * (1 + Int(q[unsafe_offset=FQ_IQ_COUNT]) + Int(q[unsafe_offset=FQ_EQ_COUNT]))), ws)


@always_inline
def free_point(p: Int, k: Int, x0: PF, a: PF, q: PI, dst: PF, ws: PF):
    """The functions of problem p at first point k around x0 (nf words) into dst: the objective, then the programs'."""
    var z = ws
    free_first(k, x0, a, q, z)
    dst[unsafe_offset=0] = free_eval(p, z, a, q, dst.unsafe_offset(1), ws.unsafe_offset(Int(q[unsafe_offset=FQ_FREE])))


@always_inline
def free_first(k: Int, x0: PF, a: PF, q: PI, z: PF):
    """First point k around x0 (nf words each)."""
    var nf = Int(q[unsafe_offset=FQ_FREE])
    var r = a[unsafe_offset=FS_RHOBEG]
    for j in range(nf):  # small-loop(over the free variables)
        if Int(q[unsafe_offset=FQ_METHOD]) == FREE_COBYLA:
            z[unsafe_offset=j] = _nd_add(x0[unsafe_offset=j], r) if k == j + 1 else x0[unsafe_offset=j]
        else:
            var side = 0
            var at = cobyqa_base(x0[unsafe_offset=j], a[unsafe_offset=Int(q[unsafe_offset=FQ_LO]) + j], a[unsafe_offset=Int(q[unsafe_offset=FQ_HI]) + j], r, side)
            z[unsafe_offset=j] = _nd_add(at, cobyqa_offset(k, nf, j, side, r))
