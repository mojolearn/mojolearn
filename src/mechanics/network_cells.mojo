# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE NETWORKS AT ONE STATE: what each answers, its gradient, its loss, and the gradient of a step of its fit. One item is one state; every
derivative is a sweep of the evaluator over the plans E, S and T of mechanics/network.mojo (the derivations: docs/families/mechanics.md).

A HAMILTONIAN NETWORK answers (q', p') = (E_p, -E_q). With r = (rq, rp) a gradient in that answer, its gradient in the weights and the state is
that of S(x, d; w) at d = (-rp, rq) held.

A LAGRANGIAN NETWORK answers the acceleration a of the Euler-Lagrange equations,
    R(a, x, w) = L_vv a + L_vq v - L_q = 0,
(L with its term mass |v|^2 / 2, which adds mass u . a to u . R below: no weight and no coordinate stands in it, so T goes without it)
a system of n equations whose matrix, the mass matrix, is n Hessian products, factored with pivoting. With r a gradient in a and L_vv u = r, its
gradient in the weights is minus that of u . R, and u . R = T(x, d, e, g; w) at d = (0, u), e = (v, a), g = (-u, 0); in v there is e's part too.
A mass matrix without an inverse in float32 answers NaN: one of its pivots is at most n spacings of float32 of its column's largest number, which is what the
factoring's own rounding leaves of a matrix that has none.

THE GRADIENT OF A FIT'S STEP (`FitBackCell`): u the gradient in the step's gradient g = dl/dw, the cell answers the gradient of u . g, which is the
derivative of the loss along u.
  Hamiltonian: u . g = S_w . u at d = d(r), whose Hessian product along u has the parts in w and x and, in d, t = E_xw u. Through r, which the state,
      the weights and the targets move: that of S at d = k t, k the loss's factor.
  Lagrangian: u . g = k (a - y) . a', L_vv a' = -R_w u. With L_vv m = k (a - y) it is -(m . (L_vv a' + R_w u)) differentiated at m and a' held, two
      Hessian products of T; what is left moves a, whose gradient k a' - (the part in a) goes back as above.

One thread an item; the caller's words only; float32 by the pinned operations; no state."""
from cde.column import CdeCell
from checks.numerics import _nd_nan
from core.lu_inverse import lu_factor, lu_solve_columns
from mechanics.step_body import mech_gradient, mech_zero
from pkpd.bodies import FPtr, IPtr, pk_a, pk_abs, pk_fma, pk_m, pk_max, pk_q, pk_s
from randstreams.stream import rs_stream_words, rs_uniform_at
from std.memory import bitcast
from usermodel.eval import um_header, um_hessian_product, um_ref
from usermodel.words import UH_OUT

# ---------------------------------------------------------------- the ints of the networks' launches
comptime NN_N = 0
comptime NN_ALL = 1        # every weight
comptime NN_BATCH = 2      # the states the mean is over
comptime NN_E = 3          # the plans E, and S or T, in the float block; their values' scratch words
comptime NN_E_SLOTS = 4
comptime NN_S = 5
comptime NN_S_SLOTS = 6
comptime NN_ONE = 7        # the weights of one network, and of its first layer
comptime NN_FIRST = 8
comptime NN_SEED = 9       # two words
comptime NN_BY_ANSWER = 11  # 1: a gradient in the answer is given; and one in the energy
comptime NN_BY_ENERGY = 12
# where an item's workspace holds what (`nn_layout`)
comptime NN_AT_E = 13      # E's evaluation: its values, their adjoints
comptime NN_AT_S = 14      # S's or T's
comptime NN_AT_WORK = 15   # a second derivative's scratch
comptime NN_AT_DIR = 16    # a direction in a plan's inputs
comptime NN_AT_PROD = 17   # and the Hessian's product with it
comptime NN_AT_MASS = 18   # n^2: the mass matrix, factored
comptime NN_AT_A = 19      # n: the acceleration
comptime NN_AT_U = 20      # n: a multiplier
comptime NN_AT_MOVED = 21  # n: a', or a difference
comptime NN_AT_PART = 22   # n: the part in a
comptime NN_WORDS = 23
comptime NN_LEN = 24


@always_inline
def nn(p: IPtr, k: Int) -> Int:
    return Int(p[unsafe_offset=k])


def nn_layout(mut p: List[Int], lagrangian: Bool, by_energy: Bool, by_s: Bool, curved: Bool):
    """Every NN_AT_* word and NN_WORDS: `by_energy`, E is evaluated; `by_s`, S or T; `curved`, Hessian products are taken."""
    var n = p[NN_N]
    var e = 2 * p[NN_E_SLOTS] if by_energy else 0
    var s = 2 * p[NN_S_SLOTS] if by_s else 0
    var inputs = (8 * n + p[NN_ALL] if lagrangian else 4 * n + p[NN_ALL]) if curved else 0
    var vector = n if lagrangian else 0
    var sizes: List[Int] = [e, s, max(e, s) if curved else 0, inputs, inputs, vector * n, vector, vector, vector, vector]
    var at = 0
    for k in range(len(sizes)):  # small-loop(the parts of a workspace)
        p[NN_AT_E + k] = at
        at += sizes[k]
    p[NN_WORDS] = at


@always_inline
def _put(src: FPtr, dst: FPtr, at: Int, count: Int):
    for e in range(count):
        dst[unsafe_offset=at + e] = src[unsafe_offset=e]


@always_inline
def _curve(d: FPtr, p: IPtr, ws: FPtr, plan: Int, scr: Int) -> FPtr:
    """The Hessian of a plan's value, at the point of its last gradient, times the direction in NN_AT_DIR."""
    um_hessian_product(d.unsafe_offset(nn(p, plan)), ws.unsafe_offset(nn(p, scr)), ws.unsafe_offset(nn(p, NN_AT_WORK)),
                       ws.unsafe_offset(nn(p, NN_AT_DIR)), ws.unsafe_offset(nn(p, NN_AT_PROD)))
    return ws.unsafe_offset(nn(p, NN_AT_PROD))


@always_inline
def _share(p: IPtr, count: Int) -> Float32:
    """1 / (the states of the batch, `count` numbers each)."""
    return pk_q(pk_q(Float32(1), Float32(Int32(nn(p, NN_BATCH)))), Float32(Int32(count)))


@always_inline
def _add(w: Float32, src: FPtr, dst: FPtr, count: Int):
    for e in range(count):
        dst[unsafe_offset=e] = pk_fma(w, src[unsafe_offset=e], dst[unsafe_offset=e])


struct FirstWeightCell(CdeCell):
    """Weight item before any step: uniform in (-w, w), w = 1 / root(the inputs of its layer), as a linear layer begins; d the two w, of a first
    layer and of the others. The draw is word item of the seed's stream."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var one = nn(p, NN_ONE)
        var reach = d[unsafe_offset=0 if item - (item // one) * one < nn(p, NN_FIRST) else 1]
        var stream = rs_stream_words(bitcast[DType.uint32](p[unsafe_offset=NN_SEED]), bitcast[DType.uint32](p[unsafe_offset=NN_SEED + 1]),
                                     UInt32(0), UInt32(0))
        h[unsafe_offset=item] = rs_uniform_at(stream, UInt64(item), -reach, pk_m(Float32(2), reach))


# ---------------------------------------------------------------- E and S at a state
@always_inline
def _energy(a: FPtr, d: FPtr, p: IPtr, ws: FPtr, x: FPtr) -> FPtr:
    """E's gradient in (the time, x, the weights) at x; its value is its scratch's answer."""
    var both = 2 * nn(p, NN_N)
    var scr = ws.unsafe_offset(nn(p, NN_AT_E))
    scr[unsafe_offset=0] = Float32(0)
    _put(x, scr, 1, both)
    _put(a, scr, 1 + both, nn(p, NN_ALL))
    return mech_gradient(d.unsafe_offset(nn(p, NN_E)), scr, nn(p, NN_E_SLOTS))


@always_inline
def _again(d: FPtr, p: IPtr, ws: FPtr) -> FPtr:
    """S's or T's gradient at the inputs that stand in its scratch."""
    return mech_gradient(d.unsafe_offset(nn(p, NN_S)), ws.unsafe_offset(nn(p, NN_AT_S)), nn(p, NN_S_SLOTS))


@always_inline
def _residual(given: FPtr, wanted: FPtr, n: Int, i: Int) -> Float32:
    """Component i of (E_p, -E_q) - wanted, `given` grad E."""
    var own = given[unsafe_offset=n + i] if i < n else -given[unsafe_offset=i - n]
    return pk_s(own, wanted[unsafe_offset=i])


@always_inline
def _turned(r: Float32, scr: FPtr, n: Int, i: Int):
    """Component i of a gradient in (q', p') into S's direction d = (-rp, rq)."""
    if i < n:
        scr[unsafe_offset=3 * n + i] = r
    else:
        scr[unsafe_offset=2 * n + i - n] = -r


# ---------------------------------------------------------------- a Lagrangian's acceleration
def _accelerate(a: FPtr, d: FPtr, p: IPtr, ws: FPtr, piv: IPtr, x: FPtr) -> Bool:
    """The acceleration at x = [q, v] into NN_AT_A, the mass matrix' factors into NN_AT_MASS. False: it has no inverse (module note). NN_AT_U holds
    the columns' largest numbers meanwhile."""
    var n = nn(p, NN_N)
    var mass = nn(p, NN_AT_MASS)
    var acc = nn(p, NN_AT_A)
    var dir = nn(p, NN_AT_DIR)
    var largest = nn(p, NN_AT_U)
    var g = _energy(a, d, p, ws, x)
    for i in range(n):
        ws[unsafe_offset=acc + i] = g[unsafe_offset=1 + i]
    for j in range(n):  # small-loop(the mass matrix' columns, a Hessian product each)
        ws[unsafe_offset=dir + 1 + n + j] = Float32(1)
        var column = _curve(d, p, ws, NN_E, NN_AT_E)
        ws[unsafe_offset=dir + 1 + n + j] = Float32(0)
        var top = Float32(0)
        for i in range(n):
            ws[unsafe_offset=mass + i + j * n] = column[unsafe_offset=1 + n + i]
            top = pk_max(top, pk_abs(column[unsafe_offset=1 + n + i]))
        ws[unsafe_offset=largest + j] = top
    _put(x.unsafe_offset(n), ws, dir + 1, n)
    var bent = _curve(d, p, ws, NN_E, NN_AT_E)  # (L_vq v stands at v)
    mech_zero(ws, dir + 1, n)
    for i in range(n):
        ws[unsafe_offset=acc + i] = pk_s(ws[unsafe_offset=acc + i], bent[unsafe_offset=1 + n + i])
    var inverts = lu_factor(ws, mass, n, piv, 0) == Int32(0)
    var rounding = pk_m(Float32(Int32(n)), Float32(1.1920928955078125e-07))
    for j in range(n):
        inverts = inverts and pk_abs(ws[unsafe_offset=mass + j + j * n]) > pk_m(rounding, ws[unsafe_offset=largest + j])
    if not inverts:
        for i in range(n):
            ws[unsafe_offset=acc + i] = _nd_nan()
        return False
    lu_solve_columns(ws, mass, ws, acc, n, piv, 0, 1)
    return True


@always_inline
def _held(p: IPtr, ws: FPtr, u: Int):
    """T's d and g for the multiplier ws[u ..]: d = (0, u), g = (-u, 0)."""
    var n = nn(p, NN_N)
    var scr = nn(p, NN_AT_S)
    for i in range(n):
        ws[unsafe_offset=scr + 3 * n + i] = ws[unsafe_offset=u + i]
        ws[unsafe_offset=scr + 6 * n + i] = -ws[unsafe_offset=u + i]


@always_inline
def _paired(a: FPtr, p: IPtr, ws: FPtr, x: FPtr):
    """T's other inputs: x, e = (v, a), the weights; the halves of d and g that stay 0."""
    var n = nn(p, NN_N)
    var scr = ws.unsafe_offset(nn(p, NN_AT_S))
    _put(x, scr, 0, 2 * n)
    _put(x.unsafe_offset(n), scr, 4 * n, n)
    _put(ws.unsafe_offset(nn(p, NN_AT_A)), scr, 5 * n, n)
    for i in range(n):
        scr[unsafe_offset=2 * n + i] = Float32(0)
        scr[unsafe_offset=7 * n + i] = Float32(0)
    _put(a, scr, 8 * n, nn(p, NN_ALL))


@always_inline
def _less(part: FPtr, p: IPtr, row: FPtr, x_bar: FPtr, with_x: Bool):
    """A gradient (or Hessian product) of T, by its inputs' places, taken from the weights' gradient and the state's: in v with e's half."""
    var n = nn(p, NN_N)
    _add(Float32(-1), part.unsafe_offset(8 * n), row, nn(p, NN_ALL))
    if with_x:
        _add(Float32(-1), part, x_bar, 2 * n)
        _add(Float32(-1), part.unsafe_offset(4 * n), x_bar.unsafe_offset(n), n)


@always_inline
def _clear(row: FPtr, count: Int, v: Float32):
    for e in range(count):
        row[unsafe_offset=e] = v


# ---------------------------------------------------------------- the cells
struct PredictCell[LAGRANGIAN: Bool](CdeCell):
    """State item's answer: a the weights, c the states, d the plans, e the workspaces, h the answers (2 n numbers a state; of a Lagrangian n); g the
    energies of a Hamiltonian; q a Lagrangian's pivots."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = nn(p, NN_N)
        var ws = e.unsafe_offset(slot * nn(p, NN_WORDS))
        var x = c.unsafe_offset(item * 2 * n)
        comptime if Self.LAGRANGIAN:
            mech_zero(ws, nn(p, NN_AT_DIR), 8 * n + nn(p, NN_ALL))
            _ = _accelerate(a, d, p, ws, q.unsafe_offset(slot * n), x)
            _put(ws.unsafe_offset(nn(p, NN_AT_A)), h, item * n, n)
        else:
            var given = _energy(a, d, p, ws, x).unsafe_offset(1)
            for i in range(n):
                h[unsafe_offset=item * 2 * n + i] = given[unsafe_offset=n + i]
                h[unsafe_offset=item * 2 * n + n + i] = -given[unsafe_offset=i]
            var plan = d.unsafe_offset(nn(p, NN_E))
            g[unsafe_offset=item] = um_ref(plan, ws.unsafe_offset(nn(p, NN_AT_E)), um_header(plan, UH_OUT))[unsafe_offset=0]


struct PullCell[LAGRANGIAN: Bool](CdeCell):
    """`PredictCell` transposed at state item: b the gradient in the answers, f that in the energies; h the weights' gradient, a row a state, g the
    states'."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = nn(p, NN_N)
        var all = nn(p, NN_ALL)
        var ws = e.unsafe_offset(slot * nn(p, NN_WORDS))
        var x = c.unsafe_offset(item * 2 * n)
        var row = h.unsafe_offset(item * all)
        var x_bar = g.unsafe_offset(item * 2 * n)
        _clear(row, all, Float32(0))
        _clear(x_bar, 2 * n, Float32(0))
        comptime if Self.LAGRANGIAN:
            var piv = q.unsafe_offset(slot * n)
            mech_zero(ws, nn(p, NN_AT_DIR), 8 * n + all)
            if not _accelerate(a, d, p, ws, piv, x):
                _clear(row, all, _nd_nan())
                _clear(x_bar, 2 * n, _nd_nan())
                return
            var u = nn(p, NN_AT_U)
            _put(b.unsafe_offset(item * n), ws, u, n)
            lu_solve_columns(ws, nn(p, NN_AT_MASS), ws, u, n, piv, 0, 1)  # (the matrix is its own transpose but for rounding)
            _paired(a, p, ws, x)
            _held(p, ws, u)
            _less(_again(d, p, ws), p, row, x_bar, True)
        else:
            if nn(p, NN_BY_ANSWER) != 0:
                var scr = ws.unsafe_offset(nn(p, NN_AT_S))
                _put(x, scr, 0, 2 * n)
                _put(a, scr, 4 * n, all)
                for i in range(2 * n):
                    _turned(b[unsafe_offset=item * 2 * n + i], scr, n, i)
                var given = _again(d, p, ws)
                _add(Float32(1), given.unsafe_offset(4 * n), row, all)
                _add(Float32(1), given, x_bar, 2 * n)
            if nn(p, NN_BY_ENERGY) != 0:
                var given = _energy(a, d, p, ws, x)
                _add(f[unsafe_offset=item], given.unsafe_offset(1 + 2 * n), row, all)
                _add(f[unsafe_offset=item], given.unsafe_offset(1), x_bar, 2 * n)


struct FitCell[LAGRANGIAN: Bool](CdeCell):
    """State item's share of the batch's mean square error and its gradient in the weights: b the targets, g the losses, h a row a state."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = nn(p, NN_N)
        var all = nn(p, NN_ALL)
        var ws = e.unsafe_offset(slot * nn(p, NN_WORDS))
        var x = c.unsafe_offset(item * 2 * n)
        var row = h.unsafe_offset(item * all)
        var loss = Float32(0)
        _clear(row, all, Float32(0))
        comptime if Self.LAGRANGIAN:
            var piv = q.unsafe_offset(slot * n)
            var share = _share(p, n)
            mech_zero(ws, nn(p, NN_AT_DIR), 8 * n + all)
            if not _accelerate(a, d, p, ws, piv, x):
                _clear(row, all, _nd_nan())
                g[unsafe_offset=item] = _nd_nan()
                return
            var u = nn(p, NN_AT_U)
            for i in range(n):
                var off = pk_s(ws[unsafe_offset=nn(p, NN_AT_A) + i], b[unsafe_offset=item * n + i])
                loss = pk_fma(off, off, loss)
                ws[unsafe_offset=u + i] = pk_m(pk_m(Float32(2), share), off)
            lu_solve_columns(ws, nn(p, NN_AT_MASS), ws, u, n, piv, 0, 1)
            _paired(a, p, ws, x)
            _held(p, ws, u)
            _less(_again(d, p, ws), p, row, row, False)
            g[unsafe_offset=item] = pk_m(loss, share)
        else:
            var share = _share(p, 2 * n)
            var given = _fitted_field(a, d, p, ws, x)
            var scr = ws.unsafe_offset(nn(p, NN_AT_S))
            for i in range(2 * n):
                var off = _residual(given, b.unsafe_offset(item * 2 * n), n, i)
                loss = pk_fma(off, off, loss)
                _turned(pk_m(pk_m(Float32(2), share), off), scr, n, i)
            _add(Float32(1), _again(d, p, ws).unsafe_offset(4 * n), row, all)
            g[unsafe_offset=item] = pk_m(loss, share)


@always_inline
def _fitted_field(a: FPtr, d: FPtr, p: IPtr, ws: FPtr, x: FPtr) -> FPtr:
    """grad E at x, 2 n numbers, as S's gradient in its direction, which is the same wherever d is: here at 0. So a fit holds one plan and one
    copy of the weights."""
    var n = nn(p, NN_N)
    var scr = ws.unsafe_offset(nn(p, NN_AT_S))
    _put(x, scr, 0, 2 * n)
    _clear(scr.unsafe_offset(2 * n), 2 * n, Float32(0))
    _put(a, scr, 4 * n, nn(p, NN_ALL))
    return _again(d, p, ws).unsafe_offset(2 * n)


struct FitBackCell[LAGRANGIAN: Bool](CdeCell):
    """The gradient of f . (`FitCell`'s gradient) at state item (module note): a the weights, b the targets, c the states, h the weights' part, a row a
    state; g a row a state of the states' part (2 n) and the targets'."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = nn(p, NN_N)
        var all = nn(p, NN_ALL)
        var ws = e.unsafe_offset(slot * nn(p, NN_WORDS))
        var dir = nn(p, NN_AT_DIR)
        var x = c.unsafe_offset(item * 2 * n)
        var row = h.unsafe_offset(item * all)
        _clear(row, all, Float32(0))
        comptime if Self.LAGRANGIAN:
            var piv = q.unsafe_offset(slot * n)
            var x_bar = g.unsafe_offset(item * 3 * n)
            var y_bar = x_bar.unsafe_offset(2 * n)
            var factor = pk_m(Float32(2), _share(p, n))
            _clear(x_bar, 3 * n, Float32(0))
            mech_zero(ws, dir, 8 * n + all)
            if not _accelerate(a, d, p, ws, piv, x):
                _clear(row, all, _nd_nan())
                _clear(x_bar, 3 * n, _nd_nan())
                return
            var mass = nn(p, NN_AT_MASS)
            var u = nn(p, NN_AT_U)
            var moved = nn(p, NN_AT_MOVED)
            var part = nn(p, NN_AT_PART)
            for i in range(n):
                ws[unsafe_offset=u + i] = pk_m(factor, pk_s(ws[unsafe_offset=nn(p, NN_AT_A) + i], b[unsafe_offset=item * n + i]))
            lu_solve_columns(ws, mass, ws, u, n, piv, 0, 1)
            _paired(a, p, ws, x)
            _held(p, ws, u)
            _ = _again(d, p, ws)
            _put(f, ws, dir + 8 * n, all)
            var along = _curve(d, p, ws, NN_S, NN_AT_S)
            for i in range(n):  # a' = -L_vv^-1 R_w u; R stands at d's second half and, turned, at g's first
                ws[unsafe_offset=moved + i] = pk_s(along[unsafe_offset=6 * n + i], along[unsafe_offset=3 * n + i])
                ws[unsafe_offset=part + i] = along[unsafe_offset=5 * n + i]
            _less(along, p, row, x_bar, True)
            lu_solve_columns(ws, mass, ws, moved, n, piv, 0, 1)
            mech_zero(ws, dir + 8 * n, all)
            _put(ws.unsafe_offset(moved), ws, dir + 5 * n, n)
            along = _curve(d, p, ws, NN_S, NN_AT_S)
            _less(along, p, row, x_bar, True)
            for i in range(n):
                var own = pk_m(factor, ws[unsafe_offset=moved + i])
                y_bar[unsafe_offset=i] = -own
                ws[unsafe_offset=u + i] = pk_s(own, pk_a(ws[unsafe_offset=part + i], along[unsafe_offset=5 * n + i]))
            lu_solve_columns(ws, mass, ws, u, n, piv, 0, 1)
            _held(p, ws, u)
            _less(_again(d, p, ws), p, row, x_bar, True)
        else:
            var x_bar = g.unsafe_offset(item * 4 * n)
            var y_bar = x_bar.unsafe_offset(2 * n)
            var factor = pk_m(Float32(2), _share(p, 2 * n))
            var scr = ws.unsafe_offset(nn(p, NN_AT_S))
            _clear(x_bar, 2 * n, Float32(0))
            mech_zero(ws, dir, 4 * n + all)
            var given = _fitted_field(a, d, p, ws, x)
            for i in range(2 * n):
                _turned(pk_m(factor, _residual(given, b.unsafe_offset(item * 2 * n), n, i)), scr, n, i)
            _ = _again(d, p, ws)
            _put(f, ws, dir + 4 * n, all)
            var along = _curve(d, p, ws, NN_S, NN_AT_S)
            _add(Float32(1), along.unsafe_offset(4 * n), row, all)
            _add(Float32(1), along, x_bar, 2 * n)
            for i in range(n):
                var in_q = pk_m(factor, along[unsafe_offset=2 * n + i])
                var in_p = pk_m(factor, along[unsafe_offset=3 * n + i])
                y_bar[unsafe_offset=i] = -in_p
                y_bar[unsafe_offset=n + i] = in_q
                scr[unsafe_offset=2 * n + i] = in_q
                scr[unsafe_offset=3 * n + i] = in_p
            var through = _again(d, p, ws)
            _add(Float32(1), through.unsafe_offset(4 * n), row, all)
            _add(Float32(1), through, x_bar, 2 * n)


struct GatherCell(CdeCell):
    """Word item of h gains its word of the rows a, each of (k >> 32) words: h has k mod 2^32 of them a row, from the place p[0] on."""

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var wide = k & 0xFFFFFFFF
        var row = item // wide
        h[unsafe_offset=item] = pk_a(h[unsafe_offset=item], a[unsafe_offset=row * (k >> 32) + Int(p[unsafe_offset=0]) + item - row * wide])
