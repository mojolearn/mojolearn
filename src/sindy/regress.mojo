# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SPARSE REGRESSIONS from the normal matrix, one target of one model a unit: `regress_cell` is the one function a host task's turn and
a device thread run. With T the features and y a target, G = T' T and b = T' y, every method below reads G, b and y' y alone (the matrix
of sindy/cells.mojo SC_GRAM_SUM, features then targets), so its work does not grow with the samples.

  SC_STLSQ        sequentially thresholded least squares (S. Brunton, J. Proctor and J. Kutz, PNAS 113, 2016, 3932-3937): ridge on the
                  features left, those below the threshold out, until none goes
  SC_SR3          sparse relaxed regularized regression (P. Zheng et al., IEEE Access 7, 2019, 1404-1423): min over c, w of
                  |T c - y|^2 / 2 + lam R(w) + |c - w|^2 / (2 nu), by turns
  SC_SSR          the stepwise sparse regressor (L. Boninsegna, F. Nueske and C. Clementi, J. Chem. Phys. 148, 2018, 241723): one feature
                  out a step; SC_PICK then takes the step that is best for all the targets of a model together
  SC_FROLS       forward regression by orthogonal least squares (S. Billings, Nonlinear System Identification, 2013, chapter 3): one in a
                  step, the one that takes most off the error
  SC_MIOSR       the best subset: the least |T c - y|^2 + alpha |c|^2 with at most so many coefficients that are not 0 (D. Bertsimas and W. Gurnee,
                  Nonlinear Dynamics 111, 2023, 6585-6604), by a branch and bound over the features (A. Land and A. Doig, Econometrica 28,
                  1960, 497-520); SC_ALLOT then shares the count among the targets of a model
  SC_CONSTRAINED  SR3 of all the targets together with C c = d (K. Champion et al., IEEE Access 8, 2020, 169259-169271)
  SC_ADJOINT, SC_CONSTRAINED_ADJOINT      the unknowns the gradient of a regression is made of (docs/families/sindy.md THE GRADIENT)

A feature the ones before it determine (its pivot is below 2^-40 of its own square) gets the coefficient 0: what the factorization here has
that cholesky/chol_cell.mojo's, which stops at such a pivot, has not. A sum of residuals over the samples is y' y - 2 c' b + c' G c.
float64 words in one fixed order. No allocation, no state."""
from cholesky.trsm_cell import trsm_pivot_d64, trsm_term_d64
from core.d64_words import (
    D64, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dfma, dfrom_int, dge, dgt, dlt, dmax, dmin, dmul, dneg, dsqrt,
    dsub,
)
from core.sym_jacobi64 import dsym_rotation
from optimize.quad_words import QuadArgs
from sindy.cells import PW
from sindy.words import (
    MS_DEPTH, MS_KEPT, MS_LEN, MS_MADE, MS_MANY, MS_STATE, SC_ALLOT, SC_MIOSR, RG_L0, RG_L1, RG_L2, RH_ALLOWED, RH_CONDITION, RH_FIRST, RH_KIND, RH_MAX_ITER, RH_NORMALIZE, RH_P, RH_Q, RH_ROWS, RH_RULE, RH_SECOND,
    RH_START, RH_TOL, RH_UNBIAS, SC_ADJOINT, SC_CONDITION, SC_CONSTRAINED, SC_CONSTRAINED_ADJOINT, SC_FROLS, SC_PICK, SC_SR3, SC_SSR, SC_STLSQ,
    SINDY_DEPENDENT,
)

#: 2^-52, the least part of the largest eigenvalue the smallest one is taken for
comptime _LEAST = UInt64(0x3CB0000000000000)
#: what counts as a coefficient of a first guess, 1e-14
comptime _NOTHING = UInt64(0x3D06849B86A12B9B)
comptime _SWEEPS = 40


def regress_slots(cell: Int, p: Int, q: Int, rows: Int) -> Int:
    """The words of one unit of the launch `cell`."""
    if cell == SC_CONSTRAINED:
        return p * p + p + rows * p * q + rows * rows + 3 * p * q + rows
    if cell == SC_CONSTRAINED_ADJOINT:
        return p * p + 2 * p + rows * p * q + rows * rows + rows
    if cell == SC_CONDITION:
        return p * p
    return 2 * p * p + 10 * p


def ssr_steps(p: Int, max_iter: Int) -> Int:
    """The models SC_SSR makes of one target, the one of every feature the first."""
    return min(max_iter, p - 1) + 1


@always_inline
def _int(w: PW, at: Int) -> Int:
    return Int(w[unsafe_offset=at])


# ---------------------------------------------------------------- a system over some of the features
#
# A unit's words: the matrix (p p), then lines of p words each: 0 the features' scales, 1 those left (integers), 2 their solution, and what
# a method names itself.


@always_inline
def _build(g: PW, side: Int, scales: PW, left: PW, k: Int, ridge: D64, m: PW):
    """The lower triangle of the k features `left`'s part of G, each scaled, with `ridge` on the diagonal."""
    for r in range(k):  # the features left
        var a = _int(left, r)
        for c in range(r + 1):
            var b = _int(left, c)
            m[unsafe_offset=r * k + c] = dmul(dmul(scales[unsafe_offset=a], scales[unsafe_offset=b]), g[unsafe_offset=a * side + b])
        m[unsafe_offset=r * k + r] = dadd(m[unsafe_offset=r * k + r], ridge)


@always_inline
def _factor(m: PW, k: Int):
    """Its factor L, in place; a pivot that is 0 to rounding leaves a 0 on the diagonal and a column of zeros."""
    for j in range(k):  # the columns
        var whole = m[unsafe_offset=j * k + j]
        var rest = whole
        for e in range(j):  # the columns before
            rest = trsm_term_d64(m[unsafe_offset=j * k + e], m[unsafe_offset=j * k + e], rest)
        var none = not dgt(rest, dmul(SINDY_DEPENDENT, dabs(whole)))
        var root = D64_ZERO if none else dsqrt(rest)
        m[unsafe_offset=j * k + j] = root
        for i in range(j + 1, k):  # the rows below
            var t = m[unsafe_offset=i * k + j]
            for e in range(j):  # the columns before
                t = trsm_term_d64(m[unsafe_offset=i * k + e], m[unsafe_offset=j * k + e], t)
            m[unsafe_offset=i * k + j] = D64_ZERO if none else trsm_pivot_d64(t, root)


@always_inline
def _factor_row(g: PW, side: Int, scales: PW, left: PW, r: Int, ridge: D64, m: PW, wide: Int):
    """Row r of the factor `_build` and `_factor` make, of feature left[r] behind the r features before it, whose rows stand in m, `wide` words a
    row: the same numbers, since no row before it reads it."""
    var a = _int(left, r)
    for j in range(r + 1):  # the columns
        var b = _int(left, j)
        var t = dmul(dmul(scales[unsafe_offset=a], scales[unsafe_offset=b]), g[unsafe_offset=a * side + b])
        if j == r:
            t = dadd(t, ridge)
        var whole = t
        for e in range(j):  # the columns before
            t = trsm_term_d64(m[unsafe_offset=r * wide + e], m[unsafe_offset=j * wide + e], t)
        if j == r:
            m[unsafe_offset=r * wide + r] = dsqrt(t) if dgt(t, dmul(SINDY_DEPENDENT, dabs(whole))) else D64_ZERO
        else:
            var root = m[unsafe_offset=j * wide + j]
            m[unsafe_offset=r * wide + j] = D64_ZERO if root == D64_ZERO else trsm_pivot_d64(t, root)


@always_inline
def _solve(m: PW, k: Int, x: PW):
    """L L' x = x, an unknown without a pivot 0."""
    _solve_in(m, k, k, x)


@always_inline
def _solve_in(m: PW, wide: Int, k: Int, x: PW):
    """`_solve` with the factor's rows `wide` words apart."""
    for i in range(k):  # the unknowns
        var t = x[unsafe_offset=i]
        for e in range(i):  # the solved ones
            t = trsm_term_d64(m[unsafe_offset=i * wide + e], x[unsafe_offset=e], t)
        var pivot = m[unsafe_offset=i * wide + i]
        x[unsafe_offset=i] = D64_ZERO if pivot == D64_ZERO else trsm_pivot_d64(t, pivot)
    for back in range(k):  # the unknowns, the last first
        var i = k - 1 - back
        var t = x[unsafe_offset=i]
        for e in range(i + 1, k):  # the solved ones
            t = trsm_term_d64(m[unsafe_offset=e * wide + i], x[unsafe_offset=e], t)
        var pivot = m[unsafe_offset=i * wide + i]
        x[unsafe_offset=i] = D64_ZERO if pivot == D64_ZERO else trsm_pivot_d64(t, pivot)


@always_inline
def _ridge(g: PW, side: Int, target: Int, scales: PW, left: PW, k: Int, ridge: D64, m: PW, x: PW):
    """The ridge regression of a target on the k features `left`: (G + ridge I) x = b in the scaled features."""
    _build(g, side, scales, left, k, ridge, m)
    _factor(m, k)
    for r in range(k):  # the features left
        var a = _int(left, r)
        x[unsafe_offset=r] = dmul(scales[unsafe_offset=a], g[unsafe_offset=target * side + a])
    _solve(m, k, x)


@always_inline
def _error(g: PW, side: Int, target: Int, scales: PW, left: PW, k: Int, x: PW) -> D64:
    """The sum over the samples of the squared residual of such coefficients."""
    var s = g[unsafe_offset=target * side + target]
    for r in range(k):  # the features left
        var a = _int(left, r)
        var along = dmul(dneg(D64_TWO), dmul(scales[unsafe_offset=a], g[unsafe_offset=target * side + a]))
        for c in range(k):  # and again
            var b = _int(left, c)
            var entry = dmul(dmul(scales[unsafe_offset=a], scales[unsafe_offset=b]), g[unsafe_offset=a * side + b])
            along = dfma(entry, x[unsafe_offset=c], along)
        s = dfma(along, x[unsafe_offset=r], s)
    return s


@always_inline
def _scales(g: PW, side: Int, h: PW, p: Int, scales: PW):
    """One over each feature's length where the features are normalized, else 1."""
    for a in range(p):  # the features
        var square = g[unsafe_offset=a * side + a]
        var some = _int(h, RH_NORMALIZE) != 0 and dgt(square, D64_ZERO)
        scales[unsafe_offset=a] = ddiv(D64_ONE, dsqrt(square)) if some else D64_ONE


@always_inline
def _allowed(w: PW, h: PW, model: Int, target: Int, p: Int, left: PW) -> Int:
    """The features a regression begins with: those the model has, and of a first guess those that are not 0 in it."""
    var k = 0
    for a in range(p):  # the features
        var some = _int(h, RH_ALLOWED) == 0 or _int(w, _int(h, RH_ALLOWED) + model * p + a) != 0
        if some and _int(h, RH_START) != 0:
            some = dgt(dabs(w[unsafe_offset=_int(h, RH_START) + target * p + a]), _NOTHING)
        if some:
            left[unsafe_offset=k] = UInt64(a)
            k += 1
    return k


@always_inline
def _put(dst: PW, p: Int, scales: PW, left: PW, k: Int, x: PW):
    """The coefficients of all p features."""
    for a in range(p):
        dst[unsafe_offset=a] = D64_ZERO
    for r in range(k):  # the features left
        var a = _int(left, r)
        dst[unsafe_offset=a] = dmul(scales[unsafe_offset=a], x[unsafe_offset=r])


# ---------------------------------------------------------------- the methods


@always_inline
def _stlsq(w: PW, h: PW, g: PW, model: Int, j: Int, dst: PW, scr: PW) -> Int:
    """SC_STLSQ; the ridge regressions made."""
    var p = _int(h, RH_P)
    var side = p + _int(h, RH_Q)
    var scales = scr.unsafe_offset(p * p)
    var left = scales.unsafe_offset(p)
    var x = left.unsafe_offset(p)
    _scales(g, side, h, p, scales)
    var k = _allowed(w, h, model, j, p, left)
    var made = 0
    while made < _int(h, RH_MAX_ITER) and k > 0:  # a regression, then those too small out
        _ridge(g, side, p + j, scales, left, k, h[unsafe_offset=RH_SECOND], scr, x)
        made += 1
        var kept = 0
        for r in range(k):  # the features left
            if dge(dabs(x[unsafe_offset=r]), h[unsafe_offset=RH_FIRST]):
                left[unsafe_offset=kept] = left[unsafe_offset=r]
                x[unsafe_offset=kept] = x[unsafe_offset=r]
                kept += 1
        var same = kept == k
        k = kept
        if same:
            break
    if _int(h, RH_UNBIAS) != 0 and k > 0:
        _ridge(g, side, p + j, scales, left, k, D64_ZERO, scr, x)
    _put(dst, p, scales, left, k, x)
    return made


@always_inline
def _price(h: PW) -> D64:
    """What one term costs: kappa times the features' condition number."""
    var kappa = h[unsafe_offset=RH_FIRST]
    return dmul(kappa, h[unsafe_offset=RH_CONDITION]) if dgt(kappa, D64_ZERO) else D64_ZERO


@always_inline
def _ssr(w: PW, h: PW, g: PW, model: Int, j: Int, costs: PW, rows: PW, steps: Int, scr: PW) -> Int:
    """SC_SSR; the steps made. Of each of the `steps` models its error with a term's price added for each (`costs`), and its coefficients
    (`rows`). A target with no feature left to take out stands at its last model while the others go on."""
    var p = _int(h, RH_P)
    var side = p + _int(h, RH_Q)
    var scales = scr.unsafe_offset(p * p)
    var left = scales.unsafe_offset(p)
    var x = left.unsafe_offset(p)
    var fewer = x.unsafe_offset(p)
    var tried = fewer.unsafe_offset(p)
    _scales(g, side, h, p, scales)
    var k = _allowed(w, h, model, j, p, left)
    var alpha = h[unsafe_offset=RH_SECOND]
    var made = 0
    while True:  # the features left, one fewer a turn
        _ridge(g, side, p + j, scales, left, k, alpha, scr, x)
        costs[unsafe_offset=made] = dadd(_error(g, side, p + j, scales, left, k, x), dmul(_price(h), dfrom_int(k)))
        _put(rows.unsafe_offset(made * p), p, scales, left, k, x)
        if k <= 1 or made + 1 >= steps:
            break
        made += 1
        var gone = 0
        if _int(h, RH_KIND) == 0:
            for r in range(1, k):  # the smallest coefficient, the first of equals
                if dlt(dabs(x[unsafe_offset=r]), dabs(x[unsafe_offset=gone])):
                    gone = r
        else:
            var least = D64_INF
            for r in range(k):  # the feature whose loss costs least
                var at = 0
                for e in range(k):  # the others
                    if e != r:
                        fewer[unsafe_offset=at] = left[unsafe_offset=e]
                        at += 1
                _ridge(g, side, p + j, scales, fewer, k - 1, alpha, scr, tried)
                var without = _error(g, side, p + j, scales, fewer, k - 1, tried)
                if dlt(without, least):
                    least = without
                    gone = r
        for r in range(gone, k - 1):  # the ones behind move up
            left[unsafe_offset=r] = left[unsafe_offset=r + 1]
        k -= 1
    for s in range(made + 1, steps):  # the steps the other targets may still make
        costs[unsafe_offset=s] = costs[unsafe_offset=made]
        for a in range(p):
            rows[unsafe_offset=s * p + a] = rows[unsafe_offset=made * p + a]
    return made


@always_inline
def _refitted(h: PW, g: PW, j: Int, dst: PW, scr: PW):
    """Least squares of target j, without the ridge, on the features whose coefficient in `dst` is not 0, where the caller asked for it."""
    if _int(h, RH_UNBIAS) == 0:
        return
    var p = _int(h, RH_P)
    var side = p + _int(h, RH_Q)
    var scales = scr.unsafe_offset(p * p)
    var left = scales.unsafe_offset(p)
    var x = left.unsafe_offset(p)
    _scales(g, side, h, p, scales)
    var k = 0
    for a in range(p):  # the features
        if dabs(dst[unsafe_offset=a]) != D64_ZERO:
            left[unsafe_offset=k] = UInt64(a)
            k += 1
    _ridge(g, side, p + j, scales, left, k, D64_ZERO, scr, x)
    _put(dst, p, scales, left, k, x)


@always_inline
def _pick(u: Int, a: QuadArgs, w: PW, p: Int, q: Int, scr: PW):
    """SC_PICK. The coefficients (i2) of target u % q of model u // q at the step whose costs, added over the model's targets, are the least, the
    first of equals, refitted (`_refitted`): i3 the costs, i4 the steps' coefficients, i5 the steps."""
    var steps = a.i5
    var first = u - u % q
    var best = D64_INF
    var taken = 0
    for s in range(steps):
        var whole = D64_ZERO
        for j in range(q):  # the model's targets
            whole = dadd(whole, w[unsafe_offset=a.i3 + (first + j) * steps + s])
        if dlt(whole, best):
            best = whole
            taken = s
    for k in range(p):  # the features
        w[unsafe_offset=a.i2 + u * p + k] = w[unsafe_offset=a.i4 + (u * steps + taken) * p + k]
    var side = p + q
    _refitted(w.unsafe_offset(a.i1), w.unsafe_offset(a.i0 + (u // q) * side * side), u % q, w.unsafe_offset(a.i2 + u * p), scr)


@always_inline
def _frols(w: PW, h: PW, g: PW, model: Int, j: Int, dst: PW, scr: PW) -> Int:
    """SC_FROLS; the features taken in. The features are made orthogonal to those taken by the columns of a Cholesky factor of G in the
    order they are taken: what is left of feature a's square is `rest`, of its product with the target `along`."""
    var p = _int(h, RH_P)
    var side = p + _int(h, RH_Q)
    var scales = scr.unsafe_offset(p * p)
    var left = scales.unsafe_offset(p)
    var x = left.unsafe_offset(p)
    var usable = x.unsafe_offset(p)
    var rest = usable.unsafe_offset(p)
    var along = rest.unsafe_offset(p)
    var columns = along.unsafe_offset(p)  # p words a feature taken, p of them at most
    var least = columns.unsafe_offset(p * p)  # below which a candidate's rest is none: a share of its own square, the same in every turn
    _scales(g, side, h, p, scales)
    var candidates = _allowed(w, h, model, j, p, usable)
    for r in range(candidates):  # the candidates
        var a = _int(usable, r)
        var whole = dmul(dmul(scales[unsafe_offset=a], scales[unsafe_offset=a]), g[unsafe_offset=a * side + a])
        rest[unsafe_offset=r] = whole
        least[unsafe_offset=r] = dmul(SINDY_DEPENDENT, whole)
        along[unsafe_offset=r] = dmul(scales[unsafe_offset=a], g[unsafe_offset=(p + j) * side + a])
    var best = D64_INF
    _put(dst, p, scales, left, 0, x)
    var k = 0
    while k < min(candidates, _int(h, RH_MAX_ITER)):  # one more feature a turn
        var taken = -1
        var most = D64_ZERO
        for r in range(candidates):  # the one that takes most off the error, the first of equals
            if not dgt(rest[unsafe_offset=r], least[unsafe_offset=r]):
                continue
            var gain = ddiv(dmul(along[unsafe_offset=r], along[unsafe_offset=r]), rest[unsafe_offset=r])
            if taken < 0 or dgt(gain, most):
                taken = r
                most = gain
        if taken < 0:
            break
        var a = _int(usable, taken)
        var root = dsqrt(rest[unsafe_offset=taken])
        var part = ddiv(along[unsafe_offset=taken], root)
        var own = columns.unsafe_offset(k * p)
        for r in range(candidates):  # this feature's direction taken out of the others
            var b = _int(usable, r)
            var t = dmul(dmul(scales[unsafe_offset=a], scales[unsafe_offset=b]), g[unsafe_offset=a * side + b])
            for e in range(k):  # the features taken before
                t = trsm_term_d64(columns[unsafe_offset=e * p + r], columns[unsafe_offset=e * p + taken], t)
            own[unsafe_offset=r] = trsm_pivot_d64(t, root)
        for r in range(candidates):
            rest[unsafe_offset=r] = trsm_term_d64(own[unsafe_offset=r], own[unsafe_offset=r], rest[unsafe_offset=r])
            along[unsafe_offset=r] = trsm_term_d64(own[unsafe_offset=r], part, along[unsafe_offset=r])
        rest[unsafe_offset=taken] = D64_ZERO
        left[unsafe_offset=k] = UInt64(a)
        # (`_ridge` on the features so far: the factor of those before stands, and this one is a row more of it)
        _factor_row(g, side, scales, left, k, h[unsafe_offset=RH_SECOND], scr, p)
        k += 1
        for r in range(k):  # the features taken
            var b = _int(left, r)
            x[unsafe_offset=r] = dmul(scales[unsafe_offset=b], g[unsafe_offset=(p + j) * side + b])
        _solve_in(scr, p, k, x)
        var cost = dadd(_error(g, side, p + j, scales, left, k, x), dmul(_price(h), dfrom_int(k)))
        if dlt(cost, best):
            best = cost
            _put(dst, p, scales, left, k, x)
    _refitted(h, g, j, dst, scr)
    return k


@always_inline
def _penalized(g: PW, side: Int, target: Int, scales: PW, left: PW, k: Int, alpha: D64, m: PW, x: PW) -> D64:
    """The least of |T c - y|^2 + alpha |c|^2 over the coefficients of the k features `left`, which are then `x`."""
    _ridge(g, side, target, scales, left, k, alpha, m, x)
    var cost = _error(g, side, target, scales, left, k, x)
    if dgt(alpha, D64_ZERO):
        var sizes = D64_ZERO
        for r in range(k):  # the features left
            sizes = dfma(x[unsafe_offset=r], x[unsafe_offset=r], sizes)
        cost = dfma(alpha, sizes, cost)
    return cost


@always_inline
def _search(w: PW, h: PW, g: PW, model: Int, j: Int, fresh: Bool, costs: PW, rows: PW, steps: Int, state: PW, turns: Int, scr: PW) -> Bool:
    """SC_MIOSR: `turns` steps of a branch and bound over the target's features, in the order of the sizes of their coefficients when all are
    in, the largest first; whether it goes on. `costs`[k] and `rows`[k]: the least cost found with k features, k below `steps`, and its
    coefficients. A feature is first in, then out. What a choice can still reach is the cost of the features it has in with every one it has not
    decided yet, since a further feature never raises the least cost; where that is not below the least cost found with one feature more than
    are in, or fewer, no choice behind it is better for any count, and it is left."""
    var p = _int(h, RH_P)
    var side = p + _int(h, RH_Q)
    var scales = scr.unsafe_offset(p * p)
    var left = scales.unsafe_offset(p)
    var x = left.unsafe_offset(p)
    var sizes = x.unsafe_offset(p)
    var order = state.unsafe_offset(MS_LEN)
    var within = order.unsafe_offset(p)
    var alpha = h[unsafe_offset=RH_SECOND]
    _scales(g, side, h, p, scales)
    if fresh:
        var many = _allowed(w, h, model, j, p, left)
        _ridge(g, side, p + j, scales, left, many, alpha, scr, x)
        for r in range(many):  # the features, each put in its place
            var size = dabs(x[unsafe_offset=r])
            var at = r
            while at > 0 and dlt(sizes[unsafe_offset=at - 1], size):  # the smaller ones before
                sizes[unsafe_offset=at] = sizes[unsafe_offset=at - 1]
                order[unsafe_offset=at] = order[unsafe_offset=at - 1]
                at -= 1
            sizes[unsafe_offset=at] = size
            order[unsafe_offset=at] = left[unsafe_offset=r]
        state[unsafe_offset=MS_STATE] = UInt64(1)
        state[unsafe_offset=MS_DEPTH] = UInt64(0)
        state[unsafe_offset=MS_KEPT] = UInt64(0)
        state[unsafe_offset=MS_MADE] = UInt64(1)
        state[unsafe_offset=MS_MANY] = UInt64(many)
        for s in range(steps):  # the counts of features
            costs[unsafe_offset=s] = D64_INF
            for a in range(p):
                rows[unsafe_offset=s * p + a] = D64_ZERO
        costs[unsafe_offset=0] = g[unsafe_offset=(p + j) * side + p + j]
    if _int(state, MS_STATE) == 2:
        return False
    var many = _int(state, MS_MANY)
    var depth = _int(state, MS_DEPTH)
    var kept = _int(state, MS_KEPT)
    var made = _int(state, MS_MADE)
    var going = True
    for _ in range(turns):  # the steps
        if kept < steps - 1 and depth < many:  # the next feature in
            within[unsafe_offset=depth] = UInt64(1)
            depth += 1
            kept = _within(order, within, depth, left)
            var cost = _penalized(g, side, p + j, scales, left, kept, alpha, scr, x)
            made += 1
            if dlt(cost, costs[unsafe_offset=kept]):
                costs[unsafe_offset=kept] = cost
                _put(rows.unsafe_offset(kept * p), p, scales, left, kept, x)
            continue
        while depth > 0 and _int(within, depth - 1) == 0:  # back to the last one that is in
            depth -= 1
        if depth == 0:
            going = False
            break
        # (that one out; the choices behind it are entered where they can reach less, and left where they cannot: the next step goes back)
        within[unsafe_offset=depth - 1] = UInt64(0)
        kept = _within(order, within, depth, left)
        var still = kept
        for r in range(depth, many):  # those not decided yet
            left[unsafe_offset=still] = order[unsafe_offset=r]
            still += 1
        var reach = D64_INF
        if still > kept:
            reach = _penalized(g, side, p + j, scales, left, still, alpha, scr, x)
            made += 1
        var least = costs[unsafe_offset=0]
        for s in range(1, kept + 2):  # one feature more than are in, or fewer
            least = dmin(least, costs[unsafe_offset=s])
        if not dlt(reach, least):  # the rest decided: out
            for r in range(depth, many):
                within[unsafe_offset=r] = UInt64(0)
            depth = many
    state[unsafe_offset=MS_STATE] = UInt64(1 if going else 2)
    state[unsafe_offset=MS_DEPTH] = UInt64(depth)
    state[unsafe_offset=MS_KEPT] = UInt64(kept)
    state[unsafe_offset=MS_MADE] = UInt64(made)
    return going


@always_inline
def _within(order: PW, within: PW, depth: Int, left: PW) -> Int:
    """The features that are in among the first `depth` of the order, into `left`; how many."""
    var k = 0
    for r in range(depth):  # the decided ones
        if _int(within, r) != 0:
            left[unsafe_offset=k] = order[unsafe_offset=r]
            k += 1
    return k


@always_inline
def _allot(m: Int, a: QuadArgs, w: PW, h: PW, scr: PW):
    """SC_ALLOT. How many features each target of model m gets, so that the costs of its targets (i3, a word a count, i5 counts a target) add
    up to the least with at most max_iter features in all, and at most the number at i6 (0: none) of a target's own; its coefficients from
    i4 into i2. Target after target, the least for every total so far; of equals the fewest features."""
    var p = _int(h, RH_P)
    var q = _int(h, RH_Q)
    var steps = a.i5
    var wide = min(_int(h, RH_MAX_ITER), p * q) + 1
    var taken = scr.unsafe_offset((q + 1) * wide)
    for t in range(wide):  # the totals
        scr[unsafe_offset=t] = D64_ZERO
    for j in range(q):  # the targets
        var own = w.unsafe_offset(a.i3 + (m * q + j) * steps)
        var most = steps - 1 if a.i6 == 0 else min(steps - 1, _int(w, a.i6 + j))
        for t in range(wide):  # the totals
            var best = D64_INF
            var count = 0
            for s in range(min(t, most) + 1):  # this target's
                var v = dadd(scr[unsafe_offset=j * wide + t - s], own[unsafe_offset=s])
                if dlt(v, best):
                    best = v
                    count = s
            scr[unsafe_offset=(j + 1) * wide + t] = best
            taken[unsafe_offset=j * wide + t] = UInt64(count)
    var total = wide - 1
    for back in range(q):  # the targets, the last first
        var j = q - 1 - back
        var u = m * q + j
        var count = _int(taken, j * wide + total)
        for k in range(p):  # the features
            w[unsafe_offset=a.i2 + u * p + k] = w[unsafe_offset=a.i4 + (u * steps + count) * p + k]
        total -= count


@always_inline
def _measure(h: PW) -> D64:
    """What `_shrunk` measures a coefficient against, the same in every turn: of L0 sqrt(2 nu lam), of L1 nu lam, of L2 1 + 2 nu lam."""
    var weight = dmul(h[unsafe_offset=RH_FIRST], h[unsafe_offset=RH_SECOND])
    if _int(h, RH_KIND) == RG_L0:
        return dsqrt(dmul(D64_TWO, weight))
    return weight if _int(h, RH_KIND) == RG_L1 else dfma(D64_TWO, weight, D64_ONE)


@always_inline
def _shrunk(v: D64, kind: Int, measure: D64) -> D64:
    """The proximal map of nu lam R at v: R the count of numbers that are not 0 (L0), the sum of sizes (L1) or of squares (L2)."""
    if kind == RG_L0:
        return v if dgt(dabs(v), measure) else D64_ZERO
    if kind == RG_L1:
        if not dgt(dabs(v), measure):
            return D64_ZERO
        return dsub(v, measure) if dgt(v, D64_ZERO) else dadd(v, measure)
    return ddiv(v, measure)


@always_inline
def _sr3(w: PW, h: PW, g: PW, model: Int, j: Int, dst: PW, scr: PW) -> Int:
    """SC_SR3; the turns made."""
    var p = _int(h, RH_P)
    var side = p + _int(h, RH_Q)
    var scales = scr.unsafe_offset(p * p)
    var left = scales.unsafe_offset(p)
    var x = left.unsafe_offset(p)
    var sparse = x.unsafe_offset(p)
    _scales(g, side, h, p, scales)
    var k = _allowed(w, h, model, j, p, left)
    if _int(h, RH_START) != 0:
        for r in range(k):  # the first guess
            var a = _int(left, r)
            sparse[unsafe_offset=r] = ddiv(w[unsafe_offset=_int(h, RH_START) + j * p + a], scales[unsafe_offset=a])
    else:
        _ridge(g, side, p + j, scales, left, k, D64_ZERO, scr, sparse)
    var nu = h[unsafe_offset=RH_SECOND]
    _build(g, side, scales, left, k, ddiv(D64_ONE, nu), scr)
    _factor(scr, k)
    var right = sparse.unsafe_offset(p)  # b in the scaled features, the same in every turn
    for r in range(k):  # the features left
        var a = _int(left, r)
        right[unsafe_offset=r] = dmul(scales[unsafe_offset=a], g[unsafe_offset=(p + j) * side + a])
    var kind = _int(h, RH_KIND)
    var measure = _measure(h)
    var most = _int(h, RH_MAX_ITER)
    var tol = h[unsafe_offset=RH_TOL]
    var made = 0
    while made < most:  # c given w, then w given c
        for r in range(k):
            x[unsafe_offset=r] = dadd(right[unsafe_offset=r], ddiv(sparse[unsafe_offset=r], nu))
        _solve(scr, k, x)
        var moved = D64_ZERO
        for r in range(k):
            var v = _shrunk(x[unsafe_offset=r], kind, measure)
            var step = dsub(v, sparse[unsafe_offset=r])
            moved = dfma(step, step, moved)
            sparse[unsafe_offset=r] = v
        made += 1
        if dlt(moved, tol):
            break
    if _int(h, RH_UNBIAS) != 0:
        var kept = 0
        for r in range(k):  # those that are not 0
            if sparse[unsafe_offset=r] != D64_ZERO:
                left[unsafe_offset=kept] = left[unsafe_offset=r]
                kept += 1
        k = kept
        _ridge(g, side, p + j, scales, left, k, D64_ZERO, scr, sparse)
    _put(dst, p, scales, left, k, sparse)
    return made


@always_inline
def _held_matrix(c: PW, turned: PW, rows: Int, many: Int, small: PW):
    """The factor of C H^-1 C', `turned` the rows of C H^-1."""
    for r in range(rows):  # the constraints
        for s in range(r + 1):
            var v = D64_ZERO
            for e in range(many):  # the coefficients
                v = dfma(c[unsafe_offset=r * many + e], turned[unsafe_offset=s * many + e], v)
            small[unsafe_offset=r * rows + s] = v
    _factor(small, rows)


@always_inline
def _constrained(w: PW, h: PW, g: PW, dst: PW, scr: PW) -> Int:
    """SC_CONSTRAINED: every target at once; the turns made. c = the free solution less H^-1 C' s, with (C H^-1 C') s = C c_free - d,
    H = G + I / nu for each target; then w, as in `_sr3`."""
    var p = _int(h, RH_P)
    var q = _int(h, RH_Q)
    var rows = _int(h, RH_ROWS)
    var side = p + q
    var many = p * q
    var ones = scr.unsafe_offset(p * p)
    var turned = ones.unsafe_offset(p)          # H^-1 of each constraint's row, target by target
    var small = turned.unsafe_offset(rows * many)
    var x = small.unsafe_offset(rows * rows)
    var sparse = x.unsafe_offset(many)
    var all = sparse.unsafe_offset(many)        # the features, as `_build` names them
    var held = all.unsafe_offset(many)
    var c = w.unsafe_offset(_int(h, RH_RULE))
    var d = c.unsafe_offset(rows * many)
    var nu = h[unsafe_offset=RH_SECOND]
    for a in range(p):  # the features
        ones[unsafe_offset=a] = D64_ONE
        all[unsafe_offset=a] = UInt64(a)
    for j in range(q):  # the first guess: given, or least squares
        if _int(h, RH_START) != 0:
            for a in range(p):
                sparse[unsafe_offset=j * p + a] = w[unsafe_offset=_int(h, RH_START) + j * p + a]
        else:
            _ridge(g, side, p + j, ones, all, p, D64_ZERO, scr, sparse.unsafe_offset(j * p))
    _build(g, side, ones, all, p, ddiv(D64_ONE, nu), scr)
    _factor(scr, p)
    for r in range(rows):  # the constraints
        for e in range(many):
            turned[unsafe_offset=r * many + e] = c[unsafe_offset=r * many + e]
        for j in range(q):  # the targets
            _solve(scr, p, turned.unsafe_offset(r * many + j * p))
    _held_matrix(c, turned, rows, many, small)
    var kind = _int(h, RH_KIND)
    var measure = _measure(h)
    var most = _int(h, RH_MAX_ITER)
    var tol = h[unsafe_offset=RH_TOL]
    var made = 0
    while made < most:  # c given w, then w given c
        for j in range(q):  # the targets
            for a in range(p):
                x[unsafe_offset=j * p + a] = dadd(g[unsafe_offset=(p + j) * side + a], ddiv(sparse[unsafe_offset=j * p + a], nu))
            _solve(scr, p, x.unsafe_offset(j * p))
        for r in range(rows):  # how far the constraints are off
            var v = dneg(d[unsafe_offset=r])
            for e in range(many):
                v = dfma(c[unsafe_offset=r * many + e], x[unsafe_offset=e], v)
            held[unsafe_offset=r] = v
        _solve(small, rows, held)
        var moved = D64_ZERO
        for e in range(many):  # the coefficients
            var u = x[unsafe_offset=e]
            for r in range(rows):
                u = dfma(dneg(turned[unsafe_offset=r * many + e]), held[unsafe_offset=r], u)
            var v = _shrunk(u, kind, measure)
            var step = dsub(v, sparse[unsafe_offset=e])
            moved = dfma(step, step, moved)
            sparse[unsafe_offset=e] = v
        made += 1
        if dlt(moved, tol):
            break
    for e in range(many):
        dst[unsafe_offset=e] = sparse[unsafe_offset=e]
    return made


@always_inline
def _shrinkage(h: PW) -> D64:
    """What L2's proximal map multiplies by: 1 / (1 + 2 lam nu)."""
    return ddiv(D64_ONE, dfma(D64_TWO, dmul(h[unsafe_offset=RH_FIRST], h[unsafe_offset=RH_SECOND]), D64_ONE))


@always_inline
def _system(h: PW, g: PW, j: Int, given: PW, c: PW, relaxed: Bool, scaled: Bool, left: PW, k: Int, ones: PW, x: PW, y: PW, scr: PW):
    """Of target j, over the k features `left`: the factor (at `scr`) of M, where M u = r are the equations the coefficients c solve while the
    choice of features stands still, and x = the gradient that reached c (`given`) in u, y = r. Least squares and ridge: M the part of G
    there and the ridge (0 where the coefficients were refitted), r = b. SR3's own (`relaxed`), u its relaxed coefficients: M = G and 1 / nu
    on those that are 0 (L0, L1), r = b, less lam times the signs (L1); or G and 2 lam / (1 + 2 lam nu), c = u / (1 + 2 lam nu) (L2).
    `scaled`: the regression was on features of length 1, so what stands on the diagonal beside G is times the square of the feature's
    length, and lam times its length."""
    var p = _int(h, RH_P)
    var side = p + _int(h, RH_Q)
    var kind = _int(h, RH_KIND)
    var lam = h[unsafe_offset=RH_FIRST]
    var nu = h[unsafe_offset=RH_SECOND]
    var share = _shrinkage(h) if relaxed and kind == RG_L2 else D64_ONE
    _build(g, side, ones, left, k, D64_ZERO, scr)
    for r in range(k):  # the features of the system
        var a = _int(left, r)
        var value = c[unsafe_offset=a]
        var some = dabs(value) != D64_ZERO
        x[unsafe_offset=r] = dmul(share, given[unsafe_offset=a]) if some or (relaxed and kind == RG_L2) else D64_ZERO
        y[unsafe_offset=r] = g[unsafe_offset=(p + j) * side + a]
        var beside = _beside(h, relaxed, some)
        if relaxed and kind == RG_L1 and some:
            var weight = dmul(lam, _length(g, side, a)) if scaled else lam
            y[unsafe_offset=r] = dsub(y[unsafe_offset=r], weight if dgt(value, D64_ZERO) else dneg(weight))
        if scaled:
            beside = dmul(beside, _square(g, side, a))
        scr[unsafe_offset=r * k + r] = dadd(scr[unsafe_offset=r * k + r], beside)
    _factor(scr, k)


@always_inline
def _beside(h: PW, relaxed: Bool, some: Bool) -> D64:
    """What stands on the diagonal of `_system`'s M beside G, of a feature whose coefficient is (`some`) or is not another number than 0."""
    if not relaxed:
        return h[unsafe_offset=RH_SECOND] if _int(h, RH_UNBIAS) == 0 else D64_ZERO  # (alpha)
    if _int(h, RH_KIND) == RG_L2:
        return dmul(D64_TWO, dmul(h[unsafe_offset=RH_FIRST], _shrinkage(h)))
    return D64_ZERO if some else ddiv(D64_ONE, h[unsafe_offset=RH_SECOND])


@always_inline
def _square(g: PW, side: Int, a: Int) -> D64:
    """The square of what `_scales` divides feature a by: of its length, or 1 where it is 0 throughout."""
    var square = g[unsafe_offset=a * side + a]
    return square if dgt(square, D64_ZERO) else D64_ONE


@always_inline
def _length(g: PW, side: Int, a: Int) -> D64:
    return dsqrt(_square(g, side, a))


@always_inline
def _adjoint(w: PW, h: PW, g: PW, model: Int, j: Int, given: PW, c: PW, l: PW, u: PW, own: PW, method: Int, scr: PW):
    """SC_ADJOINT of target j: l with M l = the gradient in u, and u (`_system`), over the features whose coefficient is not 0, or, SR3's own,
    every feature the regression had. Where the features were scaled, `own`: what each feature's number is multiplied by in the gradient
    besides, since the lengths N are the features' own. From N^2 = the sum of squares, with D what stands beside G: - 2 D l u; and of L1,
    whose c = u - nu lam sign / N: - lam sign l / N + given nu lam sign / N^3."""
    var p = _int(h, RH_P)
    var side = p + _int(h, RH_Q)
    var ones = scr.unsafe_offset(p * p)
    var left = ones.unsafe_offset(p)
    var x = left.unsafe_offset(p)
    var y = x.unsafe_offset(p)
    var relaxed = method == SC_SR3 and _int(h, RH_UNBIAS) == 0
    var scaled = _int(h, RH_NORMALIZE) != 0 and _int(h, RH_UNBIAS) == 0
    var k = 0
    for a in range(p):  # the features
        ones[unsafe_offset=a] = D64_ONE
        l[unsafe_offset=a] = D64_ZERO
        u[unsafe_offset=a] = D64_ZERO
        if not relaxed and dabs(c[unsafe_offset=a]) != D64_ZERO:
            left[unsafe_offset=k] = UInt64(a)
            k += 1
    if relaxed:
        k = _allowed(w, h, model, j, p, left)
    _system(h, g, j, given, c, relaxed, scaled, left, k, ones, x, y, scr)
    _solve(scr, k, x)
    _solve(scr, k, y)
    for r in range(k):
        var a = _int(left, r)
        l[unsafe_offset=a] = x[unsafe_offset=r]
        u[unsafe_offset=a] = y[unsafe_offset=r]
    if not scaled:
        return
    for a in range(p):  # the features
        own[unsafe_offset=a] = D64_ZERO
    for r in range(k):  # those of the system
        var a = _int(left, r)
        var some = dabs(c[unsafe_offset=a]) != D64_ZERO
        var v = dmul(dneg(D64_TWO), dmul(_beside(h, relaxed, some), dmul(x[unsafe_offset=r], y[unsafe_offset=r])))
        if relaxed and _int(h, RH_KIND) == RG_L1 and some:
            var size = _length(g, side, a)
            var weight = h[unsafe_offset=RH_FIRST] if dgt(c[unsafe_offset=a], D64_ZERO) else dneg(h[unsafe_offset=RH_FIRST])
            var direct = ddiv(dmul(given[unsafe_offset=a], h[unsafe_offset=RH_SECOND]), dmul(size, size))
            v = dadd(v, ddiv(dmul(weight, dsub(direct, x[unsafe_offset=r])), size))
        own[unsafe_offset=a] = v


@always_inline
def _constrained_adjoint(w: PW, h: PW, g: PW, given: PW, c: PW, l: PW, u: PW, scr: PW):
    """SC_CONSTRAINED_ADJOINT: every target at once. At the fixed point M u + C' s = r and C u = d, M and r each target's own (`_system`), so with
    T = C M^-1: u = M^-1 r - T' s, (T C') s = C M^-1 r - d; and l the same with the gradient for r and 0 for d."""
    var p = _int(h, RH_P)
    var q = _int(h, RH_Q)
    var rows = _int(h, RH_ROWS)
    var many = p * q
    var ones = scr.unsafe_offset(p * p)
    var all = ones.unsafe_offset(p)          # the features, as `_build` names them
    var turned = all.unsafe_offset(p)        # T
    var small = turned.unsafe_offset(rows * many)
    var held = small.unsafe_offset(rows * rows)
    var rule = w.unsafe_offset(_int(h, RH_RULE))
    for a in range(p):  # the features
        ones[unsafe_offset=a] = D64_ONE
        all[unsafe_offset=a] = UInt64(a)
    for j in range(q):  # the targets
        _system(h, g, j, given.unsafe_offset(j * p), c.unsafe_offset(j * p), True, False, all, p, ones, l.unsafe_offset(j * p),
                u.unsafe_offset(j * p), scr)
        _solve(scr, p, l.unsafe_offset(j * p))
        _solve(scr, p, u.unsafe_offset(j * p))
        for r in range(rows):  # the constraints
            for a in range(p):
                turned[unsafe_offset=r * many + j * p + a] = rule[unsafe_offset=r * many + j * p + a]
            _solve(scr, p, turned.unsafe_offset(r * many + j * p))
    _held_matrix(rule, turned, rows, many, small)
    for side in range(2):  # l, then u
        var v = l if side == 0 else u
        for r in range(rows):  # how far the constraints are off
            var off = D64_ZERO if side == 0 else dneg(rule[unsafe_offset=rows * many + r])
            for e in range(many):  # the coefficients
                off = dfma(rule[unsafe_offset=r * many + e], v[unsafe_offset=e], off)
            held[unsafe_offset=r] = off
        _solve(small, rows, held)
        for e in range(many):  # the coefficients
            var t = v[unsafe_offset=e]
            for r in range(rows):  # the constraints
                t = dfma(dneg(turned[unsafe_offset=r * many + e]), held[unsafe_offset=r], t)
            v[unsafe_offset=e] = t


@always_inline
def _condition(g: PW, side: Int, p: Int, scr: PW) -> D64:
    """SC_CONDITION: the largest singular value of the features over the smallest, by C. Jacobi's cyclic rotations of G; the smallest
    eigenvalue counts as at least 2^-52 of the largest."""
    for r in range(p):  # G
        for c in range(p):
            scr[unsafe_offset=r * p + c] = g[unsafe_offset=r * side + c]
    var nothing = dmul(_LEAST, _LEAST)
    for _ in range(_SWEEPS):  # the sweeps
        var turned = False
        for r in range(p):
            for c in range(r + 1, p):
                var off = scr[unsafe_offset=r * p + c]
                var a = scr[unsafe_offset=r * p + r]
                var b = scr[unsafe_offset=c * p + c]
                if not dgt(dmul(off, off), dmul(nothing, dabs(dmul(a, b)))):
                    continue
                turned = True
                var turn = dsym_rotation(a, b, off)
                var cosine = turn[0]
                var sine = turn[1]
                for e in range(p):  # the two rows
                    var first = scr[unsafe_offset=r * p + e]
                    var second = scr[unsafe_offset=c * p + e]
                    scr[unsafe_offset=r * p + e] = dsub(dmul(cosine, first), dmul(sine, second))
                    scr[unsafe_offset=c * p + e] = dadd(dmul(sine, first), dmul(cosine, second))
                for e in range(p):  # the two columns
                    var first = scr[unsafe_offset=e * p + r]
                    var second = scr[unsafe_offset=e * p + c]
                    scr[unsafe_offset=e * p + r] = dsub(dmul(cosine, first), dmul(sine, second))
                    scr[unsafe_offset=e * p + c] = dadd(dmul(sine, first), dmul(cosine, second))
        if not turned:
            break
    var most = scr[unsafe_offset=0]
    var least = most
    for r in range(1, p):  # the eigenvalues
        most = dmax(most, scr[unsafe_offset=r * p + r])
        least = dmin(least, scr[unsafe_offset=r * p + r])
    if not dgt(most, D64_ZERO):
        return D64_ONE
    return dsqrt(ddiv(most, dmax(least, dmul(_LEAST, most))))


@always_inline
def regress_cell[CELL: Int](u: Int, a: QuadArgs, w: PW, scr: PW):
    """Unit u, target u % q of model u // q: i0 the models' matrices, i1 the regression's numbers (RH_*), i2 the coefficients, i3 the turns
    made, a word a unit. SC_SSR: i4 the costs of the i6 steps of each unit, i5 their coefficients; SC_PICK: `_pick`. SC_MIOSR: the same two, i2
    whether the searches begin, i7 what they stand at, i8 their steps, i9 whether each goes on; SC_ALLOT: `_allot`, a model a unit. The adjoints: i3 what
    `_adjoint` calls own, i4 the gradient that reached the coefficients, i5 and i6 l and u, i7 the method. SC_CONDITION: the number into
    i2."""
    var h = w.unsafe_offset(a.i1)
    var p = _int(h, RH_P)
    var q = _int(h, RH_Q)
    var side = p + q
    comptime if CELL == SC_CONDITION:
        w[unsafe_offset=a.i2] = _condition(w.unsafe_offset(a.i0), side, p, scr)
    elif CELL == SC_PICK:
        _pick(u, a, w, p, q, scr)
    elif CELL == SC_ALLOT:
        _allot(u, a, w, h, scr)
    elif CELL == SC_MIOSR:
        var model = u // q
        var state = w.unsafe_offset(a.i7 + u * (MS_LEN + 2 * p))
        var going = _search(w, h, w.unsafe_offset(a.i0 + model * side * side), model, u - model * q, a.i2 != 0, w.unsafe_offset(a.i4 + u * a.i6),
                           w.unsafe_offset(a.i5 + u * a.i6 * p), a.i6, state, a.i8, scr)
        w[unsafe_offset=a.i3 + u] = state[unsafe_offset=MS_MADE]
        w[unsafe_offset=a.i9 + u] = UInt64(1 if going else 0)
    elif CELL == SC_CONSTRAINED:
        w[unsafe_offset=a.i3] = UInt64(_constrained(w, h, w.unsafe_offset(a.i0), w.unsafe_offset(a.i2), scr))
    elif CELL == SC_CONSTRAINED_ADJOINT:
        _constrained_adjoint(w, h, w.unsafe_offset(a.i0), w.unsafe_offset(a.i4), w.unsafe_offset(a.i2), w.unsafe_offset(a.i5), w.unsafe_offset(a.i6),
                             scr)
    elif CELL == SC_ADJOINT:
        var model = u // q
        _adjoint(w, h, w.unsafe_offset(a.i0 + model * side * side), model, u - model * q, w.unsafe_offset(a.i4 + u * p), w.unsafe_offset(a.i2 + u * p),
                 w.unsafe_offset(a.i5 + u * p), w.unsafe_offset(a.i6 + u * p), w.unsafe_offset(a.i3 + u * p), a.i7, scr)
    else:
        var model = u // q
        var j = u - model * q
        var g = w.unsafe_offset(a.i0 + model * side * side)
        var dst = w.unsafe_offset(a.i2 + u * p)
        var made: Int
        comptime if CELL == SC_STLSQ:
            made = _stlsq(w, h, g, model, j, dst, scr)
        elif CELL == SC_SR3:
            made = _sr3(w, h, g, model, j, dst, scr)
        elif CELL == SC_SSR:
            made = _ssr(w, h, g, model, j, w.unsafe_offset(a.i4 + u * a.i6), w.unsafe_offset(a.i5 + u * a.i6 * p), a.i6, scr)
        else:
            comptime assert CELL == SC_FROLS, "no such launch"
            made = _frols(w, h, g, model, j, dst, scr)
        w[unsafe_offset=a.i3 + u] = UInt64(made)
