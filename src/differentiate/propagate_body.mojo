# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE MEAN AND THE COVARIANCE OF A PROGRAM'S ANSWER when its first N inputs are uncertain, with the mean mu and the covariance S (propagate):
the words of a call and its stages, each a range of cells no two of which write one number.

  linear       m = f(mu),  C = J S J', J the program's own Jacobian at mu, a row by one reverse sweep
  unscented    Julier and Uhlmann's 2 N + 1 points mu, mu +- g L e_j, with S = L L', l = alpha^2 (N + kappa) - N and g = sqrt(N + l), whose weights
               are l / (N + l) at mu (1 - alpha^2 + beta more of it in the covariance) and 1 / (2 (N + l)) elsewhere
  monte_carlo  P points mu + L z, z the normal numbers of the library's counter-based stream 0 of the seed (randstreams/stream.mojo), number
               p N + j for input j of point p; the covariance divides by P - 1
  pce          f(mu + L z) expanded in the orthonormal Hermite polynomials of z, those of total degree at most R (pce/degrees.mojo), by projection:
               the coefficient c_b = sum_p w_p psi_b(z_p) f_p over Gauss' rule of R + 1 nodes a variable, the first variable's changing slowest;
               m = c_0 and C = sum_(b > 0) c_b c_b'. The weight of point p in term b is a product of numbers of one table, w_i psi_k(x_i).
               grid='smolyak' (lane w1419): the points are those of Smolyak's grid of Gauss' rules of 1 to R + 1 nodes (pce/smolyak.mojo), LISTED
               with a weight each, which may be below 0; the weight of point p in term b is then w_p times the polynomials at the point's own
               numbers, by their recurrence. Exact for a polynomial f of total degree at most R too, with far fewer points in many variables

A point is mu + L u: u, its deviates, is an answer of the call, and the rule reads the points from it (differentiate/rules_propagate.mojo); of
'pce' the weights of the terms too.

L is the lower factor of the symmetric part of S, by the library's steps (cholesky/chol_cell.mojo) with the pivots of a matrix that may be
semidefinite: one not above 2^-40 of its own diagonal entry is 0, and its column with it. What such a column would have held must be 0 but for
rounding, and no pivot may lie below -2^-20 of its entry: else S is no covariance, and every answer is NaN.

64-bit words throughout; the program is evaluated in them too. A program that calls functions of the library is asked at every point first and
answered by its replay (optimize/points_asked_cells.mojo), in float32. One thread a cell; no allocation, no state."""
from cholesky.chol_cell import chol_rest_d64
from cholesky.trsm_cell import trsm_pivot_d64
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_ONE, D64_ZERO, dadd, ddiv, dfrom_f32, dfrom_int, dgt, dlt, dmul, dneg, dsqrt, dsub,
)
from differentiate.words import PW
from optimize.points_asked_cells import EV_ASK, EV_TAKE, pa_begin, pa_forward, pa_gradient
from optimize.simplex_body import VI, VW
from randstreams.stream import rs_normal_at, rs_stream
from usermodel.eval import um_backward, um_forward, um_header, um_ref
from usermodel.words import UH_OUT

comptime PM_LINEAR = 0
comptime PM_UNSCENTED = 1
comptime PM_MONTE_CARLO = 2
comptime PM_PCE = 3

# ---- the ints
comptime PG_METHOD = 0
comptime PG_N = 1       # the uncertain inputs, the program's first
comptime PG_D = 2       # all of them
comptime PG_M = 3       # the program's values
comptime PG_P = 4       # the points
comptime PG_SLOTS = 5   # the words of one evaluation (twice those with its adjoints)
comptime PG_PLAN = 6    # where in the numbers the program's plan lies
comptime PG_NODES = 7   # pce: the nodes of a variable; 0: the points are listed (a sparse grid)
comptime PG_TERMS = 8   # pce: the polynomials
comptime PG_TABLE = 9   # pce: where in the numbers lie the nodes (PG_NODES), then w_i psi_k(x_i), a row a degree k (PG_NODES, PG_NODES);
                        # of listed points: the points' weights (PG_P), then their numbers, variable after variable (PG_N, PG_P)
comptime PG_LEN = 10    # pce: behind them each term's degrees (PG_TERMS, PG_N)

# ---- the numbers
comptime PN_REACH = 0   # g
comptime PN_MEAN_0 = 1  # the weights of point 0 and of any other, in the mean and in the covariance
comptime PN_MEAN = 2
comptime PN_COV_0 = 3
comptime PN_COV = 4
comptime PN_SEED = 5    # an integer
comptime PN_HEAD = 6

# ---- the stages, and their cells
comptime PS_FACTOR = 0   # (1)
comptime PS_DEVIATE = 1  # (P N)
comptime PS_VALUE = 2    # (P)
comptime PS_ROW = 3      # (M) linear: a value and its row of J
comptime PS_HALF = 4     # (M N) linear: J S
comptime PS_MEAN = 5     # (M)
comptime PS_COV = 6      # (M M)
comptime PS_ASK = 7      # (P) a program that calls the library
comptime PS_TAKE = 8     # (P)
comptime PS_WEIGHT = 9   # (B P) pce: a point's weight in a term
comptime PS_COEF = 10    # (B M) pce
comptime PS_DEVIATE_LISTED = 11  # (P N) pce of listed points: a point's number
comptime PS_WEIGHT_LISTED = 12   # (B P) pce of listed points: a point's weight in a term

comptime _NOTHING = UInt64(0x3D70000000000000)  # 2^-40
comptime _BELOW = UInt64(0xBEB0000000000000)    # -2^-20
comptime _ROUNDED = UInt64(0x3DB0000000000000)  # 2^-36


@fieldwise_init
struct PgRun(ImplicitlyCopyable, Movable):
    """What every stage reads and writes, where it lies on the column the call runs on."""
    var prm: VW
    var spec: VI
    var mean: VW
    var cov: VW
    var args: VW
    var work: VW      # the factor L (N N), or J S (M N)
    var deviates: VW  # (P N)
    var values: VW    # (P M)
    var jac: VW       # (M N)
    var to_mean: VW   # (M)
    var to_cov: VW    # (M M)
    var coef: VW      # (B M), of pce as the next
    var weights: VW   # (B P)

    @always_inline
    def says(self, w: Int) -> Int:
        return Int(self.spec[w])


@always_inline
def _entry(r: PgRun, n: Int, i: Int, j: Int) -> D64:
    """Entry (i, j) of S's symmetric part."""
    return dmul(D64_HALF, dadd(r.cov[i * n + j], r.cov[j * n + i]))


@always_inline
def _factored(r: PgRun, n: Int):
    """L (module note)."""
    var w = r.work.raw()
    var sound = True
    for j in range(n):  # small-loop(the columns of one small matrix)
        var own = _entry(r, n, j, j)
        var pivot = chol_rest_d64(w, j * n, j * n, j, own)
        var root = D64_ZERO
        if dgt(pivot, dmul(_NOTHING, own)) and dgt(pivot, D64_ZERO):
            root = dsqrt(pivot)
        elif dlt(own, D64_ZERO) or dlt(pivot, dmul(_BELOW, own)) or not dlt(pivot, D64_INF):  # (a NaN is not below an infinity)
            sound = False
        for i in range(n):  # small-loop(the column)
            var v = root if i == j else D64_ZERO
            if i > j:
                var rest = chol_rest_d64(w, i * n, j * n, j, _entry(r, n, i, j))
                if dgt(root, D64_ZERO):
                    v = trsm_pivot_d64(rest, root)
                elif dgt(dmul(rest, rest), dmul(_ROUNDED, dmul(own, _entry(r, n, i, i)))):
                    sound = False
            r.work[i * n + j] = v
    if not sound:
        for k in range(n * n):  # small-loop(as above)
            r.work[k] = D64_NAN


@always_inline
def _weight(r: PgRun, t: Int):
    """Point p's weight in term b: the product over the variables of the table's number at the term's degree and the point's node."""
    var points = r.says(PG_P)
    var n = r.says(PG_N)
    var q = r.says(PG_NODES)
    var b = t // points
    var rest = t - b * points
    var table = r.says(PG_TABLE) + q
    var total = D64_ONE
    for back in range(n):  # the variables, from the last, whose node changes fastest
        var j = n - 1 - back
        var up = rest // q
        total = dmul(total, r.prm[table + r.says(PG_LEN + b * n + j) * q + (rest - up * q)])
        rest = up
    r.weights[t] = total


@always_inline
def _weight_listed(r: PgRun, t: Int):
    """Of listed points (a sparse grid): point p's weight in term b, its own weight times the orthonormal Hermite polynomials of the term's degrees
    at the point's numbers, psi_0 = 1, psi_(k + 1) = (x psi_k - sqrt(k) psi_(k - 1)) / sqrt(k + 1)."""
    var points = r.says(PG_P)
    var n = r.says(PG_N)
    var b = t // points
    var p = t - b * points
    var table = r.says(PG_TABLE)
    var total = r.prm[table + p]
    for j in range(n):  # the variables
        var x = r.prm[table + points + j * points + p]
        var before = D64_ZERO
        var here = D64_ONE
        for k in range(r.says(PG_LEN + b * n + j)):  # the degrees below the term's
            var next = ddiv(dsub(dmul(x, here), dmul(dsqrt(dfrom_int(k)), before)), dsqrt(dfrom_int(k + 1)))
            before = here
            here = next
        total = dmul(total, here)
    r.weights[t] = total


@always_inline
def _deviate_listed(r: PgRun, t: Int):
    """Of listed points: number j of point p's deviates, as the list holds it."""
    var n = r.says(PG_N)
    var points = r.says(PG_P)
    var p = t // n
    var j = t - p * n
    r.deviates[t] = r.prm[r.says(PG_TABLE) + points + j * points + p]


@always_inline
def _coefficient(r: PgRun, t: Int):
    """Coefficient b of value e."""
    var m = r.says(PG_M)
    var points = r.says(PG_P)
    var b = t // m
    var e = t - b * m
    var total = D64_ZERO
    for p in range(points):  # the points
        total = dadd(total, dmul(r.weights[b * points + p], r.values[p * m + e]))
    r.coef[t] = total


@always_inline
def _deviate(r: PgRun, t: Int):
    """Number j of point p's deviates."""
    var n = r.says(PG_N)
    var p = t // n
    var j = t - p * n
    var v = D64_ZERO
    if r.says(PG_METHOD) == PM_PCE:
        var q = r.says(PG_NODES)
        var rest = p
        for _ in range(n - 1 - j):  # the variables behind this one
            rest = rest // q
        v = r.prm[r.says(PG_TABLE) + rest % q]
    elif r.says(PG_METHOD) == PM_MONTE_CARLO:
        v = dfrom_f32(rs_normal_at(rs_stream(r.prm[PN_SEED], UInt64(0)), UInt64(t), Float32(0), Float32(1)))
    elif p == 1 + j:
        v = r.prm[PN_REACH]
    elif p == 1 + n + j:
        v = dneg(r.prm[PN_REACH])
    r.deviates[t] = v


@always_inline
def _inputs(r: PgRun, p: Int, ws: PW):
    """The program's inputs at point p: mu + L u, then args' numbers."""
    var n = r.says(PG_N)
    var moved = r.says(PG_METHOD) != PM_LINEAR
    for i in range(n):  # the uncertain inputs
        var v = r.mean[i]
        if moved:
            for j in range(i + 1):  # the deviates that reach it
                v = dadd(v, dmul(r.work[i * n + j], r.deviates[p * n + j]))
        ws[unsafe_offset=i] = v
    for k in range(r.says(PG_D) - n):  # args' numbers
        ws[unsafe_offset=n + k] = r.args[k]


@always_inline
def _valued(r: PgRun, p: Int, plan: PW, ws: PW):
    """Point p's values out of an evaluation's words. The one point of linear is the mean."""
    var m = r.says(PG_M)
    var src = um_ref[DType.uint64](plan, ws, um_header[DType.uint64](plan, UH_OUT))
    var linear = r.says(PG_METHOD) == PM_LINEAR
    for e in range(m):  # the program's values
        if linear:
            r.to_mean[e] = src[unsafe_offset=e]
        else:
            r.values[p * m + e] = src[unsafe_offset=e]


@always_inline
def _row(r: PgRun, e: Int, plan: PW, ws: PW):
    """Value e at the mean and its row of J, by one sweep forward and one back."""
    var slots = r.says(PG_SLOTS)
    var n = r.says(PG_N)
    _inputs(r, 0, ws)
    for k in range(slots):  # the adjoints
        ws[unsafe_offset=slots + k] = D64_ZERO
    um_forward[DType.uint64](plan, ws)
    var at = um_header[DType.uint64](plan, UH_OUT)
    r.to_mean[e] = um_ref[DType.uint64](plan, ws, at)[unsafe_offset=e]
    if at >= 0:  # (below 0 the answer is a constant, and J is 0)
        ws[unsafe_offset=slots + at + e] = D64_ONE
        um_backward[DType.uint64](plan, ws)
    for j in range(n):  # the uncertain inputs
        r.jac[e * n + j] = ws[unsafe_offset=slots + j]


@always_inline
def _mean(r: PgRun, e: Int):
    var m = r.says(PG_M)
    if r.says(PG_METHOD) == PM_PCE:
        r.to_mean[e] = r.coef[e]
        return
    var total = dmul(r.prm[PN_MEAN_0], r.values[e])
    for p in range(1, r.says(PG_P)):  # the points
        total = dadd(total, dmul(r.prm[PN_MEAN], r.values[p * m + e]))
    r.to_mean[e] = total


@always_inline
def _spread(r: PgRun, t: Int):
    """Entry (i, k) of C; (k, i) is the same sum."""
    var m = r.says(PG_M)
    var a = t // m
    var b = t - a * m
    var i = max(a, b)
    var k = min(a, b)
    var total = D64_ZERO
    if r.says(PG_METHOD) == PM_LINEAR:
        var n = r.says(PG_N)
        for j in range(n):  # the uncertain inputs
            total = dadd(total, dmul(r.work[i * n + j], r.jac[k * n + j]))
    elif r.says(PG_METHOD) == PM_PCE:
        for term in range(1, r.says(PG_TERMS)):  # the terms but the constant one
            total = dadd(total, dmul(r.coef[term * m + i], r.coef[term * m + k]))
    else:
        for p in range(r.says(PG_P)):  # the points
            var left = dsub(r.values[p * m + i], r.to_mean[i])
            var right = dsub(r.values[p * m + k], r.to_mean[k])
            total = dadd(total, dmul(r.prm[PN_COV_0 if p == 0 else PN_COV], dmul(left, right)))
    r.to_cov[t] = total


@always_inline
def pg_cell[S: Int](r: PgRun, t: Int, ws: PW):
    """Cell t of stage S; `ws` the words of one evaluation, of the stages that make one."""
    comptime if S == PS_FACTOR:
        _factored(r, r.says(PG_N))
    elif S == PS_DEVIATE:
        _deviate(r, t)
    elif S == PS_HALF:
        var n = r.says(PG_N)
        var e = t // n
        var j = t - e * n
        var total = D64_ZERO
        for k in range(n):  # the uncertain inputs
            total = dadd(total, dmul(r.jac[e * n + k], _entry(r, n, k, j)))
        r.work[t] = total
    elif S == PS_MEAN:
        _mean(r, t)
    elif S == PS_COV:
        _spread(r, t)
    elif S == PS_WEIGHT:
        _weight(r, t)
    elif S == PS_WEIGHT_LISTED:
        _weight_listed(r, t)
    elif S == PS_DEVIATE_LISTED:
        _deviate_listed(r, t)
    elif S == PS_COEF:
        _coefficient(r, t)
    else:
        var plan = r.prm.raw().unsafe_offset(r.says(PG_PLAN))
        comptime if S == PS_VALUE:
            _inputs(r, t, ws)
            um_forward[DType.uint64](plan, ws)
            _valued(r, t, plan, ws)
        elif S == PS_ROW:
            _row(r, t, plan, ws)
        elif S == PS_ASK:
            pa_begin[DType.uint64](plan, ws, 1)
            _inputs(r, t, ws)
            pa_forward[EV_ASK, DType.uint64](plan, ws, 0)
        else:
            pa_forward[EV_TAKE, DType.uint64](plan, ws, 0)
            _valued(r, t, plan, ws)
            if r.says(PG_METHOD) == PM_LINEAR:
                var n = r.says(PG_N)
                var slopes = pa_gradient[DType.uint64](plan, ws, 0)
                for e in range(r.says(PG_M)):  # the program's values
                    for j in range(n):  # the uncertain inputs
                        r.jac[e * n + j] = slopes[unsafe_offset=e * r.says(PG_D) + j]


@always_inline
def pg_words[S: Int](slots: Int) -> Int:
    """The words of `ws` a cell of stage S has: an evaluation's, with its adjoints where it is swept back; else one, never read."""
    comptime if S == PS_ROW:
        return 2 * slots
    elif S == PS_VALUE or S == PS_ASK or S == PS_TAKE:
        return slots
    else:
        return 1
