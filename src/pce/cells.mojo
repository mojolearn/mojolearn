# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF A POLYNOMIAL CHAOS EXPANSION over binary64 words. `PceCells.cell[CELL, KIND]` is called alike by the
host's loop and by the kernel (core/cell_call.mojo), so every column makes the same words. A unit reads the step's numbers `p`
and up to three arrays (one more, `d1`, where the table below says so) and writes its own places.

THE PLAN of an expansion, the numbers most steps read (pce/words.mojo `Basis.plan` writes them): whole numbers as they are,
not as float64 words.
  PL_D variables, PL_P polynomials, PL_N the highest degree of one variable, PL_POINTS points, PL_K outputs, PL_M the products'
  polynomials, PL_RUNS runs of a sum; from PL_HEAD on the P x D degrees; then P scales s_j, then for each variable the 2 N + 2
  numbers a_k and the 2 N + 2 numbers r_k = sqrt(b_k) of its recurrence, then the M x D degrees of the products.

THE TABLE of the variables' polynomials (PC_TABLE): for variable d at point i the values psi_0 .. psi_N from (d n + i) stride on,
stride N + 1; with the slopes stride 2 (N + 1), the slopes behind the values; for the products the degrees 0 .. 2 N, no slopes.
A polynomial past the points of a law with few of them is 0.

Psi_j(x_i) = prod_d psi_(i(j)_d)(x_i,d); phi_j = s_j Psi_j. Coefficients are (P, K), the values (K, n), solves (n, K).

CARE: a kernel is a step and a kind fixed at compile time; its loops are over the polynomials, the variables, the outputs, or
one run of the points. No state, no allocation, no launch."""
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.cell_call import CellBody
from core.d64_math import dcospi
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dadd, dcanon, ddiv, deq, dfrom_int, dge, dgt, dle, dlt, dmul, dneg, dsqrt, dsub,
)
from core.device_sort64 import sortable64
from core.words_up import TailsP

comptime PL_D = 0
comptime PL_P = 1
comptime PL_N = 2
comptime PL_POINTS = 3
comptime PL_K = 4
comptime PL_M = 5
comptime PL_RUNS = 6
comptime PL_HEAD = 8

#: the points of one run of a sum over points, and the sums one unit of PC_FOLD adds, in order
comptime PC_RUN = 256

# the steps: what each reads and writes. "plan" is THE PLAN above; other numbers stand in the order given
comptime PC_TABLE = 0  # plan; a the points (D, n) -> d0 the table. KIND 0 values, 1 with slopes, 2 the products' degrees
comptime PC_VALUE = 1  # plan; a the table, b coef -> (K, n). KIND 1: the polynomials (P, n); 2: them as (n, P)
comptime PC_SLOPE = 2  # plan; a the table with slopes, b coef, c the gradient (K, n) -> (D, n). KIND 1: of the polynomials, c (P, n)
comptime PC_MOMENT = 3  # plan; a the table, c the gradient (K, n) -> sums (P, K, runs). KIND 1: b weights, c solves (n, K), over s_j
comptime PC_FOLD = 4  # the sums' width before and after; a -> d0
comptime PC_FIT_BACK = 5  # plan; a the table, b G (P, K), c weights -> (n, K). KIND 1: c solves -> (n,); 2: a with slopes, c solves times weights -> (D, n)
comptime PC_WEIGHED = 6  # K; a solves (n, K), b weights -> their products
# n, whether symmetric, the ends lo and hi, a_k (n), b_k (n) -> d0 node, d1 weight. KIND 1: the most points Q of a variable, then such a
# block of 4 + 2 Q numbers a variable -> (D, Q), 0 past a variable's own points
comptime PC_NODE = 7
comptime PC_GRID = 8  # D, N, then sizes, strides and offsets (D each); a the variables' nodes -> (D, N). KIND 1: a the weights -> (N,)
comptime PC_CLENSHAW = 9  # n, lo, hi; b the density at the nodes -> d0 (n + 1). KIND 0: the nodes; 1: weight times density
comptime PC_TRIPLE = 10  # D, N; a the products' table at the rule's points, b its weights (D, 2 N + 1) -> t (D, N + 1, N + 1, 2 N + 1)
comptime PC_GAMMA = 11  # plan; a coef -> coef times s. KIND 1: the constant's 0; 2: the unit matrix times s, no a
comptime PC_SQUARE = 12  # plan; a gamma, b t -> q (M, K)
comptime PC_CUBE = 13  # plan; a gamma, b t, c q -> u (P, K)
comptime PC_STAT = 14  # plan; KIND a statistic below; a gamma, b q -> the statistic
comptime PC_STAT_BACK = 15  # plan; KIND a statistic; a gamma, b and d1 (read) as the statistic says, c its gradient -> (P, K)
comptime PC_NUMBER = 16  # n -> d0 the place in its line, a whole number
comptime PC_MERGE = 17  # n, the width of the sorted runs; a the order, b the values (K, n) -> the order of runs twice as wide
comptime PC_PICK = 18  # n, Q, then low places, high places and shares (Q each); a the order, b the values -> (Q, K)
comptime PC_PICK_BACK = 19  # as PC_PICK, behind them the plan; a the table, b the order, c the gradient (Q, K) -> (P, K)
comptime PC_WIDE = 20  # a float32 -> float64
comptime PC_NARROW = 21  # a float64 -> float32 in d0
comptime PC_RESIDUAL = 22  # P, K; a (n, P), b coef, c solves -> solves less a coef
comptime PC_ADD = 23  # a + b
comptime PC_LOWER = 24  # D, n, L (D, D); a z (D, n) -> L z. KIND 1: L^T z
comptime PC_LOWER_SOLVE = 25  # the same: a unit a point; KIND 0: y with L y = a; 1: L^T y = a
comptime PC_RATIO = 26  # a times b over c

# the statistics: what each needs beside gamma (`PC_STAT` b; `PC_STAT_BACK` b, d1)
comptime ST_E = 0
comptime ST_VAR = 1
comptime ST_STD = 2  # back: b the deviations (K,)
comptime ST_COV = 3  # (K, K)
comptime ST_CORR = 4  # back: b the correlations, d1 the deviations
comptime ST_SENS_M = 5  # (D, K); back: b the variances, d1 the indices
comptime ST_SENS_T = 6
comptime ST_SENS_M2 = 7  # (D, D, K)
comptime ST_SKEW = 8  # b q; back: b q, d1 the pairs of ST_SKEW_PAIR
comptime ST_KURT = 9  # b q; Pearson's; back: b u, d1 the pairs of ST_KURT_PAIR
comptime ST_SKEW_PAIR = 10  # (K, 2): the skewness and the variance
comptime ST_KURT_PAIR = 11
comptime ST_COUNT = 10

comptime _THREE = UInt64(0x4008000000000000)
comptime _FOUR = UInt64(0x4010000000000000)
comptime _LEAST = UInt64(0x01A56E1FC2F8F359)  # 1e-300


@always_inline
def _whole(p: TailsP, k: Int) -> Int:
    return Int(p[unsafe_offset=k])


@always_inline
def _degree(p: TailsP, j: Int, d: Int) -> Int:
    """The degree of polynomial j in variable d."""
    return Int(p[unsafe_offset=PL_HEAD + j * _whole(p, PL_D) + d])


@always_inline
def _scales(p: TailsP) -> TailsP:
    return p.unsafe_offset(PL_HEAD + _whole(p, PL_P) * _whole(p, PL_D))


@always_inline
def _recurrence(p: TailsP, d: Int) -> TailsP:
    """Variable d's a_k, then its r_k, 2 N + 2 each."""
    return _scales(p).unsafe_offset(_whole(p, PL_P) + d * 2 * (2 * _whole(p, PL_N) + 2))


@always_inline
def _products(p: TailsP) -> TailsP:
    """The M x D degrees of the products."""
    return _recurrence(p, _whole(p, PL_D))


@always_inline
def _table[KIND: Int](u: Int, p: TailsP, a: TailsP, d0: TailsP):
    var n = _whole(p, PL_POINTS)
    var most = _whole(p, PL_N)
    var half = 2 * most + 2
    var wide = 2 * most + 1 if KIND == 2 else most + 1
    var stride = 2 * wide if KIND == 1 else wide
    var one = _recurrence(p, u // n)
    var two = one.unsafe_offset(half)
    var x = a[unsafe_offset=u]
    var to = d0.unsafe_offset(u * stride)
    var below = D64_ZERO
    var here = D64_ONE
    var slope_below = D64_ZERO
    var slope = D64_ZERO
    to[unsafe_offset=0] = D64_ONE
    comptime if KIND == 1:
        to[unsafe_offset=wide] = D64_ZERO
    for k in range(wide - 1):  # small-loop(the degrees of one variable: a chain)
        var next = two[unsafe_offset=k + 1]
        var gap = dsub(x, one[unsafe_offset=k])
        var fresh = D64_ZERO
        var fresh_slope = D64_ZERO
        if dgt(next, D64_ZERO):
            fresh = ddiv(dsub(dmul(gap, here), dmul(two[unsafe_offset=k], below)), next)
            comptime if KIND == 1:
                fresh_slope = ddiv(dsub(dadd(here, dmul(gap, slope)), dmul(two[unsafe_offset=k], slope_below)), next)
        below = here
        here = fresh
        to[unsafe_offset=k + 1] = here
        comptime if KIND == 1:
            slope_below = slope
            slope = fresh_slope
            to[unsafe_offset=wide + k + 1] = slope


@always_inline
def _psi(p: TailsP, table: TailsP, stride: Int, j: Int, i: Int) -> D64:
    """Psi_j at point i."""
    var n = _whole(p, PL_POINTS)
    var value = D64_ONE
    for d in range(_whole(p, PL_D)):  # small-loop(the variables)
        var degree = _degree(p, j, d)
        if degree > 0:
            value = dmul(value, table[unsafe_offset=(d * n + i) * stride + degree])
    return value


@always_inline
def _psi_slope(p: TailsP, table: TailsP, j: Int, i: Int, along: Int) -> D64:
    """The derivative of Psi_j at point i in variable `along`, over a table with slopes."""
    var n = _whole(p, PL_POINTS)
    var wide = _whole(p, PL_N) + 1
    if _degree(p, j, along) == 0:
        return D64_ZERO
    var value = D64_ONE
    for d in range(_whole(p, PL_D)):  # small-loop(the variables)
        var degree = _degree(p, j, d)
        if degree > 0:
            var at = (d * n + i) * 2 * wide + degree
            value = dmul(value, table[unsafe_offset=at + wide if d == along else at])
    return value


@always_inline
def _run_ends(p: TailsP, run: Int) -> Tuple[Int, Int]:
    var first = run * PC_RUN
    return (first, min(first + PC_RUN, _whole(p, PL_POINTS)))


@always_inline
def _node(i: Int, p: TailsP, d0: TailsP, d1: TailsP):
    """Node i, ascending, of the rule of n points: the eigenvalue with i others below it, by halvings of the ends with the count of
    negative pivots, and its weight 1 / sum psi_k^2. The middle node of a symmetric law is its centre itself."""
    var n = _whole(p, 0)
    var one = p.unsafe_offset(4)
    var two = p.unsafe_offset(4 + n)
    var lo = p[unsafe_offset=2]
    var hi = p[unsafe_offset=3]
    for _ in range(90):  # small-loop(the halvings: some sixty to float64's resolution)
        var middle = dmul(D64_HALF, dadd(lo, hi))
        if dle(middle, lo) or dge(middle, hi):
            break
        var count = 0
        var pivot = D64_ONE
        for k in range(n):  # small-loop(the matrix of one rule)
            var fresh = dsub(one[unsafe_offset=k], middle)
            if k > 0:
                fresh = dsub(fresh, ddiv(two[unsafe_offset=k], pivot))
            if dlt(fresh, _LEAST) and dgt(fresh, dneg(_LEAST)):
                fresh = dneg(_LEAST)
            if dlt(fresh, D64_ZERO):
                count += 1
            pivot = fresh
        if count > i:
            hi = middle
        else:
            lo = middle
    var x = dmul(D64_HALF, dadd(lo, hi))
    if _whole(p, 1) != 0 and 2 * i + 1 == n:
        x = one[unsafe_offset=0]
    var below = D64_ZERO
    var here = D64_ONE
    var total = D64_ONE
    var root = D64_ZERO
    for k in range(n - 1):  # small-loop(the degrees below n: a chain)
        var next = dsqrt(two[unsafe_offset=k + 1])
        var fresh = ddiv(dsub(dmul(dsub(x, one[unsafe_offset=k]), here), dmul(root, below)), next)
        below = here
        here = fresh
        root = next
        total = dadd(total, dmul(here, here))
    d0[unsafe_offset=i] = dcanon(x)
    d1[unsafe_offset=i] = dcanon(ddiv(D64_ONE, total))


@always_inline
def _clenshaw[KIND: Int](i: Int, p: TailsP, b: TailsP, d0: TailsP):
    """Node i, ascending, of Clenshaw and Curtis' rule of n + 1 points on [lo, hi], or its weight for the mean over the interval
    times the density there."""
    var n = _whole(p, 0)
    var lo = p[unsafe_offset=1]
    var hi = p[unsafe_offset=2]
    comptime if KIND == 0:
        var share = D64_HALF
        if n > 0:
            share = dmul(D64_HALF, dsub(D64_ONE, dcospi(ddiv(dfrom_int(i), dfrom_int(n)))))
        d0[unsafe_offset=i] = dcanon(dadd(lo, dmul(dsub(hi, lo), share)))
    else:
        var weight = D64_ONE
        if n > 0:
            for j in range(1, n // 2 + 1):  # small-loop(the terms of one weight)
                var term = ddiv(dcospi(ddiv(dfrom_int(2 * i * j), dfrom_int(n))), dfrom_int(4 * j * j - 1))
                weight = dsub(weight, term if 2 * j == n else dmul(D64_TWO, term))
            weight = ddiv(weight, dfrom_int(2 * n if i == 0 or i == n else n))
        d0[unsafe_offset=i] = dcanon(dmul(weight, b[unsafe_offset=i]))


@always_inline
def _triple(u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """E psi_i psi_j psi_m of variable d; exactly 0 where the degrees make it so."""
    var most = _whole(p, 1)
    var wide = most + 1
    var many = 2 * most + 1
    var m = u % many
    var rest = u // many
    var j = rest % wide
    rest //= wide
    var i = rest % wide
    var d = rest // wide
    var total = D64_ZERO
    if m <= i + j and i <= j + m and j <= i + m:
        for q in range(many):  # small-loop(the rule's points)
            var at = a.unsafe_offset((d * many + q) * many)
            var each = dmul(dmul(at[unsafe_offset=i], at[unsafe_offset=j]), at[unsafe_offset=m])
            total = dadd(total, dmul(b[unsafe_offset=d * many + q], each))
    d0[unsafe_offset=u] = total


@always_inline
def _coupled(p: TailsP, t: TailsP, i: Int, j: Int, m: Int) -> D64:
    """E Psi_i Psi_j Psi_m, m a polynomial of the products."""
    var variables = _whole(p, PL_D)
    var wide = _whole(p, PL_N) + 1
    var many = 2 * _whole(p, PL_N) + 1
    var third = _products(p)
    var value = D64_ONE
    for d in range(variables):  # small-loop(the variables)
        var at = ((d * wide + _degree(p, i, d)) * wide + _degree(p, j, d)) * many + _whole(third, m * variables + d)
        var each = t[unsafe_offset=at]
        if deq(each, D64_ZERO):
            return D64_ZERO
        value = dmul(value, each)
    return value


@always_inline
def _bears[KIND: Int](p: TailsP, j: Int, entry: Int) -> Bool:
    """Whether polynomial j counts in entry `entry` of the sensitivities: d alone (ST_SENS_M), d at all (ST_SENS_T), the two of
    d D + e alone (ST_SENS_M2)."""
    var variables = _whole(p, PL_D)
    var one = entry
    var two = entry
    comptime if KIND == ST_SENS_M2:
        one = entry // variables
        two = entry % variables
        if one == two:
            return False
    if _degree(p, j, one) == 0 or _degree(p, j, two) == 0:
        return False
    comptime if KIND == ST_SENS_T:
        return True
    for d in range(variables):  # small-loop(the variables)
        if d != one and d != two and _degree(p, j, d) > 0:
            return False
    return True


@always_inline
def _shared(p: TailsP, gamma: TailsP, k: Int, l: Int) -> D64:
    """The covariance of outputs k and l."""
    var outputs = _whole(p, PL_K)
    var total = D64_ZERO
    for j in range(1, _whole(p, PL_P)):  # small-loop(the polynomials but the constant)
        total = dadd(total, dmul(gamma[unsafe_offset=j * outputs + k], gamma[unsafe_offset=j * outputs + l]))
    return total


@always_inline
def _standard(p: TailsP, gamma: TailsP, q: TailsP, k: Int, fourth: Bool) -> D64:
    """The third or fourth central moment of output k over that power of its deviation; `gamma`'s constant is 0."""
    var outputs = _whole(p, PL_K)
    var variance = _shared(p, gamma, k, k)
    var total = D64_ZERO
    if fourth:
        for m in range(_whole(p, PL_M)):  # small-loop(the products' polynomials)
            var each = q[unsafe_offset=m * outputs + k]
            total = dadd(total, dmul(each, each))
        return ddiv(total, dmul(variance, variance))
    for j in range(1, _whole(p, PL_P)):  # small-loop(the polynomials: the first ones of the products)
        total = dadd(total, dmul(q[unsafe_offset=j * outputs + k], gamma[unsafe_offset=j * outputs + k]))
    return ddiv(total, dmul(variance, dsqrt(variance)))


@always_inline
def _statistic[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    var outputs = _whole(p, PL_K)
    comptime if KIND == ST_E:
        d0[unsafe_offset=u] = dcanon(a[unsafe_offset=u])
    elif KIND == ST_VAR:
        d0[unsafe_offset=u] = dcanon(_shared(p, a, u, u))
    elif KIND == ST_STD:
        d0[unsafe_offset=u] = dcanon(dsqrt(_shared(p, a, u, u)))
    elif KIND == ST_COV:
        d0[unsafe_offset=u] = dcanon(_shared(p, a, u // outputs, u % outputs))
    elif KIND == ST_CORR:
        var k = u // outputs
        var l = u % outputs
        var under = dmul(dsqrt(_shared(p, a, k, k)), dsqrt(_shared(p, a, l, l)))
        d0[unsafe_offset=u] = D64_ONE if k == l and dgt(under, D64_ZERO) else dcanon(ddiv(_shared(p, a, k, l), under))
    elif KIND == ST_SKEW:
        d0[unsafe_offset=u] = dcanon(_standard(p, a, b, u, False))
    elif KIND == ST_KURT:
        d0[unsafe_offset=u] = dcanon(_standard(p, a, b, u, True))
    elif KIND == ST_SKEW_PAIR or KIND == ST_KURT_PAIR:
        d0[unsafe_offset=2 * u] = _standard(p, a, b, u, KIND == ST_KURT_PAIR)
        d0[unsafe_offset=2 * u + 1] = _shared(p, a, u, u)
    else:
        comptime assert KIND == ST_SENS_M or KIND == ST_SENS_T or KIND == ST_SENS_M2, "pce/cells.mojo: unknown statistic"
        var entry = u // outputs
        var k = u % outputs
        var part = D64_ZERO
        var whole = D64_ZERO
        for j in range(1, _whole(p, PL_P)):  # small-loop(the polynomials but the constant)
            var each = a[unsafe_offset=j * outputs + k]
            var square = dmul(each, each)
            whole = dadd(whole, square)
            if _bears[KIND](p, j, entry):
                part = dadd(part, square)
        d0[unsafe_offset=u] = dcanon(ddiv(part, whole)) if dgt(whole, D64_ZERO) else D64_ZERO


@always_inline
def _statistic_back[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d1: TailsP) -> D64:
    """The gradient of the sum of c times the statistic in coefficient (j, k), but for the factor s_j."""
    var outputs = _whole(p, PL_K)
    var j = u // outputs
    var k = u % outputs
    comptime if KIND == ST_E:
        return c[unsafe_offset=k] if j == 0 else D64_ZERO
    if j == 0:
        return D64_ZERO
    var gamma = a[unsafe_offset=u]
    comptime if KIND == ST_VAR:
        return dmul(D64_TWO, dmul(c[unsafe_offset=k], gamma))
    elif KIND == ST_STD:
        return dmul(c[unsafe_offset=k], ddiv(gamma, b[unsafe_offset=k]))
    elif KIND == ST_COV or KIND == ST_CORR:
        var total = D64_ZERO
        for l in range(outputs):  # small-loop(the outputs)
            var both = dadd(c[unsafe_offset=k * outputs + l], c[unsafe_offset=l * outputs + k])
            var each = a[unsafe_offset=j * outputs + l]
            comptime if KIND == ST_CORR:
                var own = dmul(b[unsafe_offset=k * outputs + l], ddiv(gamma, d1[unsafe_offset=k]))
                each = ddiv(dsub(ddiv(each, d1[unsafe_offset=l]), own), d1[unsafe_offset=k])
                if l == k:  # (a correlation with itself is 1)
                    each = D64_ZERO
            total = dadd(total, dmul(both, each))
        return total
    elif KIND == ST_SKEW:  # d1: the skewness and the variance; b: q
        var variance = d1[unsafe_offset=2 * k + 1]
        var first = ddiv(b[unsafe_offset=u], dmul(variance, dsqrt(variance)))
        var second = dmul(d1[unsafe_offset=2 * k], ddiv(gamma, variance))
        return dmul(dmul(_THREE, c[unsafe_offset=k]), dsub(first, second))
    elif KIND == ST_KURT:  # d1: the kurtosis and the variance; b: u
        var variance = d1[unsafe_offset=2 * k + 1]
        var first = ddiv(b[unsafe_offset=u], dmul(variance, variance))
        var second = dmul(d1[unsafe_offset=2 * k], ddiv(gamma, variance))
        return dmul(dmul(_FOUR, c[unsafe_offset=k]), dsub(first, second))
    else:
        comptime assert KIND == ST_SENS_M or KIND == ST_SENS_T or KIND == ST_SENS_M2, "pce/cells.mojo: unknown statistic"
        var variables = _whole(p, PL_D)
        var entries = variables * variables if KIND == ST_SENS_M2 else variables
        var total = D64_ZERO
        for e in range(entries):  # small-loop(the variables, or their pairs)
            var each = c[unsafe_offset=e * outputs + k]
            var held = dneg(d1[unsafe_offset=e * outputs + k])
            if _bears[KIND](p, j, e):
                held = dadd(D64_ONE, held)
            total = dadd(total, dmul(each, held))
        return dmul(dmul(D64_TWO, total), ddiv(gamma, b[unsafe_offset=k]))


@always_inline
def _before(b: TailsP, one: Int, two: Int) -> Bool:
    """Whether value number `one` of a line stands before number `two`: by the value, then by the number."""
    var x = sortable64(b[unsafe_offset=one])
    var y = sortable64(b[unsafe_offset=two])
    return x < y or (x == y and one < two)


@always_inline
def _merge(u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Entry u of the order of sorted runs, put at its place in the run twice as wide: its place in its own run and the count of the
    other run's entries before it."""
    var n = _whole(p, 0)
    var width = _whole(p, 1)
    var line = u // n
    var i = u - line * n
    var order = a.unsafe_offset(line * n)
    var values = b.unsafe_offset(line * n)
    var run = i // width
    var pair = (run // 2) * 2 * width
    var first = (run ^ 1) * width  # the other run
    var last = min(first + width, n)
    var own = _whole(order, i)
    var lo = min(first, n)
    var hi = max(lo, last)
    while lo < hi:  # small-loop(the halvings of a run)
        var middle = (lo + hi) // 2
        if _before(values, _whole(order, middle), own):
            lo = middle + 1
        else:
            hi = middle
    d0[unsafe_offset=line * n + pair + (i - run * width) + (lo - min(first, n))] = UInt64(own)


@always_inline
def _lower[KIND: Int](u: Int, p: TailsP, a: TailsP) -> D64:
    """L z, or L^T z, at variable u // n and point u % n."""
    var variables = _whole(p, 0)
    var n = _whole(p, 1)
    var d = u // n
    var i = u - d * n
    var total = D64_ZERO
    for e in range(d if KIND == 1 else 0, variables if KIND == 1 else d + 1):  # small-loop(the variables)
        var entry = p[unsafe_offset=2 + (e * variables + d if KIND == 1 else d * variables + e)]
        total = dadd(total, dmul(entry, a[unsafe_offset=e * n + i]))
    return total


@always_inline
def _lower_solve[KIND: Int](i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Point i's y with L y = a, or L^T y = a: each variable less what the ones before it took."""
    var variables = _whole(p, 0)
    var n = _whole(p, 1)
    for step in range(variables):  # small-loop(the variables: a chain)
        var d = variables - 1 - step if KIND == 1 else step
        var left = a[unsafe_offset=d * n + i]
        for back in range(step):  # small-loop(those before)
            var e = variables - 1 - back if KIND == 1 else back
            var entry = p[unsafe_offset=2 + (e * variables + d if KIND == 1 else d * variables + e)]
            left = dsub(left, dmul(entry, d0[unsafe_offset=e * n + i]))
        d0[unsafe_offset=d * n + i] = ddiv(left, p[unsafe_offset=2 + d * variables + d])


@always_inline
def pce_cell[CELL: Int, KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Unit u of the step CELL (module note and the table of the steps)."""
    comptime if CELL == PC_TABLE:
        _table[KIND](u, p, a, d0)
    elif CELL == PC_VALUE:
        var n = _whole(p, PL_POINTS)
        var stride = _whole(p, PL_N) + 1
        comptime if KIND == 0:
            var outputs = _whole(p, PL_K)
            var k = u // n
            var i = u - k * n
            var total = D64_ZERO
            for j in range(_whole(p, PL_P)):  # small-loop(the polynomials)
                var each = dmul(b[unsafe_offset=j * outputs + k], _scales(p)[unsafe_offset=j])
                total = dadd(total, dmul(each, _psi(p, a, stride, j, i)))
            d0[unsafe_offset=u] = dcanon(total)
        else:
            var many = _whole(p, PL_P)
            var j = u // n if KIND == 1 else u % many
            var i = u % n if KIND == 1 else u // many
            d0[unsafe_offset=u] = dcanon(dmul(_scales(p)[unsafe_offset=j], _psi(p, a, stride, j, i)))
    elif CELL == PC_SLOPE:
        var n = _whole(p, PL_POINTS)
        var outputs = _whole(p, PL_K)
        var d = u // n
        var i = u - d * n
        var total = D64_ZERO
        for j in range(_whole(p, PL_P)):  # small-loop(the polynomials)
            if _degree(p, j, d) == 0:
                continue
            var pull = D64_ZERO
            comptime if KIND == 0:
                for k in range(outputs):  # small-loop(the outputs)
                    pull = dadd(pull, dmul(c[unsafe_offset=k * n + i], b[unsafe_offset=j * outputs + k]))
            else:
                pull = c[unsafe_offset=j * n + i]
            total = dadd(total, dmul(dmul(pull, _scales(p)[unsafe_offset=j]), _psi_slope(p, a, j, i, d)))
        d0[unsafe_offset=u] = dcanon(total)
    elif CELL == PC_MOMENT:
        var n = _whole(p, PL_POINTS)
        var outputs = _whole(p, PL_K)
        var runs = _whole(p, PL_RUNS)
        var row = u // runs
        var j = row // outputs
        var k = row - j * outputs
        var ends = _run_ends(p, u - row * runs)
        var total = D64_ZERO
        for i in range(ends[0], ends[1]):  # small-loop(one run of the points)
            var each = c[unsafe_offset=k * n + i] if KIND == 0 else dmul(b[unsafe_offset=i], c[unsafe_offset=i * outputs + k])
            total = dadd(total, dmul(each, _psi(p, a, _whole(p, PL_N) + 1, j, i)))
        var scale = _scales(p)[unsafe_offset=j]
        d0[unsafe_offset=u] = dcanon(dmul(total, scale) if KIND == 0 else ddiv(total, scale))
    elif CELL == PC_FOLD:
        var wide = _whole(p, 0)
        var narrow = _whole(p, 1)
        var row = u // narrow
        var first = (u - row * narrow) * PC_RUN
        var total = D64_ZERO
        for t in range(first, min(first + PC_RUN, wide)):  # small-loop(one run of the sums)
            total = dadd(total, a[unsafe_offset=row * wide + t])
        d0[unsafe_offset=u] = dcanon(total)
    elif CELL == PC_FIT_BACK:
        var n = _whole(p, PL_POINTS)
        var outputs = _whole(p, PL_K)
        var stride = _whole(p, PL_N) + 1
        var total = D64_ZERO
        comptime if KIND == 0:
            var i = u // outputs
            var k = u - i * outputs
            for j in range(_whole(p, PL_P)):  # small-loop(the polynomials)
                var pull = ddiv(b[unsafe_offset=j * outputs + k], _scales(p)[unsafe_offset=j])
                total = dadd(total, dmul(pull, _psi(p, a, stride, j, i)))
            total = dmul(total, c[unsafe_offset=i])
        else:
            var d = u // n if KIND == 2 else 0
            var i = u - d * n
            for j in range(_whole(p, PL_P)):  # small-loop(the polynomials)
                var pull = D64_ZERO
                for k in range(outputs):  # small-loop(the outputs)
                    pull = dadd(pull, dmul(b[unsafe_offset=j * outputs + k], c[unsafe_offset=i * outputs + k]))
                var at = _psi_slope(p, a, j, i, d) if KIND == 2 else _psi(p, a, stride, j, i)
                total = dadd(total, dmul(ddiv(pull, _scales(p)[unsafe_offset=j]), at))
        d0[unsafe_offset=u] = dcanon(total)
    elif CELL == PC_WEIGHED:
        d0[unsafe_offset=u] = dmul(a[unsafe_offset=u], b[unsafe_offset=u // _whole(p, 0)])
    elif CELL == PC_NODE:
        comptime if KIND == 0:
            _node(u, p, d0, d1)
        else:
            var most = _whole(p, 0)
            var d = u // most
            var own = p.unsafe_offset(1 + d * (4 + 2 * most))
            var i = u - d * most
            if i < _whole(own, 0):
                _node(i, own, d0.unsafe_offset(d * most), d1.unsafe_offset(d * most))
            else:  # (a law of fewer points)
                d0[unsafe_offset=u] = D64_ZERO
                d1[unsafe_offset=u] = D64_ZERO
    elif CELL == PC_GRID:
        var variables = _whole(p, 0)
        var n = _whole(p, 1)
        comptime if KIND == 0:
            var d = u // n
            var t = ((u - d * n) // _whole(p, 2 + variables + d)) % _whole(p, 2 + d)
            d0[unsafe_offset=u] = a[unsafe_offset=_whole(p, 2 + 2 * variables + d) + t]
        else:
            var value = D64_ONE
            for d in range(variables):  # small-loop(the variables)
                var t = (u // _whole(p, 2 + variables + d)) % _whole(p, 2 + d)
                value = dmul(value, a[unsafe_offset=_whole(p, 2 + 2 * variables + d) + t])
            d0[unsafe_offset=u] = dcanon(value)
    elif CELL == PC_CLENSHAW:
        _clenshaw[KIND](u, p, b, d0)
    elif CELL == PC_TRIPLE:
        _triple(u, p, a, b, d0)
    elif CELL == PC_GAMMA:
        var outputs = _whole(p, PL_K)
        var j = u // outputs
        var scale = _scales(p)[unsafe_offset=j]
        comptime if KIND == 2:
            d0[unsafe_offset=u] = scale if u - j * outputs == j else D64_ZERO
        else:
            d0[unsafe_offset=u] = D64_ZERO if KIND == 1 and j == 0 else dmul(a[unsafe_offset=u], scale)
    elif CELL == PC_SQUARE:
        var outputs = _whole(p, PL_K)
        var many = _whole(p, PL_P)
        var m = u // outputs
        var k = u - m * outputs
        var total = D64_ZERO
        for i in range(many):  # small-loop(the polynomials)
            var one = a[unsafe_offset=i * outputs + k]
            if deq(one, D64_ZERO):
                continue
            for j in range(i, many):  # small-loop(the polynomials, each pair once)
                var both = _coupled(p, b, i, j, m)
                if deq(both, D64_ZERO):
                    continue
                var each = dmul(dmul(one, a[unsafe_offset=j * outputs + k]), both)
                total = dadd(total, each if i == j else dmul(D64_TWO, each))
        d0[unsafe_offset=u] = total
    elif CELL == PC_CUBE:
        var outputs = _whole(p, PL_K)
        var i = u // outputs
        var k = u - i * outputs
        var total = D64_ZERO
        for j in range(_whole(p, PL_P)):  # small-loop(the polynomials)
            var one = a[unsafe_offset=j * outputs + k]
            if deq(one, D64_ZERO):
                continue
            for m in range(_whole(p, PL_M)):  # small-loop(the products' polynomials)
                var both = _coupled(p, b, i, j, m)
                if deq(both, D64_ZERO):
                    continue
                total = dadd(total, dmul(dmul(one, c[unsafe_offset=m * outputs + k]), both))
        d0[unsafe_offset=u] = total
    elif CELL == PC_STAT:
        _statistic[KIND](u, p, a, b, d0)
    elif CELL == PC_STAT_BACK:
        var scale = _scales(p)[unsafe_offset=u // _whole(p, PL_K)]
        d0[unsafe_offset=u] = dcanon(dmul(_statistic_back[KIND](u, p, a, b, c, d1), scale))
    elif CELL == PC_NUMBER:
        d0[unsafe_offset=u] = UInt64(u % _whole(p, 0))
    elif CELL == PC_MERGE:
        _merge(u, p, a, b, d0)
    elif CELL == PC_PICK:
        var n = _whole(p, 0)
        var asked = _whole(p, 1)
        var outputs = _whole(p, 2)
        var q = u // outputs
        var k = u - q * outputs
        var low = b[unsafe_offset=k * n + _whole(a, k * n + _whole(p, 3 + q))]
        var high = b[unsafe_offset=k * n + _whole(a, k * n + _whole(p, 3 + asked + q))]
        var share = p[unsafe_offset=3 + 2 * asked + q]
        d0[unsafe_offset=u] = low if deq(share, D64_ZERO) else dcanon(dadd(low, dmul(share, dsub(high, low))))
    elif CELL == PC_PICK_BACK:
        var n = _whole(p, 0)
        var asked = _whole(p, 1)
        var outputs = _whole(p, 2)
        var plan = p.unsafe_offset(3 + 3 * asked)
        var j = u // outputs
        var k = u - j * outputs
        var stride = _whole(plan, PL_N) + 1
        var total = D64_ZERO
        for q in range(asked):  # small-loop(the percentiles)
            var share = p[unsafe_offset=3 + 2 * asked + q]
            var low = _psi(plan, a, stride, j, _whole(b, k * n + _whole(p, 3 + q)))
            var high = _psi(plan, a, stride, j, _whole(b, k * n + _whole(p, 3 + asked + q)))
            var each = dadd(dmul(dsub(D64_ONE, share), low), dmul(share, high))
            total = dadd(total, dmul(c[unsafe_offset=q * outputs + k], each))
        d0[unsafe_offset=u] = dcanon(dmul(total, _scales(plan)[unsafe_offset=j]))
    elif CELL == PC_WIDE:
        d0[unsafe_offset=u] = f32_to_f64_bits(UInt64(a.unsafe_bitcast[UInt32]()[unsafe_offset=u]))
    elif CELL == PC_NARROW:
        d0.unsafe_bitcast[UInt32]()[unsafe_offset=u] = f64_to_f32_bits(a[unsafe_offset=u])
    elif CELL == PC_RESIDUAL:
        var many = _whole(p, 0)
        var outputs = _whole(p, 1)
        var i = u // outputs
        var k = u - i * outputs
        var left = c[unsafe_offset=u]
        for j in range(many):  # small-loop(the polynomials)
            left = dsub(left, dmul(a[unsafe_offset=i * many + j], b[unsafe_offset=j * outputs + k]))
        d0[unsafe_offset=u] = left
    elif CELL == PC_ADD:
        d0[unsafe_offset=u] = dcanon(dadd(a[unsafe_offset=u], b[unsafe_offset=u]))
    elif CELL == PC_LOWER:
        d0[unsafe_offset=u] = _lower[KIND](u, p, a)
    elif CELL == PC_LOWER_SOLVE:
        _lower_solve[KIND](u, p, a, d0)
    else:
        comptime assert CELL == PC_RATIO, "pce/cells.mojo: unknown step"
        d0[unsafe_offset=u] = dcanon(ddiv(dmul(a[unsafe_offset=u], b[unsafe_offset=u]), c[unsafe_offset=u]))


struct PceCells(CellBody):
    """`pce_cell` as the body that core/cell_call.mojo `CellCall` runs."""

    @staticmethod
    @always_inline
    def cell[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
        pce_cell[CELL, KIND](i, p, a, b, c, d0, d1)
