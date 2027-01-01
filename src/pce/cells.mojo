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
from std.memory import bitcast
from std.sys import is_defined
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.cell_call import CellBody
from core.d64_math import dcospi
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dfrom_int, dge, dgt, disnan, dle, dlog, dlt,
    dmul, dneg, dsqrt, dsub,
)
from core.device_sort64 import sortable64
from core.resample_index_map import permutation_merge_place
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
# plan; a the table, b coef -> (K, n). KIND 1: the polynomials (P, n); 2: them as (n, P); 3: the Psi_j (P, n), not times s_j;
# 4: a what KIND 3 made, b coef -> (K, n)
comptime PC_VALUE = 1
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
# AN ORDER of the values of each output is a line of n places, int32, two a word; a pass of its merge is core/resample_index_map.mojo's
comptime PC_NUMBER = 16  # n -> d0 the place in its line
comptime PC_MERGE = 17  # n, the width of the sorted runs; a the order, b the keys (K, n) of PC_KEYS -> the order of runs twice as wide
comptime PC_PICK = 18  # n, Q, then low places, high places and shares (Q each); a the order, b the values -> (Q, K)
comptime PC_PICK_BACK = 19  # as PC_PICK, behind them the plan; a the table, b the order, c the gradient (Q, K) -> (P, K)
comptime PC_WIDE = 20  # a float32 -> float64
comptime PC_NARROW = 21  # a float64 -> float32 in d0
comptime PC_RESIDUAL = 22  # P, K; a (n, P), b coef, c solves -> solves less a coef
comptime PC_ADD = 23  # a + b
comptime PC_LOWER = 24  # D, n, L (D, D); a z (D, n) -> L z. KIND 1: L^T z
comptime PC_LOWER_SOLVE = 25  # the same: a unit a point; KIND 0: y with L y = a; 1: L^T y = a
comptime PC_RATIO = 26  # a times b over c
comptime PC_KEYS = 27  # a the values -> whole numbers in their order
# THE GRADIENT OF GAUSS' RULE. n, a_k (n), b_k (n); V (n, n) holds the unit eigenvectors v_ik = sqrt(w_i) psi_k(x_i) of the recurrence's
# matrix T. dx_i = v_i' dT v_i, and dw_i = 2 v_i0 sum_(m != i) v_m0 (v_m' dT v_i) / (x_i - x_m)
comptime PC_SPIN = 28  # a the nodes -> V
comptime PC_SPIN_TURN = 29  # a V, b the nodes, c the gradients in the nodes, then in the weights -> H = G V: d(loss) = sum G_mi v_m' dT v_i
comptime PC_SPIN_PULL = 30  # a V, b H -> the gradients in the a_k (n), then in the b_k (n)
# D, N, the runs of a sum, then sizes, strides and offsets (D each); a the gradient in the grid's nodes (D, N), b the variables' weights ->
# the gradient in each of the variables' nodes (all of them, runs). KIND 1: a the gradient in the grid's weights (N,), in the variables' weights
comptime PC_GRID_BACK = 31
# THE RULE OF LEJA. m nodes x_j; a points, b the logarithm of the density there -> log(sqrt(density) prod |point - x_j|). KIND 1: m, Q, the
# nodes; a Gauss' Q nodes, b their weights -> the mean of each node's Lagrange polynomial (m,). THE SEARCH OF THE NEXT NODE, over m + 1
# intervals, a row of LS_LEN words each, LEJA_POINTS places in each: p holds m, the law's deviation, its two ends, whether the lower and the upper
# one are at infinity, then the m nodes ascending (from LEJA_HEAD on). KIND 2: the first round's places; 3: a the rows -> a later round's;
# 4 and 5, of a first and a later round: a the places, b their heights -> the rows
comptime PC_LEJA = 32
#: the places of an interval
comptime LEJA_POINTS = 33
comptime LEJA_HEAD = 6
comptime LS_NEAR = 0    # an interval's ends
comptime LS_FAR = 1
comptime LS_BEST = 2    # its highest place so far, and the height
comptime LS_HEIGHT = 3
comptime LS_ROUND = 4   # whole numbers: the round, and 0 or 1 + 2 r for a density that is not finite in round r, 2 + 2 r for a tail without an end
comptime LS_WRONG = 5
comptime LS_LEN = 6
# THE GRADIENTS IN THE NUMBERS OF AN EXPANSION AND OF A LAW (pce/structure_pulls.mojo)
# plan; a the table, d1 (read) the points (D, n) -> for variable d at point i, from (d n + i) 2 (N + 1) on, the gradients in a_(m-1) and
# in r_m for m = 1 .. N at the places m and N + 1 + m. KIND 0: b coef, c the values' gradient (K, n); 1: c the polynomials' (P, n);
# 2: b G (P, K), c solves times weights (n, K), over s_j; 3: b the gradient in the table itself, of the products' degrees, 2 N + 1 a point
comptime PC_CHAIN = 33
comptime PC_CHAIN_SUM = 34  # n, the numbers W of a point, runs; a (D n, W) -> sums over the points (D W, runs)
comptime PC_CHAIN_POINT = 35  # the degrees N + 1; a PC_CHAIN's answer -> the gradient in the points (D, n)
comptime PC_OWN_MOMENT = 36  # plan; a the table, c the polynomials' gradient (P, n) -> sums (P, runs)
comptime PC_NORM_PULL = 37  # plan; a the gradient in the coefficients -> in the h_j. KIND 0: (P, K), b coef; 1: (P, P), its diagonal; 2: (P,)
comptime PC_PICK_SPREAD = 38  # as PC_PICK; a the order, c the gradient (Q, K) -> in the values (K, n)
comptime PC_SQUARE_PULL = 39  # plan; KIND ST_SKEW or ST_KURT; a gamma, b q, c the gradient (K,), d1 (read) the pairs -> in q (M, K)
comptime PC_TRIPLE_PULL = 40  # plan; a gamma, b t, c the gradient in q -> in t
# D, N; a the products' table at the rule's points, b its weights, c the gradient in t -> in the table. KIND 1: in the weights (D, 2 N + 1)
comptime PC_TRIPLE_BACK = 41
# n, runs, then each variable's shift and scale; a (D, n) the gradient in the points at held probabilities, b the points -> sums (D, 2, runs)
# in the shift and the scale. KIND 1, a component of a mixture: n, runs, the place of its variable's row, its shift, scale and weight; a that
# gradient over the density, c and d1 (read) the component's own density and lower tail (n,) -> (3, runs), the weight's last
comptime PC_LAW_SUM = 42
comptime PC_LOWER_SUM = 43  # D, n, runs; a the gradient in L z, b z -> sums (D, D, runs) in L
comptime PC_LAID = 44  # the first place in d0, 1 where a is one number -> a laid from there on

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
comptime ST_CORR_HELD = 12  # (K, K): ST_CORR of b, the deviations (K,)

#: OWED A/B (lane w1441; w1357 15): -D MOJOLEARN_PCE_FAST_POLYNOMIALS_KEPT, default off. An expansion of several outputs is evaluated from
#: its polynomials at the points, made once by a launch, where the default multiplies each out again for every output. It holds P n words,
#: up to PCE_POLYNOMIALS_MOST; above that, none. The same words; nothing was run
comptime PCE_POLYNOMIALS_KEPT = is_defined["MOJOLEARN_PCE_FAST_POLYNOMIALS_KEPT"]()
comptime PCE_POLYNOMIALS_MOST = 134217728
#: OWED A/B (lane w1441; w1357 16): -D MOJOLEARN_PCE_FAST_DEVIATIONS_HELD, default off. Corr makes the K deviations by a launch of their own,
#: where the default sums two variances again for each of the K^2 pairs. The same words; nothing was run
comptime PCE_DEVIATIONS_HELD = is_defined["MOJOLEARN_PCE_FAST_DEVIATIONS_HELD"]()

comptime _THREE = UInt64(0x4008000000000000)
comptime _FOUR = UInt64(0x4010000000000000)
comptime _LEAST = UInt64(0x01A56E1FC2F8F359)  # 1e-300
comptime _MOST = bitcast[DType.uint64](Float64(1.0e300))
comptime _SEED = UInt64(0x20B0000000000000)  # 2^-500: a chain of polynomials begun there has the range of twice as many digits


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
    negative pivots, and its weight 1 / sum psi_k^2. The middle node of a symmetric law is its centre itself.
    (core/special_orth_d64.mojo's rules make each entry of the matrix from a family's formula; here the matrix is any law's, given.)"""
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
        if not dlt(total, _MOST):  # (a weight below 1e-300 is 0: past it the chain leaves float64's range)
            total = D64_INF
            break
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
    elif KIND == ST_CORR_HELD:
        var k = u // outputs
        var l = u % outputs
        var under = dmul(b[unsafe_offset=k], b[unsafe_offset=l])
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
def _placed(order: TailsP, k: Int) -> Int:
    """Entry k of an order."""
    return Int(order.unsafe_bitcast[Int32]()[unsafe_offset=k])


@always_inline
def _merge(u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Entry u of one pass: the sorted runs of a line joined two by two, equal values by their number."""
    var n = _whole(p, 0)
    var first = u // n * n
    permutation_merge_place(d0.unsafe_bitcast[Int32]().unsafe_offset(first), a.unsafe_bitcast[Int32]().unsafe_offset(first),
                            b.unsafe_offset(first), n, _whole(p, 1), u - first)


@always_inline
def _spin(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Row i of V: the orthonormal polynomials at node i, by their length."""
    var n = _whole(p, 0)
    var one = p.unsafe_offset(1)
    var two = p.unsafe_offset(1 + n)
    var x = a[unsafe_offset=i]
    var to = d0.unsafe_offset(i * n)
    var below = D64_ZERO
    var here = _SEED
    var root = D64_ZERO
    var total = dmul(here, here)
    to[unsafe_offset=0] = here
    for k in range(n - 1):  # small-loop(the degrees below n: a chain)
        var next = dsqrt(two[unsafe_offset=k + 1])
        var fresh = ddiv(dsub(dmul(dsub(x, one[unsafe_offset=k]), here), dmul(root, below)), next)
        below = here
        here = fresh
        root = next
        total = dadd(total, dmul(here, here))
        to[unsafe_offset=k + 1] = here
    var length = dsqrt(total)
    for k in range(n):  # small-loop(the same degrees)
        to[unsafe_offset=k] = ddiv(to[unsafe_offset=k], length)


@always_inline
def _spin_turn(u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """H_mk = sum over the nodes i of G_mi v_ik."""
    var n = _whole(p, 0)
    var m = u // n
    var k = u - m * n
    var total = D64_ZERO
    for i in range(n):  # small-loop(the nodes of one rule)
        var pull = c[unsafe_offset=i]
        if i != m:
            var both = dmul(D64_TWO, dmul(a[unsafe_offset=i * n], a[unsafe_offset=m * n]))
            pull = ddiv(dmul(c[unsafe_offset=n + i], both), dsub(b[unsafe_offset=i], b[unsafe_offset=m]))
        total = dadd(total, dmul(pull, a[unsafe_offset=i * n + k]))
    d0[unsafe_offset=u] = total


@always_inline
def _spin_pull(u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """The gradient in a_u, or in b_(u - n): the entry beside the diagonal is its root, and stands twice in T."""
    var n = _whole(p, 0)
    var k = u if u < n else u - n
    var total = D64_ZERO
    if u == n:  # (b_0 is the law's mass)
        d0[unsafe_offset=u] = D64_ZERO
        return
    for m in range(n):  # small-loop(the nodes of one rule)
        var at = m * n + k
        if u < n:
            total = dadd(total, dmul(a[unsafe_offset=at], b[unsafe_offset=at]))
        else:
            var one = dmul(a[unsafe_offset=at - 1], b[unsafe_offset=at])
            total = dadd(total, dadd(one, dmul(a[unsafe_offset=at], b[unsafe_offset=at - 1])))
    if u >= n:
        total = ddiv(total, dmul(D64_TWO, dsqrt(p[unsafe_offset=1 + n + k])))
    d0[unsafe_offset=u] = total


@always_inline
def _grid_back[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """One run of the sum over the grid's points that hold one node of one variable."""
    var variables = _whole(p, 0)
    var points = _whole(p, 1)
    var runs = _whole(p, 2)
    var sizes = p.unsafe_offset(3)
    var strides = p.unsafe_offset(3 + variables)
    var offsets = p.unsafe_offset(3 + 2 * variables)
    var node = u // runs
    var d = 0
    while d + 1 < variables and _whole(offsets, d + 1) <= node:  # small-loop(the variables)
        d += 1
    var t = node - _whole(offsets, d)
    var size = _whole(sizes, d)
    var stride = _whole(strides, d)
    var first = (u - node * runs) * PC_RUN
    var total = D64_ZERO
    for q in range(first, min(first + PC_RUN, points // size)):  # small-loop(one run of the points)
        var block = q // stride
        var point = (block * size + t) * stride + (q - block * stride)
        var each: D64
        comptime if KIND == 0:
            each = a[unsafe_offset=d * points + point]
        else:
            each = a[unsafe_offset=point]
            for e in range(variables):  # small-loop(the variables)
                if e != d:
                    var s = (point // _whole(strides, e)) % _whole(sizes, e)
                    each = dmul(each, b[unsafe_offset=_whole(offsets, e) + s])
        total = dadd(total, each)
    d0[unsafe_offset=u] = total


@always_inline
def _leja_outward(p: TailsP, k: Int, m: Int) -> Bool:
    """Whether interval k lies between an outermost node and an end at infinity."""
    return (k == 0 and _whole(p, 4) != 0) or (k == m and _whole(p, 5) != 0)


@always_inline
def _leja_places[FIRST: Bool](u: Int, p: TailsP, state: TailsP, d0: TailsP):
    """Place u % LEJA_POINTS of interval u // LEJA_POINTS: between its two ends, in the first round the nodes beside it."""
    var m = _whole(p, 0)
    var k = u // LEJA_POINTS
    var t = u - k * LEJA_POINTS
    var near = state[unsafe_offset=k * LS_LEN + LS_NEAR]
    var far = state[unsafe_offset=k * LS_LEN + LS_FAR]
    comptime if FIRST:
        var ranked = p.unsafe_offset(LEJA_HEAD)
        if _leja_outward(p, k, m):
            var reach = dmul(p[unsafe_offset=1], UInt64(0x3F30000000000000))  # 2^-12
            for _ in range(t):  # small-loop(the places of one interval)
                reach = dmul(D64_TWO, reach)
            d0[unsafe_offset=u] = dsub(ranked[unsafe_offset=0], reach) if k == 0 else dadd(ranked[unsafe_offset=m - 1], reach)
            return
        near = p[unsafe_offset=2] if k == 0 else ranked[unsafe_offset=k - 1]
        far = p[unsafe_offset=3] if k == m else ranked[unsafe_offset=k]
    if t == LEJA_POINTS - 1:
        d0[unsafe_offset=u] = far
    else:
        d0[unsafe_offset=u] = dadd(near, dmul(dsub(far, near), ddiv(dfrom_int(t), dfrom_int(LEJA_POINTS - 1))))


@always_inline
def _leja_best[FIRST: Bool](k: Int, p: TailsP, points: TailsP, values: TailsP, state: TailsP):
    """Interval k's best place and the places beside it, its next ends; what is wrong is kept from the first round it is met in."""
    var m = _whole(p, 0)
    var at = k * LEJA_POINTS
    var own = state.unsafe_offset(k * LS_LEN)
    var round = 0
    var wrong = UInt64(0)
    var outward = False
    comptime if FIRST:
        outward = _leja_outward(p, k, m)
    else:
        round = _whole(own, LS_ROUND) + 1
        wrong = own[unsafe_offset=LS_WRONG]
    var top = 0
    var infinite = False
    for t in range(LEJA_POINTS):  # small-loop(the places of one interval)
        var value = values[unsafe_offset=at + t]
        infinite = infinite or disnan(value) or dgt(value, UInt64(0x7E37E43C8800759C))  # 1e300
        if dgt(value, values[unsafe_offset=at + top]):
            top = t
    if wrong == UInt64(0):
        if infinite:
            wrong = UInt64(1 + 2 * round)
        elif outward and top == LEJA_POINTS - 1:
            wrong = UInt64(2 + 2 * round)
    var near = points[unsafe_offset=at + max(top - 1, 0)]
    if outward and top == 0:
        near = p[unsafe_offset=LEJA_HEAD + (0 if k == 0 else m - 1)]
    own[unsafe_offset=LS_NEAR] = near
    own[unsafe_offset=LS_FAR] = points[unsafe_offset=at + min(top + 1, LEJA_POINTS - 1)]
    own[unsafe_offset=LS_BEST] = points[unsafe_offset=at + top]
    own[unsafe_offset=LS_HEIGHT] = values[unsafe_offset=at + top]
    own[unsafe_offset=LS_ROUND] = UInt64(round)
    own[unsafe_offset=LS_WRONG] = wrong


@always_inline
def _leja[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    var m = _whole(p, 0)
    comptime if KIND == 0:
        var x = a[unsafe_offset=u]
        var total = dmul(D64_HALF, b[unsafe_offset=u])
        for j in range(m):  # small-loop(the nodes of one rule)
            var gap = dabs(dsub(x, p[unsafe_offset=1 + j]))
            total = D64_NEG_INF if deq(gap, D64_ZERO) else dadd(total, dlog(gap))
            if deq(gap, D64_ZERO):
                break
        d0[unsafe_offset=u] = dcanon(total)
    else:
        var nodes = p.unsafe_offset(2)
        var total = D64_ZERO
        for q in range(_whole(p, 1)):  # small-loop(Gauss' nodes)
            var each = b[unsafe_offset=q]
            for j in range(m):  # small-loop(the nodes of one rule)
                if j != u:
                    var over = dsub(nodes[unsafe_offset=u], nodes[unsafe_offset=j])
                    each = dmul(each, ddiv(dsub(a[unsafe_offset=q], nodes[unsafe_offset=j]), over))
            total = dadd(total, each)
        d0[unsafe_offset=u] = dcanon(total)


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
def _chain[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, x: TailsP):
    """The adjoint of one variable's recurrence at one point: with t the gradient in psi_m over r_m, psi_m = ((x - a_(m-1)) psi_(m-1) -
    r_(m-1) psi_(m-2)) / r_m gives a_(m-1) -t psi_(m-1), r_m -t psi_m, r_(m-1) -t psi_(m-2), and the two psi their factors times t."""
    var n = _whole(p, PL_POINTS)
    var most = _whole(p, PL_N)
    var wide = 2 * most + 1 if KIND == 3 else most + 1
    var d = u // n
    var i = u - d * n
    var to = d0.unsafe_offset(u * 2 * wide)
    for m in range(2 * wide):  # small-loop(the degrees of one variable)
        to[unsafe_offset=m] = D64_ZERO
    comptime if KIND == 3:
        for m in range(wide):  # small-loop(as above)
            to[unsafe_offset=m] = b[unsafe_offset=u * wide + m]
    else:
        var outputs = _whole(p, PL_K)
        for j in range(_whole(p, PL_P)):  # small-loop(the polynomials)
            var degree = _degree(p, j, d)
            if degree == 0:
                continue
            var scale = _scales(p)[unsafe_offset=j]
            var pull = D64_ZERO
            comptime if KIND == 0:
                for k in range(outputs):  # small-loop(the outputs)
                    pull = dadd(pull, dmul(c[unsafe_offset=k * n + i], b[unsafe_offset=j * outputs + k]))
                pull = dmul(pull, scale)
            elif KIND == 1:
                pull = dmul(c[unsafe_offset=j * n + i], scale)
            else:
                for k in range(outputs):  # small-loop(the outputs)
                    pull = dadd(pull, dmul(b[unsafe_offset=j * outputs + k], c[unsafe_offset=i * outputs + k]))
                pull = ddiv(pull, scale)
            for e in range(_whole(p, PL_D)):  # small-loop(the variables)
                var beside = _degree(p, j, e)
                if e != d and beside > 0:
                    pull = dmul(pull, a[unsafe_offset=(e * n + i) * wide + beside])
            to[unsafe_offset=degree] = dadd(to[unsafe_offset=degree], pull)
    var one = _recurrence(p, d)
    var two = one.unsafe_offset(2 * most + 2)
    var at = a.unsafe_offset(u * wide)
    var here = x[unsafe_offset=u]
    for back in range(wide - 1):  # small-loop(the degrees of one variable: a chain)
        var m = wide - 1 - back
        var root = two[unsafe_offset=m]
        var whole = to[unsafe_offset=m]
        to[unsafe_offset=m] = D64_ZERO
        if not dgt(root, D64_ZERO):  # (past the points of a law with few of them)
            continue
        var t = ddiv(whole, root)
        to[unsafe_offset=wide + m] = dsub(to[unsafe_offset=wide + m], dmul(t, at[unsafe_offset=m]))
        to[unsafe_offset=m] = dneg(dmul(t, at[unsafe_offset=m - 1]))
        to[unsafe_offset=m - 1] = dadd(to[unsafe_offset=m - 1], dmul(t, dsub(here, one[unsafe_offset=m - 1])))
        if m > 1:
            to[unsafe_offset=wide + m - 1] = dneg(dmul(t, at[unsafe_offset=m - 2]))
            to[unsafe_offset=m - 2] = dsub(to[unsafe_offset=m - 2], dmul(t, two[unsafe_offset=m - 1]))
    to[unsafe_offset=0] = D64_ZERO


@always_inline
def _square_pull[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d1: TailsP) -> D64:
    """The gradient in q of a standardized moment, gamma held: gamma_m over V^1.5 of the third, 2 q_m over V^2 of the fourth."""
    var outputs = _whole(p, PL_K)
    var m = u // outputs
    var k = u - m * outputs
    var variance = d1[unsafe_offset=2 * k + 1]
    comptime if KIND == ST_SKEW:
        if m == 0 or m >= _whole(p, PL_P):
            return D64_ZERO
        return dmul(c[unsafe_offset=k], ddiv(a[unsafe_offset=u], dmul(variance, dsqrt(variance))))
    else:
        comptime assert KIND == ST_KURT, "pce/cells.mojo: unknown standardized moment"
        return dmul(dmul(D64_TWO, c[unsafe_offset=k]), ddiv(b[unsafe_offset=u], dmul(variance, variance)))


@always_inline
def _triple_pull(u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP) -> D64:
    """The gradient in E psi_i psi_j psi_m of variable d: over the polynomials I, J and M of those degrees in d, the gradient in q_M
    times gamma_I gamma_J times the other variables' factors. 0 where the degrees make the mean 0 of every law."""
    var variables = _whole(p, PL_D)
    var outputs = _whole(p, PL_K)
    var many = _whole(p, PL_P)
    var wide = _whole(p, PL_N) + 1
    var deep = 2 * _whole(p, PL_N) + 1
    var third = _products(p)
    var m = u % deep
    var rest = u // deep
    var j = rest % wide
    rest //= wide
    var i = rest % wide
    var d = rest // wide
    var total = D64_ZERO
    if m > i + j or i > j + m or j > i + m:
        return total
    for one in range(1, many):  # small-loop(the polynomials but the constant, whose gamma is 0)
        if _degree(p, one, d) != i:
            continue
        for two in range(1, many):  # small-loop(as above)
            if _degree(p, two, d) != j:
                continue
            for three in range(_whole(p, PL_M)):  # small-loop(the products' polynomials)
                if _whole(third, three * variables + d) != m:
                    continue
                var share = D64_ONE
                for e in range(variables):  # small-loop(the variables)
                    if e != d:
                        var at = ((e * wide + _degree(p, one, e)) * wide + _degree(p, two, e)) * deep + _whole(third, three * variables + e)
                        share = dmul(share, b[unsafe_offset=at])
                if deq(share, D64_ZERO):
                    continue
                var pull = D64_ZERO
                for k in range(outputs):  # small-loop(the outputs)
                    var both = dmul(a[unsafe_offset=one * outputs + k], a[unsafe_offset=two * outputs + k])
                    pull = dadd(pull, dmul(c[unsafe_offset=three * outputs + k], both))
                total = dadd(total, dmul(pull, share))
    return total


@always_inline
def _triple_back[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP) -> D64:
    """The gradient in psi_r at one point of the rule, or in that point's weight, from the one in every E psi_i psi_j psi_m, which is the
    same for (i, j) as for (j, i)."""
    var wide = _whole(p, 1) + 1
    var deep = 2 * _whole(p, 1) + 1
    var place = u if KIND == 1 else u // deep
    var r = 0 if KIND == 1 else u - place * deep
    var at = a.unsafe_offset(place * deep)
    var means = c.unsafe_offset(place // deep * wide * wide * deep)
    var total = D64_ZERO
    comptime if KIND == 1:
        for i in range(wide):  # small-loop(the degrees)
            for j in range(wide):  # small-loop(as above)
                for m in range(deep):  # small-loop(as above)
                    var each = dmul(dmul(at[unsafe_offset=i], at[unsafe_offset=j]), at[unsafe_offset=m])
                    total = dadd(total, dmul(means[unsafe_offset=(i * wide + j) * deep + m], each))
        return total
    else:
        if r < wide:
            for j in range(wide):  # small-loop(the degrees)
                for m in range(deep):  # small-loop(as above)
                    var each = dmul(at[unsafe_offset=j], at[unsafe_offset=m])
                    total = dadd(total, dmul(means[unsafe_offset=(r * wide + j) * deep + m], each))
            total = dmul(D64_TWO, total)
        for i in range(wide):  # small-loop(the degrees)
            for j in range(wide):  # small-loop(as above)
                var each = dmul(at[unsafe_offset=i], at[unsafe_offset=j])
                total = dadd(total, dmul(means[unsafe_offset=(i * wide + j) * deep + r], each))
        return dmul(total, b[unsafe_offset=place])


@always_inline
def _law_sum[KIND: Int](u: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d1: TailsP) -> D64:
    """One run of a sum over the points of a law's gradient (the table of the steps)."""
    var n = _whole(p, 0)
    var runs = _whole(p, 1)
    var row = u // runs
    var first = (u - row * runs) * PC_RUN
    var at = 0
    var which = row
    var loc: D64
    var scale: D64
    comptime if KIND == 0:
        var d = row // 2
        which = row - 2 * d
        at = d * n
        loc = p[unsafe_offset=2 + 2 * d]
        scale = p[unsafe_offset=3 + 2 * d]
    else:
        at = _whole(p, 2)
        loc = p[unsafe_offset=3]
        scale = p[unsafe_offset=4]
    var total = D64_ZERO
    for i in range(first, min(first + PC_RUN, n)):  # small-loop(one run of the points)
        var each = a[unsafe_offset=at + i]
        comptime if KIND == 1:
            if which == 2:
                total = dsub(total, dmul(each, d1[unsafe_offset=i]))
                continue
            each = dmul(each, dmul(p[unsafe_offset=5], c[unsafe_offset=i]))
        if which == 1:
            each = dmul(each, ddiv(dsub(b[unsafe_offset=at + i], loc), scale))
        total = dadd(total, each)
    return total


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
        elif KIND == 3:
            d0[unsafe_offset=u] = _psi(p, a, stride, u // n, u % n)
        elif KIND == 4:
            var outputs = _whole(p, PL_K)
            var k = u // n
            var i = u - k * n
            var total = D64_ZERO
            for j in range(_whole(p, PL_P)):  # small-loop(the polynomials)
                var each = dmul(b[unsafe_offset=j * outputs + k], _scales(p)[unsafe_offset=j])
                total = dadd(total, dmul(each, a[unsafe_offset=j * n + i]))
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
        d0.unsafe_bitcast[Int32]()[unsafe_offset=u] = Int32(u % _whole(p, 0))
    elif CELL == PC_MERGE:
        _merge(u, p, a, b, d0)
    elif CELL == PC_PICK:
        var n = _whole(p, 0)
        var asked = _whole(p, 1)
        var outputs = _whole(p, 2)
        var q = u // outputs
        var k = u - q * outputs
        var low = b[unsafe_offset=k * n + _placed(a, k * n + _whole(p, 3 + q))]
        var high = b[unsafe_offset=k * n + _placed(a, k * n + _whole(p, 3 + asked + q))]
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
            var low = _psi(plan, a, stride, j, _placed(b, k * n + _whole(p, 3 + q)))
            var high = _psi(plan, a, stride, j, _placed(b, k * n + _whole(p, 3 + asked + q)))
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
    elif CELL == PC_LAID:
        d0[unsafe_offset=_whole(p, 0) + u] = a[unsafe_offset=0 if _whole(p, 1) != 0 else u]
    elif CELL == PC_KEYS:
        d0[unsafe_offset=u] = sortable64(a[unsafe_offset=u])
    elif CELL == PC_SPIN:
        _spin(u, p, a, d0)
    elif CELL == PC_SPIN_TURN:
        _spin_turn(u, p, a, b, c, d0)
    elif CELL == PC_SPIN_PULL:
        _spin_pull(u, p, a, b, d0)
    elif CELL == PC_GRID_BACK:
        _grid_back[KIND](u, p, a, b, d0)
    elif CELL == PC_LEJA:
        comptime if KIND == 2 or KIND == 3:
            _leja_places[KIND == 2](u, p, a, d0)
        elif KIND == 4 or KIND == 5:
            _leja_best[KIND == 4](u, p, a, b, d0)
        else:
            _leja[KIND](u, p, a, b, d0)
    elif CELL == PC_CHAIN:
        _chain[KIND](u, p, a, b, c, d0, d1)
    elif CELL == PC_CHAIN_SUM:
        var n = _whole(p, 0)
        var held = _whole(p, 1)
        var runs = _whole(p, 2)
        var row = u // runs
        var first = (u - row * runs) * PC_RUN
        var place = (row // held) * n * held + row % held
        var total = D64_ZERO
        for i in range(first, min(first + PC_RUN, n)):  # small-loop(one run of the points)
            total = dadd(total, a[unsafe_offset=place + i * held])
        d0[unsafe_offset=u] = dcanon(total)
    elif CELL == PC_CHAIN_POINT:
        var wide = _whole(p, 0)
        var total = D64_ZERO
        for m in range(1, wide):  # small-loop(the degrees of one variable)
            total = dsub(total, a[unsafe_offset=u * 2 * wide + m])
        d0[unsafe_offset=u] = dcanon(total)
    elif CELL == PC_OWN_MOMENT:
        var n = _whole(p, PL_POINTS)
        var runs = _whole(p, PL_RUNS)
        var j = u // runs
        var ends = _run_ends(p, u - j * runs)
        var total = D64_ZERO
        for i in range(ends[0], ends[1]):  # small-loop(one run of the points)
            total = dadd(total, dmul(c[unsafe_offset=j * n + i], _psi(p, a, _whole(p, PL_N) + 1, j, i)))
        d0[unsafe_offset=u] = dcanon(dmul(total, _scales(p)[unsafe_offset=j]))
    elif CELL == PC_NORM_PULL:
        var scale = _scales(p)[unsafe_offset=u]
        var total = D64_ZERO
        comptime if KIND == 0:
            var outputs = _whole(p, PL_K)
            for k in range(outputs):  # small-loop(the outputs)
                total = dadd(total, dmul(a[unsafe_offset=u * outputs + k], b[unsafe_offset=u * outputs + k]))
        elif KIND == 1:
            total = a[unsafe_offset=u * _whole(p, PL_K) + u]
        else:
            total = a[unsafe_offset=u]
        d0[unsafe_offset=u] = dcanon(ddiv(total, dmul(D64_TWO, dmul(scale, scale))))
    elif CELL == PC_PICK_SPREAD:
        var n = _whole(p, 0)
        var asked = _whole(p, 1)
        var outputs = _whole(p, 2)
        var k = u // n
        var i = u - k * n
        var total = D64_ZERO
        for q in range(asked):  # small-loop(the percentiles)
            var share = p[unsafe_offset=3 + 2 * asked + q]
            var each = c[unsafe_offset=q * outputs + k]
            if _placed(a, k * n + _whole(p, 3 + q)) == i:
                total = dadd(total, dmul(dsub(D64_ONE, share), each))
            if _placed(a, k * n + _whole(p, 3 + asked + q)) == i:
                total = dadd(total, dmul(share, each))
        d0[unsafe_offset=u] = total
    elif CELL == PC_SQUARE_PULL:
        d0[unsafe_offset=u] = _square_pull[KIND](u, p, a, b, c, d1)
    elif CELL == PC_TRIPLE_PULL:
        d0[unsafe_offset=u] = _triple_pull(u, p, a, b, c)
    elif CELL == PC_TRIPLE_BACK:
        d0[unsafe_offset=u] = dcanon(_triple_back[KIND](u, p, a, b, c))
    elif CELL == PC_LAW_SUM:
        d0[unsafe_offset=u] = dcanon(_law_sum[KIND](u, p, a, b, c, d1))
    elif CELL == PC_LOWER_SUM:
        var variables = _whole(p, 0)
        var n = _whole(p, 1)
        var runs = _whole(p, 2)
        var row = u // runs
        var first = (u - row * runs) * PC_RUN
        var d = row // variables
        var e = row - d * variables
        var total = D64_ZERO
        if e <= d:
            for i in range(first, min(first + PC_RUN, n)):  # small-loop(one run of the points)
                total = dadd(total, dmul(a[unsafe_offset=d * n + i], b[unsafe_offset=e * n + i]))
        d0[unsafe_offset=u] = dcanon(total)
    else:
        comptime assert CELL == PC_RATIO, "pce/cells.mojo: unknown step"
        d0[unsafe_offset=u] = dcanon(ddiv(dmul(a[unsafe_offset=u], b[unsafe_offset=u]), c[unsafe_offset=u]))


struct PceCells(CellBody):
    """`pce_cell` as the body that core/cell_call.mojo `CellCall` runs."""

    @staticmethod
    @always_inline
    def cell[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
        pce_cell[CELL, KIND](i, p, a, b, c, d0, d1)
