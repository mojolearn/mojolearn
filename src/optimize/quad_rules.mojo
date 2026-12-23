# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The quadrature rules as words (lane w751; the layouts: optimize/quad_words.mojo): Gauss-Kronrod of 15 and 21 nodes
(QUADPACK's qk15 and qk21; the odd nodes are the Gauss rule's), the trapezoid of quad_vec, and the Genz-Malik rule of
degree 7 with its degree 5 (A. C. Genz and A. A. Malik, "Remarks on algorithm 006", J. Comput. Appl. Math. 6, 1980).
The Gauss-Legendre rule of any n is computed on the column (core/special_orth_d64.mojo `sx_nodes_legendre`).

The Newton-Cotes weights: Boole's table of the closed rules up to 14 intervals as scipy keeps it (rationals), and the
weights of unequal positions from their moments. Host, once a call; no state."""
from checks.numerics import identical_exp64, identical_log64, identical_mul64
from core.d64_words import dsqrt64, dw
from optimize.quad_words import QR_PRODUCT, QR_TABLE

#: The most nodes of a rule written out: the Genz-Malik rule of 20 dimensions, or a product of 21^5.
comptime QUAD_MOST_NODES = 16777216


struct QuadRule(Movable):
    """A rule: its layout (QR_*), its nodes n in d dimensions, the nodes n1 of one factor, and its words."""

    var kind: Int
    var n: Int
    var n1: Int
    var d: Int
    var words: List[UInt64]

    def __init__(out self, kind: Int, n: Int, n1: Int, d: Int, var words: List[UInt64]):
        self.kind = kind
        self.n = n
        self.n1 = n1
        self.d = d
        self.words = words^


def gk_half(n: Int) -> List[Float64]:
    """The Gauss-Kronrod rule's nodes from the outermost to 0, then their weights, then the Gauss rule's weights (0 at a
    node it has not)."""
    if n == 15:
        return [
            0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
            0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
            0.586087235467691130294144838258730, 0.405845151377397166906606412076961,
            0.207784955007898467600689403773245, 0.0,
            0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
            0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
            0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
            0.204432940075298892414161999234649, 0.209482141084727828012999174891714,
            0.0, 0.129484966168869693270611432679082, 0.0, 0.279705391489276667901467771423780, 0.0,
            0.381830050505118944950369775488975, 0.0, 0.417959183673469387755102040816327,
        ]
    return [
        0.995657163025808080735527280689003, 0.973906528517171720077964012084452,
        0.930157491355708226001207180059508, 0.865063366688984510732096688423493,
        0.780817726586416897063717578345042, 0.679409568299024406234327365114874,
        0.562757134668604683339000099272694, 0.433395394129247190799265943165784,
        0.294392862701460198131126603103866, 0.148874338981631210884826001129720, 0.0,
        0.011694638867371874278064396062192, 0.032558162307964727478818972459390,
        0.054755896574351996031381300244580, 0.075039674810919952767043140916190,
        0.093125454583697605535065465083366, 0.109387158802297641899210590325805,
        0.123491976262065851077958109831074, 0.134709217311473325928054001771707,
        0.142775938577060080797094273138717, 0.147739104901338491374841515972068,
        0.149445554002916905664936468389821,
        0.0, 0.066671344308688137593568809893332, 0.0, 0.149451349150580593145776339657697, 0.0,
        0.219086362515982043995534934228163, 0.0, 0.269266719309996355091226921569469, 0.0,
        0.295524224714752870173892994651338, 0.0,
    ]


def gk_rule(n: Int, d: Int) raises -> QuadRule:
    """The Gauss-Kronrod rule of n nodes (15 or 21), or its product in d dimensions: the nodes from 1 to -1."""
    var half = gk_half(n)
    var m = n // 2 + 1
    var words = List[UInt64](capacity=3 * n)
    for part in range(3):  # small-loop(the nodes, the weights, the lower weights)
        for j in range(n):  # small-loop(the 15 or 21 nodes)
            if j < m:
                words.append(dw(half[part * m + j]))
            else:
                var v = half[part * m + (n - 1 - j)]
                words.append(dw(-v if part == 0 else v))
    if d == 1:
        return QuadRule(QR_TABLE, n, n, 1, words^)
    var nodes = 1
    for _ in range(d):  # small-loop(the dimensions)
        nodes *= n
        if nodes > QUAD_MOST_NODES:
            raise Error("ValueError: mojolearn.integrate.cubature: the product of the " + String(n) + "-node rule in "
                        + String(d) + " dimensions has more than " + String(QUAD_MOST_NODES) + " nodes: use "
                        + "rule='genz-malik'")
    return QuadRule(QR_PRODUCT, nodes, n, d, words^)


def trapezoid_rule() -> QuadRule:
    """quad_vec's 'trapezoid' on an interval: the middle and the ends by two panels, the ends alone the lower rule."""
    var words: List[UInt64] = [dw(-1.0), dw(0.0), dw(1.0), dw(0.5), dw(1.0), dw(0.5), dw(1.0), dw(0.0), dw(1.0)]
    return QuadRule(QR_TABLE, 3, 3, 1, words^)


def genz_malik_rule(d: Int) raises -> QuadRule:
    """scipy's `GenzMalikCubature`: the centre, two points an axis at sqrt(9/70) and at sqrt(9/10), four a pair of axes at
    sqrt(9/10), and the 2^d corners at sqrt(9/19), which the rule of degree 5 has not."""
    if d < 2:
        raise Error("ValueError: Genz-Malik cubature is only defined for ndim >= 2")
    if d > 20:
        raise Error("ValueError: mojolearn.integrate.cubature: rule='genz-malik' takes at most 20 dimensions, got "
                    + String(d))
    var l2 = dsqrt64(9.0 / 70.0)
    var l4 = dsqrt64(9.0 / 10.0)
    var l5 = dsqrt64(9.0 / 19.0)
    var corners = 1 << d
    var n = 1 + 2 * (d + 1) * d + corners
    var x = List[Float64](length=n * d, fill=0.0)
    var high = List[Float64](length=n, fill=0.0)
    var low = List[Float64](length=n, fill=0.0)
    var dd = Float64(d)
    var volume = Float64(corners)
    high[0] = identical_mul64(volume, 12824.0 - 9120.0 * dd + 400.0 * dd * dd) / 19683.0
    low[0] = identical_mul64(volume, 729.0 - 950.0 * dd + 50.0 * dd * dd) / 729.0
    var j = 1
    for ring in range(2):  # small-loop(the two distances on an axis)
        for i in range(d):  # small-loop(the axes)
            for side in range(2):  # small-loop(the two sides)
                var at = l2 if ring == 0 else l4
                x[j * d + i] = at if side == 0 else -at
                if ring == 0:
                    high[j] = identical_mul64(volume, 980.0) / 6561.0
                    low[j] = identical_mul64(volume, 245.0) / 486.0
                else:
                    high[j] = identical_mul64(volume, 1820.0 - 400.0 * dd) / 19683.0
                    low[j] = identical_mul64(volume, 265.0 - 100.0 * dd) / 1458.0
                j += 1
    for i in range(d):  # small-loop(the pairs of axes)
        for k in range(i + 1, d):  # small-loop(the pairs of axes)
            for sides in range(4):  # small-loop(their four corners)
                x[j * d + i] = l4 if sides < 2 else -l4
                x[j * d + k] = l4 if sides % 2 == 0 else -l4
                high[j] = identical_mul64(volume, 200.0) / 19683.0
                low[j] = identical_mul64(volume, 25.0) / 729.0
                j += 1
    for c in range(corners):  # driver-loop: over the rule's corners (its table, once a call)
        for i in range(d):  # small-loop(the axes)
            x[j * d + i] = l5 if ((c >> i) & 1) == 0 else -l5
        high[j] = 6859.0 / 19683.0
        j += 1
    var words = List[UInt64](capacity=n * (d + 2))
    for k in range(n * d):  # driver-loop: over the rule's nodes (its table, once a call)
        words.append(dw(x[k]))
    for k in range(n):  # driver-loop: over the rule's weights
        words.append(dw(high[k]))
    for k in range(n):  # driver-loop: over the rule's weights
        words.append(dw(low[k]))
    return QuadRule(QR_TABLE, n, n, d, words^)


# ---------------------------------------------------------------- Newton-Cotes


def _cotes_row(n: Int) -> List[Int]:
    """The rule of n equal intervals, 1 <= n <= 14: a numerator, a denominator, the error's two, then the integers of the
    first half of the weights, the middle one included."""
    if n == 1:
        return [1, 2, -1, 12, 1]
    if n == 2:
        return [1, 3, -1, 90, 1, 4]
    if n == 3:
        return [3, 8, -3, 80, 1, 3]
    if n == 4:
        return [2, 45, -8, 945, 7, 32, 12]
    if n == 5:
        return [5, 288, -275, 12096, 19, 75, 50]
    if n == 6:
        return [1, 140, -9, 1400, 41, 216, 27, 272]
    if n == 7:
        return [7, 17280, -8183, 518400, 751, 3577, 1323, 2989]
    if n == 8:
        return [4, 14175, -2368, 467775, 989, 5888, -928, 10496, -4540]
    if n == 9:
        return [9, 89600, -4671, 394240, 2857, 15741, 1080, 19344, 5778]
    if n == 10:
        return [5, 299376, -673175, 163459296, 16067, 106300, -48525, 272400, -260550, 427368]
    if n == 11:
        return [11, 87091200, -2224234463, 237758976000, 2171465, 13486539, -3237113, 25226685, -9595542, 15493566]
    if n == 12:
        return [1, 5255250, -3012, 875875, 1364651, 9903168, -7587864, 35725120, -51491295, 87516288, -87797136]
    if n == 13:
        return [13, 402361344000, -2639651053, 344881152000, 8181904909, 56280729661, -31268252574, 156074417954,
                -151659573325, 206683437987, -43111992612]
    return [7, 2501928000, -3740727473, 1275983280000, 90241897, 710986864, -770720657, 3501442784, -6625093363,
            12630121616, -16802270373, 19534438464]


def _power(x: Float64, k: Int) -> Float64:
    """x^k by repeated products, k >= 0."""
    var v = Float64(1.0)
    for _ in range(k):  # small-loop(the rule's order)
        v = identical_mul64(v, x)
    return v


def _solve(var m: List[Float64], var b: List[Float64], n: Int) raises -> List[Float64]:
    """m x = b by elimination with row pivoting, then two steps of refinement."""
    var kept = m.copy()
    var goal = b.copy()
    var order = List[Int](capacity=n)
    for k in range(n):  # small-loop(the rule's order)
        var top = k
        for i in range(k + 1, n):  # small-loop(the rule's order)
            if abs(m[i * n + k]) > abs(m[top * n + k]):
                top = i
        order.append(top)
        if m[top * n + k] == 0.0:
            raise Error("ValueError: mojolearn.integrate.newton_cotes: two sample positions are the same")
        if top != k:
            for j in range(n):  # small-loop(the rule's order)
                var held = m[k * n + j]
                m[k * n + j] = m[top * n + j]
                m[top * n + j] = held
        for i in range(k + 1, n):  # small-loop(the rule's order)
            m[i * n + k] = m[i * n + k] / m[k * n + k]
            for j in range(k + 1, n):  # small-loop(the rule's order)
                m[i * n + j] -= identical_mul64(m[i * n + k], m[k * n + j])
    var x = List[Float64](length=n, fill=0.0)
    for turn in range(3):  # small-loop(the solve, then two refinements)
        if turn > 0:
            for i in range(n):  # small-loop(the rule's order: the residual)
                var r = goal[i]
                for j in range(n):  # small-loop(the rule's order)
                    r -= identical_mul64(kept[i * n + j], x[j])
                b[i] = r
        for k in range(n):  # small-loop(the rule's order: the rows' exchanges, as they were made)
            var held = b[order[k]]
            b[order[k]] = b[k]
            b[k] = held
        for i in range(n):  # small-loop(the rule's order: forward)
            for j in range(i):  # small-loop(the rule's order)
                b[i] -= identical_mul64(m[i * n + j], b[j])
        var i = n - 1
        while i >= 0:  # small-loop(the rule's order: backward)
            for j in range(i + 1, n):  # small-loop(the rule's order)
                b[i] -= identical_mul64(m[i * n + j], b[j])
            b[i] = b[i] / m[i * n + i]
            i -= 1
        for k in range(n):  # small-loop(the rule's order)
            x[k] += b[k]
    return x^


def newton_cotes_weights(var rn: List[Float64], equal_in: Bool, mut weights: List[Float64]) raises -> Float64:
    """scipy's `newton_cotes` for the N + 1 positions rn: the weights, and the error's coefficient. The weights of
    unequal positions solve the moments of the powers of 2 r / N - 1 (scipy inverts that matrix by Newton's steps)."""
    var n = len(rn) - 1
    var equal = equal_in
    if not equal:
        equal = True
        for i in range(n):  # small-loop(the positions)
            equal = equal and rn[i + 1] - rn[i] == 1.0
    else:
        for i in range(n + 1):  # small-loop(the positions)
            rn[i] = Float64(i)
    if equal and n >= 1 and n <= 14:
        var row = _cotes_row(n)
        for i in range(n + 1):  # small-loop(the weights)
            weights.append(Float64(row[0] * row[4 + min(i, n - i)]) / Float64(row[1]))
        return Float64(row[2]) / Float64(row[3])
    if rn[0] != 0.0 or rn[n] != Float64(n):
        raise Error("ValueError: The sample positions must start at 0 and end at N")
    var size = n + 1
    var m = List[Float64](capacity=size * size)
    var b = List[Float64](capacity=size)
    for k in range(size):  # small-loop(the powers)
        for i in range(size):  # small-loop(the positions)
            m.append(_power(identical_mul64(2.0, rn[i]) / Float64(n) - 1.0, k))
        b.append(Float64(n) / Float64(k + 1) if k % 2 == 0 else 0.0)
    weights = _solve(m^, b^, size)
    var even = n % 2 == 0 and equal
    var power = n + 2 if even else n + 1
    var bn = Float64(n) / Float64(n + 3 if even else n + 2)
    for i in range(size):  # small-loop(the positions)
        bn -= identical_mul64(_power(rn[i] / Float64(n), power), weights[i])
    var log_factor = identical_mul64(Float64(power), identical_log64(Float64(n)))
    for k in range(2, power + 1):  # small-loop(the factorial's logarithm)
        log_factor -= identical_log64(Float64(k))
    return identical_mul64(bn, identical_exp64(log_factor))
