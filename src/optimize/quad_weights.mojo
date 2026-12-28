# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""quad's weighted integrands (lane w751; QUADPACK's qc25c, qc25s, qc25f, qmomo and qk15w): the rule each interval takes
and its words, a factor of f's value, a weight and a lower weight a node (optimize/quad_words.mojo QR_CELL).

An interval that holds the pole of 1 / (x - c), that ends where an algebraic or logarithmic factor is singular, or over
which cos(omega x) turns by more than 4 radians, takes the modified Clenshaw-Curtis rule: f, times what is smooth of the
weight, is a Chebyshev series through the 25 points cos(j pi / 24), integrated against the rest by its moments; the 13
points of even j give the lower rule. The series is linear in f's values, so the whole is one weight a node, and the
error is the difference of the two rules. (qc25f adds the differences of its cosine and sine parts without their signs,
which needs two sums a node; one weight a node sees the difference of the whole.) Any other interval takes the 15 node
Gauss-Kronrod rule of f times the weight.

THE MOMENTS OF AN OSCILLATION, the integrals over [-1, 1] of T_k(t) cos(w t) for an even k and T_k(t) sin(w t) for an odd
one (the others are 0): for w > 24 by their recurrence upward in k, which is stable while k < w; else by the 64 node
Gauss-Legendre rule, exact to rounding there (a polynomial of degree 24 times a function whose Chebyshev coefficients of
degree 65 and more are under 1e-17 for w <= 24, against a rule exact to degree 127). They depend on w alone, half an
interval's width times omega, so each width's are made once a call (qawo's chebmo).

Host: a table of at most 25 nodes an interval, float64, every product pinned; no value of f is read here."""
from checks.numerics import identical_log64, identical_pow64
from core.d64_math import dcospi, dsinpi
from core.d64_words import dv, dw
from core.host_parallel import host_parallelize
from optimize.quad_rules import gk_half
from optimize.quadpack import qp_mul

comptime WEIGHT_NONE = 0
comptime WEIGHT_ALG = 1        # (x - a)^alpha (b - x)^beta
comptime WEIGHT_ALG_LOGA = 2   # times log(x - a)
comptime WEIGHT_ALG_LOGB = 3   # times log(b - x)
comptime WEIGHT_ALG_LOG = 4    # times both
comptime WEIGHT_CAUCHY = 5     # 1 / (x - c)
comptime WEIGHT_COS = 6        # cos(omega x), omega >= 0 (the driver takes the sign of a negative one out)
comptime WEIGHT_SIN = 7

comptime CC_NODES = 25
comptime GK_NODES = 15
#: the nodes of the rule that makes the moments of an oscillation
comptime WAVE_NODES = 64
comptime _PI = Float64(3.141592653589793)
comptime _INF = Float64(1.7976931348623157e308)  # above it: infinite
#: the most places of a list of quad's infodict that maxp1 or limlst may ask for
comptime _MOST_PLACES = 1000000


def _cosine(x: Float64) -> Float64:
    return dv(dcospi(dw(x / _PI)))


def _sine(x: Float64) -> Float64:
    return dv(dsinpi(dw(x / _PI)))


@fieldwise_init
struct QuadWeight(ImplicitlyCopyable, Movable):
    """The weight of a call: its kind, the range it is of, and wvar (c, or alpha and beta, or omega)."""

    var kind: Int
    var a: Float64
    var b: Float64
    var p: Float64
    var q: Float64

    def wave(self) -> Bool:
        return self.kind == WEIGHT_COS or self.kind == WEIGHT_SIN

    def left(self) -> Bool:
        """The weight is singular, or not smooth, at a."""
        return self.p != 0.0 or self.kind == WEIGHT_ALG_LOGA or self.kind == WEIGHT_ALG_LOG

    def right(self) -> Bool:
        return self.q != 0.0 or self.kind == WEIGHT_ALG_LOGB or self.kind == WEIGHT_ALG_LOG

    def nodes(self, lo: Float64, hi: Float64) -> Int:
        """The rule of [lo, hi]: 25 Clenshaw-Curtis nodes or 15 Gauss-Kronrod ones."""
        if self.wave():
            return CC_NODES if qp_mul(self.p, qp_mul(0.5, hi - lo)) > 2.0 else GK_NODES
        if self.kind == WEIGHT_CAUCHY:
            return CC_NODES if abs(self._pole(lo, hi)) < 1.1 else GK_NODES
        return CC_NODES if (lo == self.a and self.left()) or (hi == self.b and self.right()) else GK_NODES

    def _pole(self, lo: Float64, hi: Float64) -> Float64:
        return (qp_mul(2.0, self.p) - hi - lo) / (hi - lo)


def cc_cosines() -> List[Float64]:
    """cos(j pi / 24) for j = 0 .. 47, one period."""
    var table: List[Float64] = [
        1.0, 0.9914448613738104111, 0.9659258262890682867, 0.9238795325112867561, 0.8660254037844386468,
        0.7933533402912351646, 0.7071067811865475244, 0.6087614290087206394, 0.5, 0.3826834323650897717,
        0.2588190451025207624, 0.1305261922200515916, 0.0,
    ]
    for j in range(13, 25):  # small-loop(the second quarter)
        table.append(-table[24 - j])
    for j in range(25, 48):  # small-loop(the second half)
        table.append(table[48 - j])
    return table^


def cc_nodes() -> List[UInt64]:
    var cosines = cc_cosines()
    var words = List[UInt64](capacity=CC_NODES)
    for j in range(CC_NODES):  # small-loop(the 25 nodes)
        words.append(dw(cosines[j]))
    return words^


def gk_nodes() -> List[UInt64]:
    """The 15 nodes as `gk_rule` orders them."""
    var half = gk_half(GK_NODES)
    var words = List[UInt64](capacity=GK_NODES)
    for j in range(GK_NODES):  # small-loop(the 15 nodes)
        words.append(dw(half[j] if j < 8 else -half[14 - j]))
    return words^


def _series_weights(cosines: List[Float64], moments: List[Float64], step: Int) -> List[Float64]:
    """The weights of the points cos(j pi / 24), j a multiple of `step`, for the Chebyshev series through them and the
    moments of T_k."""
    var degree = 24 // step
    var weights = List[Float64](length=CC_NODES, fill=0.0)
    for i in range(degree + 1):  # small-loop(the points)
        var total = Float64(0.0)
        for k in range(degree + 1):  # small-loop(the polynomials)
            var term = qp_mul(cosines[(i * k * step) % 48], moments[k])
            total += term if k > 0 and k < degree else qp_mul(0.5, term)
        total = qp_mul(total, 2.0) / Float64(degree)
        weights[i * step] = total if i > 0 and i < degree else qp_mul(0.5, total)
    return weights^


def _pole_moments(pole: Float64) -> List[Float64]:
    """The integrals of T_k(t) / (t - pole) over [-1, 1] (principal values), by their recurrence."""
    var m: List[Float64] = [identical_log64(abs((1.0 - pole) / (1.0 + pole)))]
    m.append(2.0 + qp_mul(pole, m[0]))
    for k in range(2, CC_NODES):  # small-loop(the polynomials)
        var next = qp_mul(qp_mul(2.0, pole), m[k - 1]) - m[k - 2]
        if k % 2 == 1:
            next -= 4.0 / Float64((k - 1) * (k - 1) - 1)
        m.append(next)
    return m^


def _end_moments(alpha: Float64, half: Float64, logarithm: Bool, mirrored: Bool) -> List[Float64]:
    """The integrals over [-1, 1] of (h (1 + t))^alpha T_k(t) h, times log(h (1 + t)) when asked; `mirrored`: of
    1 - t."""
    var a1 = alpha + 1.0
    var a2 = alpha + 2.0
    var two = identical_pow64(2.0, a1)
    var plain: List[Float64] = [two / a1]
    plain.append(qp_mul(plain[0], alpha) / a2)
    var logs: List[Float64] = [-plain[0] / a1]
    logs.append(-qp_mul(2.0, two) / qp_mul(a2, a2) - logs[0])
    for k in range(2, CC_NODES):  # small-loop(the polynomials)
        var kf = Float64(k)
        var grow = qp_mul(kf, kf - a2)
        var under = qp_mul(kf - 1.0, kf + a1)
        plain.append(-(two + qp_mul(grow, plain[k - 1])) / under)
        logs.append(-(qp_mul(grow, logs[k - 1]) - qp_mul(kf, plain[k - 1]) + qp_mul(kf - 1.0, plain[k])) / under)
    var scale = identical_pow64(half, a1)
    var width = identical_log64(qp_mul(2.0, half)) if logarithm else 1.0
    var m = List[Float64](capacity=CC_NODES)
    for k in range(CC_NODES):  # small-loop(the polynomials)
        var v = qp_mul(width, plain[k])
        if logarithm:
            v += logs[k]
        v = qp_mul(scale, v)
        m.append(-v if mirrored and k % 2 == 1 else v)
    return m^


struct WaveMoments(Copyable, Movable):
    """The moments of the oscillations met so far (module note), 25 a width: `nodes` is the 64 node Gauss-Legendre rule,
    its nodes ascending, then its weights; none for a weight that does not oscillate."""

    var nodes: List[Float64]
    var turns: List[Float64]  # w of each row
    var rows: List[Float64]

    def __init__(out self, var nodes: List[Float64]):
        self.nodes = nodes^
        self.turns = List[Float64]()
        self.rows = List[Float64]()

    def row(mut self, turn: Float64) -> Int:
        """Where the 25 moments of w = `turn` begin among `rows`; made at the first call for it. Intervals halved as often
        differ in width by the rounding of their ends: 1e-12 of a radian moves no moment by more than that."""
        for k in range(len(self.turns)):  # small-loop(the widths met: log2 of the shortest interval)
            if abs(self.turns[k] - turn) <= 1e-12:
                return CC_NODES * k
        var at = len(self.rows)
        self.turns.append(turn)
        if turn > 24.0:
            var c = _cosine(turn)
            var s = _sine(turn)
            self.rows.append(qp_mul(2.0, s) / turn)
            self.rows.append(qp_mul(2.0, s - qp_mul(turn, c)) / qp_mul(turn, turn))
            var third = self.rows[at] + qp_mul(8.0, c) / qp_mul(turn, turn)
            self.rows.append(third - qp_mul(8.0, s) / qp_mul(turn, turn) / turn)
            for k in range(2, CC_NODES - 1):  # small-loop(the polynomials: k + 1 from k and k - 1)
                var below = qp_mul(Float64(k + 1), self.rows[at + k - 1]) / Float64(k - 1)
                var here = qp_mul(Float64(2 * (k + 1)), self.rows[at + k]) / turn
                if k % 2 == 0:
                    self.rows.append(below + here + qp_mul(4.0, c) / turn / Float64(k - 1))
                else:
                    self.rows.append(below - here - qp_mul(4.0, s) / turn / Float64(k - 1))
            return at
        for _ in range(CC_NODES):  # small-loop(the polynomials)
            self.rows.append(0.0)
        for i in range(WAVE_NODES // 2, WAVE_NODES):  # small-loop(the nodes above 0: every product is even)
            var t = self.nodes[i]
            var twice = qp_mul(2.0, self.nodes[WAVE_NODES + i])
            var c = qp_mul(twice, _cosine(qp_mul(turn, t)))
            var s = qp_mul(twice, _sine(qp_mul(turn, t)))
            var below = Float64(1.0)
            var here = t
            self.rows[at] += c
            self.rows[at + 1] += qp_mul(s, t)
            for k in range(2, CC_NODES):  # small-loop(the polynomials, by their recurrence)
                var next = qp_mul(qp_mul(2.0, t), here) - below
                below = here
                here = next
                self.rows[at + k] += qp_mul(c if k % 2 == 0 else s, next)
        return at


def _wave_moments(weight: QuadWeight, centre: Float64, half: Float64, waves: WaveMoments, at: Int) -> List[Float64]:
    """The integrals of h T_k(t) cos(omega (centre + h t)), or of the sine: the cosine and the sine of a sum. `at`: where the
    width's moments begin (`quad_wave_row`)."""
    var c = qp_mul(half, _cosine(qp_mul(weight.p, centre)))
    var s = qp_mul(half, _sine(qp_mul(weight.p, centre)))
    var even = c if weight.kind == WEIGHT_COS else s
    var odd = -s if weight.kind == WEIGHT_COS else c
    var m = List[Float64](capacity=CC_NODES)
    for k in range(CC_NODES):  # small-loop(the polynomials)
        m.append(qp_mul(even if k % 2 == 0 else odd, waves.rows[at + k]))
    return m^


def quad_wave_row(weight: QuadWeight, lo: Float64, hi: Float64, mut waves: WaveMoments) -> Int:
    """Where the moments of the interval's width stand in `waves`, made if it is the first of it; 0 where its rule takes none."""
    if not weight.wave() or weight.nodes(lo, hi) != CC_NODES:
        return 0
    return waves.row(qp_mul(weight.p, qp_mul(0.5, hi - lo)))


def quad_weight_words(weight: QuadWeight, lo: Float64, hi: Float64, mut waves: WaveMoments) -> List[UInt64]:
    """The words of the interval [lo, hi]: the factors, the weights and the lower weights of its rule's nodes."""
    var at = quad_wave_row(weight, lo, hi, waves)
    return _interval_words(weight, lo, hi, waves, at)


def quad_weight_block(weights: List[QuadWeight], ends: List[Float64], rows: List[Int], waves: WaveMoments,
                      n: Int) raises -> List[UInt64]:
    """`quad_weight_words` of many intervals of one rule of n nodes, one after another, made side by side across the host's
    cores: interval i is [ends[2 i], ends[2 i + 1]], of the weight weights[i], and its row is rows[i] (`quad_wave_row`)."""
    var count = len(weights)
    var words = List[UInt64](length=3 * n * count, fill=UInt64(0))

    def interval(i: Int) {mut words, imm weights, imm ends, imm rows, imm waves, imm n}:
        var own = _interval_words(weights[i], ends[2 * i], ends[2 * i + 1], waves, rows[i])
        for k in range(3 * n):  # small-loop(the rule's words)
            words[3 * n * i + k] = own[k]

    host_parallelize(interval, count, count * 6000)
    return words^


def _interval_words(weight: QuadWeight, lo: Float64, hi: Float64, waves: WaveMoments, at: Int) -> List[UInt64]:
    """`quad_weight_words`; at: `quad_wave_row`'s answer."""
    var n = weight.nodes(lo, hi)
    var centre = qp_mul(0.5, lo + hi)
    var half = qp_mul(0.5, hi - lo)
    var factor = List[Float64](length=n, fill=1.0)
    var high: List[Float64]
    var low: List[Float64]
    var nodes: List[Float64]
    var at_left = False
    var at_right = False
    if n == CC_NODES:
        nodes = cc_cosines()
        var moments: List[Float64]
        if weight.wave():
            moments = _wave_moments(weight, centre, half, waves, at)
        elif weight.kind == WEIGHT_CAUCHY:
            moments = _pole_moments(weight._pole(lo, hi))
        elif lo == weight.a and weight.left():
            at_left = True
            moments = _end_moments(weight.p, half, weight.kind == WEIGHT_ALG_LOGA or weight.kind == WEIGHT_ALG_LOG,
                                   False)
        else:
            at_right = True
            moments = _end_moments(weight.q, half, weight.kind == WEIGHT_ALG_LOGB or weight.kind == WEIGHT_ALG_LOG,
                                   True)
        high = _series_weights(nodes, moments, 1)
        low = _series_weights(nodes, moments, 2)
    else:
        var table = gk_half(GK_NODES)
        nodes = List[Float64](capacity=n)
        high = List[Float64](capacity=n)
        low = List[Float64](capacity=n)
        for j in range(n):  # small-loop(the 15 nodes)
            nodes.append(table[j] if j < 8 else -table[14 - j])
            high.append(table[8 + min(j, 14 - j)])
            low.append(table[16 + min(j, 14 - j)])
    # (the moments hold the whole of a pole's or an oscillation's weight)
    if n == GK_NODES or not (weight.wave() or weight.kind == WEIGHT_CAUCHY):
        for j in range(n):  # small-loop(the nodes)
            var x = centre + qp_mul(half, nodes[j])
            if weight.kind == WEIGHT_CAUCHY:
                factor[j] = 1.0 / (x - weight.p)
                continue
            if weight.wave():
                factor[j] = _cosine(qp_mul(weight.p, x)) if weight.kind == WEIGHT_COS else _sine(qp_mul(weight.p, x))
                continue
            var v = Float64(1.0)
            if not at_left:
                v = identical_pow64(x - weight.a, weight.p)
                if weight.kind == WEIGHT_ALG_LOGA or weight.kind == WEIGHT_ALG_LOG:
                    v = qp_mul(v, identical_log64(x - weight.a))
            if not at_right:
                v = qp_mul(v, identical_pow64(weight.b - x, weight.q))
                if weight.kind == WEIGHT_ALG_LOGB or weight.kind == WEIGHT_ALG_LOG:
                    v = qp_mul(v, identical_log64(weight.b - x))
            factor[j] = v
    var words = List[UInt64](capacity=3 * n)
    for j in range(n):  # small-loop(the nodes)
        words.append(dw(factor[j]))
    for j in range(n):  # small-loop(the nodes)
        words.append(dw(high[j]))
    for j in range(n):  # small-loop(the nodes)
        words.append(dw(low[j]))
    return words^


def quad_weight_checks(where: String, weight: Int, wvar: List[Float64], lo: Float64, hi: Float64, eps_abs: Float64,
                       limit: Int, maxp1: Int, limlst: Int) raises:
    """scipy's refusals of a weight's numbers and range."""
    var low = min(lo, hi)
    var high = max(lo, hi)
    var wave = weight == WEIGHT_COS or weight == WEIGHT_SIN
    var one = wave or weight == WEIGHT_CAUCHY
    if len(wvar) != (1 if one else 2):
        raise Error("ValueError: " + where + ": wvar must be " + ("omega, one number" if wave else (
                    "the pole c, one number" if one else "(alpha, beta), two numbers")) + ", got " + String(len(wvar)))
    if lo == hi:  # 0 whatever the weight
        return
    if low < -_INF or high > _INF:
        if not wave:
            raise Error("ValueError: Cannot integrate with this weight over an infinite interval.")
        if low < -_INF and high > _INF:
            raise Error("ValueError: Cannot integrate with this weight from -Inf to +Inf.")
        if not (eps_abs > 0.0):
            raise Error("ValueError: Sine or cosine weighted integrals with infinite domain must have 'epsabs'>0.")
        if limlst < 3 or limlst > _MOST_PLACES:
            raise Error("ValueError: Cycle limit limlst must be >=3.")
    if wave:
        if not (abs(wvar[0]) <= _INF):
            raise Error("ValueError: " + where + ": wvar, omega, must be a finite number")
        if maxp1 < 1 or maxp1 > _MOST_PLACES:
            raise Error("ValueError: Chebyshev moment limit maxp1 must be >=1.")
    elif weight == WEIGHT_CAUCHY:
        if wvar[0] == low or wvar[0] == high:
            raise Error("ValueError: Parameter 'wvar' must not equal integration limits 'a' or 'b'.")
    else:
        if not (wvar[0] > -1.0 and wvar[1] > -1.0):
            raise Error("ValueError: wvar parameters (alpha, beta) must both be >= -1.")
        if limit < 2:  # the range is halved before the first rule
            raise Error("ValueError: Invalid 'limit' argument. There must be at least two subintervals with weight 'alg'")
