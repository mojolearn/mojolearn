# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""quad's weighted integrands (lane w751; QUADPACK's qc25c, qc25s, qmomo and qk15w): the rule each interval takes and
its words, a factor of f's value, a weight and a lower weight a node (optimize/quad_words.mojo QR_CELL).

An interval that holds the pole of 1 / (x - c), or that ends where an algebraic or logarithmic factor is singular, takes
the modified Clenshaw-Curtis rule: f, times what is smooth of the weight, is a Chebyshev series through the 25 points
cos(j pi / 24), integrated against the singular part by its moments; the 13 points of even j give the lower rule. The
series is linear in f's values, so the whole is one weight a node. Any other interval takes the 15 node Gauss-Kronrod
rule of f times the weight.

Host: a table of at most 25 nodes an interval, float64, every product pinned; no value of f is read here."""
from checks.numerics import identical_log64, identical_pow64
from core.d64_words import dw
from optimize.quad_rules import gk_half
from optimize.quadpack import qp_mul

comptime WEIGHT_NONE = 0
comptime WEIGHT_ALG = 1        # (x - a)^alpha (b - x)^beta
comptime WEIGHT_ALG_LOGA = 2   # times log(x - a)
comptime WEIGHT_ALG_LOGB = 3   # times log(b - x)
comptime WEIGHT_ALG_LOG = 4    # times both
comptime WEIGHT_CAUCHY = 5     # 1 / (x - c)

comptime CC_NODES = 25
comptime GK_NODES = 15


@fieldwise_init
struct QuadWeight(ImplicitlyCopyable, Movable):
    """The weight of a call: its kind, the range it is of, and wvar (c, or alpha and beta)."""

    var kind: Int
    var a: Float64
    var b: Float64
    var p: Float64
    var q: Float64

    def left(self) -> Bool:
        """The weight is singular, or not smooth, at a."""
        return self.p != 0.0 or self.kind == WEIGHT_ALG_LOGA or self.kind == WEIGHT_ALG_LOG

    def right(self) -> Bool:
        return self.q != 0.0 or self.kind == WEIGHT_ALG_LOGB or self.kind == WEIGHT_ALG_LOG

    def nodes(self, lo: Float64, hi: Float64) -> Int:
        """The rule of [lo, hi]: 25 Clenshaw-Curtis nodes or 15 Gauss-Kronrod ones."""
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


def quad_weight_words(weight: QuadWeight, lo: Float64, hi: Float64) -> List[UInt64]:
    """The words of the interval [lo, hi]: the factors, the weights and the lower weights of its rule's nodes."""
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
        if weight.kind == WEIGHT_CAUCHY:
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
    if weight.kind != WEIGHT_CAUCHY or n == GK_NODES:
        for j in range(n):  # small-loop(the nodes)
            var x = centre + qp_mul(half, nodes[j])
            if weight.kind == WEIGHT_CAUCHY:
                factor[j] = 1.0 / (x - weight.p)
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
