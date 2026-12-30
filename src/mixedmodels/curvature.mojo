# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The gradient and the Hessian of an objective at a point by central differences of its values (lane w1116): the
schedule of the points and the arithmetic of the differences, asked and told one value at a time as
mixedmodels/nm.mojo's optimizer is, so the host and the device column of a fit drive it with their own evaluation.

FOR AN OBJECTIVE THAT HAS NO DERIVATIVE BODY: MixedGLM's Laplace objective (mixedmodels/glmm.mojo) is the sum over
groups of a value at an inner mode found by a search; the fit itself is a simplex over its values. Its derivatives in
(beta, theta) are taken here from the same evaluation the fit runs, a pure function of the point on every column, so
the differences are the same words on every column.

THE POINTS (K coordinates, steps h_k = step max(1, |x_k|)): x; then x + h_k e_k and x - h_k e_k for each k; then, for
the Hessian, the four corners x +- h_a e_a +- h_b e_b of each pair a < b in the order (+ +), (+ -), (- +), (- -).
1 + 2 K values for the gradient, 2 K^2 + 1 with the Hessian.
    g_k  = (f(x + h_k) - f(x - h_k)) / (2 h_k),
    H_kk = (f(x + h_k) - 2 f(x) + f(x - h_k)) / h_k^2,
    H_ab = ((f++ - f+-) - (f-+ - f--)) / (4 h_a h_b).
ACCURACY, said so that nothing reads these as exact: the truncation is of the order of h^2 times the objective's
fourth derivatives, and a value's own error e (the inner search stops at a step of 1e-10) enters the Hessian as
about 4 e / h^2. With the default step 2^-10 both are near 1e-6 of an element of ordinary size. The arithmetic is
the float64 words of core/d64_words.mojo, on the host of either column.
"""
from core.d64_words import dw, dv, dadd, dsub, dmul, ddiv
from mixedmodels.common import F64P

#: the default relative step, 2^-10 (a power of two: x + h and x - h are exact for most x)
comptime MM_CURVATURE_STEP = 0.0009765625


@always_inline
def _add(a: Float64, b: Float64) -> Float64:
    return dv(dadd(dw(a), dw(b)))


@always_inline
def _sub(a: Float64, b: Float64) -> Float64:
    return dv(dsub(dw(a), dw(b)))


@always_inline
def _mul(a: Float64, b: Float64) -> Float64:
    return dv(dmul(dw(a), dw(b)))


@always_inline
def _div(a: Float64, b: Float64) -> Float64:
    return dv(ddiv(dw(a), dw(b)))


struct MmCurvature(Movable):
    """The schedule and what was told so far. `trial` is the point whose value the next `tell` gives."""
    var x: List[Float64]
    var h: List[Float64]
    var trial: List[Float64]
    var plus: List[Float64]
    var minus: List[Float64]
    var hess: List[Float64]
    var corner: List[Float64]
    var f0: Float64
    var k: Int
    var at: Int
    var total: Int
    var pa: Int
    var pb: Int
    var second: Bool
    var finite: Bool

    def __init__(out self, x: List[Float64], step: Float64, second: Bool):
        var k = len(x)
        var h = List[Float64](length=k if k > 0 else 1, fill=0.0)
        for i in range(k):  # small-loop(coordinates)
            var size = x[i] if x[i] >= 0.0 else -x[i]
            h[i] = _mul(step, size if size > 1.0 else 1.0)
        self.x = x.copy()
        self.h = h^
        self.trial = x.copy()
        self.plus = List[Float64](length=k if k > 0 else 1, fill=0.0)
        self.minus = List[Float64](length=k if k > 0 else 1, fill=0.0)
        self.hess = List[Float64](length=k * k if k > 0 else 1, fill=0.0)
        self.corner = List[Float64](length=4, fill=0.0)
        self.f0 = 0.0
        self.k = k
        self.at = 0
        self.total = 1 + 2 * k + (2 * k * (k - 1) if second else 0)
        self.pa = 0
        self.pb = 1
        self.second = second
        self.finite = True

    def done(self) -> Bool:
        return self.at >= self.total

    def place(mut self):
        """`trial` becomes the point of evaluation `at` (THE POINTS)."""
        var k = self.k
        for i in range(k):  # small-loop(coordinates)
            self.trial[i] = self.x[i]
        if self.at == 0 or self.at >= self.total:
            return
        if self.at <= 2 * k:
            var i = (self.at - 1) // 2
            if (self.at - 1) % 2 == 0:
                self.trial[i] = _add(self.x[i], self.h[i])
            else:
                self.trial[i] = _sub(self.x[i], self.h[i])
            return
        var c = (self.at - 1 - 2 * k) % 4
        var a = self.pa
        var b = self.pb
        if c < 2:
            self.trial[a] = _add(self.x[a], self.h[a])
        else:
            self.trial[a] = _sub(self.x[a], self.h[a])
        if c % 2 == 0:
            self.trial[b] = _add(self.x[b], self.h[b])
        else:
            self.trial[b] = _sub(self.x[b], self.h[b])

    def tell(mut self, value: Float64):
        """The objective at `trial`; `trial` becomes the next point."""
        var k = self.k
        if not (value - value == 0.0):
            self.finite = False
        if self.at == 0:
            self.f0 = value
        elif self.at <= 2 * k:
            var i = (self.at - 1) // 2
            if (self.at - 1) % 2 == 0:
                self.plus[i] = value
            else:
                self.minus[i] = value
        else:
            var c = (self.at - 1 - 2 * k) % 4
            self.corner[c] = value
            if c == 3:
                var a = self.pa
                var b = self.pb
                var top = _sub(_sub(self.corner[0], self.corner[1]), _sub(self.corner[2], self.corner[3]))
                var v = _div(top, _mul(4.0, _mul(self.h[a], self.h[b])))
                self.hess[a * k + b] = v
                self.hess[b * k + a] = v
                self.pb += 1
                if self.pb >= k:
                    self.pa += 1
                    self.pb = self.pa + 1
        self.at += 1
        self.place()

    def publish(self, dst: Int):
        """The gradient (K words), then, with the Hessian, its K x K words row-major, into the caller's float64 buffer
        at `dst` (THE POINTS' formulas)."""
        var k = self.k
        var words = F64P(unsafe_from_address=dst)
        for i in range(k):  # small-loop(coordinates)
            words[unsafe_offset=i] = _div(_sub(self.plus[i], self.minus[i]), _mul(2.0, self.h[i]))
        if not self.second:
            return
        for a in range(k):  # small-loop(coordinates)
            for b in range(k):  # small-loop(coordinates)
                var v = self.hess[a * k + b]
                if a == b:
                    var top = _add(_sub(self.plus[a], self.f0), _sub(self.minus[a], self.f0))
                    v = _div(top, _mul(self.h[a], self.h[a]))
                words[unsafe_offset=k + a * k + b] = v
