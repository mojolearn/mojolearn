# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""MixedLM's gradient methods (lane w1054, 2026-12-28): BFGS, limited-memory BFGS and nonlinear conjugate gradients over
the free words of theta, from J. Nocedal and S. J. Wright, Numerical Optimization, 2nd edition (Springer, 2006): BFGS
algorithm 6.1, L-BFGS algorithms 7.4 and 7.5, Polak and Ribiere's conjugate gradients with the non-negative beta of
equation 5.45, each with the strong Wolfe line search of algorithms 3.5 and 3.6.

THE FUNCTION is statsmodels': minus the log-likelihood over the number of rows, here f / (2 n) of the profiled objective
f. THE STOPS are those its MixedLM.fit gives these methods: the gradient's largest component within 1e-5; L-BFGS also
when a step lowers the function by no more than 1e7 machine epsilons of max(|before|, |after|, 1); at most `maxiter`
iterations. A line search that finds no step ends a method unconverged.

SERIAL BY NATURE (every step reads the last), on the host of both columns, a few words a step; each objective and each
gradient it asks for is the column's own pass over the groups. Products go through `mul`, as in mixedmodels/nm.mojo.
"""
from mixedmodels.common import mul, sqrtd

#: the method words of MixedLM.fit (core/schema/mixedmodels.json; 0 None: bfgs, then lbfgs, then cg until one converges)
comptime LMM_METHOD_NONE = 0
comptime LMM_METHOD_NM = 1
comptime LMM_METHOD_BFGS = 2
comptime LMM_METHOD_LBFGS = 3
comptime LMM_METHOD_CG = 4

comptime DESCENT_GTOL = 1e-5
comptime DESCENT_FTOL = 2.220446049250313e-09  # 1e7 machine epsilons
comptime DESCENT_MEMORY = 10
comptime DESCENT_C1 = 1e-4
comptime DESCENT_STEPS = 20  # a line search's doublings, and then its interval's cuts


trait LmmObjective:
    def evaluate(mut self, theta: List[Float64]) raises -> Float64:
        """The objective at theta."""
        ...

    def gradient(mut self, mut dst: List[Float64]) raises:
        """The objective's derivatives in every word of theta where `evaluate` was last called."""
        ...


def _dot(a: List[Float64], b: List[Float64]) -> Float64:
    var s = 0.0
    for k in range(len(a)):  # small-loop(theta's free words)
        s += mul(a[k], b[k])
    return s


struct Descent(Movable):
    """The point, its function value and gradient, and the counts."""
    var theta: List[Float64]
    var places: List[Int]  # theta's free words
    var rows: Float64
    var x: List[Float64]
    var f: Float64
    var g: List[Float64]
    var whole: List[Float64]
    var iterations: Int
    var evaluations: Int
    var converged: Bool

    def __init__(out self, theta: List[Float64], places: List[Int], rows: Int):
        self.theta = theta.copy()
        self.places = places.copy()
        self.rows = Float64(2 * rows)
        self.x = List[Float64](length=len(places), fill=0.0)
        for k in range(len(places)):  # small-loop(theta's free words)
            self.x[k] = theta[places[k]]
        self.f = 0.0
        self.g = List[Float64](length=len(places), fill=0.0)
        self.whole = List[Float64](length=len(theta), fill=0.0)
        self.iterations = 0
        self.evaluations = 0
        self.converged = False

    def value[C: LmmObjective](mut self, mut column: C, x: List[Float64]) raises -> Float64:
        for k in range(len(self.places)):  # small-loop(theta's free words)
            self.theta[self.places[k]] = x[k]
        self.evaluations += 1
        return column.evaluate(self.theta) / self.rows

    def slope[C: LmmObjective](mut self, mut column: C, mut dst: List[Float64]) raises:
        """The gradient where `value` was last called."""
        column.gradient(self.whole)
        for k in range(len(self.places)):  # small-loop(theta's free words)
            dst[k] = self.whole[self.places[k]] / self.rows

    def flat(self) -> Bool:
        for k in range(len(self.g)):  # small-loop(theta's free words)
            if not (abs(self.g[k]) <= DESCENT_GTOL):
                return False
        return True

    def search[C: LmmObjective](mut self, mut column: C, d: List[Float64], first: Float64, c2: Float64) raises -> Bool:
        """A step along d from x that meets the strong Wolfe conditions; x, f and g move there. False: none was found,
        and they stay."""
        var n = len(self.x)
        var d0 = _dot(self.g, d)
        if not (d0 < 0.0):
            return False
        var f0 = self.f
        var trial = List[Float64](length=n, fill=0.0)
        var g = List[Float64](length=n, fill=0.0)
        # the interval's better end (its step, value and slope) and its other end
        var lo = 0.0
        var f_lo = f0
        var s_lo = d0
        var hi = 0.0
        var f_hi = 0.0
        var bracketed = False
        var step = first
        for _ in range(2 * DESCENT_STEPS):  # driver-loop: over the line search's evaluations (serial by nature)
            for k in range(n):  # small-loop(theta's free words)
                trial[k] = self.x[k] + mul(step, d[k])
            var f = self.value(column, trial)
            if not (f <= f0 + mul(mul(DESCENT_C1, step), d0)) or not (f < f_lo or lo == 0.0):
                hi = step  # too far: the interval's other end
                f_hi = f
                bracketed = True
            else:
                self.slope(column, g)
                var s = _dot(g, d)
                if abs(s) <= -mul(c2, d0):
                    self.x = trial^
                    self.f = f
                    self.g = g^
                    return True
                var ahead = hi - lo if bracketed else 1.0
                if mul(s, ahead) >= 0.0:  # the minimum lies back toward the old end
                    hi = lo
                    f_hi = f_lo
                    bracketed = True
                lo = step
                f_lo = f
                s_lo = s
            if not bracketed:
                step = 2.0 * step
                continue
            # the minimum of the parabola through f_lo, s_lo and f_hi, kept a tenth away from the ends
            var width = hi - lo
            var part = 0.5
            var bend = f_hi - f_lo - mul(s_lo, width)
            if bend > 0.0:
                part = -mul(s_lo, width) / (2.0 * bend)
            if not (part >= 0.1):
                part = 0.1
            if part > 0.9:
                part = 0.9
            step = lo + mul(part, width)
        return False


def _first_step(f: Float64, before: Float64, slope: Float64) -> Float64:
    """The step that would lower the function by what the last one did, at most 1 (Nocedal and Wright, section 3.5)."""
    var step = 2.02 * (f - before) / slope
    return step if step > 0.0 and step < 1.0 else 1.0


def _bfgs[C: LmmObjective](mut at: Descent, mut column: C, maxiter: Int) raises:
    var n = len(at.x)
    var h = List[Float64](length=n * n, fill=0.0)  # the inverse Hessian's approximation, from the identity
    for i in range(n):  # small-loop
        h[i * n + i] = 1.0
    var before = at.f + sqrtd(_dot(at.g, at.g)) / 2.0
    var d = List[Float64](length=n, fill=0.0)
    var hy = List[Float64](length=n, fill=0.0)
    for _ in range(maxiter):  # driver-loop: over the method's iterations (serial by nature)
        if at.flat():
            at.converged = True
            return
        for i in range(n):  # small-loop: d = -H g
            var s = 0.0
            for j in range(n):  # small-loop
                s += mul(h[i * n + j], at.g[j])
            d[i] = -s
        var x = at.x.copy()
        var g = at.g.copy()
        var f = at.f
        if not at.search(column, d, _first_step(f, before, _dot(g, d)), 0.9):
            return
        before = f
        at.iterations += 1
        for i in range(n):  # small-loop: x and g become the step s and the gradient's change y
            x[i] = at.x[i] - x[i]
            g[i] = at.g[i] - g[i]
        var sy = _dot(x, g)
        if not (sy > 0.0):
            continue
        for i in range(n):  # small-loop
            var s = 0.0
            for j in range(n):  # small-loop
                s += mul(h[i * n + j], g[j])
            hy[i] = s
        var scale = (1.0 + _dot(g, hy) / sy) / sy
        for i in range(n):  # small-loop: H + (1 + y'Hy / s'y) s s' / s'y - (Hy s' + s y'H) / s'y
            for j in range(n):  # small-loop
                h[i * n + j] = (h[i * n + j] + mul(scale, mul(x[i], x[j]))
                                - (mul(hy[i], x[j]) + mul(x[i], hy[j])) / sy)
    at.converged = at.flat()


def _lbfgs[C: LmmObjective](mut at: Descent, mut column: C, maxiter: Int) raises:
    var n = len(at.x)
    var steps = List[List[Float64]]()  # the newest DESCENT_MEMORY steps and gradient changes, the oldest first
    var changes = List[List[Float64]]()
    for _ in range(maxiter):  # driver-loop: over the method's iterations (serial by nature)
        if at.flat():
            at.converged = True
            return
        var d = at.g.copy()
        var kept = len(steps)
        var weights = List[Float64](length=kept, fill=0.0)
        for i in range(kept):  # small-loop(the memory, the newest first)
            var k = kept - 1 - i
            weights[k] = _dot(steps[k], d) / _dot(steps[k], changes[k])
            for j in range(n):  # small-loop
                d[j] -= mul(weights[k], changes[k][j])
        if kept > 0:
            var gamma = _dot(steps[kept - 1], changes[kept - 1]) / _dot(changes[kept - 1], changes[kept - 1])
            for j in range(n):  # small-loop
                d[j] = mul(gamma, d[j])
        for k in range(kept):  # small-loop(the memory, the oldest first)
            var b = _dot(changes[k], d) / _dot(steps[k], changes[k])
            for j in range(n):  # small-loop
                d[j] += mul(weights[k] - b, steps[k][j])
        for j in range(n):  # small-loop
            d[j] = -d[j]
        var first = 1.0
        if kept == 0:
            var size = sqrtd(_dot(d, d))
            if size > 1.0:
                first = 1.0 / size
        var x = at.x.copy()
        var g = at.g.copy()
        var f = at.f
        if not at.search(column, d, first, 0.9):
            return
        at.iterations += 1
        for j in range(n):  # small-loop: x and g become the step and the gradient's change
            x[j] = at.x[j] - x[j]
            g[j] = at.g[j] - g[j]
        if f - at.f <= mul(DESCENT_FTOL, max(max(abs(f), abs(at.f)), 1.0)):
            at.converged = True
            return
        if _dot(x, g) > 0.0:
            if kept == DESCENT_MEMORY:
                _ = steps.pop(0)
                _ = changes.pop(0)
            steps.append(x^)
            changes.append(g^)
    at.converged = at.flat()


def _cg[C: LmmObjective](mut at: Descent, mut column: C, maxiter: Int) raises:
    var n = len(at.x)
    var before = at.f + sqrtd(_dot(at.g, at.g)) / 2.0
    var d = List[Float64](length=n, fill=0.0)
    for k in range(n):  # small-loop
        d[k] = -at.g[k]
    for _ in range(maxiter):  # driver-loop: over the method's iterations (serial by nature)
        if at.flat():
            at.converged = True
            return
        if not (_dot(at.g, d) < 0.0):  # not a descent direction: start again from the gradient's
            for k in range(n):  # small-loop
                d[k] = -at.g[k]
        var g = at.g.copy()
        var f = at.f
        if not at.search(column, d, _first_step(f, before, _dot(g, d)), 0.4):
            return
        before = f
        at.iterations += 1
        var beta = (_dot(at.g, at.g) - _dot(at.g, g)) / _dot(g, g)
        if not (beta > 0.0):
            beta = 0.0
        for k in range(n):  # small-loop
            d[k] = mul(beta, d[k]) - at.g[k]
    at.converged = at.flat()


def lmm_descend[C: LmmObjective](mut at: Descent, mut column: C, method: Int, maxiter: Int, first: Float64) raises:
    """The method's fit from `at`, whose objective is `first`, evaluated last. LMM_METHOD_NONE: bfgs, then lbfgs from
    where it stopped, then cg, until one converges (statsmodels' MixedLM.fit)."""
    at.f = first / at.rows
    at.evaluations = 1
    var g = List[Float64](length=len(at.x), fill=0.0)
    at.slope(column, g)
    at.g = g^
    var one = LMM_METHOD_BFGS if method == LMM_METHOD_NONE else method
    var last = LMM_METHOD_CG if method == LMM_METHOD_NONE else method
    while one <= last and not at.converged:  # driver-loop: over at most three methods
        if one == LMM_METHOD_BFGS:
            _bfgs(at, column, maxiter)
        elif one == LMM_METHOD_LBFGS:
            _lbfgs(at, column, maxiter)
        else:
            _cg(at, column, maxiter)
        one += 1
    for k in range(len(at.places)):  # small-loop(theta's free words)
        at.theta[at.places[k]] = at.x[k]
