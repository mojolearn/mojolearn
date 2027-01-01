# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RADAU OF A LARGE STATE (lane S11): SciPy's radau.py (the three-stage Radau IIA method of order 5) as pkpd/ode_bodies.mojo `radau_step_of` has
it, decision for decision, with each of its loops over components a launch and its two dense inverses two systems of stiff/system.mojo's:
slot 0 the real one, mu M - h J, and slot 1 the complex one, solved as the real system of twice the order. Both are kept over steps whose
length and Jacobian are kept.

State: none."""
from core.pinned_scalar import pk_a, pk_fma, pk_inf, pk_m, pk_max, pk_min, pk_q, pk_s
from pkpd.implicit_coefficients import (
    PK_ODE_OK, PK_ODE_TOO_SMALL, _MAX_FACTOR, _MIN_FACTOR, _RADAU_NEWTON_MAXITER, _RD_IM, _RD_RE, _RD_REAL, _SAFETY, _radau_c, _radau_factor,
    _rounding_norm,
)
from spectral.krylov import KrylovOps
from stiff.cells import Added, Combined, Moved
from stiff.column import StiffArgs, StiffWords
from stiff.start import consistent_start, first_step_of
from stiff.step_cells import RadauAccept, RadauAt, RadauEnd, RadauGuess, RadauNewton, RadauResidual, RadauStage
from stiff.steps import StiffSteps, least_step, newton_bound
from stiff.steps_bdf import NOISE_NORM
from stiff.system import StiffOps


struct RadauSteps(StiffSteps, Movable):
    var y: Int
    var old: Int
    var new: Int
    var f: Int
    var slope: Int
    var scale: Int
    var error_scale: Int
    var z: Int  # three vectors each: Z, W, the stages' states and slopes, the residuals and dW, the polynomial
    var w: Int
    var stages: Int
    var slopes: Int
    var right: Int
    var dw: Int
    var room: Int
    var poly: Int
    var error: Int
    var t: Float32
    var h: Float32
    var h_prev: Float32
    var h_old: Float32  # the controller's; below 0: none
    var error_old: Float32
    var h_made: Float32  # the h of the matrices
    var ready: Bool
    var fresh: Bool  # J is the one at the current state
    var most: Float32
    var tol: Float32

    def __init__[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](out self, mut ops: StiffOps[DEVICE, O], most: Float32) raises:
        var m = ops.sys.m
        ref col = ops.sys.col
        self.y = col.rent(m)
        self.old = col.rent(m)
        self.new = col.rent(m)
        self.f = col.rent(m)
        self.slope = col.rent(m)
        self.scale = col.rent(m)
        self.error_scale = col.rent(m)
        self.z = col.rent(3 * m)
        self.w = col.rent(3 * m)
        self.stages = col.rent(3 * m)
        self.slopes = col.rent(3 * m)
        self.right = col.rent(3 * m)
        self.dw = col.rent(3 * m)
        self.room = col.rent(3 * m)
        self.poly = col.rent(3 * m, True)
        self.error = col.rent(m)
        self.t = Float32(0)
        self.h = Float32(0)
        self.h_prev = Float32(0)
        self.h_old = Float32(-1)
        self.error_old = Float32(-1)
        self.h_made = Float32(0)
        self.ready = False
        self.fresh = True
        self.most = most
        self.tol = newton_bound(ops.sys.rtol)

    def state(self) -> Int:
        return self.y

    def now(self) -> Float32:
        return self.t

    def begin[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], first: Float32, span: Float32) raises:
        consistent_start(ops, self.y, self.f, self.slope, self.scale, span, self.tol)
        if first > Float32(0):
            self.h = pk_min(first, span)
        else:
            self.h = first_step_of(ops, self.y, self.f, self.slope, self.scale, Float32(0), span, self.most, 3)
        self.ready = False

    def _matrices[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], h: Float32) raises:
        self.h_made = h
        self.ready = (ops.sys.matrix(0, _RD_REAL, h, Float32(0), False) and ops.sys.matrix(1, _RD_RE, h, _RD_IM, True))

    def step[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], bound: Float32) raises -> Int:
        var m = ops.sys.m
        var B = ops.sys.B
        var mixed = ops.sys.algebraic > 0
        var least = least_step(self.t)
        var h_abs = self.h
        if self.h > self.most or self.h < least:
            h_abs = self.most if self.h > self.most else least
            self.h_old = Float32(-1)
            self.error_old = Float32(-1)
        ops.sys.scale(self.y, 0, self.scale)
        var current = self.fresh
        var rejected = False
        while True:  # driver-loop: over the trials of one step
            if h_abs < least:
                return PK_ODE_TOO_SMALL
            var t_new = pk_a(self.t, h_abs)
            if t_new > bound:
                t_new = bound
            var h = pk_s(t_new, self.t)
            h_abs = h
            var converged = False
            var iterations = 0
            var rate = Float32(0)
            var part = Float32(1)
            while not converged:  # driver-loop: over at most two Newton solves (the second with a fresh Jacobian)
                if not self.ready:
                    self._matrices(ops, h)
                    if not self.ready:
                        break
                part = pk_q(self.h_made, h)
                var ratio = pk_q(h, self.h_prev) if self.h_prev > Float32(0) else Float32(0)
                ops.sys.col.cells[RadauGuess](
                    m, 24, StiffArgs(n=m, i0=1 if self.h_prev > Float32(0) else 0, s0=pk_fma(_radau_c(0), ratio, Float32(1)),
                                     s1=pk_fma(_radau_c(1), ratio, Float32(1)), s2=pk_fma(_radau_c(2), ratio, Float32(1))),
                    StiffWords(a=self.z, b=self.poly, c=self.old, d=self.y, f=self.w))
                var times: List[Float32] = [pk_fma(_radau_c(0), h, self.t), pk_fma(_radau_c(1), h, self.t), t_new]
                var before = Float32(-1)
                for kk in range(_RADAU_NEWTON_MAXITER):  # driver-loop: over Newton's iterations
                    iterations = kk + 1
                    ops.sys.col.cells[RadauStage](3 * m, 1, StiffArgs(n=m), StiffWords(a=self.stages, b=self.z, c=self.y))
                    ops.sys.slope(times, self.stages, self.slopes)
                    var massed = ops.sys.mass_of(self.w, 3 * B, self.room)
                    ops.sys.col.cells[RadauResidual](
                        m, 24, StiffArgs(n=m, s0=self.h_made, s1=pk_m(_RD_REAL, part), s2=pk_m(_RD_RE, part), s3=pk_m(_RD_IM, part)),
                        StiffWords(a=self.right, b=self.slopes, c=massed))
                    if not (ops.solve(0, self.right, self.dw, self.scale, self.tol)
                            and ops.solve(1, self.right + 4 * m, self.dw + 4 * m, self.scale, self.tol)):
                        break
                    var size = ops.sys.norm(self.dw, self.scale, Float32(1), 3)
                    if not (size < pk_inf()):
                        break
                    var rated = before >= Float32(0)
                    var settled = size <= _rounding_norm(ops.sys.rtol)
                    if settled:
                        rate = Float32(0)
                    elif rated:
                        rate = pk_q(size, before)
                        if not (rate < Float32(1)):
                            converged = mixed and size <= NOISE_NORM
                            break
                        var left = Float32(1)
                        for _ in range(_RADAU_NEWTON_MAXITER - kk):  # small-loop(a power)
                            left = pk_m(left, rate)
                        if pk_m(pk_q(left, pk_s(Float32(1), rate)), size) > self.tol:
                            converged = mixed and size <= NOISE_NORM
                            break
                    ops.sys.col.cells[RadauNewton](m, 16, StiffArgs(n=m), StiffWords(a=self.w, b=self.dw, c=self.z))
                    if settled or (rated and pk_m(pk_q(rate, pk_s(Float32(1), rate)), size) < self.tol):
                        converged = True
                        break
                    before = size
                if not converged:
                    if current:
                        break
                    ops.sys.linearize(self.t, self.y)
                    self.ready = False
                    current = True
            if not converged:
                h_abs = pk_m(h_abs, Float32(0.5))
                self.ready = False
                continue
            # the new state, and the error (mu M / h - J)^-1 (F + M Z^T E / h)
            ops.sys.col.cells[RadauEnd](m, 12, StiffArgs(n=m, i1=ops.sys.n, s0=ops.sys.rtol, s1=part),
                                        StiffWords(a=self.new, b=self.z, c=self.y, d=ops.sys.atol, e=self.error_scale, f=self.stages))
            var weighted = ops.sys.mass_of(self.stages, B, self.room)
            ops.sys.col.cells[Moved](m, 2, StiffArgs(s0=self.h_made), StiffWords(a=self.right, b=weighted, c=self.f))
            var error = pk_inf()
            if ops.solve(0, self.right, self.error, self.error_scale, Float32(0.1)):
                error = ops.sys.norm(self.error, self.error_scale, Float32(1))
            if rejected and error > Float32(1) and error < pk_inf():
                ops.sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=self.dw, b=self.y, c=self.error))
                ops.sys.slope([self.t], self.dw, self.slopes)
                ops.sys.col.cells[Moved](m, 2, StiffArgs(s0=self.h_made), StiffWords(a=self.right, b=weighted, c=self.slopes))
                if ops.solve(0, self.right, self.error, self.error_scale, Float32(0.1)):
                    error = ops.sys.norm(self.error, self.error_scale, Float32(1))
            if not (error < pk_inf()):  # float32 ran out: a shorter step, as one that does not converge
                h_abs = pk_m(h_abs, Float32(0.5))
                self.ready = False
                rejected = True
                continue
            var safety = pk_q(pk_m(_SAFETY, Float32(2 * _RADAU_NEWTON_MAXITER + 1)), Float32(2 * _RADAU_NEWTON_MAXITER + iterations))
            var factor = pk_m(safety, _radau_factor(h_abs, self.h_old, error, self.error_old))
            if error > Float32(1):
                h_abs = pk_m(h_abs, pk_max(_MIN_FACTOR, factor))
                self.ready = False
                rejected = True
                continue
            factor = pk_min(_MAX_FACTOR, factor)
            var fresh = iterations > 2 and rate > Float32(1e-3)
            if not fresh and factor < Float32(1.2):
                factor = Float32(1)  # h and with it the matrices are kept
            else:
                self.ready = False
            ops.sys.slope([t_new], self.new, self.f)
            if fresh:
                ops.sys.linearize(t_new, self.new)
            self.fresh = fresh
            self.h_old = self.h
            self.error_old = error
            ops.sys.col.cells[RadauAccept](m, 16, StiffArgs(n=m), StiffWords(a=self.poly, b=self.z, c=self.old, d=self.y, e=self.new))
            self.t = t_new
            self.h_prev = h
            self.h = pk_m(h_abs, factor)
            return PK_ODE_OK
        return PK_ODE_TOO_SMALL  # not reached: the loop returns

    def at[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], tl: Float32, dst: Int) raises:
        """SciPy's RadauDenseOutput at a time of the last step."""
        var x = pk_q(pk_s(tl, pk_s(self.t, self.h_prev)), self.h_prev)
        ops.sys.col.cells[RadauAt](ops.sys.m, 6, StiffArgs(n=ops.sys.m, s0=x), StiffWords(a=dst, b=self.poly, c=self.old))

    def slope_now[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O]) raises -> Int:
        """The slope of that polynomial at its end: (q0 + 2 q1 + 3 q2) / h; at the start the slope the start found."""
        if self.h_prev == Float32(0):
            return self.slope
        var one = pk_q(Float32(1), self.h_prev)
        var table = ops.sys.col.table([one, pk_m(Float32(2), one), pk_m(Float32(3), one)])
        ops.sys.col.cells[Combined](ops.sys.m, 3, StiffArgs(n=ops.sys.m, i0=3), StiffWords(a=self.slope, b=self.poly, c=table))
        return self.slope
