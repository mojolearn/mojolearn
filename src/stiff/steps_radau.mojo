# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RADAU OF A LARGE STATE (lane S11): SciPy's radau.py (the three-stage Radau IIA method of order 5) as pkpd/ode_bodies.mojo `radau_step_of` has
it, decision for decision, with each of its loops over components a launch and its two dense inverses two systems of stiff/system.mojo's:
slot 0 the real one, mu M - h J, and slot 1 the complex one, solved as the real system of twice the order. Both are kept over steps whose
length and Jacobian are kept. W: the integration's word.

State: none."""
from core.width_words import uge, ugt, ule, ult, upos_inf
from pkpd.implicit_coefficients import (
    PK_ODE_OK, PK_ODE_TOO_SMALL, RX_IM, RX_RE, RX_REAL, _RADAU_NEWTON_MAXITER, _radau_c, _radau_factor, _rounding_norm,
)
from pkpd.width_steps import oa, ofma, oint, om, omax, omin, onum, oq, os
from spectral.krylov import KrylovOps
from stiff.cells import AddedOf, Combined, Moved
from stiff.column import StiffArgsOf, StiffWords, word_bytes
from stiff.start import consistent_start, first_step_of
from stiff.step_cells import RadauAccept, RadauAt, RadauEnd, RadauGuess, RadauNewton, RadauResidual, RadauStage
from stiff.steps import StiffSteps, least_step, newton_bound
from stiff.steps_bdf import NOISE_NORM
from stiff.system import StiffOps


struct RadauStepsOf[W: DType](StiffSteps, Movable):
    comptime E = Self.W
    comptime Args = StiffArgsOf[Self.W]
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
    var t: Scalar[Self.W]
    var h: Scalar[Self.W]
    var h_prev: Scalar[Self.W]
    var h_old: Scalar[Self.W]  # the controller's; below 0: none
    var error_old: Scalar[Self.W]
    var h_made: Scalar[Self.W]  # the h of the matrices
    var ready: Bool
    var fresh: Bool  # J is the one at the current state
    var most: Scalar[Self.W]
    var tol: Scalar[Self.W]

    def __init__[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](out self, mut ops: StiffOps[DEVICE, O, Self.W], most: Scalar[Self.W]) raises:
        var m = ops.sys.m
        ref col = ops.sys.col
        self.y = col.room[Self.W](m)
        self.old = col.room[Self.W](m)
        self.new = col.room[Self.W](m)
        self.f = col.room[Self.W](m)
        self.slope = col.room[Self.W](m)
        self.scale = col.room[Self.W](m)
        self.error_scale = col.room[Self.W](m)
        self.z = col.room[Self.W](3 * m)
        self.w = col.room[Self.W](3 * m)
        self.stages = col.room[Self.W](3 * m)
        self.slopes = col.room[Self.W](3 * m)
        self.right = col.room[Self.W](3 * m)
        self.dw = col.room[Self.W](3 * m)
        self.room = col.room[Self.W](3 * m)
        self.poly = col.room[Self.W](3 * m, True)
        self.error = col.room[Self.W](m)
        self.t = oint[Self.W](0)
        self.h = oint[Self.W](0)
        self.h_prev = oint[Self.W](0)
        self.h_old = oint[Self.W](-1)
        self.error_old = oint[Self.W](-1)
        self.h_made = oint[Self.W](0)
        self.ready = False
        self.fresh = True
        self.most = most
        self.tol = newton_bound(ops.sys.rtol)

    def state(self) -> Int:
        return self.y

    def now(self) -> Scalar[Self.W]:
        return self.t

    def begin[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], first: Scalar[Self.W],
                                                                 span: Scalar[Self.W]) raises:
        var none = oint[Self.W](0)
        consistent_start(ops, self.y, self.f, self.slope, self.scale, span, self.tol, none)
        if ugt(first, none):
            self.h = omin(first, span)
        else:
            self.h = first_step_of(ops, self.y, self.f, self.slope, self.scale, none, span, self.most, 3)
        self.ready = False

    def _matrices[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], h: Scalar[Self.W]) raises:
        self.h_made = h
        self.ready = (ops.sys.matrix(0, onum[Self.W, RX_REAL](), h, oint[Self.W](0), False)
                      and ops.sys.matrix(1, onum[Self.W, RX_RE](), h, onum[Self.W, RX_IM](), True))

    def step[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], bound: Scalar[Self.W]) raises -> Int:
        var m = ops.sys.m
        var B = ops.sys.B
        var none = oint[Self.W](0)
        var one = oint[Self.W](1)
        var half = onum[Self.W, 0.5]()
        var tenth = onum[Self.W, 0.1]()
        var noise = onum[Self.W, NOISE_NORM]()
        var mixed = ops.sys.algebraic > 0
        var least = least_step(self.t)
        var h_abs = self.h
        if ugt(self.h, self.most) or ult(self.h, least):
            h_abs = self.most if ugt(self.h, self.most) else least
            self.h_old = oint[Self.W](-1)
            self.error_old = oint[Self.W](-1)
        ops.sys.scale(self.y, 0, self.scale)
        var current = self.fresh
        var rejected = False
        while True:  # driver-loop: over the trials of one step
            if ult(h_abs, least):
                return PK_ODE_TOO_SMALL
            var t_new = oa(self.t, h_abs)
            if ugt(t_new, bound):
                t_new = bound
            var h = os(t_new, self.t)
            h_abs = h
            var converged = False
            var iterations = 0
            var rate = none
            var part = one
            while not converged:  # driver-loop: over at most two Newton solves (the second with a fresh Jacobian)
                if not self.ready:
                    self._matrices(ops, h)
                    if not self.ready:
                        break
                part = oq(self.h_made, h)
                var stepped = ugt(self.h_prev, none)
                var ratio = oq(h, self.h_prev) if stepped else none
                ops.sys.col.word_cells[RadauGuess[Self.W]](
                    m, 24, Self.Args(n=m, i0=1 if stepped else 0, s0=ofma(_radau_c[Self.W](0), ratio, one), s1=ofma(_radau_c[Self.W](1), ratio, one),
                                     s2=ofma(_radau_c[Self.W](2), ratio, one)),
                    StiffWords(a=self.z, b=self.poly, c=self.old, d=self.y, f=self.w))
                var times: List[Scalar[Self.W]] = [ofma(_radau_c[Self.W](0), h, self.t), ofma(_radau_c[Self.W](1), h, self.t), t_new]
                var before = oint[Self.W](-1)
                for kk in range(_RADAU_NEWTON_MAXITER):  # driver-loop: over Newton's iterations
                    iterations = kk + 1
                    ops.sys.col.word_cells[RadauStage[Self.W]](3 * m, 1, Self.Args(n=m), StiffWords(a=self.stages, b=self.z, c=self.y))
                    ops.sys.slope(times, self.stages, self.slopes)
                    var massed = ops.sys.mass_of(self.w, 3 * B, self.room)
                    ops.sys.col.word_cells[RadauResidual[Self.W]](
                        m, 24, Self.Args(n=m, s0=self.h_made, s1=om(onum[Self.W, RX_REAL](), part), s2=om(onum[Self.W, RX_RE](), part),
                                         s3=om(onum[Self.W, RX_IM](), part)),
                        StiffWords(a=self.right, b=self.slopes, c=massed))
                    if not (ops.solve(0, self.right, self.dw, self.scale, self.tol)
                            and ops.solve(1, self.right + word_bytes[Self.W]() * m, self.dw + word_bytes[Self.W]() * m, self.scale, self.tol)):
                        break
                    var size = ops.sys.norm(self.dw, self.scale, one, 3)
                    if not ult(size, upos_inf[Self.W]()):
                        break
                    var rated = uge(before, none)
                    var settled = ule(size, _rounding_norm(ops.sys.rtol))
                    if settled:
                        rate = none
                    elif rated:
                        rate = oq(size, before)
                        if not ult(rate, one):
                            converged = mixed and ule(size, noise)
                            break
                        var left = one
                        for _ in range(_RADAU_NEWTON_MAXITER - kk):  # small-loop(a power)
                            left = om(left, rate)
                        if ugt(om(oq(left, os(one, rate)), size), self.tol):
                            converged = mixed and ule(size, noise)
                            break
                    ops.sys.col.word_cells[RadauNewton[Self.W]](m, 16, Self.Args(n=m), StiffWords(a=self.w, b=self.dw, c=self.z))
                    if settled or (rated and ult(om(oq(rate, os(one, rate)), size), self.tol)):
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
                h_abs = om(h_abs, half)
                self.ready = False
                continue
            # the new state, and the error (mu M / h - J)^-1 (F + M Z^T E / h)
            ops.sys.col.word_cells[RadauEnd[Self.W]](m, 12, Self.Args(n=m, i1=ops.sys.n, s0=ops.sys.rtol, s1=part),
                                                     StiffWords(a=self.new, b=self.z, c=self.y, d=ops.sys.atol, e=self.error_scale, f=self.stages))
            var weighted = ops.sys.mass_of(self.stages, B, self.room)
            ops.sys.col.word_cells[Moved[Self.W]](m, 2, Self.Args(s0=self.h_made), StiffWords(a=self.right, b=weighted, c=self.f))
            var error = upos_inf[Self.W]()
            if ops.solve(0, self.right, self.error, self.error_scale, tenth):
                error = ops.sys.norm(self.error, self.error_scale, one)
            if rejected and ugt(error, one) and ult(error, upos_inf[Self.W]()):
                ops.sys.col.word_cells[AddedOf[Self.W]](m, 1, Self.Args(), StiffWords(a=self.dw, b=self.y, c=self.error))
                ops.sys.slope([self.t], self.dw, self.slopes)
                ops.sys.col.word_cells[Moved[Self.W]](m, 2, Self.Args(s0=self.h_made), StiffWords(a=self.right, b=weighted, c=self.slopes))
                if ops.solve(0, self.right, self.error, self.error_scale, tenth):
                    error = ops.sys.norm(self.error, self.error_scale, one)
            if not ult(error, upos_inf[Self.W]()):  # the word's range ran out: a shorter step, as one that does not converge
                h_abs = om(h_abs, half)
                self.ready = False
                rejected = True
                continue
            var safety = oq(om(onum[Self.W, 0.9](), oint[Self.W](2 * _RADAU_NEWTON_MAXITER + 1)), oint[Self.W](2 * _RADAU_NEWTON_MAXITER + iterations))
            var factor = om(safety, _radau_factor(h_abs, self.h_old, error, self.error_old))
            if ugt(error, one):
                h_abs = om(h_abs, omax(onum[Self.W, 0.2](), factor))
                self.ready = False
                rejected = True
                continue
            factor = omin(oint[Self.W](10), factor)
            var fresh = iterations > 2 and ugt(rate, onum[Self.W, 1e-3]())
            if not fresh and ult(factor, onum[Self.W, 1.2]()):
                factor = one  # h and with it the matrices are kept
            else:
                self.ready = False
            ops.sys.slope([t_new], self.new, self.f)
            if fresh:
                ops.sys.linearize(t_new, self.new)
            self.fresh = fresh
            self.h_old = self.h
            self.error_old = error
            ops.sys.col.word_cells[RadauAccept[Self.W]](m, 16, Self.Args(n=m), StiffWords(a=self.poly, b=self.z, c=self.old, d=self.y, e=self.new))
            self.t = t_new
            self.h_prev = h
            self.h = om(h_abs, factor)
            return PK_ODE_OK
        return PK_ODE_TOO_SMALL  # not reached: the loop returns

    def at[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], tl: Scalar[Self.W], dst: Int) raises:
        """SciPy's RadauDenseOutput at a time of the last step."""
        var x = oq(os(tl, os(self.t, self.h_prev)), self.h_prev)
        ops.sys.col.word_cells[RadauAt[Self.W]](ops.sys.m, 6, Self.Args(n=ops.sys.m, s0=x), StiffWords(a=dst, b=self.poly, c=self.old))

    def slope_now[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W]) raises -> Int:
        """The slope of that polynomial at its end: (q0 + 2 q1 + 3 q2) / h; at the start the slope the start found."""
        if not ugt(self.h_prev, oint[Self.W](0)):
            return self.slope
        var one = oq(oint[Self.W](1), self.h_prev)
        var table = ops.sys.col.table[Self.W]([one, om(oint[Self.W](2), one), om(oint[Self.W](3), one)])
        ops.sys.col.word_cells[Combined[Self.W]](ops.sys.m, 3, Self.Args(n=ops.sys.m, i0=3), StiffWords(a=self.slope, b=self.poly, c=table))
        return self.slope


#: of a float32 run
comptime RadauSteps = RadauStepsOf[DType.float32]
