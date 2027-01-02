# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN IMPLICIT-EXPLICIT STEP (lane S11): the additive Runge-Kutta pair ARK3(2)4L[2]SA of C. A. Kennedy and M. H. Carpenter, Appl. Numer. Math.
44 (2003) 139, doi:10.1016/S0168-9274(02)00138-1, for M y' = F(t, y) + g(t, y): F, L y and the implicit program, by its L-stable singly
diagonal implicit half, g by its explicit one. Four stages of order 3 with an embedded order 2.

A STAGE solves M (Y - y) = r + h gamma F(Y), r the earlier stages' part, by BDF's Newton iteration with the one matrix M - h gamma J of all
the stages, kept over steps whose length and Jacobian are kept. Its slope F(Y) is read off the solved equation, (M (Y - y) - r) / (h
gamma), not evaluated: a stiff F would multiply the iteration's error.

THE ERROR is the two orders' difference times (M - h gamma J)^-1, M's own inverse where F is not stiff, and bounded where it is (L. F.
Shampine's filter). Between steps the state is the cubic Hermite polynomial of both ends' states and slopes, of the method's order.

COST beside Newton's: two evaluations a step that the next one begins with. W: the integration's word. State: none."""
from core.width_words import uge, ugt, ule, ult, upos_inf
from pkpd.implicit_coefficients import PK_ODE_OK, PK_ODE_TOO_SMALL, _NEWTON_MAXITER, _rounding_norm
from pkpd.width_steps import oa, oint, om, omax, omin, onum, opow, oq, os
from spectral.krylov import KrylovOps
from stiff.ark_table import ARK_STAGES, ark_explicit, ark_gamma, ark_implicit, ark_less, ark_time, ark_weight
from stiff.cells import AddedOf, Combined, CopiedOf, Moved, Stretched, ZeroOf
from stiff.column import StiffArgsOf, StiffWords, word_bytes
from stiff.path import hermite_between
from stiff.start import first_step_of, mass_matrix, mass_solve
from stiff.step_cells import AddedBoth, ScaledLess
from stiff.steps import StiffSteps, least_step, newton_bound
from stiff.system import StiffOps


struct ArkStepsOf[W: DType](StiffSteps, Movable):
    comptime E = Self.W
    comptime Args = StiffArgsOf[Self.W]
    comptime BYTES = word_bytes[Self.W]()
    var y: Int
    var new: Int
    var rows: Int  # the stages' slopes, g's and F's of each stage in turn: eight vectors
    var r: Int
    var d: Int
    var dy: Int
    var right: Int
    var room: Int
    var error: Int
    var scale: Int
    var old: Int  # the last step's two ends: states, and the sums F + g with the slopes made of them when they are asked for
    var sum_old: Int
    var sum_new: Int
    var slope_old: Int
    var slope_new: Int
    var t: Scalar[Self.W]
    var t_old: Scalar[Self.W]
    var h: Scalar[Self.W]
    var h_made: Scalar[Self.W]
    var ready: Bool
    var fresh: Bool
    var old_ready: Bool
    var new_ready: Bool
    var most: Scalar[Self.W]
    var tol: Scalar[Self.W]

    def __init__[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](out self, mut ops: StiffOps[DEVICE, O, Self.W], most: Scalar[Self.W]) raises:
        var m = ops.sys.m
        ref col = ops.sys.col
        self.y = col.room[Self.W](m)
        self.new = col.room[Self.W](m)
        self.rows = col.room[Self.W](2 * ARK_STAGES * m)
        self.r = col.room[Self.W](m)
        self.d = col.room[Self.W](m)
        self.dy = col.room[Self.W](m)
        self.right = col.room[Self.W](m)
        self.room = col.room[Self.W](m)
        self.error = col.room[Self.W](m)
        self.scale = col.room[Self.W](m)
        self.old = col.room[Self.W](m)
        self.sum_old = col.room[Self.W](m)
        self.sum_new = col.room[Self.W](m)
        self.slope_old = col.room[Self.W](m)
        self.slope_new = col.room[Self.W](m)
        self.t = oint[Self.W](0)
        self.t_old = oint[Self.W](0)
        self.h = oint[Self.W](0)
        self.h_made = oint[Self.W](0)
        self.ready = False
        self.fresh = True
        self.old_ready = False
        self.new_ready = False
        self.most = most
        self.tol = newton_bound(ops.sys.rtol)

    def state(self) -> Int:
        return self.y

    def now(self) -> Scalar[Self.W]:
        return self.t

    def _first[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W]) raises:
        """The first stage's two slopes at (t, y), which are the last step's end's, and their sum."""
        var m = ops.sys.m
        ops.sys.explicit(self.t, self.y, self.rows)
        ops.sys.slope([self.t], self.y, self.rows + Self.BYTES * m)
        ops.sys.col.word_cells[AddedOf[Self.W]](m, 1, Self.Args(), StiffWords(a=self.sum_new, b=self.rows, c=self.rows + Self.BYTES * m))
        self.new_ready = False

    def begin[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], first: Scalar[Self.W],
                                                                 span: Scalar[Self.W]) raises:
        if ops.sys.algebraic > 0:
            raise Error("ValueError: mojolearn.integrate.solve_ivp: method='ARK324L2SA' takes a nonsingular mass; a differential-algebraic "
                        + "system is integrated by 'BDF' and 'Radau'")
        var none = oint[Self.W](0)
        ops.sys.linearize(none, self.y)
        ops.sys.scale(self.y, 0, self.scale)
        if not mass_matrix(ops):
            raise Error("ValueError: mojolearn.integrate.solve_ivp: mass is singular")
        self._first(ops)
        _ = self.slope_now(ops)
        if ugt(first, none):
            self.h = omin(first, span)
        else:
            self.h = first_step_of(ops, self.y, self.rows + Self.BYTES * ops.sys.m, self.slope_new, self.scale, none, span, self.most, 2)

    def _stage[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], i: Int, h: Scalar[Self.W],
                                                                  mut iterations: Int) raises -> Bool:
        """Stage i: its correction d = Y - y and its two slopes. False: Newton's iteration did not converge."""
        var m = ops.sys.m
        var none = oint[Self.W](0)
        var one = oint[Self.W](1)
        var weights = List[Scalar[Self.W]](capacity=2 * i)
        for j in range(i):  # small-loop(the stages before)
            weights.append(om(h, ark_explicit[Self.W](i, j)))
            weights.append(om(h, ark_implicit[Self.W](i, j)))
        var table = ops.sys.col.table[Self.W](weights)
        ops.sys.col.word_cells[Combined[Self.W]](m, 2 * i, Self.Args(n=m, i0=2 * i), StiffWords(a=self.r, b=self.rows, c=table))
        if i == 1:
            ops.sys.col.word_cells[ZeroOf[Self.W]](m, 1, Self.Args(), StiffWords(a=self.d))  # (a later stage begins where the one before ended)
        var c = om(h, ark_gamma[Self.W]())
        var at = oa(self.t, om(ark_time[Self.W](i), h))
        var f = self.rows + Self.BYTES * (2 * i + 1) * m
        var old = oint[Self.W](-1)
        ops.sys.col.word_cells[AddedOf[Self.W]](m, 1, Self.Args(), StiffWords(a=self.new, b=self.y, c=self.d))
        for kk in range(_NEWTON_MAXITER):  # driver-loop: over Newton's iterations
            iterations = max(iterations, kk + 1)
            ops.sys.slope([at], self.new, f)
            var massed = ops.sys.mass_of(self.d, ops.sys.B, self.room)
            ops.sys.col.word_cells[Moved[Self.W]](m, 2, Self.Args(s0=c), StiffWords(a=self.right, b=self.r, c=f))
            ops.sys.col.word_cells[ScaledLess[Self.W]](m, 2, Self.Args(s0=one), StiffWords(a=self.right, b=self.right, c=massed))
            if not ops.solve(0, self.right, self.dy, self.scale, self.tol):
                return False
            var size = ops.sys.norm(self.dy, self.scale, one)
            if not ult(size, upos_inf[Self.W]()):
                return False
            var rate = none
            var settled = ule(size, _rounding_norm(ops.sys.rtol))
            if uge(old, none) and not settled:
                rate = oq(size, old)
                if uge(rate, one):
                    return False
            ops.sys.col.word_cells[AddedBoth[Self.W]](m, 2, Self.Args(), StiffWords(a=self.new, b=self.d, c=self.dy))
            if settled or (uge(old, none) and ult(om(oq(rate, os(one, rate)), size), self.tol)):
                # F(Y) from the equation the stage solved
                var moved = ops.sys.mass_of(self.d, ops.sys.B, self.room)
                ops.sys.col.word_cells[ScaledLess[Self.W]](m, 2, Self.Args(s0=one), StiffWords(a=f, b=moved, c=self.r))
                ops.sys.col.word_cells[Stretched[Self.W]](m, 1, Self.Args(s0=oq(one, c)), StiffWords(a=f, b=f))
                ops.sys.explicit(at, self.new, self.rows + Self.BYTES * 2 * i * m)
                return True
            old = size
        return False

    def step[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], bound: Scalar[Self.W]) raises -> Int:
        var m = ops.sys.m
        var none = oint[Self.W](0)
        var one = oint[Self.W](1)
        var tenth = onum[Self.W, 0.1]()
        var half = onum[Self.W, 0.5]()
        var least = least_step(self.t)
        var h_abs = omax(omin(self.h, self.most), least)
        var current = self.fresh
        ops.sys.scale(self.y, 0, self.scale)
        while True:  # driver-loop: over the trials of one step
            if ult(h_abs, least):
                return PK_ODE_TOO_SMALL
            var t_new = omin(oa(self.t, h_abs), bound)
            var h = os(t_new, self.t)
            h_abs = h
            if h != self.h_made:
                self.ready = False
            if not self.ready:
                self.h_made = h
                self.ready = ops.sys.matrix(0, one, om(h, ark_gamma[Self.W]()), none, False)
            var iterations = 0
            var solved = self.ready
            for i in range(1, ARK_STAGES):  # driver-loop: over the stages
                if solved:
                    solved = self._stage(ops, i, h, iterations)
            if not solved:
                self.ready = False
                if not current:  # the same step with a Jacobian of its own
                    ops.sys.linearize(self.t, self.y)
                    current = True
                else:
                    h_abs = om(h_abs, half)
                continue
            var weights = List[Scalar[Self.W]](capacity=2 * ARK_STAGES)
            var parts = List[Scalar[Self.W]](capacity=2 * ARK_STAGES)
            for j in range(ARK_STAGES):  # small-loop(the stages)
                for _ in range(2):  # small-loop(the two halves, whose weights are one)
                    weights.append(om(h, ark_weight[Self.W](j)))
                    parts.append(om(h, ark_less[Self.W](j)))
            var whole = ops.sys.col.table[Self.W](weights)
            ops.sys.col.word_cells[Combined[Self.W]](m, 8, Self.Args(n=m, i0=2 * ARK_STAGES), StiffWords(a=self.right, b=self.rows, c=whole))
            mass_solve(ops, self.right, self.dy, self.scale, om(self.tol, tenth))
            ops.sys.col.word_cells[AddedOf[Self.W]](m, 1, Self.Args(), StiffWords(a=self.new, b=self.y, c=self.dy))
            var less = ops.sys.col.table[Self.W](parts)
            ops.sys.col.word_cells[Combined[Self.W]](m, 8, Self.Args(n=m, i0=2 * ARK_STAGES), StiffWords(a=self.right, b=self.rows, c=less))
            ops.sys.scale(self.y, self.new, self.room)
            var error = upos_inf[Self.W]()
            if ops.solve(0, self.right, self.error, self.room, tenth):
                error = ops.sys.norm(self.error, self.room, one)
            if not ult(error, upos_inf[Self.W]()):
                h_abs = om(h_abs, half)
                continue
            var safety = oq(om(onum[Self.W, 0.9](), oint[Self.W](2 * _NEWTON_MAXITER + 1)), oint[Self.W](2 * _NEWTON_MAXITER + iterations))
            var factor = oint[Self.W](10)
            if ugt(error, none):
                factor = omin(factor, omax(onum[Self.W, 0.2](), om(safety, opow(error, onum[Self.W, -1.0 / 3.0]()))))
            if ugt(error, one):
                h_abs = om(h_abs, omin(factor, onum[Self.W, 0.9]()))
                continue
            # accepted
            ops.sys.col.word_cells[CopiedOf[Self.W]](m, 1, Self.Args(s0=one), StiffWords(a=self.old, b=self.y))
            ops.sys.col.word_cells[CopiedOf[Self.W]](m, 1, Self.Args(s0=one), StiffWords(a=self.y, b=self.new))
            swap(self.sum_old, self.sum_new)
            swap(self.slope_old, self.slope_new)
            self.old_ready = self.new_ready
            self.t_old = self.t
            self.t = t_new
            self._first(ops)
            self.fresh = iterations >= _NEWTON_MAXITER
            if self.fresh:  # a slow iteration: the next step's matrix is made of a new Jacobian
                ops.sys.linearize(self.t, self.y)
                self.ready = False
            self.h = h_abs if uge(factor, one) and ult(factor, onum[Self.W, 1.2]()) and not self.fresh else om(h_abs, factor)
            return PK_ODE_OK
        return PK_ODE_TOO_SMALL  # not reached: the loop returns

    def slope_now[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W]) raises -> Int:
        """M^-1 (F + g) at the time reached: made once a step, where it is asked for."""
        if not self.new_ready:
            mass_solve(ops, self.sum_new, self.slope_new, self.scale, self._slope_bound())
            self.new_ready = True
        return self.slope_new

    def _slope_bound(self) -> Scalar[Self.W]:
        """A slope's error moves the state between two steps by at most h times itself: the bound of a state's, divided by h (at the start, where
        there is no step yet, the longest one)."""
        var h = os(self.t, self.t_old)
        return oq(om(self.tol, onum[Self.W, 0.1]()), h if ugt(h, oint[Self.W](0)) else self.most)

    def at[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], tl: Scalar[Self.W], dst: Int) raises:
        if not self.old_ready:
            mass_solve(ops, self.sum_old, self.slope_old, self.scale, self._slope_bound())
            self.old_ready = True
        var slope = self.slope_now(ops)
        var h = os(self.t, self.t_old)
        hermite_between(ops.sys.col, ops.sys.m, h, oq(os(tl, self.t_old), h), self.old, self.y, self.slope_old, slope, dst)


#: of a float32 run
comptime ArkSteps = ArkStepsOf[DType.float32]
