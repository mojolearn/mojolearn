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

COST beside Newton's: two evaluations a step that the next one begins with. State: none."""
from core.pinned_scalar import pk_a, pk_inf, pk_m, pk_max, pk_min, pk_pow, pk_q, pk_s
from pkpd.implicit_coefficients import (
    PK_ODE_OK, PK_ODE_TOO_SMALL, _MAX_FACTOR, _MIN_FACTOR, _NEWTON_MAXITER, _SAFETY, _rounding_norm,
)
from spectral.krylov import KrylovOps
from stiff.cells import Added, Combined, Copied, Moved, Stretched, Zero
from stiff.column import StiffArgs, StiffWords
from stiff.path import hermite_between
from stiff.start import first_step_of, mass_matrix, mass_solve
from stiff.step_cells import AddedBoth, ScaledLess
from stiff.steps import StiffSteps, least_step, newton_bound
from stiff.system import StiffOps

comptime ARK_STAGES = 4
comptime ARK_GAMMA = Float32(1767732205903.0 / 4055673282236.0)


def ark_time(i: Int) -> Float32:
    """The stages' times."""
    if i == 0:
        return Float32(0)
    if i == 1:
        return Float32(1767732205903.0 / 2027836641118.0)
    return Float32(3.0 / 5.0) if i == 2 else Float32(1)


def ark_explicit(i: Int, j: Int) -> Float32:
    """The explicit half's a_ij, j < i."""
    if i == 1:
        return Float32(1767732205903.0 / 2027836641118.0)
    if i == 2:
        return Float32(5535828885825.0 / 10492691773637.0) if j == 0 else Float32(788022342437.0 / 10882634858940.0)
    if j == 0:
        return Float32(6485989280629.0 / 16251701735622.0)
    return Float32(-4246266847089.0 / 9704473918619.0) if j == 1 else Float32(10755448449292.0 / 10357097424841.0)


def ark_implicit(i: Int, j: Int) -> Float32:
    """The implicit half's a_ij, j < i; its last row and gamma are both halves' weights b."""
    if i == 1:
        return ARK_GAMMA
    if i == 2:
        return Float32(2746238789719.0 / 10658868560708.0) if j == 0 else Float32(-640167445237.0 / 6845629431997.0)
    if j == 0:
        return Float32(1471266399579.0 / 7840856788654.0)
    return Float32(-4482444167858.0 / 7529755066697.0) if j == 1 else Float32(11266239266428.0 / 11593286722821.0)


def ark_weight(j: Int) -> Float32:
    return ARK_GAMMA if j == 3 else ark_implicit(3, j)


def ark_less(j: Int) -> Float32:
    """b_j less the embedded order's weight (the quotients subtracted in float64)."""
    if j == 0:
        return Float32(1471266399579.0 / 7840856788654.0 - 2756255671327.0 / 12835298489170.0)
    if j == 1:
        return Float32(-4482444167858.0 / 7529755066697.0 + 10771552573575.0 / 22201958757719.0)
    if j == 2:
        return Float32(11266239266428.0 / 11593286722821.0 - 9247589265047.0 / 10645013368117.0)
    return Float32(1767732205903.0 / 4055673282236.0 - 2193209047091.0 / 5459859503100.0)


struct ArkSteps(StiffSteps, Movable):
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
    var t: Float32
    var t_old: Float32
    var h: Float32
    var h_made: Float32
    var ready: Bool
    var fresh: Bool
    var old_ready: Bool
    var new_ready: Bool
    var most: Float32
    var tol: Float32

    def __init__[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](out self, mut ops: StiffOps[DEVICE, O], most: Float32) raises:
        var m = ops.sys.m
        ref col = ops.sys.col
        self.y = col.rent(m)
        self.new = col.rent(m)
        self.rows = col.rent(2 * ARK_STAGES * m)
        self.r = col.rent(m)
        self.d = col.rent(m)
        self.dy = col.rent(m)
        self.right = col.rent(m)
        self.room = col.rent(m)
        self.error = col.rent(m)
        self.scale = col.rent(m)
        self.old = col.rent(m)
        self.sum_old = col.rent(m)
        self.sum_new = col.rent(m)
        self.slope_old = col.rent(m)
        self.slope_new = col.rent(m)
        self.t = Float32(0)
        self.t_old = Float32(0)
        self.h = Float32(0)
        self.h_made = Float32(0)
        self.ready = False
        self.fresh = True
        self.old_ready = False
        self.new_ready = False
        self.most = most
        self.tol = newton_bound(ops.sys.rtol)

    def state(self) -> Int:
        return self.y

    def now(self) -> Float32:
        return self.t

    def _first[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O]) raises:
        """The first stage's two slopes at (t, y), which are the last step's end's, and their sum."""
        var m = ops.sys.m
        ops.sys.explicit(self.t, self.y, self.rows)
        ops.sys.slope([self.t], self.y, self.rows + 4 * m)
        ops.sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=self.sum_new, b=self.rows, c=self.rows + 4 * m))
        self.new_ready = False

    def begin[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], first: Float32, span: Float32) raises:
        if ops.sys.algebraic > 0:
            raise Error("ValueError: mojolearn.integrate.solve_ivp: method='ARK324L2SA' takes a nonsingular mass; a differential-algebraic "
                        + "system is integrated by 'BDF' and 'Radau'")
        ops.sys.linearize(Float32(0), self.y)
        ops.sys.scale(self.y, 0, self.scale)
        if not mass_matrix(ops):
            raise Error("ValueError: mojolearn.integrate.solve_ivp: mass is singular")
        self._first(ops)
        _ = self.slope_now(ops)
        if first > Float32(0):
            self.h = pk_min(first, span)
        else:
            self.h = first_step_of(ops, self.y, self.rows + 4 * ops.sys.m, self.slope_new, self.scale, Float32(0), span, self.most, 2)

    def _stage[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], i: Int, h: Float32,
                                                                  mut iterations: Int) raises -> Bool:
        """Stage i: its correction d = Y - y and its two slopes. False: Newton's iteration did not converge."""
        var m = ops.sys.m
        var weights = List[Float32](capacity=2 * i)
        for j in range(i):  # small-loop(the stages before)
            weights.append(pk_m(h, ark_explicit(i, j)))
            weights.append(pk_m(h, ark_implicit(i, j)))
        var table = ops.sys.col.table(weights)
        ops.sys.col.cells[Combined](m, 2 * i, StiffArgs(n=m, i0=2 * i), StiffWords(a=self.r, b=self.rows, c=table))
        if i == 1:
            ops.sys.col.cells[Zero](m, 1, StiffArgs(), StiffWords(a=self.d))  # (a later stage begins where the one before ended)
        var c = pk_m(h, ARK_GAMMA)
        var at = pk_a(self.t, pk_m(ark_time(i), h))
        var f = self.rows + 4 * (2 * i + 1) * m
        var old = Float32(-1)
        ops.sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=self.new, b=self.y, c=self.d))
        for kk in range(_NEWTON_MAXITER):  # driver-loop: over Newton's iterations
            iterations = max(iterations, kk + 1)
            ops.sys.slope([at], self.new, f)
            var massed = ops.sys.mass_of(self.d, ops.sys.B, self.room)
            ops.sys.col.cells[Moved](m, 2, StiffArgs(s0=c), StiffWords(a=self.right, b=self.r, c=f))
            ops.sys.col.cells[ScaledLess](m, 2, StiffArgs(s0=Float32(1)), StiffWords(a=self.right, b=self.right, c=massed))
            if not ops.solve(0, self.right, self.dy, self.scale, self.tol):
                return False
            var size = ops.sys.norm(self.dy, self.scale, Float32(1))
            if not (size < pk_inf()):
                return False
            var rate = Float32(0)
            var settled = size <= _rounding_norm(ops.sys.rtol)
            if old >= Float32(0) and not settled:
                rate = pk_q(size, old)
                if rate >= Float32(1):
                    return False
            ops.sys.col.cells[AddedBoth](m, 2, StiffArgs(), StiffWords(a=self.new, b=self.d, c=self.dy))
            if settled or (old >= Float32(0) and pk_m(pk_q(rate, pk_s(Float32(1), rate)), size) < self.tol):
                # F(Y) from the equation the stage solved
                var moved = ops.sys.mass_of(self.d, ops.sys.B, self.room)
                ops.sys.col.cells[ScaledLess](m, 2, StiffArgs(s0=Float32(1)), StiffWords(a=f, b=moved, c=self.r))
                ops.sys.col.cells[Stretched](m, 1, StiffArgs(s0=pk_q(Float32(1), c)), StiffWords(a=f, b=f))
                ops.sys.explicit(at, self.new, self.rows + 4 * 2 * i * m)
                return True
            old = size
        return False

    def step[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], bound: Float32) raises -> Int:
        var m = ops.sys.m
        var least = least_step(self.t)
        var h_abs = pk_max(pk_min(self.h, self.most), least)
        var current = self.fresh
        ops.sys.scale(self.y, 0, self.scale)
        while True:  # driver-loop: over the trials of one step
            if h_abs < least:
                return PK_ODE_TOO_SMALL
            var t_new = pk_min(pk_a(self.t, h_abs), bound)
            var h = pk_s(t_new, self.t)
            h_abs = h
            if h != self.h_made:
                self.ready = False
            if not self.ready:
                self.h_made = h
                self.ready = ops.sys.matrix(0, Float32(1), pk_m(h, ARK_GAMMA), Float32(0), False)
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
                    h_abs = pk_m(h_abs, Float32(0.5))
                continue
            var weights = List[Float32](capacity=2 * ARK_STAGES)
            var parts = List[Float32](capacity=2 * ARK_STAGES)
            for j in range(ARK_STAGES):  # small-loop(the stages)
                for _ in range(2):  # small-loop(the two halves, whose weights are one)
                    weights.append(pk_m(h, ark_weight(j)))
                    parts.append(pk_m(h, ark_less(j)))
            var whole = ops.sys.col.table(weights)
            ops.sys.col.cells[Combined](m, 8, StiffArgs(n=m, i0=2 * ARK_STAGES), StiffWords(a=self.right, b=self.rows, c=whole))
            mass_solve(ops, self.right, self.dy, self.scale, pk_m(self.tol, Float32(0.1)))
            ops.sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=self.new, b=self.y, c=self.dy))
            var less = ops.sys.col.table(parts)
            ops.sys.col.cells[Combined](m, 8, StiffArgs(n=m, i0=2 * ARK_STAGES), StiffWords(a=self.right, b=self.rows, c=less))
            ops.sys.scale(self.y, self.new, self.room)
            var error = pk_inf()
            if ops.solve(0, self.right, self.error, self.room, Float32(0.1)):
                error = ops.sys.norm(self.error, self.room, Float32(1))
            if not (error < pk_inf()):
                h_abs = pk_m(h_abs, Float32(0.5))
                continue
            var safety = pk_q(pk_m(_SAFETY, Float32(2 * _NEWTON_MAXITER + 1)), Float32(2 * _NEWTON_MAXITER + iterations))
            var factor = _MAX_FACTOR
            if error > Float32(0):
                factor = pk_min(_MAX_FACTOR, pk_max(_MIN_FACTOR, pk_m(safety, pk_pow(error, Float32(-1.0 / 3.0)))))
            if error > Float32(1):
                h_abs = pk_m(h_abs, pk_min(factor, Float32(0.9)))
                continue
            # accepted
            ops.sys.col.cells[Copied](m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=self.old, b=self.y))
            ops.sys.col.cells[Copied](m, 1, StiffArgs(s0=Float32(1)), StiffWords(a=self.y, b=self.new))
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
            self.h = h_abs if factor >= Float32(1) and factor < Float32(1.2) and not self.fresh else pk_m(h_abs, factor)
            return PK_ODE_OK
        return PK_ODE_TOO_SMALL  # not reached: the loop returns

    def slope_now[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O]) raises -> Int:
        """M^-1 (F + g) at the time reached: made once a step, where it is asked for."""
        if not self.new_ready:
            mass_solve(ops, self.sum_new, self.slope_new, self.scale, self._slope_bound())
            self.new_ready = True
        return self.slope_new

    def _slope_bound(self) -> Float32:
        """A slope's error moves the state between two steps by at most h times itself: the bound of a state's, divided by h (at the start, where
        there is no step yet, the longest one)."""
        var h = pk_s(self.t, self.t_old)
        return pk_q(pk_m(self.tol, Float32(0.1)), h if h > Float32(0) else self.most)

    def at[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], tl: Float32, dst: Int) raises:
        if not self.old_ready:
            mass_solve(ops, self.sum_old, self.slope_old, self.scale, self._slope_bound())
            self.old_ready = True
        var slope = self.slope_now(ops)
        var h = pk_s(self.t, self.t_old)
        hermite_between(ops.sys.col, ops.sys.m, h, pk_q(pk_s(tl, self.t_old), h), self.old, self.y, self.slope_old, slope, dst)
