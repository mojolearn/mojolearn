# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BDF OF A LARGE STATE (lane S11): SciPy's bdf.py (orders 1 to 5, quasi-constant steps, the NDF corrections) as pkpd/ode_bodies.mojo
`bdf_step_of` has it, decision for decision, with each of its loops over components a launch over them and its dense inverse a solve of
stiff/system.mojo's. The matrix M - c J is made when the step, the order or the Jacobian changed, and kept otherwise, as there.

THE COST of a Newton iteration: F, one solve, one norm (the one read). State: none."""
from core.pinned_scalar import pk_a, pk_finite, pk_fma, pk_inf, pk_m, pk_max, pk_min, pk_pow, pk_q, pk_s
from pkpd.implicit_coefficients import (
    PK_ODE_NONFINITE, PK_ODE_OK, PK_ODE_TOO_SMALL, _MAX_FACTOR, _MAX_ORDER, _MIN_FACTOR, _NEWTON_MAXITER, _SAFETY, _bdf_alpha,
    _bdf_error_const, _compute_r, _norm_factor, _rounding_norm,
)
from spectral.krylov import KrylovOps
from stiff.cells import Added, Combined
from stiff.column import FPtr, StiffArgs, StiffWords
from stiff.start import consistent_start, first_step_of, mass_solve
from stiff.step_cells import AddedBoth, BdfAccept, BdfBegin, BdfChanged, BdfPredict, ScaledLess
from stiff.steps import StiffSteps, least_step, newton_bound
from stiff.system import StiffOps

#: a correction whose scaled norm is under this is good enough where an algebraic equation's rounding keeps Newton's rate near 1
#: (pkpd/ode_bodies.mojo `_NOISE_NORM`)
comptime NOISE_NORM = Float32(0.1)


struct BdfSteps(StiffSteps, Movable):
    var y: Int
    var f: Int
    var slope: Int
    var rows: Int  # the differences, eight vectors, and the room they are changed into
    var spare: Int
    var ahead: Int
    var new: Int
    var psi: Int
    var d: Int
    var dy: Int
    var right: Int
    var room: Int
    var scale: Int
    var t: Float32
    var h: Float32
    var h_prev: Float32
    var order: Int
    var equal: Int
    var ready: Bool  # the matrix is the current step's
    var most: Float32
    var tol: Float32

    def __init__[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](out self, mut ops: StiffOps[DEVICE, O], most: Float32) raises:
        var m = ops.sys.m
        ref col = ops.sys.col
        self.y = col.rent(m)
        self.f = col.rent(m)
        self.slope = col.rent(m)
        self.rows = col.rent(8 * m)
        self.spare = col.rent(8 * m, True)
        self.ahead = col.rent(m)
        self.new = col.rent(m)
        self.psi = col.rent(m)
        self.d = col.rent(m)
        self.dy = col.rent(m)
        self.right = col.rent(m)
        self.room = col.rent(m)
        self.scale = col.rent(m)
        self.t = Float32(0)
        self.h = Float32(0)
        self.h_prev = Float32(0)
        self.order = 1
        self.equal = 0
        self.ready = False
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
            self.h = first_step_of(ops, self.y, self.f, self.slope, self.scale, Float32(0), span, self.most, 1)
        self._resume(ops, Float32(0))

    def again[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], t: Float32, left: Float32) raises:
        """The method at time t from the state its `y` holds, `left` to go: after a jump of the state (stiff/adjoint.mojo)."""
        ops.sys.scale(self.y, 0, self.scale)
        ops.sys.linearize(t, self.y)
        ops.sys.slope([t], self.y, self.f)
        mass_solve(ops, 0, True, self.f, self.slope, self.scale, self.tol)
        self.h = first_step_of(ops, self.y, self.f, self.slope, self.scale, t, left, self.most, 1)
        self._resume(ops, t)

    def _resume[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], t: Float32) raises:
        """Order 1 at time t, from `y`, its slope and the step h."""
        self.t = t
        self.order = 1
        self.equal = 0
        self.ready = False
        self.h_prev = Float32(0)
        ops.sys.col.cells[BdfBegin](ops.sys.m, 8, StiffArgs(n=ops.sys.m, s0=self.h), StiffWords(a=self.rows, b=self.y, c=self.slope))

    def _change[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], order: Int, factor: Float32) raises:
        """SciPy's `change_D`; the matrix is another then."""
        var words = List[Float32](length=108, fill=Float32(0))
        var ws = FPtr(unsafe_from_address=Int(words.unsafe_ptr()))
        _compute_r(ws, 0, order, factor)
        _compute_r(ws, 36, order, Float32(1.0))
        for i in range(order + 1):  # small-loop(a 6 x 6 matrix)
            for j in range(order + 1):
                var acc = Float32(0)
                for k in range(order + 1):
                    acc = pk_fma(ws[unsafe_offset=i * 6 + k], ws[unsafe_offset=36 + k * 6 + j], acc)
                ws[unsafe_offset=72 + i * 6 + j] = acc
        var made = List[Float32](capacity=36)
        for i in range(36):  # small-loop(a 6 x 6 matrix)
            made.append(words[72 + i])
        _ = len(words)  # written through its address above
        var table = ops.sys.col.table(made)
        var m = ops.sys.m
        ops.sys.col.cells[BdfChanged](8 * m, order + 1, StiffArgs(n=m, i0=order), StiffWords(a=self.spare, b=self.rows, c=table))
        swap(self.rows, self.spare)
        self.equal = 0

    def step[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], bound: Float32) raises -> Int:
        var m = ops.sys.m
        var mixed = ops.sys.algebraic > 0
        var least = least_step(self.t)
        var h_abs = self.h
        if self.h > self.most:
            h_abs = self.most
            self._change(ops, self.order, pk_q(self.most, self.h))
            self.ready = False
        elif self.h < least:
            h_abs = least
            self._change(ops, self.order, pk_q(least, self.h))
            self.ready = False
        var order = self.order
        var current = False
        while True:  # driver-loop: over the trials of one step
            if h_abs < least:
                return PK_ODE_TOO_SMALL
            var t_new = pk_a(self.t, h_abs)
            if t_new > bound:
                t_new = bound
                self._change(ops, order, pk_q(pk_s(t_new, self.t), h_abs))
                self.ready = False
            h_abs = pk_s(t_new, self.t)
            var alpha = _bdf_alpha(order)
            var c = pk_q(h_abs, alpha)
            var converged = False
            var iterations = 0
            while not converged:  # driver-loop: over at most two Newton solves (the second with a fresh Jacobian)
                ops.sys.col.cells[BdfPredict](
                    m, 4 * order, StiffArgs(n=m, i0=order, i1=ops.sys.n, s0=ops.sys.rtol, s1=alpha),
                    StiffWords(a=self.ahead, b=self.rows, c=self.d, d=ops.sys.atol, e=self.psi, f=self.scale))
                if not self.ready:
                    self.ready = ops.sys.matrix(0, Float32(1), c, Float32(0), False)
                    if not self.ready:
                        break
                var old = Float32(-1)
                for kk in range(_NEWTON_MAXITER):  # driver-loop: over Newton's iterations
                    iterations = kk + 1
                    # the state is the prediction and the correction so far; the residual c F - M (psi + d)
                    ops.sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=self.new, b=self.ahead, c=self.d))
                    ops.sys.slope([t_new], self.new, self.f)
                    ops.sys.col.cells[Added](m, 1, StiffArgs(), StiffWords(a=self.right, b=self.psi, c=self.d))
                    var massed = ops.sys.mass_of(self.right, ops.sys.B, self.room)
                    ops.sys.col.cells[ScaledLess](m, 2, StiffArgs(s0=c), StiffWords(a=self.right, b=self.f, c=massed))
                    if not ops.solve(0, self.right, self.dy, self.scale, self.tol):
                        break
                    var size = ops.sys.norm(self.dy, self.scale, Float32(1))
                    if not (size < pk_inf()):
                        break
                    var rated = old >= Float32(0)
                    var rate = Float32(0)
                    var settled = size <= _rounding_norm(ops.sys.rtol)
                    if rated and not settled:
                        rate = pk_q(size, old)
                        if rate >= Float32(1):
                            converged = mixed and size <= NOISE_NORM
                            break
                        var left = Float32(1)
                        for _ in range(_NEWTON_MAXITER - kk):  # small-loop(a power)
                            left = pk_m(left, rate)
                        if pk_m(pk_q(left, pk_s(Float32(1), rate)), size) > self.tol:
                            converged = mixed and size <= NOISE_NORM
                            break
                    ops.sys.col.cells[AddedBoth](m, 2, StiffArgs(), StiffWords(a=self.new, b=self.d, c=self.dy))
                    if size == Float32(0) or settled or (rated and pk_m(pk_q(rate, pk_s(Float32(1), rate)), size) < self.tol):
                        converged = True
                        break
                    old = size
                if not converged:
                    if current:
                        break
                    ops.sys.linearize(t_new, self.ahead)
                    self.ready = False
                    current = True
            if not converged:
                h_abs = pk_m(h_abs, Float32(0.5))
                self._change(ops, order, Float32(0.5))
                self.ready = False
                continue
            var safety = pk_q(pk_m(_SAFETY, Float32(2 * _NEWTON_MAXITER + 1)), Float32(2 * _NEWTON_MAXITER + iterations))
            ops.sys.scale(self.new, 0, self.scale)
            var error = ops.sys.norm(self.d, self.scale, _bdf_error_const(order))
            if error > Float32(1):
                var factor = _MIN_FACTOR
                if pk_finite(error):
                    factor = pk_max(_MIN_FACTOR, pk_m(safety, pk_pow(error, pk_q(Float32(-1), Float32(order + 1)))))
                h_abs = pk_m(h_abs, factor)
                self._change(ops, order, factor)
                if mixed or ops.sys.turned or ops.sys.unmade():
                    self.ready = False
                continue
            self.equal += 1
            self.t = t_new
            self.h = h_abs
            self.h_prev = h_abs
            ops.sys.col.cells[BdfAccept](m, order + 4, StiffArgs(n=m, i0=order), StiffWords(a=self.rows, b=self.d, c=self.y, d=self.new))
            if self.equal < order + 1:
                return PK_ODE_OK
            var less = pk_inf()
            if order > 1:
                less = ops.sys.norm(self.rows + 4 * order * m, self.scale, _bdf_error_const(order - 1))
            var more = pk_inf()
            if order < _MAX_ORDER:
                more = ops.sys.norm(self.rows + 4 * (order + 2) * m, self.scale, _bdf_error_const(order + 1))
            var best = _norm_factor(less, order)
            var change = -1
            var same = _norm_factor(error, order + 1)
            if same > best:
                best = same
                change = 0
            var up = _norm_factor(more, order + 2)
            if up > best:
                best = up
                change = 1
            self.order = order + change
            var factor = pk_min(_MAX_FACTOR, pk_m(safety, best))
            self.h = pk_m(self.h, factor)
            self._change(ops, self.order, factor)
            self.ready = False
            return PK_ODE_OK
        return PK_ODE_NONFINITE  # not reached: the loop returns

    def at[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O], tl: Float32, dst: Int) raises:
        """SciPy's BdfDenseOutput, in the differences of the next step h, whose polynomial is the last step's: y = D0 + sum_j D_{j+1}
        prod_{q<=j} (tl - (t - h q)) / (h (1 + q))."""
        var weights = List[Float32](capacity=self.order + 1)
        weights.append(Float32(1))
        var p = Float32(1)
        for j in range(self.order):  # small-loop(the order)
            var shift = pk_s(self.t, pk_m(self.h, Float32(j)))
            p = pk_m(p, pk_q(pk_s(tl, shift), pk_m(self.h, Float32(1 + j))))
            weights.append(p)
        var table = ops.sys.col.table(weights)
        ops.sys.col.cells[Combined](ops.sys.m, self.order + 1, StiffArgs(n=ops.sys.m, i0=self.order + 1),
                                    StiffWords(a=dst, b=self.rows, c=table))

    def slope_now[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O]) raises -> Int:
        """The slope of that polynomial at its end, sum_j D_{j+1} / (h (j + 1)): no evaluation and no system with M; at the start the slope the
        start found."""
        if self.h_prev == Float32(0):
            return self.slope
        var weights = List[Float32](capacity=self.order + 1)
        weights.append(Float32(0))
        for j in range(self.order):  # small-loop(the order)
            weights.append(pk_q(Float32(1), pk_m(self.h, Float32(j + 1))))
        var table = ops.sys.col.table(weights)
        ops.sys.col.cells[Combined](ops.sys.m, self.order + 1, StiffArgs(n=ops.sys.m, i0=self.order + 1),
                                    StiffWords(a=self.slope, b=self.rows, c=table))
        return self.slope
