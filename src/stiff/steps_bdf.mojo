# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""BDF OF A LARGE STATE (lane S11): SciPy's bdf.py (orders 1 to 5, quasi-constant steps, the NDF corrections) as pkpd/ode_bodies.mojo
`bdf_step_of` has it, decision for decision, with each of its loops over components a launch over them and its dense inverse a solve of
stiff/system.mojo's. The matrix M - c J is made when the step, the order or the Jacobian changed, and kept otherwise, as there.

THE COST of a Newton iteration: F, one solve, one norm (the one read). W: the integration's word. State: none."""
from core.width_words import uge, ugt, ule, ult, upos_inf
from pkpd.implicit_coefficients import (
    PK_ODE_NONFINITE, PK_ODE_OK, PK_ODE_TOO_SMALL, _MAX_ORDER, _NEWTON_MAXITER, _bdf_alpha, _bdf_error_const, _compute_r, _norm_factor,
    _rounding_norm,
)
from pkpd.width_steps import WPtr, oa, ofinite, ofma, oint, om, omax, omin, onum, opow, oq, os
from spectral.krylov import KrylovOps
from stiff.cells import AddedOf, Combined
from stiff.column import StiffArgsOf, StiffWords, word_bytes
from stiff.start import consistent_start, first_step_of
from stiff.step_cells import AddedBoth, BdfAccept, BdfBegin, BdfChanged, BdfPredict, ScaledLess
from stiff.steps import StiffSteps, least_step, newton_bound
from stiff.system import StiffOps

#: a correction whose scaled norm is under this is good enough where an algebraic equation's rounding keeps Newton's rate near 1
#: (pkpd/ode_bodies.mojo `_NOISE_NORM`)
comptime NOISE_NORM = 0.1


struct BdfStepsOf[W: DType](StiffSteps, Movable):
    comptime E = Self.W
    comptime Args = StiffArgsOf[Self.W]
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
    var t: Scalar[Self.W]
    var h: Scalar[Self.W]
    var h_prev: Scalar[Self.W]
    var order: Int
    var equal: Int
    var ready: Bool  # the matrix is the current step's
    var most: Scalar[Self.W]
    var tol: Scalar[Self.W]

    def __init__[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](out self, mut ops: StiffOps[DEVICE, O, Self.W], most: Scalar[Self.W]) raises:
        var m = ops.sys.m
        ref col = ops.sys.col
        self.y = col.room[Self.W](m)
        self.f = col.room[Self.W](m)
        self.slope = col.room[Self.W](m)
        self.rows = col.room[Self.W](8 * m)
        self.spare = col.room[Self.W](8 * m, True)
        self.ahead = col.room[Self.W](m)
        self.new = col.room[Self.W](m)
        self.psi = col.room[Self.W](m)
        self.d = col.room[Self.W](m)
        self.dy = col.room[Self.W](m)
        self.right = col.room[Self.W](m)
        self.room = col.room[Self.W](m)
        self.scale = col.room[Self.W](m)
        self.t = oint[Self.W](0)
        self.h = oint[Self.W](0)
        self.h_prev = oint[Self.W](0)
        self.order = 1
        self.equal = 0
        self.ready = False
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
            self.h = first_step_of(ops, self.y, self.f, self.slope, self.scale, none, span, self.most, 1)
        self._resume(ops, none)

    def again[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], t: Scalar[Self.W],
                                                                 left: Scalar[Self.W]) raises:
        """The method at time t from the state its `y` holds, `left` to go: after a jump of the state (stiff/adjoint.mojo)."""
        consistent_start(ops, self.y, self.f, self.slope, self.scale, left, self.tol, t)
        self.h = first_step_of(ops, self.y, self.f, self.slope, self.scale, t, left, self.most, 1)
        self._resume(ops, t)

    def _resume[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], t: Scalar[Self.W]) raises:
        """Order 1 at time t, from `y`, its slope and the step h."""
        self.t = t
        self.order = 1
        self.equal = 0
        self.ready = False
        self.h_prev = oint[Self.W](0)
        ops.sys.col.word_cells[BdfBegin[Self.W]](ops.sys.m, 8, Self.Args(n=ops.sys.m, s0=self.h), StiffWords(a=self.rows, b=self.y, c=self.slope))

    def _change[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], order: Int,
                                                                   factor: Scalar[Self.W]) raises:
        """SciPy's `change_D`; the matrix is another then."""
        var words = List[Scalar[Self.W]](length=108, fill=oint[Self.W](0))
        var ws = WPtr[Self.W](unsafe_from_address=Int(words.unsafe_ptr()))
        _compute_r(ws, 0, order, factor)
        _compute_r(ws, 36, order, oint[Self.W](1))
        for i in range(order + 1):  # small-loop(a 6 x 6 matrix)
            for j in range(order + 1):
                var acc = oint[Self.W](0)
                for k in range(order + 1):
                    acc = ofma(ws[unsafe_offset=i * 6 + k], ws[unsafe_offset=36 + k * 6 + j], acc)
                ws[unsafe_offset=72 + i * 6 + j] = acc
        var made = List[Scalar[Self.W]](capacity=36)
        for i in range(36):  # small-loop(a 6 x 6 matrix)
            made.append(words[72 + i])
        _ = len(words)  # written through its address above
        var table = ops.sys.col.table[Self.W](made)
        var m = ops.sys.m
        ops.sys.col.word_cells[BdfChanged[Self.W]](8 * m, order + 1, Self.Args(n=m, i0=order), StiffWords(a=self.spare, b=self.rows, c=table))
        swap(self.rows, self.spare)
        self.equal = 0

    def step[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], bound: Scalar[Self.W]) raises -> Int:
        var m = ops.sys.m
        var none = oint[Self.W](0)
        var one = oint[Self.W](1)
        var half = onum[Self.W, 0.5]()
        var noise = onum[Self.W, NOISE_NORM]()
        var mixed = ops.sys.algebraic > 0
        var least = least_step(self.t)
        var h_abs = self.h
        if ugt(self.h, self.most):
            h_abs = self.most
            self._change(ops, self.order, oq(self.most, self.h))
            self.ready = False
        elif ult(self.h, least):
            h_abs = least
            self._change(ops, self.order, oq(least, self.h))
            self.ready = False
        var order = self.order
        var current = False
        while True:  # driver-loop: over the trials of one step
            if ult(h_abs, least):
                return PK_ODE_TOO_SMALL
            var t_new = oa(self.t, h_abs)
            if ugt(t_new, bound):
                t_new = bound
                self._change(ops, order, oq(os(t_new, self.t), h_abs))
                self.ready = False
            h_abs = os(t_new, self.t)
            var alpha = _bdf_alpha[Self.W](order)
            var c = oq(h_abs, alpha)
            var converged = False
            var iterations = 0
            while not converged:  # driver-loop: over at most two Newton solves (the second with a fresh Jacobian)
                ops.sys.col.word_cells[BdfPredict[Self.W]](
                    m, 4 * order, Self.Args(n=m, i0=order, i1=ops.sys.n, s0=ops.sys.rtol, s1=alpha),
                    StiffWords(a=self.ahead, b=self.rows, c=self.d, d=ops.sys.atol, e=self.psi, f=self.scale))
                if not self.ready:
                    self.ready = ops.sys.matrix(0, one, c, none, False)
                    if not self.ready:
                        break
                var old = oint[Self.W](-1)
                for kk in range(_NEWTON_MAXITER):  # driver-loop: over Newton's iterations
                    iterations = kk + 1
                    # the state is the prediction and the correction so far; the residual c F - M (psi + d)
                    ops.sys.col.word_cells[AddedOf[Self.W]](m, 1, Self.Args(), StiffWords(a=self.new, b=self.ahead, c=self.d))
                    ops.sys.slope([t_new], self.new, self.f)
                    ops.sys.col.word_cells[AddedOf[Self.W]](m, 1, Self.Args(), StiffWords(a=self.right, b=self.psi, c=self.d))
                    var massed = ops.sys.mass_of(self.right, ops.sys.B, self.room)
                    ops.sys.col.word_cells[ScaledLess[Self.W]](m, 2, Self.Args(s0=c), StiffWords(a=self.right, b=self.f, c=massed))
                    if not ops.solve(0, self.right, self.dy, self.scale, self.tol):
                        break
                    var size = ops.sys.norm(self.dy, self.scale, one)
                    if not ult(size, upos_inf[Self.W]()):
                        break
                    var rated = uge(old, none)
                    var rate = none
                    var settled = ule(size, _rounding_norm(ops.sys.rtol))
                    if rated and not settled:
                        rate = oq(size, old)
                        if uge(rate, one):
                            converged = mixed and ule(size, noise)
                            break
                        var left = one
                        for _ in range(_NEWTON_MAXITER - kk):  # small-loop(a power)
                            left = om(left, rate)
                        if ugt(om(oq(left, os(one, rate)), size), self.tol):
                            converged = mixed and ule(size, noise)
                            break
                    ops.sys.col.word_cells[AddedBoth[Self.W]](m, 2, Self.Args(), StiffWords(a=self.new, b=self.d, c=self.dy))
                    if ule(size, none) or settled or (rated and ult(om(oq(rate, os(one, rate)), size), self.tol)):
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
                h_abs = om(h_abs, half)
                self._change(ops, order, half)
                self.ready = False
                continue
            var safety = oq(om(onum[Self.W, 0.9](), oint[Self.W](2 * _NEWTON_MAXITER + 1)), oint[Self.W](2 * _NEWTON_MAXITER + iterations))
            ops.sys.scale(self.new, 0, self.scale)
            var error = ops.sys.norm(self.d, self.scale, _bdf_error_const[Self.W](order))
            if ugt(error, one):
                var factor = onum[Self.W, 0.2]()
                if ofinite(error):
                    factor = omax(factor, om(safety, opow(error, oq(oint[Self.W](-1), oint[Self.W](order + 1)))))
                h_abs = om(h_abs, factor)
                self._change(ops, order, factor)
                if mixed or ops.sys.turned or ops.sys.unmade():
                    self.ready = False
                continue
            self.equal += 1
            self.t = t_new
            self.h = h_abs
            self.h_prev = h_abs
            ops.sys.col.word_cells[BdfAccept[Self.W]](m, order + 4, Self.Args(n=m, i0=order), StiffWords(a=self.rows, b=self.d, c=self.y, d=self.new))
            if self.equal < order + 1:
                return PK_ODE_OK
            var less = upos_inf[Self.W]()
            if order > 1:
                less = ops.sys.norm(self.rows + word_bytes[Self.W]() * order * m, self.scale, _bdf_error_const[Self.W](order - 1))
            var more = upos_inf[Self.W]()
            if order < _MAX_ORDER:
                more = ops.sys.norm(self.rows + word_bytes[Self.W]() * (order + 2) * m, self.scale, _bdf_error_const[Self.W](order + 1))
            var best = _norm_factor(less, order)
            var change = -1
            var same = _norm_factor(error, order + 1)
            if ugt(same, best):
                best = same
                change = 0
            var up = _norm_factor(more, order + 2)
            if ugt(up, best):
                best = up
                change = 1
            self.order = order + change
            var factor = omin(oint[Self.W](10), om(safety, best))
            self.h = om(self.h, factor)
            self._change(ops, self.order, factor)
            self.ready = False
            return PK_ODE_OK
        return PK_ODE_NONFINITE  # not reached: the loop returns

    def at[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W], tl: Scalar[Self.W], dst: Int) raises:
        """SciPy's BdfDenseOutput, in the differences of the next step h, whose polynomial is the last step's: y = D0 + sum_j D_{j+1}
        prod_{q<=j} (tl - (t - h q)) / (h (1 + q))."""
        var weights = List[Scalar[Self.W]](capacity=self.order + 1)
        weights.append(oint[Self.W](1))
        var p = oint[Self.W](1)
        for j in range(self.order):  # small-loop(the order)
            var shift = os(self.t, om(self.h, oint[Self.W](j)))
            p = om(p, oq(os(tl, shift), om(self.h, oint[Self.W](1 + j))))
            weights.append(p)
        var table = ops.sys.col.table[Self.W](weights)
        ops.sys.col.word_cells[Combined[Self.W]](ops.sys.m, self.order + 1, Self.Args(n=ops.sys.m, i0=self.order + 1),
                                                 StiffWords(a=dst, b=self.rows, c=table))

    def slope_now[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](mut self, mut ops: StiffOps[DEVICE, O, Self.W]) raises -> Int:
        """The slope of that polynomial at its end, sum_j D_{j+1} / (h (j + 1)): no evaluation and no system with M; at the start the slope the
        start found."""
        if not ugt(self.h_prev, oint[Self.W](0)):
            return self.slope
        var weights = List[Scalar[Self.W]](capacity=self.order + 1)
        weights.append(oint[Self.W](0))
        for j in range(self.order):  # small-loop(the order)
            weights.append(oq(oint[Self.W](1), om(self.h, oint[Self.W](j + 1))))
        var table = ops.sys.col.table[Self.W](weights)
        ops.sys.col.word_cells[Combined[Self.W]](ops.sys.m, self.order + 1, Self.Args(n=ops.sys.m, i0=self.order + 1),
                                                 StiffWords(a=self.slope, b=self.rows, c=table))
        return self.slope


#: of a float32 run
comptime BdfSteps = BdfStepsOf[DType.float32]
