# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""least_squares(tr_solver='lsmr') (lane w787; scipy/optimize/_lsq/trf.py and dogbox.py): the trust-region subproblem
without a factorization, for `lsq_trf` and `lsq_dogbox` (optimize/lsq_body.mojo), which ask it through `LsqRegion` and
`LsqNewton`.

trf     the subproblem is solved in the plane of the scaled gradient and of LSMR's Gauss-Newton step (Byrd, Schnabel
        and Shultz, 1988; scipy's `solve_trust_region_2d`). With `regularize` the least squares get the term
        sqrt(-q / delta^2) I, q the model's value at its least point along the gradient inside the region.
dogbox  the Newton step over the free variables is LSMR's, in the variables divided by their scales.

LSMR is spectral/krylov_unit.mojo `unit_lsmr`; its damping is the diagonal block below the Jacobian, which bounds put
there anyway. A reduced model [R | Q^T r] (optimize/lsq_body.mojo) gives it the products of the whole Jacobian, since Q
is orthogonal. In the plane the 2 x 2 matrix is split by one Jacobi rotation, and the multiplier that puts the step on
the border found by Newton's iteration on 1 / |p| - 1 / delta between bounds that shrink (scipy: the roots of a quartic;
the same point, since the matrix has no negative direction). Host code of both columns; every operation a seam of
checks/numerics.mojo, sums ascending. No state."""
from checks.numerics import _nd_add, _nd_div, _nd_inf, _nd_mul, _nd_sub
from optimize.linalg_body import PF, opt_abs, opt_dot, opt_max, opt_min, opt_sqrt
from optimize.lsq_body import (
    LsqAnswer, LsqNewton, LsqProblem, LsqRegion, LsqSettings, LsqQrNewton, _Region, _image, _inner, _least_on,
    lsq_dogbox, lsq_trf,
)
from optimize.lsq_cells import LSQ_EPS, lsq_at
from optimize.trf_linear_body import _Augmented
from pmx.words import pmx_jacobi_cs, pmx_jacobi_init, pmx_rotate_cols, pmx_rotate_rows
from spectral.krylov_unit import unit_lsmr, unit_lsmr_scratch

comptime _BORDER_TRIALS = 60


@fieldwise_init
struct LsmrSettings(Copyable, Movable):
    """tr_solver and tr_options: `on` for 'lsmr'; maxiter 0 is LSMR's own, the unknowns or the residuals, whichever
    are fewer."""

    var on: Bool
    var damp: Float32
    var atol: Float32
    var btol: Float32
    var conlim: Float32
    var maxiter: Int
    var regularize: Bool


def lsmr_defaults(on: Bool) -> LsmrSettings:
    """scipy's: damp 0, atol and btol 1e-6, conlim 1e8, regularize."""
    return LsmrSettings(on, Float32(0), Float32(1e-6), Float32(1e-6), Float32(1e8), 0, True)


def _lsmr(J: PF, d: PF, c: PF, rhs: PF, m: Int, n: Int, t: LsmrSettings, own_iterations: Int, x: PF, own: PF):
    """The least |[J diag(d); diag(c)] x - rhs| by LSMR from 0 (rhs: m + n words), in at most `own_iterations` where
    the caller gave no maxiter: the smaller side of the matrix scipy hands LSMR."""
    var whole = _Augmented(J.unsafe_origin_cast[MutUntrackedOrigin](), d.unsafe_origin_cast[MutUntrackedOrigin](),
                           c.unsafe_origin_cast[MutUntrackedOrigin](), m, n)
    var most = t.maxiter if t.maxiter > 0 else own_iterations
    _ = unit_lsmr(whole, rhs, m + n, n, t.atol, t.btol, t.conlim, most, x, own)


def plane_step(b: PF, g0: Float32, g1: Float32, delta: Float32, dst: PF, own: PF):
    """The least 1/2 y^T B y + g . y with |y| <= delta, B = b (2 x 2, no negative direction to rounding; used up) into
    dst (2 words). own: 8 words."""
    for i in range(2):  # small-loop(two)
        for j in range(2):  # small-loop(two)
            pmx_jacobi_init(b, own, 2, i, j)
    if b[unsafe_offset=1] != Float32(0):
        var cs = pmx_jacobi_cs(b[unsafe_offset=0], b[unsafe_offset=3], b[unsafe_offset=1])
        for k in range(2):  # small-loop(two)
            pmx_rotate_cols(b, 2, k, 0, 1, cs[0], cs[1])
        for k in range(2):  # small-loop(two)
            pmx_rotate_rows(b, 2, k, 0, 1, cs[0], cs[1])
            pmx_rotate_cols(own, 2, k, 0, 1, cs[0], cs[1])
    var e = own.unsafe_offset(4)   # the two curvatures, at least 0, and the gradient along them
    var g = own.unsafe_offset(6)
    var size = Float32(0)
    for k in range(2):  # small-loop(two)
        e[unsafe_offset=k] = opt_max(b[unsafe_offset=3 * k], Float32(0))
        g[unsafe_offset=k] = _nd_add(_nd_mul(own[unsafe_offset=k], g0), _nd_mul(own[unsafe_offset=2 + k], g1))
        size = _nd_add(size, _nd_mul(g[unsafe_offset=k], g[unsafe_offset=k]))
    size = opt_sqrt(size)
    var lost = _nd_mul(LSQ_EPS, opt_max(e[unsafe_offset=0], e[unsafe_offset=1]))
    dst[unsafe_offset=0] = Float32(0)
    dst[unsafe_offset=1] = Float32(0)
    if not (size > Float32(0)):
        return
    var lower = Float32(0)
    var upper = _nd_div(size, delta)  # there |y| <= delta, whatever the curvatures
    var shift = Float32(0)
    if not (opt_min(e[unsafe_offset=0], e[unsafe_offset=1]) > lost):  # no step inside is told from rounding: the border
        shift = _nd_mul(Float32(1e-3), upper)
    var y0 = Float32(0)
    var y1 = Float32(0)
    var norm = Float32(0)
    for _ in range(_BORDER_TRIALS):  # small-loop(a cap: the bounds close in)
        var s0 = _nd_add(e[unsafe_offset=0], shift)
        var s1 = _nd_add(e[unsafe_offset=1], shift)
        y0 = -_nd_div(g[unsafe_offset=0], s0)
        y1 = -_nd_div(g[unsafe_offset=1], s1)
        norm = opt_sqrt(_nd_add(_nd_mul(y0, y0), _nd_mul(y1, y1)))
        var over = _nd_sub(norm, delta)
        if shift == Float32(0) and over <= Float32(0):
            break  # the step inside
        if opt_abs(over) <= _nd_mul(Float32(1e-6), delta):
            break
        if over < Float32(0):
            if shift <= lost:
                break  # inside at a shift that is rounding: g has nothing along the flat direction
            upper = shift
        else:
            lower = shift
        var slope = _nd_add(_nd_div(_nd_mul(y0, y0), s0), _nd_div(_nd_mul(y1, y1), s1))  # -|y| d|y| / dshift
        var next_ = _nd_add(shift, _nd_mul(_nd_div(_nd_mul(norm, norm), slope), _nd_div(over, delta)))
        if not (next_ > lower and next_ < upper):
            next_ = opt_max(_nd_mul(Float32(1e-3), upper), opt_sqrt(_nd_mul(lower, upper)))
        if next_ == shift:
            break
        shift = next_
    var keep = Float32(1)
    if shift > Float32(0) and norm > _nd_mul(Float32(0.999), delta):
        keep = _nd_div(delta, norm)  # on the border exactly (a shorter one is the least point inside, and stays)
    dst[unsafe_offset=0] = _nd_mul(keep, _nd_add(_nd_mul(own[unsafe_offset=0], y0), _nd_mul(own[unsafe_offset=1], y1)))
    dst[unsafe_offset=1] = _nd_mul(keep, _nd_add(_nd_mul(own[unsafe_offset=2], y0), _nd_mul(own[unsafe_offset=3], y1)))


struct LsmrPlane(LsqRegion, Movable):
    """trf's subproblem in the plane of the gradient and LSMR's step: made once an iteration, solved at each radius."""

    var n: Int
    var t: LsmrSettings
    var words: List[Float32]
    var b00: Float32
    var b01: Float32
    var b11: Float32
    var g0: Float32
    var g1: Float32
    var two: Bool  # the two directions differ

    def __init__(out self, n: Int, m: Int, t: LsmrSettings):
        self.n = n
        self.t = t.copy()
        # two directions, their images, the diagonal block's words, the right-hand side, and LSMR's
        self.words = List[Float32](length=3 * n + 2 * m + (m + n) + unit_lsmr_scratch(m + n, n) + 14, fill=Float32(0))
        self.b00 = Float32(0)
        self.b01 = Float32(0)
        self.b11 = Float32(0)
        self.g0 = Float32(0)
        self.g1 = Float32(0)
        self.two = False

    def open(mut self, mut problem: LsqProblem, d: PF, diag: PF, bounded: Bool, g: PF, delta: Float32) raises:
        var n = self.n
        var m = problem.m
        var J = lsq_at(Int(problem.J.unsafe_ptr()))
        var r = lsq_at(Int(problem.f.unsafe_ptr()))
        var q0 = lsq_at(Int(self.words.unsafe_ptr()))
        var q1 = q0.unsafe_offset(n)
        var c = q1.unsafe_offset(n)
        var im0 = c.unsafe_offset(n)
        var im1 = im0.unsafe_offset(m)
        var rhs = im1.unsafe_offset(m)
        var own = rhs.unsafe_offset(m).unsafe_offset(n)
        var gg = opt_dot(g, g, n)
        var size = opt_sqrt(gg)
        var ridge = Float32(0)
        if self.t.regularize and size > Float32(0):
            _image(J, m, n, d, g, im0)
            var a = _nd_mul(Float32(0.5), _inner(im0, im0, m, n, diag, bounded, g, g))
            var value = Float32(0)
            _ = _least_on(a, -gg, Float32(0), _nd_div(delta, size), Float32(0), value)
            ridge = -_nd_div(_nd_div(value, delta), delta)
        ridge = _nd_add(ridge, _nd_mul(self.t.damp, self.t.damp))
        for k in range(n):  # small-loop(over the unknowns)
            c[unsafe_offset=k] = opt_sqrt(_nd_add(diag[unsafe_offset=k], ridge) if bounded else ridge)
            rhs[unsafe_offset=m + k] = Float32(0)
            q0[unsafe_offset=k] = _nd_div(g[unsafe_offset=k], size) if size > Float32(0) else Float32(0)
        for i in range(m):  # native data loop (over the residuals)
            rhs[unsafe_offset=i] = r[unsafe_offset=i]
        _lsmr(J, d, c, rhs, m, n, self.t, n if bounded else min(m, n), q1, own)
        var whole = opt_sqrt(opt_dot(q1, q1, n))
        for _ in range(2):  # small-loop(twice is enough)
            var along = opt_dot(q0, q1, n)
            for k in range(n):  # small-loop(over the unknowns)
                q1[unsafe_offset=k] = _nd_sub(q1[unsafe_offset=k], _nd_mul(along, q0[unsafe_offset=k]))
        var left = opt_sqrt(opt_dot(q1, q1, n))
        self.two = left > _nd_mul(_nd_mul(Float32(10 * n), LSQ_EPS), whole) and left < _nd_inf()
        for k in range(n):  # small-loop(over the unknowns)
            q1[unsafe_offset=k] = _nd_div(q1[unsafe_offset=k], left) if self.two else Float32(0)
        _image(J, m, n, d, q0, im0)
        _image(J, m, n, d, q1, im1)
        self.b00 = _inner(im0, im0, m, n, diag, bounded, q0, q0)
        self.b01 = _inner(im0, im1, m, n, diag, bounded, q0, q1)
        self.b11 = _inner(im1, im1, m, n, diag, bounded, q1, q1)
        self.g0 = opt_dot(g, q0, n)
        self.g1 = opt_dot(g, q1, n)

    def step(mut self, mut problem: LsqProblem, delta: Float32, g: PF, mut alpha: Float32, p: PF,
             mut bent: Float32) raises:
        bent = Float32(-1)
        var n = self.n
        var q0 = lsq_at(Int(self.words.unsafe_ptr()))
        var q1 = q0.unsafe_offset(n)
        var b = q0.unsafe_offset(len(self.words) - 14)
        var y = b.unsafe_offset(4)
        b[unsafe_offset=0] = self.b00
        b[unsafe_offset=1] = self.b01
        b[unsafe_offset=2] = self.b01
        b[unsafe_offset=3] = self.b11 if self.two else self.b00  # (one direction: the other has no gradient, any curvature does)
        plane_step(b, self.g0, self.g1, delta, y, y.unsafe_offset(2))
        for k in range(n):  # small-loop(over the unknowns)
            p[unsafe_offset=k] = _nd_add(_nd_mul(y[unsafe_offset=0], q0[unsafe_offset=k]), _nd_mul(y[unsafe_offset=1], q1[unsafe_offset=k]))


struct LsmrNewton(LsqNewton, Movable):
    """dogbox's Newton step by LSMR."""

    var t: LsmrSettings
    var words: List[Float32]

    def __init__(out self, n: Int, m: Int, t: LsmrSettings):
        self.t = t.copy()
        self.words = List[Float32](length=2 * n + (m + n) + unit_lsmr_scratch(m + n, n), fill=Float32(0))

    def newton(mut self, mut problem: LsqProblem, held: PF, scale: PF, norms: PF, dst: PF) raises:
        var n = problem.n
        var m = problem.m
        var J = lsq_at(Int(problem.J.unsafe_ptr()))
        var f = lsq_at(Int(problem.f.unsafe_ptr()))
        var d = lsq_at(Int(self.words.unsafe_ptr()))
        var c = d.unsafe_offset(n)
        var rhs = c.unsafe_offset(n)
        for k in range(n):  # small-loop(over the unknowns)
            d[unsafe_offset=k] = scale[unsafe_offset=k] if held[unsafe_offset=k] == Float32(0) else Float32(0)
            c[unsafe_offset=k] = opt_abs(self.t.damp)
            rhs[unsafe_offset=m + k] = Float32(0)
        for i in range(m):  # native data loop (over the residuals)
            rhs[unsafe_offset=i] = -f[unsafe_offset=i]
        _lsmr(J, d, c, rhs, m, n, self.t, min(m, n), dst, rhs.unsafe_offset(m).unsafe_offset(n))
        for k in range(n):  # small-loop(over the unknowns)
            dst[unsafe_offset=k] = _nd_mul(d[unsafe_offset=k], dst[unsafe_offset=k])


# ---------------------------------------------------------------- the solves


def lsq_trf_by(mut problem: LsqProblem, mut ans: LsqAnswer, o: LsqSettings, t: LsmrSettings,
               var scale: List[Float32], bounds: List[Float32], bounded: Bool) raises:
    """trf by the solver `t` names, on the opened problem (made with `products` where that is LSMR)."""
    if t.on:
        var plane = LsmrPlane(problem.n, problem.m, t)
        lsq_trf[LsmrPlane](problem, ans, o, scale^, bounds, bounded, plane)
    else:
        var region = _Region(problem.n)
        lsq_trf[_Region](problem, ans, o, scale^, bounds, bounded, region)


def lsq_dogbox_by(mut problem: LsqProblem, mut ans: LsqAnswer, o: LsqSettings, t: LsmrSettings,
                  var scale: List[Float32], bounds: List[Float32]) raises:
    """dogbox by the solver `t` names, on the opened problem."""
    if t.on:
        var by_products = LsmrNewton(problem.n, problem.m, t)
        lsq_dogbox[LsmrNewton](problem, ans, o, scale^, bounds, by_products)
    else:
        var by_qr = LsqQrNewton()
        lsq_dogbox[LsqQrNewton](problem, ans, o, scale^, bounds, by_qr)
