# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Nonlinear least squares and nonnegative least squares (lane w730): the solvers behind scipy.optimize's least_squares
(methods 'trf', 'dogbox' and 'lm'), curve_fit and nnls. HOST ONLY, on every column (optimize/lsq_fn_entry.mojo says why), float32.

THE RESIDUALS are a program's output vector (usermodel/words.mojo UH_OUTN words: `LsqProblem`), less the data and
weighted where curve_fit gives them; the Jacobian is exact, one forward-mode sweep a column (usermodel/eval.mojo
`um_jacobian_column`), the columns split across the host's workers.

THE FACTORIZATION is pharmadev/drc_bodies.mojo `_qr_solve`, the tree's Householder QR of a small dense system: once for
the scaled Jacobian of an iteration, then for [R; sqrt(alpha) I] at each trial of the Levenberg-Marquardt parameter
(a problem of 2 n rows whatever the residuals' count). scipy's trf reads the same steps from one SVD; MINPACK's lm from
the same two QRs.

trf   scipy/optimize/_lsq/trf.py: `trf_no_bounds`, and `trf_bounds` (Branch, Coleman and Li's reflective method).
dogbox  scipy/optimize/_lsq/dogbox.py: the dogleg path in the box of the bounds and a rectangular trust region.
lm    MINPACK's lmder (More 1977), as scipy calls it: the scaling, the radius updates and the four tests are its own.
nnls  Lawson and Hanson's active-set method, each passive set's least squares by the same QR.

THE PINNED DECISIONS:
  L1 the trust-region step (`_Region.step`) is More's iteration as scipy's `solve_lsq_trust_region` writes it (at most
     10 values of alpha, 1 % of the radius); lm uses it too (MINPACK's lmpar stops at 10 %).
  L2 a matrix has full rank when its smallest |R_ii| exceeds eps rows max |R_ii|, eps float32's 2^-23 (scipy: singular
     values and float64's).
  L3 a point is made strictly feasible by 4 eps max(1, |bound|) (scipy: 1e-10 of it, which float32 does not hold).
  L4 nnls: a dual w_j counts as positive above 10 eps max(m, n) max |a_j|_2 |b|_2; the largest enters, the first of
     equals; a column that does not enlarge the rank, or whose own value would not be positive, is passed over.
  L5 every product, sum and quotient is a seam of checks/numerics.mojo, sums ascending.
"""
from std.math import ceildiv
from std.memory import bitcast
from astro.math import as_atan
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf, identical_log1p, ftz
from cholesky.trsm_cell import trsm_term, trsm_pivot
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from optimize.linalg_body import PF, opt_abs, opt_sqrt, opt_max, opt_min, opt_norm_inf, opt_dot
from pharmadev.drc_bodies import _qr_solve
from pmx.words import (
    pmx_forward_solve, pmx_jacobi_init, pmx_jacobi_converged, pmx_jacobi_cs, pmx_rotate_cols, pmx_rotate_rows,
    pmx_isqrt_entry, PMX_JACOBI_SWEEPS,
)
from usermodel.eval import um_outputs, um_jacobian_column
from usermodel.lower import um_plan_header
from usermodel.words import UH_D, UH_OUTN, UH_SLOTS

comptime LSQ_EPS = Float32(1.1920928955078125e-07)
comptime LSQ_ROOT_EPS = Float32(3.4526698300124393e-04)  # its square root

comptime LOSS_LINEAR = 0
comptime LOSS_SOFT_L1 = 1
comptime LOSS_HUBER = 2
comptime LOSS_CAUCHY = 3
comptime LOSS_ARCTAN = 4

comptime WEIGHT_NONE = 0
comptime WEIGHT_ROWS = 1   # one factor a residual (1 / sigma)
comptime WEIGHT_LOWER = 2  # L of the covariance L L^T, solved against (m x m, row-major)

comptime LSQ_BAD_START = -2  # a residual at the start is not finite (the entry refuses in scipy's words)

comptime _REGION_TRIALS = 10


@always_inline
def lsq_at(address: Int) -> PF:
    """The words at the address of a list its owner keeps for the whole solve."""
    return PF(unsafe_from_address=address)


@always_inline
def _norm(v: PF, n: Int) -> Float32:
    return opt_sqrt(opt_dot(v, v, n))


@always_inline
def _finite(v: PF, n: Int) -> Bool:
    return opt_norm_inf(v, n) < _nd_inf()


# ---------------------------------------------------------------- the residuals


def _weigh(v: PF, w: PF, weight: Int, m: Int):
    """v = T v (WEIGHT_*)."""
    if weight == WEIGHT_ROWS:
        for i in range(m):  # native data loop (the residuals)
            v[i] = _nd_mul(w[i], v[i])
    elif weight == WEIGHT_LOWER:
        pmx_forward_solve(w, m, m, v)


struct LsqProblem(Movable):
    """r(x) = T (program(x) - y) and its Jacobian, T none, a factor a row, or the inverse of a lower triangle."""

    var plan: List[Float32]
    var n: Int
    var m: Int
    var y: List[Float32]
    var w: List[Float32]
    var weight: Int
    var slots: Int
    var scr: List[Float32]
    var tan: List[Float32]
    var tasks: Int

    def __init__(out self, var plan: List[Float32], var y: List[Float32], var w: List[Float32], weight: Int):
        self.n = um_plan_header(plan, UH_D)
        self.m = um_plan_header(plan, UH_OUTN)
        self.slots = um_plan_header(plan, UH_SLOTS)
        self.tasks = host_predict_task_count_work(self.n, self.n * len(plan))
        self.plan = plan^
        self.y = y^
        self.w = w^
        self.weight = weight
        self.scr = List[Float32](length=2 * self.slots, fill=Float32(0))
        self.tan = List[Float32](length=self.tasks * self.slots, fill=Float32(0))

    def residuals(mut self, x: PF, r: PF):
        """r(x) into r (m words); the program's values stay in the scratch for `jacobian`."""
        um_outputs(lsq_at(Int(self.plan.unsafe_ptr())), lsq_at(Int(self.scr.unsafe_ptr())), x, r)
        if len(self.y) > 0:
            var y = lsq_at(Int(self.y.unsafe_ptr()))
            for i in range(self.m):  # native data loop (the residuals)
                r[i] = _nd_sub(r[i], y[i])
        _weigh(r, lsq_at(Int(self.w.unsafe_ptr())), self.weight, self.m)

    def jacobian(mut self, J: PF):
        """d r / d x at the last point of `residuals`, column-major, m words a column."""
        var n = self.n
        var m = self.m
        var slots = self.slots
        var weight = self.weight
        var chunk = ceildiv(n, self.tasks)
        var plan_at = Int(self.plan.unsafe_ptr())
        var scr_at = Int(self.scr.unsafe_ptr())
        var tan_at = Int(self.tan.unsafe_ptr())
        var w_at = Int(self.w.unsafe_ptr())
        var j_at = Int(J)

        def task(u: Int) {imm plan_at, imm scr_at, imm tan_at, imm w_at, imm j_at, imm n, imm m, imm slots, imm weight,
                          imm chunk}:
            for k in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's columns)
                var col = lsq_at(j_at) + k * m
                um_jacobian_column(lsq_at(plan_at), lsq_at(scr_at), lsq_at(tan_at) + u * slots, k, col)
                _weigh(col, lsq_at(w_at), weight, m)

        host_parallelize(task, self.tasks)


# ---------------------------------------------------------------- the losses


@always_inline
def _rho(loss: Int, z: Float32, rho: PF):
    """scipy's loss functions of `least_squares.py`: rho, rho', rho'' at z into rho[0..2]."""
    if loss == LOSS_HUBER:
        if z <= Float32(1):
            rho[0] = z
            rho[1] = Float32(1)
            rho[2] = Float32(0)
            return
        var root = opt_sqrt(z)
        rho[0] = _nd_sub(_nd_mul(Float32(2), root), Float32(1))
        rho[1] = _nd_div(Float32(1), root)
        rho[2] = _nd_div(_nd_mul(Float32(-0.5), rho[1]), z)
        return
    if loss == LOSS_ARCTAN:
        var q = _nd_add(Float32(1), _nd_mul(z, z))
        rho[0] = as_atan(z)
        rho[1] = _nd_div(Float32(1), q)
        rho[2] = _nd_div(_nd_mul(Float32(-2), z), _nd_mul(q, q))
        return
    var t = _nd_add(Float32(1), z)
    if loss == LOSS_SOFT_L1:
        var root = opt_sqrt(t)
        rho[0] = _nd_mul(Float32(2), _nd_sub(root, Float32(1)))
        rho[1] = _nd_div(Float32(1), root)
        rho[2] = _nd_div(_nd_mul(Float32(-0.5), rho[1]), t)
        return
    rho[0] = ftz(identical_log1p(z))  # LOSS_CAUCHY
    rho[1] = _nd_div(Float32(1), t)
    rho[2] = _nd_div(Float32(-1), _nd_mul(t, t))


def lsq_cost(r: PF, m: Int, loss: Int, f_scale: Float32, rho: PF) -> Float32:
    """1/2 sum of f_scale^2 rho((r_i / f_scale)^2), ascending; rho three words of the caller's."""
    if loss == LOSS_LINEAR:
        return _nd_mul(Float32(0.5), opt_dot(r, r, m))
    var acc = Float32(0)
    for i in range(m):  # native data loop (the residuals, ascending)
        var u = _nd_div(r[i], f_scale)
        _rho(loss, _nd_mul(u, u), rho)
        acc = _nd_add(acc, rho[0])
    return _nd_mul(_nd_mul(Float32(0.5), _nd_mul(f_scale, f_scale)), acc)


def _robust(J: PF, r: PF, m: Int, n: Int, loss: Int, f_scale: Float32, rho: PF, s: PF):
    """scipy's `scale_for_robust_loss_function`: J's rows and r scaled so that the linear problem's gradient and
    Gauss-Newton matrix are the loss's. s: m words of the caller's."""
    for i in range(m):  # native data loop (the residuals)
        var u = _nd_div(r[i], f_scale)
        var z = _nd_mul(u, u)
        _rho(loss, z, rho)
        # rho'' / f_scale^2 times r^2 is rho'' z
        var c = opt_max(_nd_add(rho[1], _nd_mul(Float32(2), _nd_mul(rho[2], z))), LSQ_EPS)
        s[i] = opt_sqrt(c)
        r[i] = _nd_mul(r[i], _nd_div(rho[1], s[i]))
    for k in range(n):  # native data loop (the columns)
        for i in range(m):  # native data loop (one column)
            J[k * m + i] = _nd_mul(s[i], J[k * m + i])


# ---------------------------------------------------------------- the trust-region step


def _transpose_solve(a: PF, ld: Int, rdiag: PF, n: Int, v: PF):
    """v = R^-T v in place, R above the diagonal at `a` (column-major) and its diagonal in `rdiag` (`_qr_solve`'s
    form); the one substitution cell."""
    for i in range(n):  # small-loop(over the unknowns)
        var acc = ftz(v[i])
        for k in range(i):  # small-loop(over the solved ones)
            acc = trsm_term(a[i * ld + k], v[k], acc)
        v[i] = trsm_pivot(acc, rdiag[i])


def _full_rank(rdiag: PF, n: Int, rows: Int) -> Bool:
    """L2."""
    var least = _nd_inf()
    var most = Float32(0)
    for k in range(n):  # small-loop(over R's diagonal)
        least = opt_min(least, opt_abs(rdiag[k]))
        most = opt_max(most, opt_abs(rdiag[k]))
    return least > _nd_mul(_nd_mul(LSQ_EPS, Float32(rows)), most)


def lsq_square_full_rank(A: PF, n: Int) -> Bool:
    """Whether the n x n matrix at A has full rank (L2, by its QR): Powell's check of direc. One copy of A."""
    var work = List[Float32](length=n * (n + 1) + 2 * n, fill=Float32(0))
    var a = lsq_at(Int(work.unsafe_ptr()))
    for i in range(n * n):  # admission: the matrix's words
        a[i] = A[i]
    var at = n * (n + 1)
    var ok = _qr_solve(a, 0, n, n, n, at, at + n)
    if ok:
        ok = _full_rank(a + at, n, n)
    _ = len(work)
    return ok


struct _Region(Movable):
    """min |A p + b| with |p| <= Delta for the scaled Jacobian A of one iteration (rows x n) and its residuals b:
    factored once, solved at each radius (`step`, L1). `a` holds A (ld x n), b, then R's diagonal and the
    least-squares solution; `c` the damped system in the same form with n spare words."""

    var n: Int
    var ld: Int
    var rows: Int
    var a: List[Float32]
    var c: List[Float32]
    var factored: Bool
    var full: Bool

    def __init__(out self, n: Int, ld: Int):
        self.n = n
        self.ld = ld
        self.rows = ld
        self.a = List[Float32](length=ld * (n + 1) + 2 * n, fill=Float32(0))
        self.c = List[Float32](length=2 * n * (n + 1) + 3 * n, fill=Float32(0))
        self.factored = False
        self.full = False

    def _load(mut self, J: PF, m: Int, d: PF, diag: PF, bounded: Bool, r: PF):
        """A = [J diag(d); diag(sqrt(diag))] (the second block with bounds only), b = [r; 0]."""
        var a = lsq_at(Int(self.a.unsafe_ptr()))
        self.rows = m + self.n if bounded else m
        for k in range(self.n):  # native data loop (the columns)
            var col = a + k * self.ld
            for i in range(m):  # native data loop (one column)
                col[i] = _nd_mul(J[k * m + i], d[k])
            for i in range(m, self.rows):  # native data loop (the diagonal block)
                col[i] = opt_sqrt(diag[k]) if i - m == k else Float32(0)
        var rhs = a + self.n * self.ld
        for i in range(self.rows):  # native data loop (the right-hand side)
            rhs[i] = r[i] if i < m else Float32(0)

    def factor(mut self, J: PF, m: Int, d: PF, diag: PF, bounded: Bool, r: PF):
        """A's QR and whether its rank is full (L2). A column that vanishes stops the factorization: A is loaded again
        and each damped system formed from it whole (the workspace grows once)."""
        self._load(J, m, d, diag, bounded, r)
        var n = self.n
        var at = self.ld * (n + 1)
        self.factored = _qr_solve(lsq_at(Int(self.a.unsafe_ptr())), 0, self.ld, self.rows, n, at, at + n)
        self.full = False
        if self.factored:
            self.full = _full_rank(lsq_at(Int(self.a.unsafe_ptr())) + at, n, self.rows)
        else:
            self._load(J, m, d, diag, bounded, r)
            var need = (self.ld + n) * (n + 1) + 3 * n
            if len(self.c) < need:
                self.c = List[Float32](length=need, fill=Float32(0))

    def _damped(mut self, alpha: Float32, p: PF, mut norm: Float32, mut slope: Float32) -> Bool:
        """p = -(A^T A + alpha I)^-1 A^T b by the QR of [R; sqrt(alpha) I] (or of A itself), |p|, and the derivative of
        |p| in alpha: -|R_a^-T p|^2 / |p|. False when the system is singular or overflows."""
        var n = self.n
        var a = lsq_at(Int(self.a.unsafe_ptr()))
        var c = lsq_at(Int(self.c.unsafe_ptr()))
        var top = n if self.factored else self.rows
        var ld = top + n
        var root = opt_sqrt(alpha)
        var rdiag = a + self.ld * (n + 1)
        for k in range(n):  # native data loop (the columns)
            var col = c + k * ld
            for i in range(ld):  # native data loop (one column)
                if i >= top:
                    col[i] = root if i - top == k else Float32(0)
                elif not self.factored or i < k:
                    col[i] = a[k * self.ld + i]
                else:
                    col[i] = rdiag[k] if i == k else Float32(0)
        var rhs = c + n * ld
        for i in range(ld):  # native data loop (the right-hand side: Q^T b, or b)
            rhs[i] = a[n * self.ld + i] if i < top else Float32(0)
        var at = ld * (n + 1)
        if not _qr_solve(c, 0, ld, ld, n, at, at + n):
            return False
        var s = c + at + n
        var q = c + at + 2 * n
        for k in range(n):  # small-loop(over the unknowns)
            p[k] = -s[k]
            q[k] = s[k]
        norm = _norm(s, n)
        _transpose_solve(c, ld, c + at, n, q)
        slope = _nd_div(-opt_dot(q, q, n), norm)
        return True

    def step(mut self, delta: Float32, g: PF, mut alpha: Float32, p: PF):
        """scipy's `solve_lsq_trust_region` (L1): p with |p| = delta, or the Gauss-Newton step inside it (alpha 0);
        g = A^T b. `alpha` starts from the last one."""
        var n = self.n
        var at = self.ld * (n + 1)
        var a = lsq_at(Int(self.a.unsafe_ptr()))
        var lower = Float32(0)
        if self.full:
            var s = a + at + n
            var size = _norm(s, n)
            for k in range(n):  # small-loop(over the unknowns)
                p[k] = -s[k]
            if size <= delta:
                alpha = Float32(0)
                return
            _transpose_solve(a, self.ld, a + at, n, p)  # |R^-T s| = |R^-T p|
            lower = _nd_div(_nd_mul(_nd_sub(size, delta), size), opt_dot(p, p, n))
        var gn = _norm(g, n)
        var upper = _nd_div(gn, delta)
        if not self.full and alpha == Float32(0):
            alpha = _nd_mul(Float32(0.001), upper)
        var norm = Float32(0)
        var slope = Float32(0)
        var solved = False
        for _ in range(_REGION_TRIALS):  # small-loop(over the trials of alpha)
            if not (alpha >= lower) or not (alpha <= upper):
                alpha = opt_max(_nd_mul(Float32(0.001), upper), opt_sqrt(_nd_mul(lower, upper)))
            solved = self._damped(alpha, p, norm, slope)
            if not solved:
                lower = opt_max(lower, _nd_mul(Float32(0.001), upper))
                alpha = upper
                continue
            var phi = _nd_sub(norm, delta)
            if phi < Float32(0):
                upper = alpha
            var ratio = _nd_div(phi, slope)
            lower = opt_max(lower, _nd_sub(alpha, ratio))
            if opt_abs(phi) < _nd_mul(Float32(0.01), delta):
                break
            alpha = _nd_sub(alpha, _nd_div(_nd_mul(norm, ratio), delta))
        if not solved or not (norm > Float32(0)) or not _finite(p, n):
            for k in range(n):  # small-loop(over the unknowns): the steepest descent step of that length
                p[k] = _nd_mul(-_nd_div(delta, gn), g[k])
            return
        var scale = _nd_div(delta, norm)
        for k in range(n):  # small-loop(over the unknowns): on the boundary exactly, as scipy
            p[k] = _nd_mul(scale, p[k])


# ---------------------------------------------------------------- trf


def _gradient(J: PF, r: PF, m: Int, n: Int, g: PF):
    """g = J^T r."""
    for k in range(n):  # native data loop (the columns)
        g[k] = opt_dot(J + k * m, r, m)


def _column_norms(J: PF, m: Int, n: Int, keep: Bool, scale: PF):
    """scipy's `compute_jac_scale`: scale_k = 1 / |J_k|, 1 for a zero column at first (`keep` False), then never above
    its last value."""
    for k in range(n):  # native data loop (the columns)
        var c = _norm(J + k * m, m)
        if keep:
            scale[k] = opt_min(scale[k], _nd_div(Float32(1), c))
        else:
            scale[k] = _nd_div(Float32(1), c) if c > Float32(0) else Float32(1)


def _quadratic(J: PF, m: Int, n: Int, d: PF, diag: PF, bounded: Bool, u: PF, v: PF, ju: PF, jv: PF) -> Float32:
    """u^T (A^T A) v for the scaled Jacobian A of the iteration; ju, jv m words of the caller's."""
    for i in range(m):  # native data loop (the residuals)
        ju[i] = Float32(0)
        jv[i] = Float32(0)
    for k in range(n):  # native data loop (the columns, ascending)
        var a = _nd_mul(d[k], u[k])
        var b = _nd_mul(d[k], v[k])
        for i in range(m):  # native data loop (one column)
            var j = J[k * m + i]
            ju[i] = _nd_add(ju[i], _nd_mul(j, a))
            jv[i] = _nd_add(jv[i], _nd_mul(j, b))
    var acc = opt_dot(ju, jv, m)
    if bounded:
        for k in range(n):  # small-loop(over the unknowns)
            acc = _nd_add(acc, _nd_mul(diag[k], _nd_mul(u[k], v[k])))
    return acc


def _to_bound(x: PF, s: PF, lo: PF, hi: PF, n: Int) -> Float32:
    """scipy's `step_size_to_bound`: the t >= 0 at which x + t s first meets a bound."""
    var t = _nd_inf()
    for k in range(n):  # small-loop(over the unknowns)
        if s[k] != Float32(0):
            t = opt_min(t, opt_max(_nd_div(_nd_sub(lo[k], x[k]), s[k]), _nd_div(_nd_sub(hi[k], x[k]), s[k])))
    return t


def _to_region(p: PF, s: PF, n: Int, delta: Float32) -> Float32:
    """scipy's `intersect_trust_region`: the larger t with |p + t s| = delta (p inside)."""
    var a = opt_dot(s, s, n)
    if a == Float32(0):
        return Float32(0)
    var b = opt_dot(p, s, n)
    var c = opt_min(_nd_sub(opt_dot(p, p, n), _nd_mul(delta, delta)), Float32(0))
    var root = opt_sqrt(_nd_sub(_nd_mul(b, b), _nd_mul(a, c)))
    var q = -_nd_add(b, root if b >= Float32(0) else -root)
    if q == Float32(0):
        return Float32(0)
    return opt_max(_nd_div(q, a), _nd_div(c, q))


def _least_on(a: Float32, b: Float32, lo: Float32, hi: Float32, c: Float32, mut value: Float32) -> Float32:
    """scipy's `minimize_quadratic_1d`: the least of a t^2 + b t + c on [lo, hi], its value in `value`."""
    var t = lo
    value = _nd_add(_nd_mul(lo, _nd_add(_nd_mul(a, lo), b)), c)
    var y = _nd_add(_nd_mul(hi, _nd_add(_nd_mul(a, hi), b)), c)
    if y < value:
        t = hi
        value = y
    if a != Float32(0):
        var e = _nd_div(_nd_mul(Float32(-0.5), b), a)
        if lo < e and e < hi:
            y = _nd_add(_nd_mul(e, _nd_add(_nd_mul(a, e), b)), c)
            if y < value:
                t = e
                value = y
    return t


@always_inline
def _next_toward(x: Float32, up: Bool) -> Float32:
    """The neighbouring float32 of a finite x, upward or downward (numpy's nextafter; from 0 the smallest normal
    number: a smaller one is flushed)."""
    if x == Float32(0):
        return Float32(1.1754943508222875e-38) if up else Float32(-1.1754943508222875e-38)
    var bits = bitcast[DType.uint32](x)
    var away = (x > Float32(0)) == up
    return bitcast[DType.float32](bits + UInt32(1) if away else bits - UInt32(1))


def lsq_make_feasible(x: PF, lo: PF, hi: PF, n: Int, touch: Bool):
    """scipy's `make_strictly_feasible`: a coordinate on (or, without `touch`, within L3 of) a bound moves inside, by
    one float32 with `touch`, else by L3's distance."""
    for k in range(n):  # small-loop(over the unknowns)
        var below = _nd_sub(x[k], lo[k])
        var above = _nd_sub(hi[k], x[k])
        var a = _nd_mul(_nd_mul(Float32(4), LSQ_EPS), opt_max(Float32(1), opt_abs(lo[k])))
        var b = _nd_mul(_nd_mul(Float32(4), LSQ_EPS), opt_max(Float32(1), opt_abs(hi[k])))
        var v = x[k]
        if touch:
            if x[k] <= lo[k]:
                v = _next_toward(lo[k], True)
            elif x[k] >= hi[k]:
                v = _next_toward(hi[k], False)
        elif opt_abs(lo[k]) < _nd_inf() and below <= opt_min(above, a):
            v = _nd_add(lo[k], a)
        elif opt_abs(hi[k]) < _nd_inf() and above <= opt_min(below, b):
            v = _nd_sub(hi[k], b)
        if v < lo[k] or v > hi[k]:
            v = _nd_mul(Float32(0.5), _nd_add(lo[k], hi[k]))
        x[k] = v


def lsq_active(x: PF, lo: PF, hi: PF, n: Int, xtol: Float32, dst: MutPointer[Int32, MutUntrackedOrigin]):
    """scipy's `find_active_constraints`: -1 at a lower bound, 1 at an upper one, 0 between, within xtol of it."""
    for k in range(n):  # small-loop(over the unknowns)
        var below = _nd_sub(x[k], lo[k])
        var above = _nd_sub(hi[k], x[k])
        dst[k] = Int32(0)
        if opt_abs(lo[k]) < _nd_inf() and below <= opt_min(above, _nd_mul(xtol, opt_max(Float32(1), opt_abs(lo[k])))):
            dst[k] = Int32(-1)
        if opt_abs(hi[k]) < _nd_inf() and above <= opt_min(below, _nd_mul(xtol, opt_max(Float32(1), opt_abs(hi[k])))):
            dst[k] = Int32(1)


@always_inline
def _status(fallen: Float32, cost: Float32, dx: Float32, xn: Float32, ratio: Float32, ftol: Float32,
            xtol: Float32) -> Int:
    """scipy's `check_termination`; -1: go on."""
    var by_f = fallen < _nd_mul(ftol, cost) and ratio > Float32(0.25)
    var by_x = dx < _nd_mul(xtol, _nd_add(xtol, xn))
    if by_f and by_x:
        return 4
    if by_f:
        return 2
    return 3 if by_x else -1


struct LsqAnswer(Movable):
    """What a solve leaves: x, the residuals r and the Jacobian J at x (column-major; with a loss J is scaled as
    scipy's), the gradient g, the cost, the first-order optimality, scipy's status and the evaluations."""

    var x: List[Float32]
    var r: List[Float32]
    var J: List[Float32]
    var g: List[Float32]
    var cost: Float32
    var optimality: Float32
    var status: Int
    var nfev: Int
    var njev: Int

    def __init__(out self, var x: List[Float32], m: Int):
        var n = len(x)
        self.x = x^
        self.r = List[Float32](length=m, fill=Float32(0))
        self.J = List[Float32](length=m * n, fill=Float32(0))
        self.g = List[Float32](length=n, fill=Float32(0))
        self.cost = Float32(0)
        self.optimality = Float32(0)
        self.status = 0
        self.nfev = 0
        self.njev = 0


@fieldwise_init
struct LsqSettings(Copyable, Movable):
    var ftol: Float32
    var xtol: Float32
    var gtol: Float32
    var loss: Int
    var f_scale: Float32
    var jac_scale: Bool  # x_scale='jac'
    var max_nfev: Int


def _select_step(x: PF, J: PF, m: Int, n: Int, diag: PF, gh: PF, d: PF, ph: PF, delta: Float32, lo: PF, hi: PF,
                 theta: Float32, step: PF, rh: PF, ah: PF, t: PF, ju: PF, jv: PF) -> Float32:
    """trf.py's `select_step`: ph (the trust-region step in the scaled variables) becomes the best of itself pulled
    back from the bound, its reflection there and the scaled steepest descent step; `step` the same in x's variables;
    the predicted reduction is returned."""
    var inside = True
    for k in range(n):  # small-loop(over the unknowns)
        step[k] = _nd_mul(d[k], ph[k])
        var v = _nd_add(x[k], step[k])
        if v < lo[k] or v > hi[k]:
            inside = False
    var half = Float32(0.5)
    if inside:
        return -_nd_add(_nd_mul(half, _quadratic(J, m, n, d, diag, True, ph, ph, ju, jv)), opt_dot(gh, ph, n))
    var stride = _to_bound(x, step, lo, hi, n)
    # the reflected direction, and the step cut at the bound
    for k in range(n):  # small-loop(over the unknowns)
        var hit = step[k] != Float32(0) and opt_max(_nd_div(_nd_sub(lo[k], x[k]), step[k]),
                                                    _nd_div(_nd_sub(hi[k], x[k]), step[k])) == stride
        rh[k] = -ph[k] if hit else ph[k]
        ph[k] = _nd_mul(stride, ph[k])
        t[k] = _nd_add(x[k], _nd_mul(stride, step[k]))  # the point on the bound
        step[k] = _nd_mul(d[k], rh[k])                  # the reflected direction in x's variables
    var to_region = _to_region(ph, rh, n, delta)
    var to_bound = _to_bound(t, step, lo, hi, n)
    var reach = opt_min(to_bound, to_region)
    var low = Float32(0)
    var high = Float32(-1)
    if reach > Float32(0):
        low = _nd_div(_nd_mul(_nd_sub(Float32(1), theta), stride), reach)
        high = _nd_mul(theta, to_bound) if reach == to_bound else to_region
    var r_value = _nd_inf()
    if low <= high:
        var qa = _nd_mul(half, _quadratic(J, m, n, d, diag, True, rh, rh, ju, jv))
        var qb = _nd_add(opt_dot(gh, rh, n), _quadratic(J, m, n, d, diag, True, ph, rh, ju, jv))
        var qc = _nd_add(_nd_mul(half, _quadratic(J, m, n, d, diag, True, ph, ph, ju, jv)), opt_dot(gh, ph, n))
        var s = _least_on(qa, qb, low, high, qc, r_value)
        for k in range(n):  # small-loop(over the unknowns)
            rh[k] = _nd_add(_nd_mul(s, rh[k]), ph[k])
    for k in range(n):  # small-loop(over the unknowns): strictly inside
        ph[k] = _nd_mul(theta, ph[k])
    var p_value = _nd_add(_nd_mul(half, _quadratic(J, m, n, d, diag, True, ph, ph, ju, jv)), opt_dot(gh, ph, n))
    # the scaled steepest descent step
    for k in range(n):  # small-loop(over the unknowns)
        ah[k] = -gh[k]
        step[k] = _nd_mul(d[k], ah[k])
    var a_region = _nd_div(delta, _norm(ah, n))
    var a_bound = _to_bound(x, step, lo, hi, n)
    var a_most = _nd_mul(theta, a_bound) if a_bound < a_region else a_region
    var a_value = Float32(0)
    var s = _least_on(_nd_mul(half, _quadratic(J, m, n, d, diag, True, ah, ah, ju, jv)), opt_dot(gh, ah, n), Float32(0),
                      a_most, Float32(0), a_value)
    var value = a_value
    if p_value < r_value and p_value < a_value:
        value = p_value
    elif r_value < p_value and r_value < a_value:
        value = r_value
        for k in range(n):  # small-loop(over the unknowns)
            ph[k] = rh[k]
    else:
        for k in range(n):  # small-loop(over the unknowns)
            ph[k] = _nd_mul(s, ah[k])
    for k in range(n):  # small-loop(over the unknowns)
        step[k] = _nd_mul(d[k], ph[k])
    return -value


def lsq_trf(mut problem: LsqProblem, mut ans: LsqAnswer, o: LsqSettings, var scale_in: List[Float32],
            bounds: List[Float32], bounded: Bool):
    """scipy's trf from ans.x (strictly inside `bounds`, lb then ub, when `bounded`). scale_in: x_scale, n words (not
    read with o.jac_scale)."""
    var n = problem.n
    var m = problem.m
    var room = List[Float32](length=11 * n + 4 * m + 3, fill=Float32(0))
    var at = lsq_at(Int(room.unsafe_ptr()))
    var xn = at
    var v = at + n
    var dv = at + 2 * n
    var d = at + 3 * n
    var diag = at + 4 * n
    var gh = at + 5 * n
    var ph = at + 6 * n
    var step = at + 7 * n
    var rh = at + 8 * n
    var ah = at + 9 * n
    var tp = at + 10 * n
    var f = at + 11 * n         # the residuals, scaled for the loss
    var fn_new = f + m
    var ju = f + 2 * m
    var jv = f + 3 * m
    var rho = f + 4 * m
    var x = lsq_at(Int(ans.x.unsafe_ptr()))
    var r = lsq_at(Int(ans.r.unsafe_ptr()))
    var J = lsq_at(Int(ans.J.unsafe_ptr()))
    var g = lsq_at(Int(ans.g.unsafe_ptr()))
    var scale = lsq_at(Int(scale_in.unsafe_ptr()))
    var lo = lsq_at(Int(bounds.unsafe_ptr()))
    var hi = lo + n
    var region = _Region(n, m + n if bounded else m)
    problem.residuals(x, r)
    if not _finite(r, m):
        ans.status = LSQ_BAD_START
        return
    problem.jacobian(J)
    ans.nfev = 1
    ans.njev = 1
    ans.cost = lsq_cost(r, m, o.loss, o.f_scale, rho)
    for i in range(m):  # native data loop (the residuals)
        f[i] = r[i]
    if o.loss != LOSS_LINEAR:
        _robust(J, f, m, n, o.loss, o.f_scale, rho, ju)
    _gradient(J, f, m, n, g)
    if o.jac_scale:
        _column_norms(J, m, n, False, scale)
    var delta = Float32(0)
    for k in range(n):  # small-loop(over the unknowns): |x0 / scale|, by the first Coleman-Li factors with bounds
        var u = _nd_div(x[k], scale[k])
        if bounded:
            var c = Float32(1)
            if g[k] < Float32(0) and hi[k] < _nd_inf():
                c = _nd_div(_nd_sub(hi[k], x[k]), scale[k])
            elif g[k] > Float32(0) and lo[k] > -_nd_inf():
                c = _nd_div(_nd_sub(x[k], lo[k]), scale[k])
            u = _nd_div(u, opt_sqrt(c))
        delta = _nd_add(delta, _nd_mul(u, u))
    delta = opt_sqrt(delta)
    if not (delta > Float32(0)) or not (delta < _nd_inf()):
        delta = Float32(1)
    var alpha = Float32(0)
    var status = -1
    while True:  # small-loop(over the iterations: each evaluates the residuals, at most max_nfev times)
        # the Coleman-Li factors: the distance to the bound the gradient points at, else 1
        var gn = Float32(0)
        for k in range(n):  # small-loop(over the unknowns)
            v[k] = Float32(1)
            dv[k] = Float32(0)
            if bounded:
                if g[k] < Float32(0) and hi[k] < _nd_inf():
                    v[k] = _nd_sub(hi[k], x[k])
                    dv[k] = Float32(-1)
                elif g[k] > Float32(0) and lo[k] > -_nd_inf():
                    v[k] = _nd_sub(x[k], lo[k])
                    dv[k] = Float32(1)
            gn = opt_max(gn, opt_abs(_nd_mul(g[k], v[k])))
        ans.optimality = gn
        if gn < o.gtol:
            status = 1
        if status >= 0 or ans.nfev >= o.max_nfev:
            break
        for k in range(n):  # small-loop(over the unknowns): the scaled variables
            if dv[k] != Float32(0):
                v[k] = _nd_div(v[k], scale[k])
            d[k] = _nd_mul(opt_sqrt(v[k]), scale[k])
            diag[k] = _nd_mul(_nd_mul(g[k], dv[k]), scale[k])
            gh[k] = _nd_mul(d[k], g[k])
        region.factor(J, m, d, diag, bounded, f)
        var theta = opt_max(Float32(0.995), _nd_sub(Float32(1), gn))
        var fallen = Float32(-1)
        while fallen <= Float32(0) and ans.nfev < o.max_nfev:  # small-loop(over the radii)
            region.step(delta, gh, alpha, ph)
            var predicted = Float32(0)
            if bounded:
                predicted = _select_step(x, J, m, n, diag, gh, d, ph, delta, lo, hi, theta, step, rh, ah, tp, ju, jv)
            else:
                predicted = -_nd_add(_nd_mul(Float32(0.5), _quadratic(J, m, n, d, diag, False, ph, ph, ju, jv)),
                                     opt_dot(gh, ph, n))
                for k in range(n):  # small-loop(over the unknowns)
                    step[k] = _nd_mul(d[k], ph[k])
            for k in range(n):  # small-loop(over the unknowns)
                xn[k] = _nd_add(x[k], step[k])
            if bounded:
                lsq_make_feasible(xn, lo, hi, n, True)
            problem.residuals(xn, fn_new)
            ans.nfev += 1
            var length = _norm(ph, n)
            if not _finite(fn_new, m):
                delta = _nd_mul(Float32(0.25), length)
                if not (delta > Float32(0)):
                    break
                continue
            var cost = lsq_cost(fn_new, m, o.loss, o.f_scale, rho)
            fallen = _nd_sub(ans.cost, cost)
            var ratio = Float32(0)
            if predicted > Float32(0):
                ratio = _nd_div(fallen, predicted)
            elif predicted == Float32(0) and fallen == Float32(0):
                ratio = Float32(1)
            var wider = delta
            if ratio < Float32(0.25):
                wider = _nd_mul(Float32(0.25), length)
            elif ratio > Float32(0.75) and length > _nd_mul(Float32(0.95), delta):
                wider = _nd_mul(Float32(2), delta)
            status = _status(fallen, ans.cost, _norm(step, n), _norm(x, n), ratio, o.ftol, o.xtol)
            if fallen > Float32(0):
                ans.cost = cost
            if status >= 0:
                break
            if not (wider > Float32(0)):
                status = 3  # the radius is gone: no float32 step is left
                break
            alpha = _nd_mul(alpha, _nd_div(delta, wider))
            delta = wider
        if fallen > Float32(0):
            for k in range(n):  # small-loop(over the unknowns)
                x[k] = xn[k]
            for i in range(m):  # native data loop (the residuals)
                r[i] = fn_new[i]
                f[i] = fn_new[i]
            problem.jacobian(J)
            ans.njev += 1
            if o.loss != LOSS_LINEAR:
                _robust(J, f, m, n, o.loss, o.f_scale, rho, ju)
            _gradient(J, f, m, n, g)
            if o.jac_scale:
                _column_norms(J, m, n, True, scale)
        elif status < 0 and ans.nfev < o.max_nfev:
            break  # no finite trial at any radius
    ans.status = max(status, 0)
    _ = len(room)
    _ = len(scale_in)
    _ = len(bounds)


# ---------------------------------------------------------------- dogbox


def _free_newton(J: PF, f: PF, m: Int, n: Int, on: PF, a: PF, dst: PF):
    """The least-squares solution of J_free p = -f over the columns with on[k] = 0 into dst (0 elsewhere). `a`: the
    QR's workspace, (m + n) (n + 1) + 2 n words. Columns of less than full rank (L2), or more of them than residuals:
    the solution with the ridge sqrt(eps) |J|, close to the one of least norm that scipy's lstsq gives."""
    var free = 0
    var widest = Float32(0)
    for k in range(n):  # native data loop (the columns)
        dst[k] = Float32(0)
        if on[k] == Float32(0):
            free += 1
            widest = opt_max(widest, _norm(J + k * m, m))
    if free == 0:
        return
    for ridge in range(2):  # small-loop(plain, then with the ridge when that has no full rank)
        var ld = m + free * ridge
        var at = ld * (free + 1)
        var c = 0
        for k in range(n):  # native data loop (the columns)
            if on[k] != Float32(0):
                continue
            var col = a + c * ld
            for i in range(m):  # native data loop (one column)
                col[i] = J[k * m + i]
            for i in range(m, ld):  # native data loop (the ridge's block)
                col[i] = _nd_mul(LSQ_ROOT_EPS, widest) if i - m == c else Float32(0)
            c += 1
        var rhs = a + free * ld
        for i in range(ld):  # native data loop (the right-hand side)
            rhs[i] = -f[i] if i < m else Float32(0)
        var ok = _qr_solve(a, 0, ld, ld, free, at, at + free)
        if ok and ridge == 0:
            ok = _full_rank(a + at, free, m)
        if ok:
            c = 0
            for k in range(n):  # native data loop (the columns)
                if on[k] == Float32(0):
                    dst[k] = a[at + free + c]
                    c += 1
            return


def _dogleg_box(x: PF, newton: PF, g: PF, held: PF, qa: Float32, qb: Float32, reach: Float32, scale: PF, lo: PF,
                hi: PF, n: Int, low: PF, high: PF, step: PF, diff: PF, hit: PF) -> Bool:
    """dogbox.py's `dogleg_step` over the variables with held[k] = 0: the Newton step inside the box of the bounds and
    of `reach` times scale, else the point where the path from the Cauchy step to it leaves the box. hit[k]: -1 or 1
    where a bound of the problem stops it. True when the trust region's own side does."""
    var whole = True
    for k in range(n):  # small-loop(over the unknowns)
        var r = _nd_mul(reach, scale[k])
        low[k] = opt_max(_nd_sub(lo[k], x[k]), -r)
        high[k] = opt_min(_nd_sub(hi[k], x[k]), r)
        hit[k] = Float32(0)
        if held[k] == Float32(0) and (newton[k] < low[k] or newton[k] > high[k]):
            whole = False
    if whole:
        for k in range(n):  # small-loop(over the unknowns)
            step[k] = newton[k]
        return False
    var most = _nd_inf()
    for k in range(n):  # small-loop(over the unknowns): the room along -g
        if held[k] == Float32(0) and g[k] != Float32(0):
            most = opt_min(most, opt_max(_nd_div(low[k], -g[k]), _nd_div(high[k], -g[k])))
    var value = Float32(0)
    var t = _least_on(qa, qb, Float32(0), most, Float32(0), value)
    var least = _nd_inf()
    for k in range(n):  # small-loop(over the unknowns)
        step[k] = _nd_mul(-t, g[k]) if held[k] == Float32(0) else Float32(0)
        diff[k] = _nd_sub(newton[k], step[k])
        if diff[k] != Float32(0):
            least = opt_min(least, opt_max(_nd_div(_nd_sub(low[k], step[k]), diff[k]),
                                           _nd_div(_nd_sub(high[k], step[k]), diff[k])))
    var region = False
    for k in range(n):  # small-loop(over the unknowns): the sides that stop the path
        if diff[k] == Float32(0):
            continue
        if opt_max(_nd_div(_nd_sub(low[k], step[k]), diff[k]), _nd_div(_nd_sub(high[k], step[k]), diff[k])) == least:
            var r = _nd_mul(reach, scale[k])
            if diff[k] < Float32(0):
                if low[k] == _nd_sub(lo[k], x[k]):
                    hit[k] = Float32(-1)
                if low[k] == -r:
                    region = True
            else:
                if high[k] == _nd_sub(hi[k], x[k]):
                    hit[k] = Float32(1)
                if high[k] == r:
                    region = True
    for k in range(n):  # small-loop(over the unknowns)
        step[k] = _nd_add(step[k], _nd_mul(least, diff[k]))
    return region


def lsq_dogbox(mut problem: LsqProblem, mut ans: LsqAnswer, o: LsqSettings, var scale_in: List[Float32],
               bounds: List[Float32]):
    """scipy's dogbox (_lsq/dogbox.py: Voglis and Lagaris' dogleg method in a rectangular trust region) from ans.x, on
    or inside `bounds` (lb then ub, infinite where there is none). scale_in: x_scale, n words (not read with
    o.jac_scale). A variable on a bound that the gradient pushes against is held."""
    var n = problem.n
    var m = problem.m
    var room = List[Float32](length=11 * n + 4 * m + 3, fill=Float32(0))
    var work = List[Float32](length=(m + n) * (n + 1) + 2 * n, fill=Float32(0))
    var at = lsq_at(Int(room.unsafe_ptr()))
    var xn = at
    var newton = at + n
    var step = at + 2 * n
    var diff = at + 3 * n
    var gf = at + 4 * n     # the gradient, 0 for a held variable
    var low = at + 5 * n
    var high = at + 6 * n
    var one = at + 7 * n
    var hit = at + 8 * n
    var on = at + 9 * n     # -1 on a lower bound, 1 on an upper one
    var held = at + 10 * n
    var f = at + 11 * n     # the residuals, scaled for the loss
    var fn_new = f + m
    var ju = f + 2 * m
    var jv = f + 3 * m
    var rho = f + 4 * m
    var x = lsq_at(Int(ans.x.unsafe_ptr()))
    var r = lsq_at(Int(ans.r.unsafe_ptr()))
    var J = lsq_at(Int(ans.J.unsafe_ptr()))
    var g = lsq_at(Int(ans.g.unsafe_ptr()))
    var scale = lsq_at(Int(scale_in.unsafe_ptr()))
    var lo = lsq_at(Int(bounds.unsafe_ptr()))
    var hi = lo + n
    problem.residuals(x, r)
    if not _finite(r, m):
        ans.status = LSQ_BAD_START
        return
    problem.jacobian(J)
    ans.nfev = 1
    ans.njev = 1
    ans.cost = lsq_cost(r, m, o.loss, o.f_scale, rho)
    for i in range(m):  # native data loop (the residuals)
        f[i] = r[i]
    if o.loss != LOSS_LINEAR:
        _robust(J, f, m, n, o.loss, o.f_scale, rho, ju)
    _gradient(J, f, m, n, g)
    if o.jac_scale:
        _column_norms(J, m, n, False, scale)
    var delta = Float32(0)
    for k in range(n):  # small-loop(over the unknowns)
        delta = opt_max(delta, opt_abs(_nd_div(x[k], scale[k])))
        one[k] = Float32(1)
        on[k] = Float32(-1) if x[k] == lo[k] else (Float32(1) if x[k] == hi[k] else Float32(0))
    if not (delta > Float32(0)) or not (delta < _nd_inf()):
        delta = Float32(1)
    var status = -1
    while True:  # small-loop(over the iterations: each evaluates the residuals, at most max_nfev times)
        for k in range(n):  # small-loop(over the unknowns)
            held[k] = Float32(1) if _nd_mul(on[k], g[k]) < Float32(0) else Float32(0)
            gf[k] = g[k] if held[k] == Float32(0) else Float32(0)
        ans.optimality = opt_norm_inf(gf, n)
        if ans.optimality < o.gtol:
            status = 1
        if status >= 0 or ans.nfev >= o.max_nfev:
            break
        _free_newton(J, f, m, n, held, lsq_at(Int(work.unsafe_ptr())), newton)
        var qa = _nd_mul(Float32(0.5), _quadratic(J, m, n, one, one, False, gf, gf, ju, jv))
        var qb = -opt_dot(gf, gf, n)
        var fallen = Float32(-1)
        while fallen <= Float32(0) and ans.nfev < o.max_nfev:  # small-loop(over the radii)
            var region = _dogleg_box(x, newton, gf, held, qa, qb, delta, scale, lo, hi, n, low, high, step, diff, hit)
            var predicted = -_nd_add(_nd_mul(Float32(0.5), _quadratic(J, m, n, one, one, False, step, step, ju, jv)),
                                     opt_dot(gf, step, n))
            var length = Float32(0)
            for k in range(n):  # small-loop(over the unknowns)
                xn[k] = opt_min(opt_max(_nd_add(x[k], step[k]), lo[k]), hi[k])
                if held[k] == Float32(0) and hit[k] != Float32(0):
                    xn[k] = lo[k] if hit[k] < Float32(0) else hi[k]
                length = opt_max(length, opt_abs(_nd_div(step[k], scale[k])))
            problem.residuals(xn, fn_new)
            ans.nfev += 1
            if not _finite(fn_new, m):
                delta = _nd_mul(Float32(0.25), length)
                if not (delta > Float32(0)):
                    break
                continue
            var cost = lsq_cost(fn_new, m, o.loss, o.f_scale, rho)
            fallen = _nd_sub(ans.cost, cost)
            var ratio = Float32(0)
            if predicted > Float32(0):
                ratio = _nd_div(fallen, predicted)
            elif predicted == Float32(0) and fallen == Float32(0):
                ratio = Float32(1)
            if ratio < Float32(0.25):
                delta = _nd_mul(Float32(0.25), length)
            elif ratio > Float32(0.75) and region:
                delta = _nd_mul(Float32(2), delta)
            status = _status(fallen, ans.cost, _norm(step, n), _norm(x, n), ratio, o.ftol, o.xtol)
            if fallen > Float32(0):
                ans.cost = cost
            if status >= 0:
                break
            if not (delta > Float32(0)):
                status = 3  # the radius is gone: no float32 step is left
                break
        if fallen > Float32(0):
            for k in range(n):  # small-loop(over the unknowns)
                if held[k] == Float32(0):
                    on[k] = hit[k]
                x[k] = xn[k]
            for i in range(m):  # native data loop (the residuals)
                r[i] = fn_new[i]
                f[i] = fn_new[i]
            problem.jacobian(J)
            ans.njev += 1
            if o.loss != LOSS_LINEAR:
                _robust(J, f, m, n, o.loss, o.f_scale, rho, ju)
            _gradient(J, f, m, n, g)
            if o.jac_scale:
                _column_norms(J, m, n, True, scale)
        elif status < 0 and ans.nfev < o.max_nfev:
            break  # no finite trial at any radius
    ans.status = max(status, 0)
    _ = len(room)
    _ = len(work)
    _ = len(scale_in)
    _ = len(bounds)


# ---------------------------------------------------------------- lm


def lsq_lm(mut problem: LsqProblem, mut ans: LsqAnswer, o: LsqSettings, var scale_in: List[Float32]):
    """MINPACK's lmder from ans.x as scipy's method 'lm' calls it (factor 100; diag 1 / x_scale, or the columns' norms
    with o.jac_scale); the status is scipy's (1 gtol, 2 ftol, 3 xtol, 4 both, 0 max_nfev). m >= n."""
    var n = problem.n
    var m = problem.m
    var room = List[Float32](length=6 * n + 3 * m, fill=Float32(0))
    var at = lsq_at(Int(room.unsafe_ptr()))
    var xn = at
    var gh = at + n
    var ph = at + 2 * n
    var none = at + 3 * n  # the bounds' diagonal block: not read
    var trial = at + 6 * n
    var ju = trial + m
    var jv = trial + 2 * m
    var x = lsq_at(Int(ans.x.unsafe_ptr()))
    var r = lsq_at(Int(ans.r.unsafe_ptr()))
    var J = lsq_at(Int(ans.J.unsafe_ptr()))
    var g = lsq_at(Int(ans.g.unsafe_ptr()))
    var d = lsq_at(Int(scale_in.unsafe_ptr()))  # 1 / MINPACK's diag
    var region = _Region(n, m)
    problem.residuals(x, r)
    if not _finite(r, m):
        ans.status = LSQ_BAD_START
        return
    ans.nfev = 1
    var fnorm = _norm(r, m)
    var delta = Float32(0)
    var xnorm = Float32(0)
    var par = Float32(0)
    var first = True
    var fresh = False  # J belongs to x
    var status = -1
    while status < 0:  # small-loop(over the iterations: each evaluates the residuals, at most max_nfev times)
        problem.jacobian(J)
        ans.njev += 1
        fresh = True
        _gradient(J, r, m, n, g)
        # the cosine of the angle between r and the columns
        var cosine = Float32(0)
        for k in range(n):  # native data loop (the columns)
            var c = _norm(J + k * m, m)
            if c > Float32(0) and fnorm > Float32(0):
                cosine = opt_max(cosine, opt_abs(_nd_div(_nd_div(g[k], fnorm), c)))
        if o.jac_scale:
            _column_norms(J, m, n, not first, d)
        if first:
            for k in range(n):  # small-loop(over the unknowns)
                ph[k] = _nd_div(x[k], d[k])
            xnorm = _norm(ph, n)
            delta = _nd_mul(Float32(100), xnorm)
            if not (delta > Float32(0)):
                delta = Float32(100)
        if cosine <= o.gtol:
            status = 1
            break
        for k in range(n):  # small-loop(over the unknowns)
            gh[k] = _nd_mul(d[k], g[k])
        region.factor(J, m, d, none, False, r)
        var ratio = Float32(0)
        while True:  # small-loop(over the radii)
            region.step(delta, gh, par, ph)
            for k in range(n):  # small-loop(over the unknowns)
                xn[k] = _nd_add(x[k], _nd_mul(d[k], ph[k]))
            var pnorm = _norm(ph, n)
            if first:
                delta = opt_min(delta, pnorm)
            problem.residuals(xn, trial)
            ans.nfev += 1
            fresh = False
            var f1 = _norm(trial, m)
            var actual = Float32(-1)
            if _nd_mul(Float32(0.1), f1) < fnorm:
                var q = _nd_div(f1, fnorm)
                actual = _nd_sub(Float32(1), _nd_mul(q, q))
            var t1 = _nd_div(opt_sqrt(_quadratic(J, m, n, d, none, False, ph, ph, ju, jv)), fnorm)
            var t2 = _nd_div(_nd_mul(opt_sqrt(par), pnorm), fnorm)
            var s1 = _nd_mul(t1, t1)
            var s2 = _nd_mul(t2, t2)
            var predicted = _nd_add(s1, _nd_mul(Float32(2), s2))
            var slope = -_nd_add(s1, s2)
            ratio = _nd_div(actual, predicted) if predicted != Float32(0) else Float32(0)
            if not (ratio > Float32(0.25)):
                var cut = Float32(0.5)
                if actual < Float32(0):
                    cut = _nd_div(_nd_mul(Float32(0.5), slope), _nd_add(slope, _nd_mul(Float32(0.5), actual)))
                if not (_nd_mul(Float32(0.1), f1) < fnorm) or not (cut >= Float32(0.1)):
                    cut = Float32(0.1)
                delta = _nd_mul(cut, opt_min(delta, _nd_mul(Float32(10), pnorm)))
                par = _nd_div(par, cut)
            elif par == Float32(0) or ratio >= Float32(0.75):
                delta = _nd_mul(Float32(2), pnorm)
                par = _nd_mul(Float32(0.5), par)
            if ratio >= Float32(1.0e-4):
                for k in range(n):  # small-loop(over the unknowns)
                    x[k] = xn[k]
                    ph[k] = _nd_div(x[k], d[k])
                for i in range(m):  # native data loop (the residuals)
                    r[i] = trial[i]
                xnorm = _norm(ph, n)
                fnorm = f1
                first = False
            var by_f = (opt_abs(actual) <= o.ftol and predicted <= o.ftol and ratio <= Float32(2))
            var by_x = delta <= _nd_mul(o.xtol, xnorm)
            if by_f or by_x:
                status = 4 if (by_f and by_x) else (2 if by_f else 3)
            elif ans.nfev >= o.max_nfev:
                status = 0
            elif not (delta > Float32(0)):
                status = 3  # the radius is gone: no float32 step is left
            if status >= 0 or ratio >= Float32(1.0e-4):
                break
    if not fresh:
        # the last trial moved x, or left the program's values at a refused point: r and J belong to x again
        problem.residuals(x, r)
        problem.jacobian(J)
        ans.njev += 1
        _gradient(J, r, m, n, g)
    ans.cost = _nd_mul(Float32(0.5), opt_dot(r, r, m))
    ans.optimality = opt_norm_inf(g, n)
    ans.status = status
    _ = len(room)
    _ = len(scale_in)


def lsq_covariance(J: List[Float32], m: Int, n: Int, dst: PF) -> Bool:
    """(J^T J)^-1 = R^-1 R^-T of J's QR into dst (n x n); False when J has not full rank (L2)."""
    if m < n:
        return False
    var work = List[Float32](length=m * (n + 1) + 2 * n + n * n, fill=Float32(0))
    var a = lsq_at(Int(work.unsafe_ptr()))
    for i in range(m * n):  # native data loop (one copy of the Jacobian)
        a[i] = J[i]
    var at = m * (n + 1)
    var ok = _qr_solve(a, 0, m, m, n, at, at + n)
    if ok:
        ok = _full_rank(a + at, n, m)
    if ok:
        # row k of `inv` is R^-T e_k, which is row k of R^-1: entry (i, j) of R^-1 R^-T is row i times row j
        var inv = a + at + 2 * n
        for k in range(n):  # small-loop(over the unit vectors)
            for i in range(n):  # small-loop(over the unknowns)
                inv[k * n + i] = Float32(1) if i == k else Float32(0)
            _transpose_solve(a, m, a + at, n, inv + k * n)
        for i in range(n):  # small-loop(over the unknowns)
            for j in range(n):  # small-loop(over the unknowns)
                var acc = Float32(0)
                for k in range(n):  # small-loop(over the unknowns, ascending)
                    acc = _nd_add(acc, _nd_mul(inv[i * n + k], inv[j * n + k]))
                dst[i * n + j] = acc
    _ = len(work)
    return ok


def lsq_pseudo_covariance(J: List[Float32], m: Int, n: Int, dst: PF):
    """The Moore-Penrose inverse of J^T J into dst (n x n), for a J without full rank: scipy's curve_fit covariance
    after 'trf' and 'dogbox' (its lm gives none). The eigenvalues of J^T J by the tree's cyclic Jacobi rotations
    (pmx/words.mojo's cells); one at most eps max(m, n) of the largest counts as 0 (scipy cuts J's singular values at
    float64's epsilon; the square of one below float32's square root of it is lost in J^T J)."""
    var work = List[Float32](length=2 * n * n + n, fill=Float32(0))
    var a = lsq_at(Int(work.unsafe_ptr()))
    var p = a + n * n
    var lam = p + n * n
    var j_at = lsq_at(Int(J.unsafe_ptr()))
    for i in range(n):  # native data loop (the columns)
        for k in range(i, n):  # native data loop (the later columns)
            a[i * n + k] = opt_dot(j_at + i * m, j_at + k * m, m)
    for i in range(n):  # small-loop(over the unknowns)
        for k in range(n):  # small-loop(over the unknowns)
            pmx_jacobi_init(a, p, n, i, k)
    for _ in range(PMX_JACOBI_SWEEPS):  # small-loop(over a fixed cap of Jacobi sweeps)
        if pmx_jacobi_converged(a, n, n):
            break
        for s in range(n - 1):  # small-loop(over the rotation pairs, row order)
            for t in range(s + 1, n):  # small-loop(over the rotation pairs, row order)
                if a[s * n + t] == Float32(0):
                    continue
                var turn = pmx_jacobi_cs(a[s * n + s], a[t * n + t], a[s * n + t])
                for k in range(n):  # small-loop(over one rotation's columns)
                    pmx_rotate_cols(a, n, k, s, t, turn[0], turn[1])
                for k in range(n):  # small-loop(over one rotation's rows)
                    pmx_rotate_rows(a, n, k, s, t, turn[0], turn[1])
                for k in range(n):  # small-loop(over one rotation of the eigenvectors)
                    pmx_rotate_cols(p, n, k, s, t, turn[0], turn[1])
    var most = Float32(0)
    for i in range(n):  # small-loop(over the eigenvalues)
        most = opt_max(most, a[i * n + i])
    var cut = _nd_mul(_nd_mul(LSQ_EPS, Float32(max(m, n))), most)
    for i in range(n):  # small-loop(over the eigenvalues)
        lam[i] = _nd_div(Float32(1), a[i * n + i]) if a[i * n + i] > cut else Float32(0)
    for i in range(n):  # small-loop(over the rows of the result)
        for k in range(n):  # small-loop(over the columns)
            dst[i * n + k] = pmx_isqrt_entry(p, lam, n, n, i, k)
    _ = len(work)
    _ = len(J)


# ---------------------------------------------------------------- nnls


def nnls_solve(A: PF, b: PF, m: Int, n: Int, maxiter: Int, x: PF, mut rnorm: Float32, rows: Int,
               tail: Float32) -> Bool:
    """Lawson and Hanson's min |A x - b| over x >= 0 for the row-major m x n A (L4); False when maxiter least-squares
    solves were not enough. The dual A^T (b - A x), one product a column, is split across the host's workers.

    `rows` and `tail` (audit w749a) describe a problem REDUCED by an orthogonal factorization (optimize/lsq_fn_entry.mojo
    `_nnls_reduced`: A and b here are the triangle R and the top of Q^T b of a problem of `rows` rows, `tail` the part
    of Q^T b below them, which no x reaches): L4's threshold keeps the original problem's row count and |b|, and the
    residual's norm takes the tail in. An unreduced problem passes rows = m and tail = 0, and nothing changes."""
    var cols = List[Float32](length=m * n, fill=Float32(0))  # A by columns
    var room = List[Float32](length=m + 4 * n, fill=Float32(0))
    var k_most = min(m, n)
    var work = List[Float32](length=m * (k_most + 1) + 2 * k_most, fill=Float32(0))
    var passive = List[Int](capacity=n)  # the passive set, ascending
    var a_at = Int(A)
    var c_at = Int(cols.unsafe_ptr())
    var r = lsq_at(Int(room.unsafe_ptr()))
    var w = r + m
    var s = w + n
    var size = s + n
    var barred = size + n  # 1: passed over until x moves
    var r_at = Int(r)
    var w_at = Int(w)
    var size_at = Int(size)
    var tasks = host_predict_task_count_work(n, m * n)
    var chunk = ceildiv(n, tasks)

    def split(u: Int) {imm a_at, imm c_at, imm size_at, imm m, imm n, imm chunk}:
        for j in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's columns)
            var col = lsq_at(c_at) + j * m
            for i in range(m):  # native data loop (one column)
                col[i] = lsq_at(a_at)[i * n + j]
            lsq_at(size_at)[j] = _norm(col, m)

    def dual(u: Int) {imm c_at, imm r_at, imm w_at, imm m, imm n, imm chunk}:
        for j in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's columns)
            lsq_at(w_at)[j] = opt_dot(lsq_at(c_at) + j * m, lsq_at(r_at), m)

    host_parallelize(split, tasks)
    var widest = Float32(0)
    for j in range(n):  # native data loop (the columns)
        x[j] = Float32(0)
        widest = opt_max(widest, size[j])
    var b_size = _norm(b, m)
    if tail != Float32(0):
        b_size = opt_sqrt(_nd_add(_nd_mul(b_size, b_size), _nd_mul(tail, tail)))
    var tol = _nd_mul(_nd_mul(_nd_mul(Float32(10), LSQ_EPS), Float32(max(max(m, rows), n))), _nd_mul(widest, b_size))
    var c = lsq_at(c_at)
    var solves = 0
    var enough = True
    var moved = True
    while len(passive) < k_most:  # small-loop(over the columns that enter: each lowers the residual)
        if moved:
            for i in range(m):  # native data loop (the residual b - A x over the passive columns)
                var acc = b[i]
                for t in range(len(passive)):  # small-loop(over the passive set)
                    acc = _nd_sub(acc, _nd_mul(c[passive[t] * m + i], x[passive[t]]))
                r[i] = acc
            host_parallelize(dual, tasks)
            for j in range(n):  # native data loop (the columns)
                barred[j] = Float32(0)
            for t in range(len(passive)):  # small-loop(over the passive set)
                barred[passive[t]] = Float32(1)
            moved = False
        var enter = -1
        var best = tol
        for j in range(n):  # native data loop (the columns: the largest dual, the first of equals)
            if barred[j] == Float32(0) and w[j] > best:
                best = w[j]
                enter = j
        if enter < 0:
            break
        var place = 0
        while place < len(passive) and passive[place] < enter:  # small-loop(over the passive set)
            place += 1
        passive.insert(place, enter)
        var refused = False
        while True:  # small-loop(over the solves: each drops at least one column)
            if solves >= maxiter:
                enough = False
                break
            solves += 1
            var k = len(passive)
            var q = lsq_at(Int(work.unsafe_ptr()))
            for t in range(k):  # small-loop(over the passive set)
                for i in range(m):  # native data loop (one column)
                    q[t * m + i] = c[passive[t] * m + i]
            for i in range(m):  # native data loop (the right-hand side)
                q[k * m + i] = b[i]
            var at = m * (k + 1)
            var ok = _qr_solve(q, 0, m, m, k, at, at + k)
            if ok:
                ok = _full_rank(q + at, k, m)
            if not moved and (not ok or not (q[at + k + place] > Float32(0))):
                refused = True  # the entering column does not help: passed over
                break
            if not ok:
                enough = False
                break
            for t in range(k):  # small-loop(over the passive set)
                s[t] = q[at + k + t]
            moved = True
            var share = Float32(1)
            for t in range(k):  # small-loop(over the passive set)
                if not (s[t] > Float32(0)):
                    var old = x[passive[t]]
                    share = opt_min(share, _nd_div(old, _nd_sub(old, s[t])))
            var kept = List[Int](capacity=k)
            for t in range(k):  # small-loop(over the passive set)
                var j = passive[t]
                var old = x[j]
                var v = s[t] if share == Float32(1) else _nd_add(old, _nd_mul(share, _nd_sub(s[t], old)))
                if s[t] > Float32(0) or (v > Float32(0) and _nd_div(old, _nd_sub(old, s[t])) > share):
                    x[j] = v
                    kept.append(j)
                else:
                    x[j] = Float32(0)
            var whole = len(kept) == k
            passive = kept^
            if whole or len(passive) == 0:
                break
        if refused:
            _ = passive.pop(place)
            barred[enter] = Float32(1)
            solves -= 1  # a column passed over is no step (at most n of them between two moves)
        if not enough:
            break
    for i in range(m):  # native data loop (the final residual)
        var acc = b[i]
        for t in range(len(passive)):  # small-loop(over the passive set)
            acc = _nd_sub(acc, _nd_mul(c[passive[t] * m + i], x[passive[t]]))
        r[i] = acc
    rnorm = _norm(r, m)
    if tail != Float32(0):
        rnorm = opt_sqrt(_nd_add(_nd_mul(rnorm, rnorm), _nd_mul(tail, tail)))
    _ = len(cols)
    _ = len(room)
    _ = len(work)
    return enough
