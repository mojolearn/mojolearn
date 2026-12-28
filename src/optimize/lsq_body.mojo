# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Nonlinear least squares and nonnegative least squares (lane w730): the solvers behind scipy.optimize's least_squares
(methods 'trf', 'dogbox' and 'lm'), curve_fit and nnls, float32. The trust-region iterations are driver code on the
host; what they ask of the DATA is asked through `LsqProblem`, which answers on the column's own device.

THE RESIDUALS are a program's output vector (usermodel/words.mojo UH_OUTN words: `LsqProblem`), less the data and
weighted where curve_fit gives them; the Jacobian is exact, forward mode. `LsqProblem` has two forms (lane w749b):
  the POINT form   one thread or host task a data point (usermodel/point.mojo's point plan; optimize/lsq_cells.mojo's
                   cells; optimize/lsq_device.mojo on a GPU library, optimize/lsq_point.mojo, its twin of the same
                   words, on a CPU one). A trial point costs one pass for THE SUM of its terms. The model of an
                   accepted point is [J | r] written by the points' threads and REDUCED there by its QR, whatever the
                   numbers of points and unknowns: the (n + 1) x (n + 1) triangle has the gradient, the Gauss-Newton
                   matrix and the residual norm of the whole problem (Q is orthogonal), and stays there. Nothing
                   data-sized comes to the host but the answer's own arrays.
  the WHOLE form   a program whose residuals are not one expression a point, and curve_fit's full covariance matrix,
                   which couples the points: the same terms and the same rows [J | r], made by the program's
                   instructions over all their words at once and by a triangular solve in blocks
                   (optimize/lsq_whole.mojo), then summed and reduced as the point form's.

THE LINEAR ALGEBRA of an iteration (lane w1006) is optimize/lsq_model.mojo's, on the library's own column: the scaled
Jacobian's triangle, then that of [A; sqrt(alpha) I] at each trial of the Levenberg-Marquardt parameter (2 n rows whatever
the residuals' count), their triangular solves, dogbox's step over the free columns, the products of the quadratic terms.
What stands here is the method: its scalars, and vectors of n words. scipy's trf reads the same steps from one SVD;
MINPACK's lm from the same two QRs. (tr_solver='lsmr' asks for no factorization: its model comes home and its products are
the host's, optimize/lsq_lsmr_body.mojo.) The small dense systems of nnls and of the box-constrained linear solvers are
pharmadev/drc_bodies.mojo `_qr_solve`'s.

READS of a GPU library, an iteration: one for the model (2 n words, or 6 n with the Gauss-Newton step in them), one a trial
of the damping where that step is too long (4 n words, at most 10), one a trial point (THE SUM's last words); with bounds
one more for the scaled system and one for the products of a step cut at a bound; dogbox one for its Newton step and one
for each quadratic term.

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
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from optimize.linalg_body import PF, opt_abs, opt_sqrt, opt_max, opt_min, opt_norm_inf, opt_dot
from pharmadev.drc_bodies import _qr_solve
from pmx.words import (
    pmx_jacobi_init, pmx_jacobi_converged, pmx_jacobi_cs, pmx_rotate_cols, pmx_rotate_rows,
    pmx_isqrt_entry, PMX_JACOBI_SWEEPS,
)
from usermodel.lower import um_plan_header
from usermodel.words import UH_D, UH_OUTN
# lane w749b: the point form's cells and constants (one definition, shared with the device kernels), its two columns
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.lsq_cells import (
    LSQ_EPS, LOSS_LINEAR, WEIGHT_ROWS, WEIGHT_LOWER,
    LSQ_HAS_Y, LSQ_HAS_W, LSQ_LOWER, LSQ_SCALED_R, lsq_at, lsq_ints_at, nnls_column_norm, nnls_row_residual,
    nnls_column_dual, nnls_gather_row, nnls_size_part, NNLS_SIZE_PART,
)
from optimize.nnls_device import (
    NnlsDevice, nnls_device_open, nnls_device_close, nnls_device_norms, nnls_device_dual, nnls_device_residual,
    nnls_device_passive, nnls_device_reduce, nnls_device_size,
)
from optimize.lsq_device import (
    LsqDevice, lsq_device_open, lsq_device_close, lsq_device_kept, lsq_device_sum, lsq_device_rows, lsq_device_triangle,
)
from optimize.lsq_model import (
    LsqModel, MH_DIAGONAL, MH_GRADIENT, MH_IMAGE, MH_NORMS, MH_STEP, MH_TURNED, model_column_scale, triangle_covariance,
)
from optimize.lsq_point import (
    lsq_host_open, lsq_host_sum, lsq_host_levels, lsq_host_rows, lsq_host_factor, lsq_sum_finish,
)
from optimize.lsq_whole import whole_host_open, whole_host_terms, whole_host_rows  # lane w842
from usermodel.point import um_point_plan

comptime LSQ_ROOT_EPS = Float32(3.4526698300124393e-04)  # the square root of LSQ_EPS

comptime LSQ_BAD_START = -2  # a residual at the start is not finite (the entry refuses in scipy's words)

comptime _REGION_TRIALS = 10

#: The most columns the tree's QR takes (x_decomp/linalg_types.mojo `_validate_shape`): a problem of more unknowns is
#: solved by tr_solver='lsmr' only, from its rows whole.
comptime LSQ_QR_MOST_COLUMNS = 46340


@always_inline
def _norm(v: PF, n: Int) -> Float32:
    return opt_sqrt(opt_dot(v, v, n))


@always_inline
def _finite(v: PF, n: Int) -> Bool:
    return opt_norm_inf(v, n) < _nd_inf()


# ---------------------------------------------------------------- the residuals


def _model(rows: List[Float32], m: Int, n: Int, reduced: Bool, J: PF, f: PF):
    """The model's J (m x n column-major) and f from its rows [J | r], m x (n + 1) row major; `reduced`: the triangle R
    of them, below whose diagonal nothing is read."""
    var wide = n + 1
    for k in range(n):  # small-loop(over the unknowns; a problem that is not reduced has m <= n rows)
        var col = J.unsafe_offset(k * m)
        var filled = min(k + 1, m) if reduced else m
        for i in range(filled):  # small-loop(over the model's rows: n + 1, or the residuals of a small problem)
            col[unsafe_offset=i] = rows[i * wide + k]
        for i in range(filled, m):  # small-loop(over the rows below the triangle's diagonal)
            col[unsafe_offset=i] = Float32(0)
    for i in range(m):  # small-loop(over the model's rows)
        f[unsafe_offset=i] = rows[i * wide + n]


def _answer_rows(rows: List[Float32], m: Int, n: Int, r_at: Int, jac_at: Int):
    """The rows [J | r] into the result's jac (m x n) and fun (m), the rows across the host's workers."""
    var tasks = host_predict_task_count_work(m, m * (n + 1))
    var chunk = ceildiv(m, tasks)
    var src_at = Int(rows.unsafe_ptr())

    def split(u: Int) {imm src_at, imm r_at, imm jac_at, imm m, imm n, imm chunk}:
        for i in range(u * chunk, min(m, (u + 1) * chunk)):  # PACK: the answer's rows (one host task's)
            var src = lsq_at(src_at).unsafe_offset(i * (n + 1))
            var row = lsq_at(jac_at).unsafe_offset(i * n)
            for k in range(n):  # PACK: one row
                row[unsafe_offset=k] = src[unsafe_offset=k]
            lsq_at(r_at)[unsafe_offset=i] = src[unsafe_offset=n]

    host_parallelize(split, tasks)
    _ = len(rows)


struct LsqProblem(Movable):
    """r(x) = T (program(x) - y) and its Jacobian, T none, a factor a row, or the inverse of a lower triangle, as the
    solvers below ask for them (the module note's two forms):

      open(loss, f_scale)   once, before the solve; `close()` once after it
      evaluate(x)           a TRIAL point: `cost_try` (the loss's cost) and `norm_try` (|r|); False when a residual is
                            not finite
      accept()              the last trial is the CURRENT point (`cost_now` its cost)
      linearize(x, ...)     the MODEL at the current point x, J (m x n) and f (m words) scaled for the loss as scipy's:
                            J^T f, the cost's gradient, and the columns' norms come back; J^T J is its Gauss-Newton
                            matrix. The model is `model`'s triangle (optimize/lsq_model.mojo). m is n there: the images
                            J u have n words (`points` is always the residuals' count: the rank tests of L2 keep it)
      images(d, u, ...)     J diag(d) u for up to three vectors u, m words each
      covariance(dst)       (J^T J)^-1 of the last model
      answer(x, r, rows)    the residuals and the points x n Jacobian (a row a point) themselves at x, written into the
                            result's arrays

    `products` (tr_solver='lsmr', whose subproblem is solved by products with J on the host): the model is `J`, m x n
    column-major, and `f`, m words, in the host's lists: the triangle of a problem of more points than unknowns
    (m = n + 1), else the rows as they are (m = points)."""

    var n: Int
    var m: Int
    var points: Int
    var y: List[Float32]
    var w: List[Float32]
    var whole: Bool
    var products: Bool
    var reduced: Bool      # `products`: J is a triangle
    var model: LsqModel    # empty with `products`
    var J: List[Float32]   # empty without
    var f: List[Float32]
    var pp: List[Float32]  # the point plan (usermodel/point.mojo); the whole form: the program's own
    var flags: Int
    var loss: Int
    var f_scale: Float32
    var dev: LsqDevice     # the solve's device words (empty in a CPU library)
    var terms: List[Float32]    # in a CPU library: `lsq_host_open`'s or `whole_host_open`'s words (empty otherwise)
    var scratch: List[Float32]
    var rows: List[Float32]
    var cost_try: Float32
    var norm_try: Float32
    var cost_now: Float32
    # lane w922: curve_fit's data where it lies on the device (0: y is the list's, and the plan holds xdata)
    var x_lent: Int
    var x_words: Int
    var y_lent: Int

    def lend(mut self, x_at: Int, x_words: Int, y_at: Int):
        """Before `open`: xdata's words, the plan's last constants, lie at device `x_at`, ydata's at `y_at` (0: not)."""
        self.x_lent = x_at
        self.x_words = x_words
        self.y_lent = y_at
        if y_at != 0:
            self.flags |= LSQ_HAS_Y

    def __init__(out self, var plan: List[Float32], var y: List[Float32], var w: List[Float32], weight: Int,
                 products: Bool = False):
        var n = um_plan_header(plan, UH_D)
        var points = um_plan_header(plan, UH_OUTN)
        # the form: the point form wherever the plan has one and the weights do not couple the points
        var whole = True
        var pp = List[Float32]()
        if weight != WEIGHT_LOWER:
            var point = um_point_plan(plan)
            if point.ok:
                whole = False
                pp = point.take()
        if whole:
            pp = plan^
        var reduced = products and points > n and n + 1 <= LSQ_QR_MOST_COLUMNS
        var flags = LSQ_HAS_Y if len(y) > 0 else 0
        if weight == WEIGHT_ROWS:
            flags |= LSQ_HAS_W
        elif weight == WEIGHT_LOWER:
            flags |= LSQ_LOWER
        self.n = n
        self.points = points
        self.m = n if not products else (n + 1 if reduced else points)
        self.whole = whole
        self.products = products
        self.reduced = reduced
        self.model = LsqModel()
        self.J = List[Float32](length=self.m * n if products else 0, fill=Float32(0))
        self.f = List[Float32](length=self.m if products else 0, fill=Float32(0))
        self.pp = pp^
        self.flags = flags
        self.loss = LOSS_LINEAR
        self.f_scale = Float32(1)
        self.dev = LsqDevice()
        self.terms = List[Float32]()
        self.scratch = List[Float32]()
        self.rows = List[Float32]()
        self.y = y^
        self.w = w^
        self.cost_try = Float32(0)
        self.norm_try = Float32(0)
        self.cost_now = Float32(0)
        self.x_lent = 0
        self.x_words = 0
        self.y_lent = 0

    def open(mut self, loss: Int, f_scale: Float32) raises:
        """Before the solve: the loss, and the solve's words: in a GPU library on the device (the plan, the data and the
        weights uploaded once: optimize/lsq_device.mojo `lsq_device_open`), in a CPU library the host twin's
        (optimize/lsq_point.mojo `lsq_host_open`, optimize/lsq_whole.mojo `whole_host_open`)."""
        self.loss = loss
        self.f_scale = f_scale
        if not self.products and self.n + 1 > LSQ_QR_MOST_COLUMNS:
            raise Error("ValueError: mojolearn optimize: a least-squares problem of " + String(self.n) + " unknowns is not "
                        + "factored (at most " + String(LSQ_QR_MOST_COLUMNS - 1) + " are); least_squares with "
                        + "tr_solver='lsmr' needs no factorization")
        # the rows of the factorization: a problem of fewer points than n + 1 is filled up with rows of zeros
        var tall = max(self.points, self.n + 1)
        if self.products and not self.reduced:
            tall = 0
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            if self.whole:
                whole_host_open(self.pp, self.points, self.n, self.terms, self.scratch, self.rows)
            else:
                lsq_host_open(self.pp, self.points, self.n, self.terms, self.scratch, self.rows)
            if tall > self.points:
                self.rows = List[Float32](length=tall * (self.n + 1), fill=Float32(0))
            if not self.products:
                self.model.open_host(self.n)
        else:
            lsq_device_open(self.dev, self.pp, self.y_lent if self.y_lent != 0 else Int(self.y.unsafe_ptr()),
                            self.points if self.y_lent != 0 else len(self.y), Int(self.w.unsafe_ptr()),
                            len(self.w) if (self.flags & (LSQ_HAS_W | LSQ_LOWER)) != 0 else 0, self.points, self.n,
                            tall, self.whole, self.x_lent, self.x_words, self.y_lent != 0)
            if not self.products:
                self.model.open_device(self.n, lsq_device_kept(self.dev))

    def close(mut self) raises:
        """After the solve (and on its error path): the device words freed."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            pass
        else:
            self.model.close()
            lsq_device_close(self.dev)  # (drains the context: the model's words too)

    def _cost(self, total: Float32) -> Float32:
        """The cost of THE SUM `total` of the points' terms (optimize/lsq_cells.mojo)."""
        if self.loss == LOSS_LINEAR:
            return _nd_mul(Float32(0.5), total)
        return _nd_mul(_nd_mul(Float32(0.5), _nd_mul(self.f_scale, self.f_scale)), total)

    def evaluate(mut self, x: PF) raises -> Bool:
        """A trial point (struct note)."""
        var last = List[Float32]()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var y_at = Int(self.y.unsafe_ptr())
            var w_at = Int(self.w.unsafe_ptr())
            if self.whole:
                whole_host_terms(self.pp, Int(x), self.points, y_at, w_at, self.flags, self.loss, self.f_scale, self.terms,
                                 self.scratch)
                last = lsq_host_levels(self.terms)
            else:
                last = lsq_host_sum(self.pp, Int(x), self.points, y_at, w_at, self.flags, self.loss, self.f_scale,
                                    self.terms, self.scratch)
        else:
            last = lsq_device_sum(self.dev, Int(x), self.flags, self.loss, self.f_scale)
        var total = lsq_sum_finish(last)
        self.cost_try = self._cost(total)
        self.norm_try = opt_sqrt(total)  # read by lm only, whose loss is linear: the terms are the squares
        return total == total            # a NaN term: a residual that is not finite

    def accept(mut self):
        """The last trial is the current point (struct note)."""
        self.cost_now = self.cost_try

    def linearize(mut self, x: PF, scale: PF, jac: Bool, keep: Bool, solve: Bool, g: PF, norms: PF) raises:
        """The model at the current point x (struct note), its gradient J^T f into g and the columns' norms (with
        `products`, only where `jac` asks for them). The diagonal D of the model's operations is `scale`, or with `jac` what
        `model_column_scale` makes of the norms and it (`keep`: not the first time), as the caller then does with its own
        copy. `solve`: the Gauss-Newton step of J D as well, for `_Region.open` without bounds."""
        var n = self.n
        var m = self.m
        if self.products:
            var J = lsq_at(Int(self.J.unsafe_ptr()))
            var f = lsq_at(Int(self.f.unsafe_ptr()))
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                self._host_rows(Int(x), self.flags | LSQ_SCALED_R)
                if self.reduced:
                    _model(lsq_host_factor(self.rows, self.points, n + 1), m, n, True, J, f)
                else:
                    _model(self.rows, m, n, False, J, f)
            else:
                _model(lsq_device_rows(self.dev, Int(x), self.flags | LSQ_SCALED_R, self.loss, self.f_scale, self.reduced),
                       m, n, self.reduced, J, f)
            for k in range(n):  # native data loop (the columns)
                g[unsafe_offset=k] = opt_dot(J.unsafe_offset(k * m), f, m)
                if jac:
                    norms[unsafe_offset=k] = _norm(J.unsafe_offset(k * m), m)
            return
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var tall = max(self.points, n + 1)
            self._host_rows(Int(x), self.flags | LSQ_SCALED_R)
            for e in range(self.points * (n + 1), tall * (n + 1)):  # native data loop (the rows of zeros behind the points')
                self.rows[e] = Float32(0)
            self.model.t = lsq_host_factor(self.rows, tall, n + 1)
        else:
            lsq_device_triangle(self.dev, Int(x), self.flags | LSQ_SCALED_R, self.loss, self.f_scale)
        self.model.measure(scale, jac, keep, solve)
        for k in range(n):  # small-loop(over the unknowns)
            g[unsafe_offset=k] = self.model.home[MH_GRADIENT * n + k]
            norms[unsafe_offset=k] = self.model.home[MH_NORMS * n + k]

    def images(mut self, d: PF, u: PF, count: Int, dst: PF) raises:
        """J diag(d) u for `count` vectors u of n words, m words each into dst. Without `products` the diagonal is the
        model's own copy of d (`linearize`'s, or `_Region.open`'s with bounds)."""
        if not self.products:
            self.model.images(u, count, dst)
            return
        var J = lsq_at(Int(self.J.unsafe_ptr()))
        for v in range(count):  # small-loop(at most three vectors)
            _image(J, self.m, self.n, d, u.unsafe_offset(v * self.n), dst.unsafe_offset(v * self.m))

    def covariance(mut self, dst: PF) raises -> Bool:
        """(J^T J)^-1 of the last model into dst (n x n); False when J has not full rank (L2)."""
        if self.points < self.n:
            return False
        var diagonal = List[Float32]()
        self.model.covariance(dst, diagonal)
        var known = _full_rank(lsq_at(Int(diagonal.unsafe_ptr())), self.n, self.points)
        _ = len(diagonal)
        return known

    def pseudo_covariance(mut self, dst: PF) raises:
        """`lsq_pseudo_covariance` of the last model, whose triangle comes home for it."""
        var m = self.n + 1
        var J = List[Float32](length=m * self.n, fill=Float32(0))
        var f = List[Float32](length=m, fill=Float32(0))
        _model(self.model.triangle(), m, self.n, True, lsq_at(Int(J.unsafe_ptr())), lsq_at(Int(f.unsafe_ptr())))
        lsq_pseudo_covariance(J, m, self.n, dst, self.points)
        _ = len(f)

    def _host_rows(mut self, at: Int, flags: Int):
        """In a CPU library: [J | r] at the unknowns at `at`, into `rows`."""
        var y_at = Int(self.y.unsafe_ptr())
        var w_at = Int(self.w.unsafe_ptr())
        if self.whole:
            whole_host_rows(self.pp, at, self.points, self.n, y_at, w_at, flags, self.loss, self.f_scale, self.rows,
                            self.scratch)
        else:
            lsq_host_rows(self.pp, at, self.points, self.n, y_at, w_at, flags, self.loss, self.f_scale, self.rows,
                          self.scratch)

    @staticmethod
    def _address(x: List[Float32]) -> Int:
        """A point's words, for the calls below that read them before they return (the caller holds the list)."""
        return Int(x.unsafe_ptr())

    def residuals(mut self, x: List[Float32]) raises -> List[Float32]:
        """The residuals at the current point x, a new list of points words (curve_fit's fvec; lane w829)."""
        var width = self.n + 1
        var r = List[Float32](capacity=self.points)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self._host_rows(Self._address(x), self.flags)
            for i in range(self.points):  # PACK: the last word of each row [J | r]
                r.append(self.rows[i * width + self.n])
        else:
            var rows = lsq_device_rows(self.dev, Self._address(x), self.flags, self.loss, self.f_scale, False)
            for i in range(self.points):  # PACK: the last word of each row [J | r]
                r.append(rows[i * width + self.n])
        return r^

    def answer(mut self, at: List[Float32], r: PF, jac: PF) raises:
        """The residuals (points words into r) and the Jacobian (points x n, a row a point, into jac; scaled for the
        loss as scipy's `jac`) at the current point `at`: the result's arrays, written once, the one time the rows come
        home."""
        var x_at = Self._address(at)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self._host_rows(x_at, self.flags)
            _answer_rows(self.rows, self.points, self.n, Int(r), Int(jac))
        else:
            _answer_rows(lsq_device_rows(self.dev, x_at, self.flags, self.loss, self.f_scale, False), self.points, self.n,
                         Int(r), Int(jac))


# ---------------------------------------------------------------- the trust-region step


def _full_rank(rdiag: PF, n: Int, rows: Int) -> Bool:
    """L2."""
    var least = _nd_inf()
    var most = Float32(0)
    for k in range(n):  # small-loop(over R's diagonal)
        least = opt_min(least, opt_abs(rdiag[unsafe_offset=k]))
        most = opt_max(most, opt_abs(rdiag[unsafe_offset=k]))
    return least > _nd_mul(_nd_mul(LSQ_EPS, Float32(rows)), most)


def lsq_square_full_rank(A: PF, n: Int) -> Bool:
    """Whether the n x n matrix at A has full rank (L2, by its QR): Powell's check of direc. One copy of A."""
    var work = List[Float32](length=n * (n + 1) + 2 * n, fill=Float32(0))
    var a = lsq_at(Int(work.unsafe_ptr()))
    for i in range(n * n):  # admission: the matrix's words
        a[unsafe_offset=i] = A[unsafe_offset=i]
    var at = n * (n + 1)
    var ok = _qr_solve(a, 0, n, n, n, at, at + n)
    if ok:
        ok = _full_rank(a.unsafe_offset(at), n, n)
    _ = len(work)
    return ok


trait LsqRegion:
    """One iteration's trust-region subproblem of trf and lm (lane w787): `_Region` by the factored Jacobian, tr_solver
    'exact'; optimize/lsq_lsmr_body.mojo `LsmrPlane` by its products alone, 'lsmr'."""

    def open(mut self, mut problem: LsqProblem, d: PF, diag: PF, bounded: Bool, g: PF, delta: Float32) raises:
        """The problem's last model |J diag(d) p + r|^2 / 2 + p^T diag(diag) p / 2 (the second with bounds only), its
        gradient g; delta the first radius."""
        ...

    def step(mut self, mut problem: LsqProblem, delta: Float32, g: PF, mut alpha: Float32, p: PF,
             mut bent: Float32) raises:
        """p: the step of at most delta. bent: |J diag(d) p|^2 where the solve has it, else -1."""
        ...


trait LsqNewton:
    """dogbox's Newton step (lane w787): `LsqQrNewton`, or optimize/lsq_lsmr_body.mojo `LsmrNewton`."""

    def newton(mut self, mut problem: LsqProblem, held: PF, scale: PF, norms: PF, dst: PF) raises:
        """The least |J p + f| over the columns with held[k] = 0 into dst, 0 elsewhere (norms: the columns')."""
        ...


struct LsqQrNewton(LsqNewton, Movable):
    """By the QR of the free columns, on the library's column. Columns of less than full rank (L2), or more of them than
    residuals: the solution with the ridge sqrt(eps) |J|, close to the one of least norm that scipy's lstsq gives
    (`_free_newton`'s rule)."""

    def __init__(out self):
        pass

    def newton(mut self, mut problem: LsqProblem, held: PF, scale: PF, norms: PF, dst: PF) raises:
        var free = List[Int32]()
        var widest = Float32(0)
        for k in range(problem.n):  # small-loop(over the unknowns)
            dst[unsafe_offset=k] = Float32(0)
            if held[unsafe_offset=k] == Float32(0):
                free.append(Int32(k))
                widest = opt_max(widest, norms[unsafe_offset=k])
        var kept = len(free)
        if kept == 0:
            return
        problem.model.newton(free, Float32(0))
        var ridge = _nd_mul(LSQ_ROOT_EPS, widest)
        if (not _full_rank(lsq_at(Int(problem.model.home.unsafe_ptr())), kept, problem.points)
                and ridge > Float32(0)):
            problem.model.newton(free, ridge)
        for c in range(kept):  # small-loop(over the free unknowns)
            var p = problem.model.home[kept + c]
            # (free columns of zeros alone, or a system that overflows: no step)
            dst[unsafe_offset=Int(free[c])] = p if widest > Float32(0) and opt_abs(p) < _nd_inf() else Float32(0)


struct _Region(LsqRegion, Movable):
    """min |A p + b| with |p| <= Delta for the scaled Jacobian A of one iteration and its residuals b: its triangle and
    Gauss-Newton solve once, a damped one at each trial of the parameter (`step`, L1), all on the library's column
    (optimize/lsq_model.mojo). `newton`: the Gauss-Newton solve's s, kept for every radius of the iteration."""

    var n: Int
    var full: Bool
    var newton: List[Float32]
    var size: Float32     # |s|, |A^-T s|^2, and |J diag(d) s|^2
    var turned: Float32
    var bent: Float32

    def __init__(out self, n: Int):
        self.n = n
        self.full = False
        self.newton = List[Float32](length=n, fill=Float32(0))
        self.size = Float32(0)
        self.turned = Float32(0)
        self.bent = Float32(0)

    def open(mut self, mut problem: LsqProblem, d: PF, diag: PF, bounded: Bool, g: PF, delta: Float32) raises:
        """A's solve and whether its rank is full (L2). Without bounds it came with the model (`LsqProblem.linearize`)."""
        var n = self.n
        if bounded:
            problem.model.reset(d, diag)
        var home = lsq_at(Int(problem.model.home.unsafe_ptr()))
        self.full = _full_rank(home.unsafe_offset(MH_DIAGONAL * n), n, problem.points + (n if bounded else 0))
        for k in range(n):  # small-loop(over the unknowns)
            self.newton[k] = home[unsafe_offset=MH_STEP * n + k]
        self.size = _norm(home.unsafe_offset(MH_STEP * n), n)
        self.turned = opt_dot(home.unsafe_offset(MH_TURNED * n), home.unsafe_offset(MH_TURNED * n), n)
        self.bent = opt_dot(home.unsafe_offset(MH_IMAGE * n), home.unsafe_offset(MH_IMAGE * n), n)

    def _damped(mut self, mut problem: LsqProblem, alpha: Float32, p: PF, mut norm: Float32, mut slope: Float32,
                mut bent: Float32) raises -> Bool:
        """p = -(A^T A + alpha I)^-1 A^T b by the QR of [R; sqrt(alpha) I], |p|, the derivative of |p| in alpha:
        -|R_a^-T p|^2 / |p|, and |J diag(d) p|^2. False when the system is singular or overflows."""
        var n = self.n
        problem.model.damped(opt_sqrt(alpha))
        var home = lsq_at(Int(problem.model.home.unsafe_ptr()))
        var s = home.unsafe_offset(MH_STEP * n)
        for k in range(n):  # small-loop(over the unknowns)
            p[unsafe_offset=k] = -s[unsafe_offset=k]
        norm = _norm(s, n)
        slope = _nd_div(-opt_dot(home.unsafe_offset(MH_TURNED * n), home.unsafe_offset(MH_TURNED * n), n), norm)
        bent = opt_dot(home.unsafe_offset(MH_IMAGE * n), home.unsafe_offset(MH_IMAGE * n), n)
        return _finite(s, n)

    def step(mut self, mut problem: LsqProblem, delta: Float32, g: PF, mut alpha: Float32, p: PF,
             mut bent: Float32) raises:
        """scipy's `solve_lsq_trust_region` (L1): p with |p| = delta, or the Gauss-Newton step inside it (alpha 0);
        g = A^T b. `alpha` starts from the last one."""
        var n = self.n
        var lower = Float32(0)
        if self.full:
            var size = self.size
            if size <= delta:
                for k in range(n):  # small-loop(over the unknowns)
                    p[unsafe_offset=k] = -self.newton[k]
                alpha = Float32(0)
                bent = self.bent
                return
            lower = _nd_div(_nd_mul(_nd_sub(size, delta), size), self.turned)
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
            solved = self._damped(problem, alpha, p, norm, slope, bent)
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
                p[unsafe_offset=k] = _nd_mul(-_nd_div(delta, gn), g[unsafe_offset=k])
            bent = Float32(-1)
            return
        var scale = _nd_div(delta, norm)
        bent = _nd_mul(_nd_mul(scale, scale), bent)
        for k in range(n):  # small-loop(over the unknowns): on the boundary exactly, as scipy
            p[unsafe_offset=k] = _nd_mul(scale, p[unsafe_offset=k])


# ---------------------------------------------------------------- trf


def _column_scales(norms: PF, n: Int, keep: Bool, scale: PF):
    """`model_column_scale` of every column, from the norms `LsqProblem.linearize` answers."""
    for k in range(n):  # small-loop(over the unknowns)
        scale[unsafe_offset=k] = model_column_scale(norms[unsafe_offset=k], keep, scale[unsafe_offset=k])


def _image(J: PF, m: Int, n: Int, d: PF, u: PF, ju: PF):
    """ju = J diag(d) u (m words)."""
    for i in range(m):  # native data loop (the residuals)
        ju[unsafe_offset=i] = Float32(0)
    for k in range(n):  # native data loop (the columns, ascending)
        var a = _nd_mul(d[unsafe_offset=k], u[unsafe_offset=k])
        var col = J.unsafe_offset(k * m)
        for i in range(m):  # native data loop (one column)
            ju[unsafe_offset=i] = _nd_add(ju[unsafe_offset=i], _nd_mul(col[unsafe_offset=i], a))


def _inner(ju: PF, jv: PF, m: Int, n: Int, diag: PF, bounded: Bool, u: PF, v: PF) -> Float32:
    """u^T (A^T A) v for the scaled Jacobian A of the iteration, from the images ju and jv of u and v (`_image`)."""
    var acc = opt_dot(ju, jv, m)
    if bounded:
        for k in range(n):  # small-loop(over the unknowns)
            acc = _nd_add(acc, _nd_mul(diag[unsafe_offset=k], _nd_mul(u[unsafe_offset=k], v[unsafe_offset=k])))
    return acc


def _quadratic(mut problem: LsqProblem, d: PF, u: PF, bent: Float32, ju: PF) raises -> Float32:
    """|J diag(d) u|^2: `bent` where the caller has it (`LsqRegion.step`), else from one image; ju m words of the
    caller's."""
    if bent >= Float32(0):
        return bent
    problem.images(d, u, 1, ju)
    return opt_dot(ju, ju, problem.m)


@always_inline
def _held_curve(bent: Float32, diag: PF, u: PF, n: Int) -> Float32:
    """`_inner` of u with itself where |J diag(d) u|^2 is `bent`: the bounds' diagonal block added."""
    var acc = bent
    for k in range(n):  # small-loop(over the unknowns)
        acc = _nd_add(acc, _nd_mul(diag[unsafe_offset=k], _nd_mul(u[unsafe_offset=k], u[unsafe_offset=k])))
    return acc


def _to_bound(x: PF, s: PF, lo: PF, hi: PF, n: Int) -> Float32:
    """scipy's `step_size_to_bound`: the t >= 0 at which x + t s first meets a bound."""
    var t = _nd_inf()
    for k in range(n):  # small-loop(over the unknowns)
        if s[unsafe_offset=k] != Float32(0):
            t = opt_min(t, opt_max(_nd_div(_nd_sub(lo[unsafe_offset=k], x[unsafe_offset=k]), s[unsafe_offset=k]), _nd_div(_nd_sub(hi[unsafe_offset=k], x[unsafe_offset=k]), s[unsafe_offset=k])))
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
        var below = _nd_sub(x[unsafe_offset=k], lo[unsafe_offset=k])
        var above = _nd_sub(hi[unsafe_offset=k], x[unsafe_offset=k])
        var a = _nd_mul(_nd_mul(Float32(4), LSQ_EPS), opt_max(Float32(1), opt_abs(lo[unsafe_offset=k])))
        var b = _nd_mul(_nd_mul(Float32(4), LSQ_EPS), opt_max(Float32(1), opt_abs(hi[unsafe_offset=k])))
        var v = x[unsafe_offset=k]
        if touch:
            if x[unsafe_offset=k] <= lo[unsafe_offset=k]:
                v = _next_toward(lo[unsafe_offset=k], True)
            elif x[unsafe_offset=k] >= hi[unsafe_offset=k]:
                v = _next_toward(hi[unsafe_offset=k], False)
        elif opt_abs(lo[unsafe_offset=k]) < _nd_inf() and below <= opt_min(above, a):
            v = _nd_add(lo[unsafe_offset=k], a)
        elif opt_abs(hi[unsafe_offset=k]) < _nd_inf() and above <= opt_min(below, b):
            v = _nd_sub(hi[unsafe_offset=k], b)
        if v < lo[unsafe_offset=k] or v > hi[unsafe_offset=k]:
            v = _nd_mul(Float32(0.5), _nd_add(lo[unsafe_offset=k], hi[unsafe_offset=k]))
        x[unsafe_offset=k] = v


def lsq_active(x: PF, lo: PF, hi: PF, n: Int, xtol: Float32, dst: MutPointer[Int32, MutUntrackedOrigin]):
    """scipy's `find_active_constraints`: -1 at a lower bound, 1 at an upper one, 0 between, within xtol of it."""
    for k in range(n):  # small-loop(over the unknowns)
        var below = _nd_sub(x[unsafe_offset=k], lo[unsafe_offset=k])
        var above = _nd_sub(hi[unsafe_offset=k], x[unsafe_offset=k])
        dst[unsafe_offset=k] = Int32(0)
        if opt_abs(lo[unsafe_offset=k]) < _nd_inf() and below <= opt_min(above, _nd_mul(xtol, opt_max(Float32(1), opt_abs(lo[unsafe_offset=k])))):
            dst[unsafe_offset=k] = Int32(-1)
        if opt_abs(hi[unsafe_offset=k]) < _nd_inf() and above <= opt_min(below, _nd_mul(xtol, opt_max(Float32(1), opt_abs(hi[unsafe_offset=k])))):
            dst[unsafe_offset=k] = Int32(1)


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
    """What a solve leaves: x, the gradient g, the cost, the first-order optimality, scipy's status and the evaluations. The
    model at x is the problem's (`LsqProblem.covariance`), and the problem's own residuals and Jacobian are the result's
    arrays (`LsqProblem.answer`)."""

    var x: List[Float32]
    var g: List[Float32]
    var cost: Float32
    var optimality: Float32
    var status: Int
    var nfev: Int
    var njev: Int

    def __init__(out self, var x: List[Float32]):
        var n = len(x)
        self.x = x^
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


def _select_step(x: PF, mut problem: LsqProblem, diag: PF, gh: PF, d: PF, ph: PF, bent: Float32, delta: Float32,
                 lo: PF, hi: PF, theta: Float32, step: PF, t: PF, ju: PF) raises -> Float32:
    """trf.py's `select_step`: ph (the trust-region step in the scaled variables, `bent` |J diag(d) ph|^2 or -1) becomes the
    best of itself pulled back from the bound, its reflection there and the scaled steepest descent step; `step` the same
    in x's variables; the predicted reduction is returned. The two vectors behind ph are this call's, and `ju` holds
    three images: the products of the three steps are asked for at once."""
    var n = problem.n
    var m = problem.m
    var ah = ph.unsafe_offset(n)  # the steepest descent step, then the reflected one: `images` takes the three together
    var rh = ph.unsafe_offset(2 * n)
    var ja = ju.unsafe_offset(m)
    var jv = ju.unsafe_offset(2 * m)
    var inside = True
    for k in range(n):  # small-loop(over the unknowns)
        step[unsafe_offset=k] = _nd_mul(d[unsafe_offset=k], ph[unsafe_offset=k])
        var v = _nd_add(x[unsafe_offset=k], step[unsafe_offset=k])
        if v < lo[unsafe_offset=k] or v > hi[unsafe_offset=k]:
            inside = False
    var half = Float32(0.5)
    if inside:
        var curve = _held_curve(_quadratic(problem, d, ph, bent, ju), diag, ph, n)
        return -_nd_add(_nd_mul(half, curve), opt_dot(gh, ph, n))
    var stride = _to_bound(x, step, lo, hi, n)
    # the reflected direction, and the step cut at the bound
    for k in range(n):  # small-loop(over the unknowns)
        var hit = step[unsafe_offset=k] != Float32(0) and opt_max(_nd_div(_nd_sub(lo[unsafe_offset=k], x[unsafe_offset=k]), step[unsafe_offset=k]),
                                                    _nd_div(_nd_sub(hi[unsafe_offset=k], x[unsafe_offset=k]), step[unsafe_offset=k])) == stride
        rh[unsafe_offset=k] = -ph[unsafe_offset=k] if hit else ph[unsafe_offset=k]
        ph[unsafe_offset=k] = _nd_mul(stride, ph[unsafe_offset=k])
        t[unsafe_offset=k] = _nd_add(x[unsafe_offset=k], _nd_mul(stride, step[unsafe_offset=k]))  # the point on the bound
        step[unsafe_offset=k] = _nd_mul(d[unsafe_offset=k], rh[unsafe_offset=k])                  # the reflected direction in x's variables
    var to_region = _to_region(ph, rh, n, delta)
    var to_bound = _to_bound(t, step, lo, hi, n)
    var reach = opt_min(to_bound, to_region)
    var low = Float32(0)
    var high = Float32(-1)
    if reach > Float32(0):
        low = _nd_div(_nd_mul(_nd_sub(Float32(1), theta), stride), reach)
        high = _nd_mul(theta, to_bound) if reach == to_bound else to_region
    var r_value = _nd_inf()
    for k in range(n):  # small-loop(over the unknowns): the scaled steepest descent step
        ah[unsafe_offset=k] = -gh[unsafe_offset=k]
    problem.images(d, ph, 3 if low <= high else 2, ju)
    # the pulled-back step's own curvature: theta^2 times that of the step it is pulled back from
    var p_curve = _nd_mul(_nd_mul(theta, theta), _inner(ju, ju, m, n, diag, True, ph, ph))
    if low <= high:
        var qa = _nd_mul(half, _inner(jv, jv, m, n, diag, True, rh, rh))
        var qb = _nd_add(opt_dot(gh, rh, n), _inner(ju, jv, m, n, diag, True, ph, rh))
        var qc = _nd_add(_nd_mul(half, _inner(ju, ju, m, n, diag, True, ph, ph)), opt_dot(gh, ph, n))
        var s = _least_on(qa, qb, low, high, qc, r_value)
        for k in range(n):  # small-loop(over the unknowns)
            rh[unsafe_offset=k] = _nd_add(_nd_mul(s, rh[unsafe_offset=k]), ph[unsafe_offset=k])
    for k in range(n):  # small-loop(over the unknowns): strictly inside
        ph[unsafe_offset=k] = _nd_mul(theta, ph[unsafe_offset=k])
    var p_value = _nd_add(_nd_mul(half, p_curve), opt_dot(gh, ph, n))
    # the scaled steepest descent step
    for k in range(n):  # small-loop(over the unknowns)
        step[unsafe_offset=k] = _nd_mul(d[unsafe_offset=k], ah[unsafe_offset=k])
    var a_region = _nd_div(delta, _norm(ah, n))
    var a_bound = _to_bound(x, step, lo, hi, n)
    var a_most = _nd_mul(theta, a_bound) if a_bound < a_region else a_region
    var a_value = Float32(0)
    var s = _least_on(_nd_mul(half, _inner(ja, ja, m, n, diag, True, ah, ah)), opt_dot(gh, ah, n), Float32(0), a_most,
                      Float32(0), a_value)
    var value = a_value
    if p_value < r_value and p_value < a_value:
        value = p_value
    elif r_value < p_value and r_value < a_value:
        value = r_value
        for k in range(n):  # small-loop(over the unknowns)
            ph[unsafe_offset=k] = rh[unsafe_offset=k]
    else:
        for k in range(n):  # small-loop(over the unknowns)
            ph[unsafe_offset=k] = _nd_mul(s, ah[unsafe_offset=k])
    for k in range(n):  # small-loop(over the unknowns)
        step[unsafe_offset=k] = _nd_mul(d[unsafe_offset=k], ph[unsafe_offset=k])
    return -value


def lsq_trf[S: LsqRegion](mut problem: LsqProblem, mut ans: LsqAnswer, o: LsqSettings, var scale_in: List[Float32],
                          bounds: List[Float32], bounded: Bool, mut region: S) raises:
    """scipy's trf from ans.x (strictly inside `bounds`, lb then ub, when `bounded`), its subproblem solved by `region`
    (optimize/lsq_lsmr_body.mojo `lsq_trf_by` makes the one tr_solver names). scale_in: x_scale, n words (not read with
    o.jac_scale). The data is read through `problem` only (its struct note): m below is the words of one image J u."""
    var n = problem.n
    var m = problem.m
    var room = List[Float32](length=12 * n + 3 * m, fill=Float32(0))
    var at = lsq_at(Int(room.unsafe_ptr()))
    var xn = at
    var v = at.unsafe_offset(n)
    var dv = at.unsafe_offset(2 * n)
    var d = at.unsafe_offset(3 * n)
    var diag = at.unsafe_offset(4 * n)
    var gh = at.unsafe_offset(5 * n)
    var ph = at.unsafe_offset(6 * n)         # and `_select_step`'s two vectors behind it
    var step = at.unsafe_offset(9 * n)
    var tp = at.unsafe_offset(10 * n)
    var norms = at.unsafe_offset(11 * n)
    var ju = at.unsafe_offset(12 * n)        # three images
    var x = lsq_at(Int(ans.x.unsafe_ptr()))
    var g = lsq_at(Int(ans.g.unsafe_ptr()))
    var scale = lsq_at(Int(scale_in.unsafe_ptr()))
    var lo = lsq_at(Int(bounds.unsafe_ptr()))
    var hi = lo.unsafe_offset(n)
    if not problem.evaluate(x):
        ans.status = LSQ_BAD_START
        return
    problem.accept()
    problem.linearize(x, scale, o.jac_scale, False, not bounded, g, norms)
    ans.nfev = 1
    ans.njev = 1
    ans.cost = problem.cost_now
    if o.jac_scale:
        _column_scales(norms, n, False, scale)
    var delta = Float32(0)
    for k in range(n):  # small-loop(over the unknowns): |x0 / scale|, by the first Coleman-Li factors with bounds
        var u = _nd_div(x[unsafe_offset=k], scale[unsafe_offset=k])
        if bounded:
            var c = Float32(1)
            if g[unsafe_offset=k] < Float32(0) and hi[unsafe_offset=k] < _nd_inf():
                c = _nd_div(_nd_sub(hi[unsafe_offset=k], x[unsafe_offset=k]), scale[unsafe_offset=k])
            elif g[unsafe_offset=k] > Float32(0) and lo[unsafe_offset=k] > -_nd_inf():
                c = _nd_div(_nd_sub(x[unsafe_offset=k], lo[unsafe_offset=k]), scale[unsafe_offset=k])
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
            v[unsafe_offset=k] = Float32(1)
            dv[unsafe_offset=k] = Float32(0)
            if bounded:
                if g[unsafe_offset=k] < Float32(0) and hi[unsafe_offset=k] < _nd_inf():
                    v[unsafe_offset=k] = _nd_sub(hi[unsafe_offset=k], x[unsafe_offset=k])
                    dv[unsafe_offset=k] = Float32(-1)
                elif g[unsafe_offset=k] > Float32(0) and lo[unsafe_offset=k] > -_nd_inf():
                    v[unsafe_offset=k] = _nd_sub(x[unsafe_offset=k], lo[unsafe_offset=k])
                    dv[unsafe_offset=k] = Float32(1)
            gn = opt_max(gn, opt_abs(_nd_mul(g[unsafe_offset=k], v[unsafe_offset=k])))
        ans.optimality = gn
        if gn < o.gtol:
            status = 1
        if status >= 0 or ans.nfev >= o.max_nfev:
            break
        for k in range(n):  # small-loop(over the unknowns): the scaled variables
            if dv[unsafe_offset=k] != Float32(0):
                v[unsafe_offset=k] = _nd_div(v[unsafe_offset=k], scale[unsafe_offset=k])
            d[unsafe_offset=k] = _nd_mul(opt_sqrt(v[unsafe_offset=k]), scale[unsafe_offset=k])
            diag[unsafe_offset=k] = _nd_mul(_nd_mul(g[unsafe_offset=k], dv[unsafe_offset=k]), scale[unsafe_offset=k])
            gh[unsafe_offset=k] = _nd_mul(d[unsafe_offset=k], g[unsafe_offset=k])
        region.open(problem, d, diag, bounded, gh, delta)  # (without bounds d is the scale `linearize` was given)
        var theta = opt_max(Float32(0.995), _nd_sub(Float32(1), gn))
        var x_size = _norm(x, n)
        var fallen = Float32(-1)
        while fallen <= Float32(0) and ans.nfev < o.max_nfev:  # small-loop(over the radii)
            var bent = Float32(-1)
            region.step(problem, delta, gh, alpha, ph, bent)
            var predicted = Float32(0)
            if bounded:
                predicted = _select_step(x, problem, diag, gh, d, ph, bent, delta, lo, hi, theta, step, tp, ju)
            else:
                predicted = -_nd_add(_nd_mul(Float32(0.5), _quadratic(problem, d, ph, bent, ju)), opt_dot(gh, ph, n))
                for k in range(n):  # small-loop(over the unknowns)
                    step[unsafe_offset=k] = _nd_mul(d[unsafe_offset=k], ph[unsafe_offset=k])
            for k in range(n):  # small-loop(over the unknowns)
                xn[unsafe_offset=k] = _nd_add(x[unsafe_offset=k], step[unsafe_offset=k])
            if bounded:
                lsq_make_feasible(xn, lo, hi, n, True)
            var finite = problem.evaluate(xn)
            ans.nfev += 1
            var length = _norm(ph, n)
            if not finite:
                delta = _nd_mul(Float32(0.25), length)
                if not (delta > Float32(0)):
                    break
                continue
            var cost = problem.cost_try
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
            status = _status(fallen, ans.cost, _norm(step, n), x_size, ratio, o.ftol, o.xtol)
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
                x[unsafe_offset=k] = xn[unsafe_offset=k]
            problem.accept()  # the trial that lowered the cost was the last one evaluated
            # (the Gauss-Newton step comes with the model where another iteration may read it)
            problem.linearize(x, scale, o.jac_scale, True, not bounded and status < 0 and ans.nfev < o.max_nfev, g, norms)
            ans.njev += 1
            if o.jac_scale:
                _column_scales(norms, n, True, scale)
        elif status < 0 and ans.nfev < o.max_nfev:
            break  # no finite trial at any radius
    ans.status = max(status, 0)
    _ = len(room)
    _ = len(scale_in)
    _ = len(bounds)


# ---------------------------------------------------------------- dogbox


def _free_newton(J: PF, f: PF, m: Int, n: Int, on: PF, a: PF, dst: PF, rows_in: Int = -1):
    """The least-squares solution of J_free p = -f over the columns with on[k] = 0 into dst (0 elsewhere). `a`: the
    QR's workspace, (m + n) (n + 1) + 2 n words. Columns of less than full rank (L2), or more of them than residuals:
    the solution with the ridge sqrt(eps) |J|, close to the one of least norm that scipy's lstsq gives. `rows_in`:
    the residuals' count L2's test counts (lane w749b: the whole problem's for a reduced model; -1, every other
    caller's, is m)."""
    var rows = rows_in if rows_in >= 0 else m
    var free = 0
    var widest = Float32(0)
    for k in range(n):  # native data loop (the columns)
        dst[unsafe_offset=k] = Float32(0)
        if on[unsafe_offset=k] == Float32(0):
            free += 1
            widest = opt_max(widest, _norm(J.unsafe_offset(k * m), m))
    if free == 0:
        return
    for ridge in range(2):  # small-loop(plain, then with the ridge when that has no full rank)
        var ld = m + free * ridge
        var at = ld * (free + 1)
        var c = 0
        for k in range(n):  # native data loop (the columns)
            if on[unsafe_offset=k] != Float32(0):
                continue
            var col = a.unsafe_offset(c * ld)
            for i in range(m):  # native data loop (one column)
                col[unsafe_offset=i] = J[unsafe_offset=k * m + i]
            for i in range(m, ld):  # native data loop (the ridge's block)
                col[unsafe_offset=i] = _nd_mul(LSQ_ROOT_EPS, widest) if i - m == c else Float32(0)
            c += 1
        var rhs = a.unsafe_offset(free * ld)
        for i in range(ld):  # native data loop (the right-hand side)
            rhs[unsafe_offset=i] = -f[unsafe_offset=i] if i < m else Float32(0)
        var ok = _qr_solve(a, 0, ld, ld, free, at, at + free)
        if ok and ridge == 0:
            ok = _full_rank(a.unsafe_offset(at), free, rows)
        if ok:
            c = 0
            for k in range(n):  # native data loop (the columns)
                if on[unsafe_offset=k] == Float32(0):
                    dst[unsafe_offset=k] = a[unsafe_offset=at + free + c]
                    c += 1
            return


def _dogleg_box(x: PF, newton: PF, g: PF, held: PF, qa: Float32, qb: Float32, reach: Float32, scale: PF, lo: PF,
                hi: PF, n: Int, low: PF, high: PF, step: PF, diff: PF, hit: PF) -> Bool:
    """dogbox.py's `dogleg_step` over the variables with held[k] = 0: the Newton step inside the box of the bounds and
    of `reach` times scale, else the point where the path from the Cauchy step to it leaves the box. hit[k]: -1 or 1
    where a bound of the problem stops it. True when the trust region's own side does."""
    var whole = True
    for k in range(n):  # small-loop(over the unknowns)
        var r = _nd_mul(reach, scale[unsafe_offset=k])
        low[unsafe_offset=k] = opt_max(_nd_sub(lo[unsafe_offset=k], x[unsafe_offset=k]), -r)
        high[unsafe_offset=k] = opt_min(_nd_sub(hi[unsafe_offset=k], x[unsafe_offset=k]), r)
        hit[unsafe_offset=k] = Float32(0)
        if held[unsafe_offset=k] == Float32(0) and (newton[unsafe_offset=k] < low[unsafe_offset=k] or newton[unsafe_offset=k] > high[unsafe_offset=k]):
            whole = False
    if whole:
        for k in range(n):  # small-loop(over the unknowns)
            step[unsafe_offset=k] = newton[unsafe_offset=k]
        return False
    var most = _nd_inf()
    for k in range(n):  # small-loop(over the unknowns): the room along -g
        if held[unsafe_offset=k] == Float32(0) and g[unsafe_offset=k] != Float32(0):
            most = opt_min(most, opt_max(_nd_div(low[unsafe_offset=k], -g[unsafe_offset=k]), _nd_div(high[unsafe_offset=k], -g[unsafe_offset=k])))
    var value = Float32(0)
    var t = _least_on(qa, qb, Float32(0), most, Float32(0), value)
    var least = _nd_inf()
    for k in range(n):  # small-loop(over the unknowns)
        step[unsafe_offset=k] = _nd_mul(-t, g[unsafe_offset=k]) if held[unsafe_offset=k] == Float32(0) else Float32(0)
        diff[unsafe_offset=k] = _nd_sub(newton[unsafe_offset=k], step[unsafe_offset=k])
        if diff[unsafe_offset=k] != Float32(0):
            least = opt_min(least, opt_max(_nd_div(_nd_sub(low[unsafe_offset=k], step[unsafe_offset=k]), diff[unsafe_offset=k]),
                                           _nd_div(_nd_sub(high[unsafe_offset=k], step[unsafe_offset=k]), diff[unsafe_offset=k])))
    var region = False
    for k in range(n):  # small-loop(over the unknowns): the sides that stop the path
        if diff[unsafe_offset=k] == Float32(0):
            continue
        if opt_max(_nd_div(_nd_sub(low[unsafe_offset=k], step[unsafe_offset=k]), diff[unsafe_offset=k]), _nd_div(_nd_sub(high[unsafe_offset=k], step[unsafe_offset=k]), diff[unsafe_offset=k])) == least:
            var r = _nd_mul(reach, scale[unsafe_offset=k])
            if diff[unsafe_offset=k] < Float32(0):
                if low[unsafe_offset=k] == _nd_sub(lo[unsafe_offset=k], x[unsafe_offset=k]):
                    hit[unsafe_offset=k] = Float32(-1)
                if low[unsafe_offset=k] == -r:
                    region = True
            else:
                if high[unsafe_offset=k] == _nd_sub(hi[unsafe_offset=k], x[unsafe_offset=k]):
                    hit[unsafe_offset=k] = Float32(1)
                if high[unsafe_offset=k] == r:
                    region = True
    for k in range(n):  # small-loop(over the unknowns)
        step[unsafe_offset=k] = _nd_add(step[unsafe_offset=k], _nd_mul(least, diff[unsafe_offset=k]))
    return region


def lsq_dogbox[S: LsqNewton](mut problem: LsqProblem, mut ans: LsqAnswer, o: LsqSettings, var scale_in: List[Float32],
                             bounds: List[Float32], mut solver: S) raises:
    """scipy's dogbox (_lsq/dogbox.py: Voglis and Lagaris' dogleg method in a rectangular trust region) from ans.x, on
    or inside `bounds` (lb then ub, infinite where there is none), its Newton steps by `solver`
    (optimize/lsq_lsmr_body.mojo `lsq_dogbox_by`). scale_in: x_scale, n words (not read with
    o.jac_scale). A variable on a bound that the gradient pushes against is held."""
    var n = problem.n
    var m = problem.m
    var room = List[Float32](length=12 * n + m, fill=Float32(0))
    var at = lsq_at(Int(room.unsafe_ptr()))
    var xn = at
    var newton = at.unsafe_offset(n)
    var step = at.unsafe_offset(2 * n)
    var diff = at.unsafe_offset(3 * n)
    var gf = at.unsafe_offset(4 * n)     # the gradient, 0 for a held variable
    var low = at.unsafe_offset(5 * n)
    var high = at.unsafe_offset(6 * n)
    var one = at.unsafe_offset(7 * n)
    var hit = at.unsafe_offset(8 * n)
    var on = at.unsafe_offset(9 * n)     # -1 on a lower bound, 1 on an upper one
    var held = at.unsafe_offset(10 * n)
    var norms = at.unsafe_offset(11 * n)
    var ju = at.unsafe_offset(12 * n)
    var x = lsq_at(Int(ans.x.unsafe_ptr()))
    var g = lsq_at(Int(ans.g.unsafe_ptr()))
    var scale = lsq_at(Int(scale_in.unsafe_ptr()))
    var lo = lsq_at(Int(bounds.unsafe_ptr()))
    var hi = lo.unsafe_offset(n)
    if not problem.evaluate(x):
        ans.status = LSQ_BAD_START
        return
    problem.accept()
    for k in range(n):  # small-loop(over the unknowns): the model's diagonal: this method scales its box, not J
        one[unsafe_offset=k] = Float32(1)
    problem.linearize(x, one, False, False, False, g, norms)
    ans.nfev = 1
    ans.njev = 1
    ans.cost = problem.cost_now
    if o.jac_scale:
        _column_scales(norms, n, False, scale)
    var delta = Float32(0)
    for k in range(n):  # small-loop(over the unknowns)
        delta = opt_max(delta, opt_abs(_nd_div(x[unsafe_offset=k], scale[unsafe_offset=k])))
        on[unsafe_offset=k] = Float32(-1) if x[unsafe_offset=k] == lo[unsafe_offset=k] else (Float32(1) if x[unsafe_offset=k] == hi[unsafe_offset=k] else Float32(0))
    if not (delta > Float32(0)) or not (delta < _nd_inf()):
        delta = Float32(1)
    var status = -1
    while True:  # small-loop(over the iterations: each evaluates the residuals, at most max_nfev times)
        for k in range(n):  # small-loop(over the unknowns)
            held[unsafe_offset=k] = Float32(1) if _nd_mul(on[unsafe_offset=k], g[unsafe_offset=k]) < Float32(0) else Float32(0)
            gf[unsafe_offset=k] = g[unsafe_offset=k] if held[unsafe_offset=k] == Float32(0) else Float32(0)
        ans.optimality = opt_norm_inf(gf, n)
        if ans.optimality < o.gtol:
            status = 1
        if status >= 0 or ans.nfev >= o.max_nfev:
            break
        solver.newton(problem, held, scale, norms, newton)
        var qa = _nd_mul(Float32(0.5), _quadratic(problem, one, gf, Float32(-1), ju))
        var qb = -opt_dot(gf, gf, n)
        var x_size = _norm(x, n)
        var fallen = Float32(-1)
        while fallen <= Float32(0) and ans.nfev < o.max_nfev:  # small-loop(over the radii)
            var region = _dogleg_box(x, newton, gf, held, qa, qb, delta, scale, lo, hi, n, low, high, step, diff, hit)
            var predicted = -_nd_add(_nd_mul(Float32(0.5), _quadratic(problem, one, step, Float32(-1), ju)),
                                     opt_dot(gf, step, n))
            var length = Float32(0)
            for k in range(n):  # small-loop(over the unknowns)
                xn[unsafe_offset=k] = opt_min(opt_max(_nd_add(x[unsafe_offset=k], step[unsafe_offset=k]), lo[unsafe_offset=k]), hi[unsafe_offset=k])
                if held[unsafe_offset=k] == Float32(0) and hit[unsafe_offset=k] != Float32(0):
                    xn[unsafe_offset=k] = lo[unsafe_offset=k] if hit[unsafe_offset=k] < Float32(0) else hi[unsafe_offset=k]
                length = opt_max(length, opt_abs(_nd_div(step[unsafe_offset=k], scale[unsafe_offset=k])))
            var finite = problem.evaluate(xn)
            ans.nfev += 1
            if not finite:
                delta = _nd_mul(Float32(0.25), length)
                if not (delta > Float32(0)):
                    break
                continue
            var cost = problem.cost_try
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
            status = _status(fallen, ans.cost, _norm(step, n), x_size, ratio, o.ftol, o.xtol)
            if fallen > Float32(0):
                ans.cost = cost
            if status >= 0:
                break
            if not (delta > Float32(0)):
                status = 3  # the radius is gone: no float32 step is left
                break
        if fallen > Float32(0):
            for k in range(n):  # small-loop(over the unknowns)
                if held[unsafe_offset=k] == Float32(0):
                    on[unsafe_offset=k] = hit[unsafe_offset=k]
                x[unsafe_offset=k] = xn[unsafe_offset=k]
            problem.accept()  # the trial that lowered the cost was the last one evaluated
            problem.linearize(x, one, False, False, False, g, norms)
            ans.njev += 1
            if o.jac_scale:
                _column_scales(norms, n, True, scale)
        elif status < 0 and ans.nfev < o.max_nfev:
            break  # no finite trial at any radius
    ans.status = max(status, 0)
    _ = len(room)
    _ = len(scale_in)
    _ = len(bounds)


# ---------------------------------------------------------------- lm


def lsq_lm(mut problem: LsqProblem, mut ans: LsqAnswer, o: LsqSettings, var scale_in: List[Float32], factor: Float32) raises:
    """MINPACK's lmder from ans.x as scipy's method 'lm' calls it (factor, the first step's bound over |diag x|, 100 but
    for leastsq's own; diag 1 / x_scale, or the columns' norms with o.jac_scale); the status is scipy's (1 gtol, 2 ftol, 3 xtol, 4 both, 0 max_nfev). m >= n."""
    var n = problem.n
    var room = List[Float32](length=5 * n + problem.m, fill=Float32(0))
    var at = lsq_at(Int(room.unsafe_ptr()))
    var xn = at
    var gh = at.unsafe_offset(n)
    var ph = at.unsafe_offset(2 * n)
    var none = at.unsafe_offset(3 * n)  # the bounds' diagonal block: not read
    var norms = at.unsafe_offset(4 * n)
    var ju = at.unsafe_offset(5 * n)
    var x = lsq_at(Int(ans.x.unsafe_ptr()))
    var g = lsq_at(Int(ans.g.unsafe_ptr()))
    var d = lsq_at(Int(scale_in.unsafe_ptr()))  # 1 / MINPACK's diag
    var region = _Region(n)
    if not problem.evaluate(x):
        ans.status = LSQ_BAD_START
        return
    problem.accept()
    ans.nfev = 1
    var fnorm = problem.norm_try
    var delta = Float32(0)
    var xnorm = Float32(0)
    var par = Float32(0)
    var first = True
    var fresh = False  # J belongs to x
    var status = -1
    while status < 0:  # small-loop(over the iterations: each evaluates the residuals, at most max_nfev times)
        problem.linearize(x, d, o.jac_scale, not first, True, g, norms)
        ans.njev += 1
        fresh = True
        # the cosine of the angle between r and the columns
        var cosine = Float32(0)
        for k in range(n):  # small-loop(over the unknowns)
            var c = norms[unsafe_offset=k]
            if c > Float32(0) and fnorm > Float32(0):
                cosine = opt_max(cosine, opt_abs(_nd_div(_nd_div(g[unsafe_offset=k], fnorm), c)))
        if o.jac_scale:  # from the same norms, as the model scaled itself
            _column_scales(norms, n, not first, d)
        if first:
            for k in range(n):  # small-loop(over the unknowns)
                ph[unsafe_offset=k] = _nd_div(x[unsafe_offset=k], d[unsafe_offset=k])
            xnorm = _norm(ph, n)
            delta = _nd_mul(factor, xnorm)
            if not (delta > Float32(0)):
                delta = factor
        if cosine <= o.gtol:
            status = 1
            break
        for k in range(n):  # small-loop(over the unknowns)
            gh[unsafe_offset=k] = _nd_mul(d[unsafe_offset=k], g[unsafe_offset=k])
        region.open(problem, d, none, False, gh, delta)
        var ratio = Float32(0)
        while True:  # small-loop(over the radii)
            var bent = Float32(-1)
            region.step(problem, delta, gh, par, ph, bent)
            for k in range(n):  # small-loop(over the unknowns)
                xn[unsafe_offset=k] = _nd_add(x[unsafe_offset=k], _nd_mul(d[unsafe_offset=k], ph[unsafe_offset=k]))
            var pnorm = _norm(ph, n)
            if first:
                delta = opt_min(delta, pnorm)
            _ = problem.evaluate(xn)  # a trial that is not finite has a norm that is not: it lowers nothing below
            ans.nfev += 1
            var f1 = problem.norm_try
            var actual = Float32(-1)
            if _nd_mul(Float32(0.1), f1) < fnorm:
                var q = _nd_div(f1, fnorm)
                actual = _nd_sub(Float32(1), _nd_mul(q, q))
            var t1 = _nd_div(opt_sqrt(_quadratic(problem, d, ph, bent, ju)), fnorm)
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
                    x[unsafe_offset=k] = xn[unsafe_offset=k]
                    ph[unsafe_offset=k] = _nd_div(x[unsafe_offset=k], d[unsafe_offset=k])
                problem.accept()  # this trial; the model (J, r) is the old point's until the next `linearize`
                fresh = False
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
        # the last trial moved x: the model and the gradient belong to x again
        problem.linearize(x, d, False, False, False, g, norms)
        ans.njev += 1
    ans.cost = problem.cost_now
    ans.optimality = opt_norm_inf(g, n)
    ans.status = status
    _ = len(room)
    _ = len(scale_in)


def lsq_rows_factor(mut rows: List[Float32], m: Int, n: Int) raises -> List[Float32]:
    """R of the QR of the m x n row-major rows (m >= n), n x n row major, on the column's own device
    (x_decomp/linalg_public_device.mojo `device_qr_r`; the CPU library's twin, `host_qr_factor`, destroys the rows)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return lsq_host_factor(rows, m, n)
    else:
        from x_decomp.linalg_public_device import device_qr_r
        var r = device_qr_r(rows, m, n)
        _ = len(rows)  # alive past the upload
        return r^


def lsq_covariance(r: List[Float32], n: Int, dst: PF, rows: Int) raises -> Bool:
    """(J^T J)^-1 = R^-1 R^-T into dst (n x n) from the triangle r of J's QR (n x n row major, `lsq_rows_factor`), on the
    column's own device (optimize/lsq_model.mojo); False when J has not full rank (L2: `rows` its rows)."""
    var diagonal = List[Float32]()
    triangle_covariance(r, n, n, dst, diagonal)
    var known = _full_rank(lsq_at(Int(diagonal.unsafe_ptr())), n, rows)
    _ = len(diagonal)
    return known


def lsq_pseudo_covariance(J: List[Float32], m: Int, n: Int, dst: PF, rows_in: Int = -1):
    """`rows_in`: the residuals' count the cut counts (lane w749b: the whole problem's for a reduced model; -1 is m).
    The Moore-Penrose inverse of J^T J into dst (n x n), for a J without full rank: scipy's curve_fit covariance
    after 'trf' and 'dogbox' (its lm gives none). The eigenvalues of J^T J by the tree's cyclic Jacobi rotations
    (pmx/words.mojo's cells); one at most eps max(m, n) of the largest counts as 0 (scipy cuts J's singular values at
    float64's epsilon; the square of one below float32's square root of it is lost in J^T J)."""
    var rows = rows_in if rows_in >= 0 else m
    var work = List[Float32](length=2 * n * n + n, fill=Float32(0))
    var a = lsq_at(Int(work.unsafe_ptr()))
    var p = a.unsafe_offset(n * n)
    var lam = p.unsafe_offset(n * n)
    var j_at = lsq_at(Int(J.unsafe_ptr()))
    for i in range(n):  # native data loop (the columns)
        for k in range(i, n):  # native data loop (the later columns)
            a[unsafe_offset=i * n + k] = opt_dot(j_at.unsafe_offset(i * m), j_at.unsafe_offset(k * m), m)
    for i in range(n):  # small-loop(over the unknowns)
        for k in range(n):  # small-loop(over the unknowns)
            pmx_jacobi_init(a, p, n, i, k)
    for _ in range(PMX_JACOBI_SWEEPS):  # small-loop(over a fixed cap of Jacobi sweeps)
        if pmx_jacobi_converged(a, n, n):
            break
        for s in range(n - 1):  # small-loop(over the rotation pairs, row order)
            for t in range(s + 1, n):  # small-loop(over the rotation pairs, row order)
                if a[unsafe_offset=s * n + t] == Float32(0):
                    continue
                var turn = pmx_jacobi_cs(a[unsafe_offset=s * n + s], a[unsafe_offset=t * n + t], a[unsafe_offset=s * n + t])
                for k in range(n):  # small-loop(over one rotation's columns)
                    pmx_rotate_cols(a, n, k, s, t, turn[0], turn[1])
                for k in range(n):  # small-loop(over one rotation's rows)
                    pmx_rotate_rows(a, n, k, s, t, turn[0], turn[1])
                for k in range(n):  # small-loop(over one rotation of the eigenvectors)
                    pmx_rotate_cols(p, n, k, s, t, turn[0], turn[1])
    var most = Float32(0)
    for i in range(n):  # small-loop(over the eigenvalues)
        most = opt_max(most, a[unsafe_offset=i * n + i])
    var cut = _nd_mul(_nd_mul(LSQ_EPS, Float32(max(rows, n))), most)
    for i in range(n):  # small-loop(over the eigenvalues)
        lam[unsafe_offset=i] = _nd_div(Float32(1), a[unsafe_offset=i * n + i]) if a[unsafe_offset=i * n + i] > cut else Float32(0)
    for i in range(n):  # small-loop(over the rows of the result)
        for k in range(n):  # small-loop(over the columns)
            dst[unsafe_offset=i * n + k] = pmx_isqrt_entry(p, lam, n, n, i, k)
    _ = len(work)
    _ = len(J)


# ---------------------------------------------------------------- nnls


def _passive_residual(c: PF, b: PF, x: PF, passive: List[Int], m: Int, r: PF):
    """r = b - A x over the passive columns, ascending; c holds A by columns (m words each)."""
    for i in range(m):  # native data loop (the rows)
        r[unsafe_offset=i] = b[unsafe_offset=i]
    for t in range(len(passive)):  # small-loop(over the passive set)
        var col = c.unsafe_offset(passive[t] * m)
        var xt = x[unsafe_offset=passive[t]]
        for i in range(m):  # native data loop (one column)
            r[unsafe_offset=i] = _nd_sub(r[unsafe_offset=i], _nd_mul(col[unsafe_offset=i], xt))


def nnls_solve(A: PF, b: PF, m: Int, n: Int, maxiter: Int, x: PF, mut rnorm: Float32, rows: Int,
               tail: Float32) -> Bool:
    """Lawson and Hanson's min |A x - b| over x >= 0 for the row-major m x n A (L4); False when maxiter least-squares
    solves were not enough. The dual A^T (b - A x), one product a column, is split across the host's workers.

    `rows` and `tail` (audit w749a) describe a problem REDUCED by an orthogonal factorization (`nnls_reduce`,
    optimize/lsq_fn_entry.mojo `_nnls_tall`'s note:
    A and b here are the triangle R and the top of Q^T b of a problem of `rows` rows, `tail` the part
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
    var w = r.unsafe_offset(m)
    var s = w.unsafe_offset(n)
    var size = s.unsafe_offset(n)
    var barred = size.unsafe_offset(n)  # 1: passed over until x moves
    var r_at = Int(r)
    var w_at = Int(w)
    var size_at = Int(size)
    var tasks = host_predict_task_count_work(n, m * n)
    var chunk = ceildiv(n, tasks)

    def split(u: Int) {imm a_at, imm c_at, imm size_at, imm m, imm n, imm chunk}:
        for j in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's columns)
            var col = lsq_at(c_at).unsafe_offset(j * m)
            for i in range(m):  # native data loop (one column)
                col[unsafe_offset=i] = lsq_at(a_at)[unsafe_offset=i * n + j]
            lsq_at(size_at)[unsafe_offset=j] = _norm(col, m)

    def dual(u: Int) {imm c_at, imm r_at, imm w_at, imm m, imm n, imm chunk}:
        for j in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's columns)
            lsq_at(w_at)[unsafe_offset=j] = opt_dot(lsq_at(c_at).unsafe_offset(j * m), lsq_at(r_at), m)

    host_parallelize(split, tasks)
    var widest = Float32(0)
    for j in range(n):  # native data loop (the columns)
        x[unsafe_offset=j] = Float32(0)
        widest = opt_max(widest, size[unsafe_offset=j])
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
            _passive_residual(c, b, x, passive, m, r)
            host_parallelize(dual, tasks)
            for j in range(n):  # native data loop (the columns)
                barred[unsafe_offset=j] = Float32(0)
            for t in range(len(passive)):  # small-loop(over the passive set)
                barred[unsafe_offset=passive[t]] = Float32(1)
            moved = False
        var enter = -1
        var best = tol
        for j in range(n):  # native data loop (the columns: the largest dual, the first of equals)
            if barred[unsafe_offset=j] == Float32(0) and w[unsafe_offset=j] > best:
                best = w[unsafe_offset=j]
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
                var src = c.unsafe_offset(passive[t] * m)
                for i in range(m):  # native data loop (one column)
                    q[unsafe_offset=t * m + i] = src[unsafe_offset=i]
            for i in range(m):  # native data loop (the right-hand side)
                q[unsafe_offset=k * m + i] = b[unsafe_offset=i]
            var at = m * (k + 1)
            var ok = _qr_solve(q, 0, m, m, k, at, at + k)
            if ok:
                ok = _full_rank(q.unsafe_offset(at), k, m)
            if not moved and (not ok or not (q[unsafe_offset=at + k + place] > Float32(0))):
                refused = True  # the entering column does not help: passed over
                break
            if not ok:
                enough = False
                break
            for t in range(k):  # small-loop(over the passive set)
                s[unsafe_offset=t] = q[unsafe_offset=at + k + t]
            moved = True
            var share = Float32(1)
            for t in range(k):  # small-loop(over the passive set)
                if not (s[unsafe_offset=t] > Float32(0)):
                    var old = x[unsafe_offset=passive[t]]
                    share = opt_min(share, _nd_div(old, _nd_sub(old, s[unsafe_offset=t])))
            var kept = 0  # the columns that stay move down in place, still ascending
            for t in range(k):  # small-loop(over the passive set)
                var j = passive[t]
                var old = x[unsafe_offset=j]
                var v = s[unsafe_offset=t] if share == Float32(1) else _nd_add(old, _nd_mul(share, _nd_sub(s[unsafe_offset=t], old)))
                if s[unsafe_offset=t] > Float32(0) or (v > Float32(0) and _nd_div(old, _nd_sub(old, s[unsafe_offset=t])) > share):
                    x[unsafe_offset=j] = v
                    passive[kept] = j
                    kept += 1
                else:
                    x[unsafe_offset=j] = Float32(0)
            if kept == k:
                break
            for _ in range(k - kept):  # small-loop(over the columns that left)
                _ = passive.pop()
            if kept == 0:
                break
        if refused:
            _ = passive.pop(place)
            barred[unsafe_offset=enter] = Float32(1)
            solves -= 1  # a column passed over is no step (at most n of them between two moves)
        if not enough:
            break
    _passive_residual(c, b, x, passive, m, r)
    rnorm = _norm(r, m)
    if tail != Float32(0):
        rnorm = opt_sqrt(_nd_add(_nd_mul(rnorm, rnorm), _nd_mul(tail, tail)))
    _ = len(cols)
    _ = len(room)
    _ = len(work)
    return enough


# ---------------------------------------------------------------- nnls with no more rows than columns (lane w749b)
# The data A (m x n, m <= n) stays on the column's device; the loop below is Lawson and Hanson's, over the unknowns.
# The four things it asks of the data: optimize/nnls_device.mojo on a GPU library, the `_nnls_*_host` twins here on a
# CPU one (the same cells of optimize/lsq_cells.mojo in the same order, `host_qr_factor` for `qr_factor`).


def _nnls_norms_host(a_at: Int, m: Int, n: Int) -> List[Float32]:
    """The n columns' norms, the columns across the host's workers."""
    var norms = List[Float32](length=n, fill=Float32(0))
    var d_at = Int(norms.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, m * n)
    var chunk = ceildiv(n, tasks)

    def task(u: Int) {imm a_at, imm d_at, imm m, imm n, imm chunk}:
        for j in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's columns)
            lsq_at(d_at)[unsafe_offset=j] = nnls_column_norm(lsq_at(a_at), j, m, n)

    host_parallelize(task, tasks)
    return norms^


def _nnls_residual_host(a_at: Int, b_at: Int, passive: List[Int32], xp: List[Float32], m: Int,
                        n: Int) -> List[Float32]:
    """b - A x over the passive columns, the rows across the host's workers."""
    var r = List[Float32](length=m, fill=Float32(0))
    var k = len(passive)
    var r_at = Int(r.unsafe_ptr())
    var p_at = Int(passive.unsafe_ptr())
    var x_at = Int(xp.unsafe_ptr())
    var tasks = host_predict_task_count_work(m, m * max(k, 1))
    var chunk = ceildiv(m, tasks)

    def task(u: Int) {imm a_at, imm b_at, imm r_at, imm p_at, imm x_at, imm k, imm m, imm n, imm chunk}:
        for i in range(u * chunk, min(m, (u + 1) * chunk)):  # native data loop (one host task's rows)
            lsq_at(r_at)[unsafe_offset=i] = nnls_row_residual(lsq_at(a_at), lsq_at(b_at), lsq_ints_at(p_at), lsq_at(x_at), k, i, n)

    host_parallelize(task, tasks)
    _ = len(passive)
    _ = len(xp)
    return r^


def _nnls_dual_host(a_at: Int, r: List[Float32], m: Int, n: Int) -> List[Float32]:
    """A^T r, the columns across the host's workers."""
    var w = List[Float32](length=n, fill=Float32(0))
    var w_at = Int(w.unsafe_ptr())
    var r_at = Int(r.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, m * n)
    var chunk = ceildiv(n, tasks)

    def task(u: Int) {imm a_at, imm r_at, imm w_at, imm m, imm n, imm chunk}:
        for j in range(u * chunk, min(n, (u + 1) * chunk)):  # native data loop (one host task's columns)
            lsq_at(w_at)[unsafe_offset=j] = nnls_column_dual(lsq_at(a_at), lsq_at(r_at), j, m, n)

    host_parallelize(task, tasks)
    _ = len(r)
    return w^


def _nnls_passive_host(a_at: Int, b_at: Int, passive: List[Int32], m: Int, n: Int, mut rows: List[Float32],
                       zero_row: Bool = True) raises -> List[Float32]:
    """R of the QR of the passive set's [A_P | b], (k + 1) x (k + 1) row major, with its zero row unless the system is
    tall without it (`zero_row` False: k < m). `rows`: the solve's words for the system, grown here when a set outgrows
    them."""
    var k = len(passive)
    var wide = k + 1
    var tall = m + 1 if zero_row else m
    if len(rows) < tall * wide:
        rows = List[Float32](length=tall * max(wide, min(2 * wide, min(m, n) + 1)), fill=Float32(0))
    var g_at = Int(rows.unsafe_ptr())
    var p_at = Int(passive.unsafe_ptr())
    var tasks = host_predict_task_count_work(tall, tall * wide)
    var chunk = ceildiv(tall, tasks)

    def task(u: Int) {imm a_at, imm b_at, imm g_at, imm p_at, imm k, imm m, imm n, imm wide, imm tall, imm chunk}:
        for i in range(u * chunk, min(tall, (u + 1) * chunk)):  # native data loop (one host task's rows)
            nnls_gather_row(lsq_at(a_at), lsq_at(b_at), lsq_ints_at(p_at), k, i, m, n, lsq_at(g_at).unsafe_offset(i * wide))

    host_parallelize(task, tasks)
    _ = len(passive)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        from x_decomp.pca_full_oracle import host_qr_factor
        var tri = host_qr_factor(rows, tall, wide)
        return tri^
    else:
        raise Error("RuntimeError: mojolearn optimize.nnls: the host factorization of a passive set was asked of a "
                    + "GPU library, which factors it on the device")


def _nnls_values(x: PF, passive: List[Int32]) -> List[Float32]:
    """x over the passive columns, in the set's order."""
    var xp = List[Float32](capacity=len(passive))
    for t in range(len(passive)):  # small-loop(over the passive set)
        xp.append(x[unsafe_offset=Int(passive[t])])
    return xp^


def _nnls_dual(mut dev: NnlsDevice, a_at: Int, b_at: Int, passive: List[Int32], xp: List[Float32], m: Int,
               n: Int) raises -> List[Float32]:
    """A^T (b - A x) on the column's device, n words."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var r = _nnls_residual_host(a_at, b_at, passive, xp, m, n)
        return _nnls_dual_host(a_at, r, m, n)
    else:
        return nnls_device_dual(dev, passive, xp)


def _nnls_wide_loop(mut dev: NnlsDevice, a_at: Int, b_at: Int, m: Int, n: Int, maxiter: Int, x: PF,
                    mut rnorm: Float32, b_lent: Bool) raises -> Bool:
    """`nnls_wide`'s active-set loop (L4, as `nnls_solve`'s): the passive set's numbers ascending, each least-squares
    solve by the QR of [A_P | b] on the column's device and one back substitution of its triangle here."""
    var size = List[Float32]()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        size = _nnls_norms_host(a_at, m, n)
    else:
        size = nnls_device_norms(dev)
    var widest = Float32(0)
    for j in range(n):  # small-loop(over the unknowns)
        x[unsafe_offset=j] = Float32(0)
        widest = opt_max(widest, size[j])
    var b_size = nnls_size(b_at, m, b_lent)
    var tol = _nd_mul(_nd_mul(_nd_mul(Float32(10), LSQ_EPS), Float32(max(m, n))), _nd_mul(widest, b_size))
    var k_most = min(m, n)
    var passive = List[Int32](capacity=k_most)  # the passive set, ascending
    var barred = List[Float32](length=n, fill=Float32(0))  # 1: passed over until x moves
    var s = List[Float32](length=max(k_most, 1), fill=Float32(0))
    var diag = List[Float32](length=max(k_most, 1), fill=Float32(0))
    var w = List[Float32]()
    var system = List[Float32]()  # a CPU library's words of a passive system (`_nnls_passive_host`)
    var solves = 0
    var enough = True
    var moved = True
    while len(passive) < k_most:  # small-loop(over the columns that enter: each lowers the residual)
        if moved:
            var xp = _nnls_values(x, passive)
            w = _nnls_dual(dev, a_at, b_at, passive, xp, m, n)
            for j in range(n):  # small-loop(over the unknowns)
                barred[j] = Float32(0)
            for t in range(len(passive)):  # small-loop(over the passive set)
                barred[Int(passive[t])] = Float32(1)
            moved = False
        var enter = -1
        var best = tol
        for j in range(n):  # small-loop(over the unknowns: the largest dual, the first of equals)
            if barred[j] == Float32(0) and w[j] > best:
                best = w[j]
                enter = j
        if enter < 0:
            break
        var place = 0
        while place < len(passive) and Int(passive[place]) < enter:  # small-loop(over the passive set)
            place += 1
        passive.insert(place, Int32(enter))
        var refused = False
        while True:  # small-loop(over the solves: each drops at least one column)
            if solves >= maxiter:
                enough = False
                break
            solves += 1
            var k = len(passive)
            var wide = k + 1
            if wide > LSQ_QR_MOST_COLUMNS:
                raise Error("ValueError: mojolearn.optimize.nnls: the passive set holds " + String(k) + " columns; "
                            + "the factorization of a passive set takes at most " + String(LSQ_QR_MOST_COLUMNS - 1))
            var tri = List[Float32]()
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                tri = _nnls_passive_host(a_at, b_at, passive, m, n, system)
            else:
                tri = nnls_device_passive(dev, passive)
            var ok = True
            for t in range(k):  # small-loop(over the passive set: R's diagonal)
                diag[t] = tri[t * wide + t]
                if not (opt_abs(diag[t]) > Float32(0)) or not (opt_abs(diag[t]) < _nd_inf()):
                    ok = False  # a column that vanishes, or a word that is not finite
            if ok:
                ok = _full_rank(lsq_at(Int(diag.unsafe_ptr())), k, m)
            if ok:
                for back in range(k):  # small-loop(over the passive set: the back substitution, last row first)
                    var t = k - 1 - back
                    var acc = tri[t * wide + k]
                    for u in range(t + 1, k):  # small-loop(over the solved ones, ascending)
                        acc = _nd_sub(acc, _nd_mul(tri[t * wide + u], s[u]))
                    s[t] = _nd_div(acc, diag[t])
            if not moved and (not ok or not (s[place] > Float32(0))):
                refused = True  # the entering column does not help: passed over
                break
            if not ok:
                enough = False
                break
            moved = True
            var share = Float32(1)
            for t in range(k):  # small-loop(over the passive set)
                if not (s[t] > Float32(0)):
                    var old = x[unsafe_offset=Int(passive[t])]
                    share = opt_min(share, _nd_div(old, _nd_sub(old, s[t])))
            var kept = 0  # the columns that stay move down in place, still ascending
            for t in range(k):  # small-loop(over the passive set)
                var j = Int(passive[t])
                var old = x[unsafe_offset=j]
                var v = s[t] if share == Float32(1) else _nd_add(old, _nd_mul(share, _nd_sub(s[t], old)))
                if s[t] > Float32(0) or (v > Float32(0) and _nd_div(old, _nd_sub(old, s[t])) > share):
                    x[unsafe_offset=j] = v
                    passive[kept] = Int32(j)
                    kept += 1
                else:
                    x[unsafe_offset=j] = Float32(0)
            if kept == k:
                break
            for _ in range(k - kept):  # small-loop(over the columns that left)
                _ = passive.pop()
            if kept == 0:
                break
        if refused:
            _ = passive.pop(place)
            barred[enter] = Float32(1)
            solves -= 1  # a column passed over is no step (at most n of them between two moves)
        if not enough:
            break
    var last = _nnls_values(x, passive)
    var r = List[Float32]()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        r = _nnls_residual_host(a_at, b_at, passive, last, m, n)
    else:
        r = nnls_device_residual(dev, passive, last)
    rnorm = _norm(lsq_at(Int(r.unsafe_ptr())), m)
    _ = len(r)
    _ = len(diag)
    return enough


def nnls_size(b_at: Int, m: Int, there: Bool) raises -> Float32:
    """|b|, of the host's words or (`there`) of words on the device: the same parts, added in the same order."""
    var total = Float32(0)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if there and m > 0:
            var parts = nnls_device_size(b_at, m)
            for t in range(len(parts)):  # small-loop(the parts, ascending)
                total = _nd_add(total, parts[t])
            return opt_sqrt(total)
    # (serial on the host: one pass over b, once a call, beside the solve's passes over A's m n numbers, which are split)
    for t in range(ceildiv(m, NNLS_SIZE_PART)):  # small-loop(the parts, ascending: once a call)
        total = _nd_add(total, nnls_size_part(lsq_at(b_at), t, m))
    return opt_sqrt(total)


def nnls_reduce(a_at: Int, b_at: Int, m: Int, n: Int, a_lent: Bool = False, b_lent: Bool = False) raises -> List[Float32]:
    """R of the QR of the tall [A | b] (m > n), (n + 1) x (n + 1) row major, on the column's own device: the passive
    set's gather and factorization with every column in the set. `a_lent`, `b_lent`: device addresses (lane w922)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var every = List[Int32](capacity=n)
        for j in range(n):  # small-loop(over the unknowns)
            every.append(Int32(j))
        var system = List[Float32]()
        return _nnls_passive_host(a_at, b_at, every, m, n, system, False)
    else:
        return nnls_device_reduce(a_at, b_at, m, n, a_lent, b_lent)


def nnls_wide(a_at: Int, b_at: Int, m: Int, n: Int, maxiter: Int, x: PF, mut rnorm: Float32, a_lent: Bool = False,
              b_lent: Bool = False) raises -> Bool:
    """Lawson and Hanson's min |A x - b| over x >= 0 for the row-major m x n A at a_at, the form of a problem with NO
    MORE ROWS THAN COLUMNS (lane w749b; any shape is solved, a tall one is first reduced by the entry instead; L4,
    the rule of `nnls_solve`), every pass over A on the column's own device (the section's note);
    False when maxiter least-squares solves were not enough. x: the n unknowns, written here."""
    var dev = NnlsDevice()
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        pass  # the host twin keeps nothing between calls
    else:
        nnls_device_open(dev, a_at, b_at, m, n, a_lent, b_lent)
    var enough = True
    try:
        enough = _nnls_wide_loop(dev, a_at, b_at, m, n, maxiter, x, rnorm, b_lent)
    finally:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            pass
        else:
            nnls_device_close(dev)
    return enough
