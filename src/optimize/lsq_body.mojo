# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Nonlinear least squares and nonnegative least squares (lane w730): the solvers behind scipy.optimize's least_squares
(methods 'trf', 'dogbox' and 'lm'), curve_fit and nnls, float32. What the trust-region methods ask of the DATA is asked
through `LsqProblem`, which answers on the column's own device; what they do with the unknowns is
optimize/lsq_drive_cells.mojo's stages over the solve's own words, on the same column (lane w1328: before, three host
functions here over host lists), and the order of their launches optimize/lsq_drive.mojo's. This file keeps the
problem, the methods' own arithmetic that those stages call, and nnls.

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
                   (optimize/lsq_whole.mojo), then summed and reduced as the point form's. A program that calls the
                   library (a Session.function node) is one too, its words made by a replay (optimize/lsq_asked.mojo).

THE LINEAR ALGEBRA of an iteration (lane w1006) is optimize/lsq_model.mojo's, on the library's own column: the scaled
Jacobian's triangle, then that of [A; sqrt(alpha) I] at each trial of the Levenberg-Marquardt parameter (2 n rows whatever
the residuals' count), their triangular solves, dogbox's step over the free columns, the products of the quadratic terms.
scipy's trf reads the same steps from one SVD; MINPACK's lm from the same two QRs. (tr_solver='lsmr' asks for no
factorization of its own: LSMR on the same column, optimize/lsq_products.mojo.) The small dense systems of the
box-constrained linear solvers are pharmadev/drc_bodies.mojo `_qr_solve`'s.

READS of a GPU library: the head of the solve's strip alone, where the order of the launches depends on it
(optimize/lsq_drive.mojo's module note counts them by method). Whether a damped system is to be factored at all, and
with which alpha, is read off the last solve, and each factorization is some 2 n launches that cannot be queued on a
guess.

trf   scipy/optimize/_lsq/trf.py: `trf_no_bounds`, and `trf_bounds` (Branch, Coleman and Li's reflective method).
dogbox  scipy/optimize/_lsq/dogbox.py: the dogleg path in the box of the bounds and a rectangular trust region.
lm    MINPACK's lmder (More 1977), as scipy calls it: the scaling, the radius updates and the four tests are its own.
nnls  Lawson and Hanson's active-set method, the passive set's QR updated as a column enters or leaves
      (optimize/passive_qr.mojo).

THE PINNED DECISIONS:
  L1 the trust-region step (optimize/lsq_region.mojo's walk) is More's iteration as scipy's `solve_lsq_trust_region` writes it (at most
     10 values of alpha, 1 % of the radius); lm uses it too (MINPACK's lmpar stops at 10 %).
  L2 a matrix has full rank when its smallest |R_ii| exceeds eps rows max |R_ii|, eps float32's 2^-23 (scipy: singular
     values and float64's).
  L3 a point is made strictly feasible by 4 eps max(1, |bound|) (scipy: 1e-10 of it, which float32 does not hold).
  L4 nnls: a dual w_j counts as positive above 10 eps max(m, n) max |a_j|_2 |b|_2; the largest enters, the first of
     equals; a column that does not enlarge the rank, or whose own value would not be positive, is passed over.
  L5 every product, sum and quotient is a seam of checks/numerics.mojo, sums ascending.
"""
from std.math import ceildiv
from std.memory import ArcPointer, bitcast
from max.gpu.host import DeviceBuffer  # lane w1328: where a trial's sum is left for the stage that judges it
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_inf
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work
from optimize.linalg_body import PF, opt_abs, opt_sqrt, opt_max, opt_min, opt_norm_inf, opt_dot
from pharmadev.drc_bodies import _qr_solve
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
    nnls_device_enter, nnls_device_reduce, nnls_device_size, nnls_device_turn,
)
from optimize.lsq_asked import LsqReplay, asked_host_rows, asked_host_terms  # lane w1255
from optimize.lsq_device import (
    LsqDevice, _ctx, lsq_device_close, lsq_device_kept, lsq_device_open, lsq_factor_enqueue, lsq_rows_enqueue,
    lsq_sum_enqueue,
)
from optimize.lsq_model import LsqModel, LsqWords, model_column_scale
from optimize.lsq_region import region_full_rank as _full_rank, region_norm as _norm
from optimize.lsq_small import small_fits, small_open_at
from optimize.lsq_point import lsq_host_open, lsq_host_sum, lsq_host_levels, lsq_host_rows, lsq_host_factor
from optimize.lsq_device import lsq_device_structure  # lane w1354
from optimize.lsq_grouped import grouped_host_rows
from optimize.lsq_whole import whole_host_open, whole_host_terms, whole_host_rows  # lane w842
from optimize.passive_qr import (
    PQ_TURN, pq_at, pq_grow, pq_leave, pq_less, pq_load, pq_scale, pq_solve, pq_sound, pq_told, pq_turn,
)
from usermodel.point import um_point_plan

comptime LSQ_ROOT_EPS = Float32(3.4526698300124393e-04)  # the square root of LSQ_EPS

comptime LSQ_BAD_START = -2  # a residual at the start is not finite (the entry refuses in scipy's words)

#: The most columns the tree's QR takes (x_decomp/linalg_types.mojo `_validate_shape`): a problem of more unknowns is
#: solved by tr_solver='lsmr' only, from its rows whole.
comptime LSQ_QR_MOST_COLUMNS = 46340


# ---------------------------------------------------------------- the residuals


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
      cost_queue(s, at)     a TRIAL point, n words of the solve's strip `s`: the last words of its terms' sum, left where
                            the stage that judges it reads them (a NaN term: a residual that is not finite)
      model_queue(s, at, ..)  the MODEL at such a point, J (m x n) and f (m words) scaled for the loss as scipy's: J^T f,
                            the cost's gradient, and the columns' norms in the model's `home`; J^T J is its Gauss-Newton
                            matrix. The model is `model`'s (optimize/lsq_model.mojo), a triangle of n + 1 rows (`points`
                            is always the residuals' count: the rank tests of L2 keep it)
      covariance(dst)       (J^T J)^-1 of the last model, for a host call
      answer_queue(s, at)   the residuals and the points x n Jacobian (a row a point) themselves at a point, queued
                            with their copy home; `answer_part` / `residuals_part` part them into a host call's arrays
                            behind the caller's one wait

    `products` (tr_solver='lsmr', whose subproblem is solved by products with J, optimize/lsq_products.mojo): the model is
    the triangle of a problem of more points than unknowns (m = n + 1), else the rows as they are (m = points)."""

    var n: Int
    var m: Int
    var points: Int
    var cols: Int          # the words of one of the solve's rows before its residual: n, or of rows in blocks (lane S2a) fewer
    var y: List[Float32]
    var w: List[Float32]
    var whole: Bool
    var products: Bool
    var reduced: Bool      # the model is a triangle
    var model: LsqModel
    var pp: List[Float32]  # the point plan (usermodel/point.mojo); the whole form: the program's own
    var flags: Int
    var loss: Int
    var f_scale: Float32
    var dev: LsqDevice     # the solve's device words (empty in a CPU library)
    var structure: List[Float32]  # lane w1354: jac_sparsity's words (empty: none)
    var terms: List[Float32]    # in a CPU library: `lsq_host_open`'s or `whole_host_open`'s words (empty otherwise)
    var scratch: List[Float32]
    var rows: List[Float32]
    # lane w922: curve_fit's data where it lies on the device (0: y is the list's, and the plan holds xdata)
    var x_lent: Int
    var x_words: Int
    var y_lent: Int
    # audit w1334: the weights where they lie on the device (0: `w` is the list's): curve_fit's 1 / sigma of a sigma
    # given as a tensor there, made there (optimize/lsq_drive.mojo `lsq_inverse_there`)
    var w_lent: Int
    # lane w1328: where the last words of a trial's sum lie for the stage that judges it: in a GPU library the first
    # `left` words of `sums[0]` (the same buffer and count at every trial: they depend on the points' count alone), in a
    # CPU library the list `tail`
    var left: Int
    var sums: List[DeviceBuffer[DType.float32]]
    var tail: List[Float32]

    def lend(mut self, x_at: Int, x_words: Int, y_at: Int):
        """Before `open`: xdata's words, the plan's last constants, lie at device `x_at`, ydata's at `y_at` (0: not)."""
        self.x_lent = x_at
        self.x_words = x_words
        self.y_lent = y_at
        if y_at != 0:
            self.flags |= LSQ_HAS_Y

    def lend_weights(mut self, w_at: Int):
        """Before `open`: the weights of a problem made with WEIGHT_ROWS, `points` of them (audit w1334), or the covariance's
        factor of one made with WEIGHT_LOWER, points x points words (lane w1343), lie at device `w_at`."""
        self.w_lent = w_at

    def replays(mut self, var program: LsqReplay):
        """Before `open`, of a problem made `replayed`: its program, which calls the library (lane w1255). Of a multiple-shooting fit whose
        rows are in blocks (lane S2a; `products` problems alone) the rows are the model as they are, never a matrix."""
        var blocks = program.blocks()
        if len(blocks) > 0:  # (once a solve)
            self.cols = program.row_words() - 1
            self.reduced = False
            self.m = self.points
            self.model.blocks = blocks^
        self.dev.asked.append(ArcPointer(program^))

    def count_crossed(self) raises:
        """After the solve: what a replayed program's functions moved between the host and the device is counted."""
        for k in range(len(self.dev.asked)):  # small-loop(one or none)
            self.dev.asked[k][].count_crossed()

    def __init__(out self, var plan: List[Float32], var y: List[Float32], var w: List[Float32], weight: Int,
                 products: Bool, replayed: Bool, var structure: List[Float32]):
        """`structure` (lane w1354): the words of jac_sparsity (optimize/grouped_jacobian.mojo `structure_words`; empty: none was given), which make
        it a whole problem, its Jacobian a sweep a group of columns. `replayed`: `plan` is the header of a program that calls the library (usermodel/jacobian.mojo `replayed_plan`),
        which `replays` gives: a whole problem."""
        var n = um_plan_header(plan, UH_D)
        var points = um_plan_header(plan, UH_OUTN)
        # the form: the point form wherever the plan has one and the weights do not couple the points
        var whole = True
        var pp = List[Float32]()
        if weight != WEIGHT_LOWER and not replayed and len(structure) == 0:
            var point = um_point_plan(plan)
            if point.ok:
                whole = False
                pp = point.take()
        if whole:
            pp = plan^
        var reduced = not products or (points > n and n + 1 <= LSQ_QR_MOST_COLUMNS)
        var flags = LSQ_HAS_Y if len(y) > 0 else 0
        if weight == WEIGHT_ROWS:
            flags |= LSQ_HAS_W
        elif weight == WEIGHT_LOWER:
            flags |= LSQ_LOWER
        self.n = n
        self.points = points
        self.cols = n
        self.m = n + 1 if reduced else points
        self.whole = whole
        self.products = products
        self.reduced = reduced
        self.model = LsqModel()
        self.pp = pp^
        self.flags = flags
        self.loss = LOSS_LINEAR
        self.f_scale = Float32(1)
        self.dev = LsqDevice()
        self.dev.groups = Int(structure[0]) if len(structure) > 0 else 0
        self.structure = structure^
        self.terms = List[Float32]()
        self.scratch = List[Float32]()
        self.rows = List[Float32]()
        self.y = y^
        self.w = w^
        self.x_lent = 0
        self.x_words = 0
        self.y_lent = 0
        self.w_lent = 0
        self.left = 0
        self.sums = List[DeviceBuffer[DType.float32]]()
        self.tail = List[Float32]()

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
        if not self.reduced:
            tall = 0
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            if self.whole:
                whole_host_open(self.pp, self.points, self.cols, self.terms, self.scratch, self.rows)
            else:
                lsq_host_open(self.pp, self.points, self.n, self.terms, self.scratch, self.rows)
            if len(self.dev.asked) > 0:
                self.dev.asked[0][].open_host()
            if tall > self.points:
                self.rows = List[Float32](length=tall * (self.n + 1), fill=Float32(0))
            self.model.open_host(self.n, self.m, self.reduced, not self.products)
            if not self.reduced:  # (the rows and the model's change places at each linearization)
                self.model.t = List[Float32](length=self.points * (self.cols + 1), fill=Float32(0))
        else:
            var w_count = len(self.w) if (self.flags & (LSQ_HAS_W | LSQ_LOWER)) != 0 else 0
            if self.w_lent != 0:
                w_count = self.points * self.points if (self.flags & LSQ_LOWER) != 0 else self.points
            lsq_device_open(self.dev, self.pp, self.y_lent if self.y_lent != 0 else Int(self.y.unsafe_ptr()),
                            self.points if self.y_lent != 0 else len(self.y),
                            self.w_lent if self.w_lent != 0 else Int(self.w.unsafe_ptr()),
                            w_count, self.points, self.cols,
                            tall, self.whole, self.x_lent, self.x_words, self.y_lent != 0, self.w_lent != 0)
            if len(self.structure) > 0:
                lsq_device_structure(self.dev, self.structure)
            # (a replay waits, so a step's trial is not queued behind the step: lane w1255)
            self.model.open_device(self.n, self.m, self.reduced, not self.products,
                                   not self.products and small_fits(2 * self.n, self.n + 1) and len(self.dev.asked) == 0,
                                   lsq_device_kept(self.dev, self.reduced))

    def close(mut self) raises:
        """After the solve (and on its error path): the device words freed, and a replayed program's session."""
        for k in range(len(self.dev.asked)):  # small-loop(one or none)
            self.dev.asked[k][].close()
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            pass
        else:
            self.sums = List[DeviceBuffer[DType.float32]]()
            self.model.close()
            lsq_device_close(self.dev)  # (drains the context: the model's words too)

    # ---- the two things a solve asks of the data, for a point that lies in the solve's strip (lane w1328;
    # optimize/lsq_model.mojo `LsqWords`): enqueued, and nothing of them is read by the host

    def cost_queue(mut self, src: LsqWords, first: Int) raises:
        """The cost's terms at the n unknowns of the strip from `first` on, summed down to the sum's last words, which
        stay where the stage that judges the trial reads them (`left`, `sums` / `tail`). A replayed program's replay
        waits (optimize/lsq_asked.mojo), behind everything queued before it; the rest is enqueued."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            var x_at = Int(src.host_at(first))
            var y_at = Int(self.y.unsafe_ptr())
            var w_at = Int(self.w.unsafe_ptr())
            if self.whole:
                if len(self.dev.asked) > 0:  # (one length test a whole problem's pass)
                    asked_host_terms(self.dev.asked[0][], x_at, self.points, y_at, w_at, self.flags, self.loss,
                                     self.f_scale, self.terms, self.scratch)
                else:
                    whole_host_terms(self.pp, x_at, self.points, y_at, w_at, self.flags, self.loss, self.f_scale,
                                     self.terms, self.scratch)
                self.tail = lsq_host_levels(self.terms)
            else:
                self.tail = lsq_host_sum(self.pp, x_at, self.points, y_at, w_at, self.flags, self.loss, self.f_scale,
                                         self.terms, self.scratch)
            self.left = len(self.tail)
        else:
            var ctx = _ctx()
            var dx = src.view(first, self.n)
            var left = 0
            var sums = lsq_sum_enqueue(ctx, self.dev, dx, self.flags, self.loss, self.f_scale, left)
            if len(self.sums) == 0:  # (the first trial of the solve: the same buffer and count at every one)
                self.left = left
                self.sums.append(sums.copy())
            _ = sums^  # (the solve's own buffer, held to its end)
            _ = dx^    # a view: the strip outlives the next wait

    def rows_queue(mut self, src: LsqWords, first: Int, scaled: Bool) raises:
        """[J | r] at the n unknowns of the strip from `first` on, in the solve's rows; `scaled`: r scaled for the loss
        as the model's is (else r itself: the answer's fun). Enqueued, but for a replayed program's pulls."""
        var flags = self.flags | (LSQ_SCALED_R if scaled else 0)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self._host_rows(Int(src.host_at(first)), flags)
        else:
            var dx = src.view(first, self.n)
            lsq_rows_enqueue(_ctx(), self.dev, dx, flags, self.loss, self.f_scale)
            _ = dx^  # a view: the strip outlives the next wait

    def model_queue(mut self, src: LsqWords, first: Int, jac: Bool, keep: Bool, solve: Bool) raises:
        """The model at the n unknowns of the strip from `first` on (struct note), D where
        `LsqModel.diagonal` left it: the rows, their triangle, the gradient and the norms, with `jac` D from the norms and
        itself, with `solve` the Gauss-Newton solve; all left in the model's own words, where the stage that follows reads
        them. Enqueued (but for a factorization in slices, and a replayed program's pulls)."""
        var n = self.n
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.rows_queue(src, first, True)
            if self.reduced:
                var tall = max(self.points, n + 1)
                for e in range(self.points * (n + 1), tall * (n + 1)):  # native data loop (the rows of zeros behind the points')
                    self.rows[e] = Float32(0)
                self.model.t = lsq_host_factor(self.rows, tall, n + 1)
            else:
                swap(self.model.t, self.rows)
            self.model.measure(jac, keep, solve and not self.products)
        else:
            if self.model.small:
                var at = src.view(first, n)
                small_open_at(self.model, self.dev, at, self.flags | LSQ_SCALED_R, self.loss, self.f_scale, jac, keep,
                              solve)
                _ = at^  # a view: the strip outlives the next wait
            else:
                self.rows_queue(src, first, True)
                if self.reduced:
                    lsq_factor_enqueue(_ctx(), self.dev)
                self.model.measure(jac, keep, solve and not self.products)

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
        """The generalized inverse of J^T J of the last model into dst (n x n), for a J without full rank."""
        self.model.pseudo_covariance(dst, self.points)

    def _host_rows(mut self, at: Int, flags: Int) raises:
        """In a CPU library: [J | r] at the unknowns at `at`, into `rows`."""
        var y_at = Int(self.y.unsafe_ptr())
        var w_at = Int(self.w.unsafe_ptr())
        if self.whole and len(self.dev.asked) > 0:  # lane w1255, as in `evaluate`
            asked_host_rows(self.dev.asked[0][], at, self.points, self.cols, y_at, w_at, flags, self.loss, self.f_scale,
                            self.rows, self.scratch)
        elif self.whole and self.dev.groups > 0:  # lane w1354: jac_sparsity
            grouped_host_rows(self.pp, self.structure, at, self.points, self.n, y_at, w_at, flags, self.loss, self.f_scale, self.rows,
                              self.scratch)
        elif self.whole:
            whole_host_rows(self.pp, at, self.points, self.n, y_at, w_at, flags, self.loss, self.f_scale, self.rows,
                            self.scratch)
        else:
            lsq_host_rows(self.pp, at, self.points, self.n, y_at, w_at, flags, self.loss, self.f_scale, self.rows,
                          self.scratch)

    # ---- a host call's rows (audit w1334: queued with their copy home and no wait of their own, so that the caller
    # waits ONCE for them, its solution and the strip's head; before, the rows, the solution and the gradient each
    # waited)

    def answer_queue(mut self, src: LsqWords, first: Int) raises -> List[Float32]:
        """[J | r] (r itself: the answer's fun) at the strip's point from `first` on, and in a GPU library their copy
        home, points x (n + 1) words, queued behind them: the list answered holds them AFTER the caller's next wait
        (the one time the rows come home). In a CPU library they are `rows` already and the list is empty."""
        self.rows_queue(src, first, False)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return List[Float32]()
        else:
            var count = self.points * (self.n + 1)
            var rows = List[Float32](unsafe_uninit_length=max(count, 0))
            if count > 0:
                var drows = lsq_device_kept(self.dev, False)
                var part = drows.create_sub_buffer[DType.float32](0, count)
                _ctx().enqueue_copy(dst_ptr=rows.unsafe_ptr(), src_buf=part)
                _ = part^   # a view: the solve's rows outlive the caller's wait
                _ = drows^
            return rows^

    def residuals_part(mut self, rows: List[Float32]) -> List[Float32]:
        """The residuals of `answer_queue`'s rows, behind the caller's wait: a new list of points words (curve_fit's
        fvec of a host call; lane w829)."""
        var width = self.n + 1
        var r = List[Float32](capacity=self.points)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            for i in range(self.points):  # PACK: the last word of each row [J | r]
                r.append(self.rows[i * width + self.n])
        else:
            for i in range(self.points):  # PACK: the last word of each row [J | r]
                r.append(rows[i * width + self.n])
        return r^

    def answer_part(mut self, rows: List[Float32], r: PF, jac: PF):
        """`answer_queue`'s rows, behind the caller's wait, parted into a host call's arrays: the residuals (points
        words into r) and the Jacobian (points x n, a row a point, into jac; scaled for the loss as scipy's `jac`)."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            _answer_rows(self.rows, self.points, self.n, Int(r), Int(jac))
        else:
            _answer_rows(rows, self.points, self.n, Int(r), Int(jac))


# ---------------------------------------------------------------- the trust-region step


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


# ---------------------------------------------------------------- the methods' own arithmetic
# The statements of trf, dogbox and lm over the unknowns are optimize/lsq_drive_cells.mojo's stages, which call the
# functions below on the solve's own words (lane w1328); the order of their launches is optimize/lsq_drive.mojo's.


@always_inline
def _column_scales(norms: PF, n: Int, keep: Bool, scale: PF):
    """`model_column_scale` of every column, from the norms a model leaves (`LsqProblem.model_queue`)."""
    for k in range(n):  # small-loop(over the unknowns)
        scale[unsafe_offset=k] = model_column_scale(norms[unsafe_offset=k], keep, scale[unsafe_offset=k])


@always_inline
def _curve(bent: Float32, diag: PF, bounded: Bool, u: PF, v: PF, n: Int) -> Float32:
    """u^T (A^T A) v for the scaled Jacobian A of the iteration, where (J diag(d) u) . (J diag(d) v) is `bent`
    (`LsqModel.curves`): with bounds, their diagonal block added."""
    var acc = bent
    if bounded:
        for k in range(n):  # small-loop(over the unknowns)
            acc = _nd_add(acc, _nd_mul(diag[unsafe_offset=k], _nd_mul(u[unsafe_offset=k], v[unsafe_offset=k])))
    return acc


@always_inline
def _to_bound(x: PF, s: PF, lo: PF, hi: PF, n: Int) -> Float32:
    """scipy's `step_size_to_bound`: the t >= 0 at which x + t s first meets a bound."""
    var t = _nd_inf()
    for k in range(n):  # small-loop(over the unknowns)
        if s[unsafe_offset=k] != Float32(0):
            t = opt_min(t, opt_max(_nd_div(_nd_sub(lo[unsafe_offset=k], x[unsafe_offset=k]), s[unsafe_offset=k]), _nd_div(_nd_sub(hi[unsafe_offset=k], x[unsafe_offset=k]), s[unsafe_offset=k])))
    return t


@always_inline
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


@always_inline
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


@always_inline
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


@always_inline
def lsq_feasible_start(lo: Float32, hi: Float32) -> Float32:
    """scipy's `_initialize_feasible` for one parameter (curve_fit without p0): 1, the middle of two finite bounds, or
    1 inside a single one. The one body (audit w1334): optimize/lsq_fn_entry.mojo `_start` on host bounds,
    optimize/lsq_drive.mojo `lsq_bounds_kernel` on bounds that lie on the device."""
    if lo > -_nd_inf() and hi < _nd_inf():
        return _nd_mul(Float32(0.5), _nd_add(lo, hi))
    if lo > -_nd_inf():
        return _nd_add(lo, Float32(1))
    if hi < _nd_inf():
        return _nd_sub(hi, Float32(1))
    return Float32(1)


@always_inline
def lsq_active_code(x: Float32, lo: Float32, hi: Float32, xtol: Float32) -> Int:
    """scipy's `find_active_constraints` for one variable: -1 at its lower bound, 1 at its upper one, 0 between, within
    xtol of it. The one body: `lsq_active` on host words, optimize/lsq_drive_cells.mojo `active_cell` on the solve's."""
    var below = _nd_sub(x, lo)
    var above = _nd_sub(hi, x)
    var code = 0
    if opt_abs(lo) < _nd_inf() and below <= opt_min(above, _nd_mul(xtol, opt_max(Float32(1), opt_abs(lo)))):
        code = -1
    if opt_abs(hi) < _nd_inf() and above <= opt_min(below, _nd_mul(xtol, opt_max(Float32(1), opt_abs(hi)))):
        code = 1
    return code


def lsq_active(x: PF, lo: PF, hi: PF, n: Int, xtol: Float32, dst: MutPointer[Int32, MutUntrackedOrigin]):
    """scipy's `find_active_constraints`: -1 at a lower bound, 1 at an upper one, 0 between, within xtol of it."""
    for k in range(n):  # small-loop(over the unknowns)
        dst[unsafe_offset=k] = Int32(lsq_active_code(x[unsafe_offset=k], lo[unsafe_offset=k], hi[unsafe_offset=k], xtol))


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


@fieldwise_init
struct LsqSettings(Copyable, Movable):
    var ftol: Float32
    var xtol: Float32
    var gtol: Float32
    var loss: Int
    var f_scale: Float32
    var jac_scale: Bool  # x_scale='jac'
    var max_nfev: Int


# ---------------------------------------------------------------- dogbox


def _free_newton(J: PF, f: PF, m: Int, n: Int, on: PF, a: PF, dst: PF, rows_in: Int = -1, first: Int = 0):
    """The least-squares solution of J_free p = -f over the columns with on[k] = 0 into dst (0 elsewhere). `a`: the
    QR's workspace, (m + n) (n + 1) + 2 n words. Columns of less than full rank (L2), or more of them than residuals:
    the solution with the ridge sqrt(eps) |J|, close to the one of least norm that scipy's lstsq gives. `rows_in`:
    the residuals' count L2's test counts (lane w749b: the whole problem's for a reduced model; -1, every other
    caller's, is m). `first` 1: the caller knows that the columns are not of full rank, and the ridge is taken at once."""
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
    for ridge in range(first, 2):  # small-loop(plain, then with the ridge when that has no full rank)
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


@always_inline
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


# ---------------------------------------------------------------- nnls


struct PassiveFactor(Movable):
    """R and z = Q^T b of the passive set's factor (optimize/passive_qr.mojo), which are as wide as the set and stay with
    the loop, its driver; Q, as tall as the data, is where the data is."""

    var R: List[Float32]
    var z: List[Float32]
    var k: Int
    var turns: List[Float32]  # the rotations that the last `leave` owes Q's columns
    var owed: Int             # how many

    def __init__(out self):
        self.R = List[Float32]()
        self.z = List[Float32]()
        self.k = 0
        self.turns = List[Float32]()
        self.owed = 0

    def enter(mut self, told: List[Float32]):
        """A column behind the others, of what it told (`pq_told`)."""
        var words = pq_at(self.k + 1)
        if len(self.R) < words:
            self.R.resize(2 * words, Float32(0))
        if len(self.z) < self.k + 1:
            self.z.resize(2 * (self.k + 1), Float32(0))
        pq_grow(lsq_at(Int(self.R.unsafe_ptr())), lsq_at(Int(self.z.unsafe_ptr())), self.k, lsq_at(Int(told.unsafe_ptr())))
        _ = len(told)
        self.k += 1

    def refuse(mut self):
        """The last column out again."""
        self.k -= 1

    def leave(mut self, places: List[Int]):
        """The columns at `places`, ascending, out, the last first."""
        self.owed = 0
        for back in range(len(places)):  # small-loop(over the columns that leave)
            var p = places[len(places) - 1 - back]
            var words = PQ_TURN * (self.owed + self.k - 1 - p)
            if len(self.turns) < words:
                self.turns.resize(words, Float32(0))
            self.owed += pq_leave(lsq_at(Int(self.R.unsafe_ptr())), lsq_at(Int(self.z.unsafe_ptr())), self.k, p,
                                  lsq_at(Int(self.turns.unsafe_ptr())).unsafe_offset(PQ_TURN * self.owed))
            self.k -= 1

    def solve(self, rows: Int, s: PF) -> Bool:
        """The set's least squares into s; False when it has not full rank (L2)."""
        var at = lsq_at(Int(self.R.unsafe_ptr()))
        if not pq_sound(at, self.k, rows):
            return False
        pq_solve(at, lsq_at(Int(self.z.unsafe_ptr())), self.k, s)
        return True


def _q_dots_host(q_at: Int, v_at: Int, w_at: Int, k: Int, m: Int):
    """w = Q^T v, Q's columns across the host's workers."""
    var tasks = host_predict_task_count_work(k, k * m)
    var chunk = ceildiv(k, tasks)

    def task(u: Int) {imm q_at, imm v_at, imm w_at, imm k, imm m, imm chunk}:
        for t in range(u * chunk, min(k, (u + 1) * chunk)):  # native data loop (one host task's columns)
            lsq_at(w_at)[unsafe_offset=t] = opt_dot(lsq_at(q_at).unsafe_offset(t * m), lsq_at(v_at), m)

    host_parallelize(task, tasks)


def _q_less_host(q_at: Int, w_at: Int, v_at: Int, k: Int, m: Int):
    """v less Q w, the rows across the host's workers."""
    var tasks = host_predict_task_count_work(m, k * m)
    var chunk = ceildiv(m, tasks)

    def task(u: Int) {imm q_at, imm v_at, imm w_at, imm k, imm m, imm chunk}:
        pq_less(lsq_at(q_at), lsq_at(w_at), lsq_at(v_at), k, m, u * chunk, min(m, (u + 1) * chunk))

    host_parallelize(task, tasks)


def _q_enter_host(src_at: Int, stride: Int, b_at: Int, mut q: List[Float32], k: Int, m: Int, most: Int) -> List[Float32]:
    """The column at src_at becomes Q's column k (`pq_enter`'s steps; the host twin of optimize/nnls_device.mojo
    `nnls_device_enter`); what it told. q grows here, to at most `most` columns."""
    if len(q) < m * (k + 1):
        q.resize(m * max(k + 1, min(2 * (k + 1), most)), Float32(0))
    var told = List[Float32](length=pq_told(k), fill=Float32(0))
    var q_at = Int(q.unsafe_ptr())
    var told_at = Int(told.unsafe_ptr())
    var v_at = q_at + 4 * k * m
    var v = lsq_at(v_at)
    pq_load(lsq_at(src_at), stride, v, 0, m)
    if k > 0:
        for pass_ in range(2):  # small-loop(its part along Q is taken off twice)
            _q_dots_host(q_at, v_at, told_at + 4 * pass_ * k, k, m)
            _q_less_host(q_at, told_at + 4 * pass_ * k, v_at, k, m)
    var last = lsq_at(told_at).unsafe_offset(2 * k)
    last[unsafe_offset=0] = opt_dot(v, v, m)
    last[unsafe_offset=1] = opt_dot(v, lsq_at(b_at), m)
    pq_scale(v, opt_sqrt(last[unsafe_offset=0]), 0, m)
    return told^


def _q_turn_host(mut q: List[Float32], turns: List[Float32], count: Int, m: Int):
    """Q's columns turned (`pq_turn`), the rows across the host's workers."""
    var q_at = Int(q.unsafe_ptr())
    var turns_at = Int(turns.unsafe_ptr())
    var tasks = host_predict_task_count_work(m, 6 * count * m)
    var chunk = ceildiv(m, tasks)

    def task(u: Int) {imm q_at, imm turns_at, imm count, imm m, imm chunk}:
        pq_turn(lsq_at(q_at), lsq_at(turns_at), count, m, u * chunk, min(m, (u + 1) * chunk))

    host_parallelize(task, tasks)
    _ = len(turns)


def _passive_residual(c: PF, b: PF, x: PF, passive: List[Int], m: Int, r: PF):
    """r = b - A x over the passive columns, in their order; c holds A by columns (m words each)."""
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
    var q = List[Float32]()  # the passive set's Q (`_q_enter_host`)
    var factor = PassiveFactor()
    var passive = List[Int](capacity=n)  # the passive set, as its columns entered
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
        var place = len(passive)
        if solves < maxiter:
            factor.enter(_q_enter_host(c_at + 4 * enter * m, 1, Int(b), q, place, m, k_most))
        passive.append(enter)
        var refused = False
        while True:  # small-loop(over the solves: each drops at least one column)
            if solves >= maxiter:
                enough = False
                break
            solves += 1
            var k = len(passive)
            var ok = factor.solve(m, s)
            if not moved and (not ok or not (s[unsafe_offset=place] > Float32(0))):
                refused = True  # the entering column does not help: passed over
                break
            if not ok:
                enough = False
                break
            moved = True
            var share = Float32(1)
            for t in range(k):  # small-loop(over the passive set)
                if not (s[unsafe_offset=t] > Float32(0)):
                    var old = x[unsafe_offset=passive[t]]
                    share = opt_min(share, _nd_div(old, _nd_sub(old, s[unsafe_offset=t])))
            var kept = 0  # the columns that stay move down in place, still in their order
            var left = List[Int]()  # the places of the others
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
                    left.append(t)
            if kept == k:
                break
            for _ in range(k - kept):  # small-loop(over the columns that left)
                _ = passive.pop()
            factor.leave(left)
            if kept == 0:
                break
            if factor.owed > 0:
                _q_turn_host(q, factor.turns, factor.owed, m)
        if refused:
            _ = passive.pop()
            factor.refuse()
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
    return enough


# ---------------------------------------------------------------- nnls with no more rows than columns (lane w749b)
# The data A (m x n, m <= n) stays on the column's device; the loop below is Lawson and Hanson's, over the unknowns.
# What it asks of the data: optimize/nnls_device.mojo on a GPU library, the `_nnls_*_host` and `_q_*_host` twins here on a
# CPU one (the same cells of optimize/lsq_cells.mojo and optimize/passive_qr.mojo in the same order).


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
    """`nnls_wide`'s active-set loop (L4, as `nnls_solve`'s): the passive set in the order its columns entered, its factor
    updated where the data is as one enters or leaves (optimize/passive_qr.mojo), and one back substitution here a
    solve."""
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
    var passive = List[Int32](capacity=k_most)  # the passive set, as its columns entered
    var barred = List[Float32](length=n, fill=Float32(0))  # 1: passed over until x moves
    var s = List[Float32](length=max(k_most, 1), fill=Float32(0))
    var w = List[Float32]()
    var q = List[Float32]()  # a CPU library's Q of the passive set (a GPU library's: `dev`)
    var factor = PassiveFactor()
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
        var place = len(passive)
        if solves < maxiter:
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                factor.enter(_q_enter_host(a_at + 4 * enter, n, b_at, q, place, m, k_most))
            else:
                factor.enter(nnls_device_enter(dev, enter, place))
        passive.append(Int32(enter))
        var refused = False
        while True:  # small-loop(over the solves: each drops at least one column)
            if solves >= maxiter:
                enough = False
                break
            solves += 1
            var k = len(passive)
            var ok = factor.solve(m, lsq_at(Int(s.unsafe_ptr())))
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
            var kept = 0  # the columns that stay move down in place, still in their order
            var left = List[Int]()  # the places of the others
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
                    left.append(t)
            if kept == k:
                break
            for _ in range(k - kept):  # small-loop(over the columns that left)
                _ = passive.pop()
            factor.leave(left)
            if kept == 0:
                break
            if factor.owed > 0:
                comptime if MEMBER_ROUTE_COLUMN_HOST:
                    _q_turn_host(q, factor.turns, factor.owed, m)
                else:
                    nnls_device_turn(dev, factor.turns, factor.owed)
        if refused:
            _ = passive.pop()
            factor.refuse()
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
    """R of the QR of the tall [A | b] (m > n), (n + 1) x (n + 1) row major, on the column's own device. `a_lent`,
    `b_lent`: device addresses (lane w922)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var wide = n + 1
        var rows = List[Float32](length=m * wide, fill=Float32(0))
        var g_at = Int(rows.unsafe_ptr())
        var tasks = host_predict_task_count_work(m, m * wide)
        var chunk = ceildiv(m, tasks)

        def task(u: Int) {imm a_at, imm b_at, imm g_at, imm m, imm n, imm wide, imm chunk}:
            for i in range(u * chunk, min(m, (u + 1) * chunk)):  # native data loop (one host task's rows)
                nnls_gather_row(lsq_at(a_at), lsq_at(b_at), i, n, lsq_at(g_at).unsafe_offset(i * wide))

        host_parallelize(task, tasks)
        from x_decomp.pca_full_oracle import host_qr_factor
        var tri = host_qr_factor(rows, m, wide)
        return tri^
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
