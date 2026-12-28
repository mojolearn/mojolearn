# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RIDGE BY THE SOLVER THE CALLER NAMES (lane w768a, 2026-12-23; AGENTS.md part 2 "A name runs what it names"):
solver='svd', 'lsqr' and 'sparse_cg' of Ridge and linear_model.ridge_regression, each scikit-learn 1.9.1's method of that
name (sklearn/linear_model/_ridge.py `_solve_svd`, `_solve_lsqr`, `_solve_sparse_cg`) over a body the library has:

  svd        X = U S V^T, w = V (s / (s^2 + alpha)) U^T y: linalg.svd's factorization (x_decomp/linalg_ops_kit_run.mojo
             `lin_svd_tall_run`, of X^T when X is wide). A singular value under 2^-20 of the largest, float32's rounding
             of a zero, counts as zero (scikit-learn: under 1e-15), so a rank-deficient fit with alpha=0 is the
             minimum-norm one
  lsqr       sparse.linalg.lsqr on X with damp = sqrt(alpha), atol = btol = tol, iter_lim = max_iter, a solve a target
  sparse_cg  sparse.linalg.cg with rtol = tol: on (X^T X + alpha I) w = X^T y, or with more features than samples on
             (X X^T + alpha I) c = y, w = X^T c. scikit-learn's cg applies X and X^T each time; the matrix is formed once
             here (one product), which gives the same iteration on a matrix of the smaller side

X and y are centred with an intercept and scaled by the square roots of the sample weights first, as scikit-learn's
`_preprocess_data` and `_rescale_data` do, by the family's own preparation (LF_PREP, LinearRegression's); the intercept is
the family's (core/lm_finish.mojo `lm_intercept`). 'cholesky' is not here: it is the weighted and several-target entry's
Cholesky solve (glm/linear_fit_run.mojo `linear_ridge_targets_run`), and the default route is untouched.

COLUMNS: the preparation, the products, the factorization and the solves run on the route's column (its LF_PREP entry, its
decomposition table, the sparse.linalg entry of this library); the host lays out the requests and finishes the d-sized
coefficients. COST: only a fit that names one of the three enters here. The targets of 'lsqr' and 'sparse_cg' are solved
one after another, as scikit-learn's, each solve parallel. State: none."""
from std.math import sqrt
from std.memory import unsafe_memcpy
from core.device_route import DeviceRoute
from core.entry_table import entry_ref_call
from core.hostptr import f32_ptr
from core.lm_finish import lm_intercept
from core.native_descriptor_call import native_descriptor_call
from core.result_store import result_at, result_release
from glm.linear_fit_types import LinearFitRequest, LF_FLAGS, LF_PREP, LF_PAIRED_MEANS
from spectral.seam_sparse_linalg import seam_sparse_linalg
from spectral.sparse_linalg_request import (
    SPARSE_SOLVE_CG, SPARSE_SOLVE_LSQR, SPARSE_SOLVE_LSQR_ITN, sparse_solve_addresses, sparse_solve_floats,
    sparse_solve_ints,
)
from x_decomp.descriptor_schema import XD_CAPABILITIES
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADDS, OP_AXPY, OP_DIV, OP_MUL, lin_svd_tall_run

#: Ridge's solver codes: the schema's (core/schema/linear.json `solver`) and solver_'s text codes but for 0, which asks
#: for 'auto' and answers 'eig'
comptime RIDGE_SOLVER_AUTO = 0
comptime RIDGE_SOLVER_LBFGS = 1
comptime RIDGE_SOLVER_SVD = 2
comptime RIDGE_SOLVER_CHOLESKY = 3
comptime RIDGE_SOLVER_LSQR = 4
comptime RIDGE_SOLVER_SPARSE_CG = 5

#: linalg.svd's rank cut (gemm/linalg_fn_entry.mojo LINALG_FN_SVD_NULL_RTOL): 2^-20
comptime _SVD_NULL_RTOL = 9.5367431640625e-07


def ridge_solver_named(code: Int) -> Bool:
    """Whether solver code `code` is one of this module's three. Once per fit."""
    return code == RIDGE_SOLVER_SVD or code == RIDGE_SOLVER_LSQR or code == RIDGE_SOLVER_SPARSE_CG


struct _Prepared(Movable):
    """X (rows x cols) and Y (rows x targets) ready to solve, float32 row-major at two host addresses, and the means that
    were taken out. The words are the caller's when there is nothing to prepare, else held here."""
    var x: Int
    var y: Int
    var held_x: List[Float32]
    var held_y: List[Float32]
    var x_mean: List[Float32]
    var y_mean: List[Float64]

    def __init__(out self, route: DeviceRoute, request: LinearFitRequest, targets: Int) raises:
        var rows = request.rows
        var cols = request.cols
        var center = request.intercept
        var weighted = request.weights != 0
        self.x = request.x
        self.y = request.y
        self.held_x = List[Float32]()
        self.held_y = List[Float32]()
        self.x_mean = List[Float32](length=cols, fill=0.0)
        self.y_mean = List[Float64](length=targets, fill=0.0)
        if not center and not weighted:
            return
        self.held_x = List[Float32](unsafe_uninit_length=rows * cols)
        self.held_y = List[Float32](unsafe_uninit_length=rows * targets)
        self.x = Int(self.held_x.unsafe_ptr())
        self.y = Int(self.held_y.unsafe_ptr())
        var mode = 2
        if not weighted:
            var flags = native_descriptor_call(route.entry.call, LF_FLAGS, List[Int](), List[Int](), List[Float64]())
            mode = 1 if flags & LF_PAIRED_MEANS else 0
        var wide_mean = List[Float64](length=max(cols, targets), fill=0.0)
        var y32 = List[Float32](length=targets, fill=0.0)
        if targets == 1:
            _ = native_descriptor_call(route.entry.call, LF_PREP,
                [request.x, request.y, request.weights, self.x, self.y, Int(wide_mean.unsafe_ptr()),
                 Int(self.x_mean.unsafe_ptr()), Int(self.y_mean.unsafe_ptr()), Int(y32.unsafe_ptr())],
                [rows, cols, Int(center), mode], List[Float64]())
        else:
            # LF_PREP prepares one target beside a matrix: X with a spare column, then Y as the matrix
            var spare = List[Float32](unsafe_uninit_length=rows)
            var spare64 = List[Float64](length=1, fill=0.0)
            var spare32 = List[Float32](length=1, fill=0.0)
            _ = native_descriptor_call(route.entry.call, LF_PREP,
                [request.x, request.y, request.weights, self.x, Int(spare.unsafe_ptr()), Int(wide_mean.unsafe_ptr()),
                 Int(self.x_mean.unsafe_ptr()), Int(spare64.unsafe_ptr()), Int(spare32.unsafe_ptr())],
                [rows, cols, Int(center), mode], List[Float64]())
            _ = native_descriptor_call(route.entry.call, LF_PREP,
                [request.y, request.y, request.weights, self.y, Int(spare.unsafe_ptr()),
                 Int(self.y_mean.unsafe_ptr()), Int(y32.unsafe_ptr()), Int(spare64.unsafe_ptr()),
                 Int(spare32.unsafe_ptr())],
                [rows, targets, Int(center), mode], List[Float64]())
            _ = len(spare)  # written through their addresses above
            _ = len(spare64)
            _ = len(spare32)
        _ = len(wide_mean)
        _ = len(y32)


def _solve(operation: Int, a: Int, b: Int, rows: Int, cols: Int, maxiter: Int, tol: Float64, damp: Float64, count: Int,
           dst: Int, mut steps: List[Float64]) raises:
    """One solve: `count` words of x at host address `dst`, and lsqr's iterations appended to `steps`."""
    var handle = seam_sparse_linalg(operation, sparse_solve_addresses(a, b), sparse_solve_ints(rows, cols, maxiter),
                                    sparse_solve_floats(tol, tol, tol, damp))
    try:
        var held = result_at(handle)
        unsafe_memcpy(dest=f32_ptr(dst), src=f32_ptr(Int(held[].arrays[0].data.unsafe_ptr())), count=count)
        if operation == SPARSE_SOLVE_LSQR:
            var words = Int(held[].arrays[SPARSE_SOLVE_LSQR_ITN].data.unsafe_ptr())
            steps.append(Float64(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=words)[]))
    finally:
        result_release(handle)


def _svd(mut kit: LinKit, x: Int, y: Int, rows: Int, cols: Int, targets: Int, alpha: Float64) raises -> Int:
    """The targets x cols coefficients (a kit matrix); -1 when X is zero to float32: they are zero."""
    var matrix = kit.borrow(x, rows, cols)
    var tall = rows >= cols
    if not tall:
        matrix = kit.transpose(matrix)
    var s = 0
    var vt = 0
    var longer = lin_svd_tall_run(kit, matrix, False, _SVD_NULL_RTOL, s, vt)
    var shorter = kit.transpose(vt)
    var p = min(rows, cols)
    var rank = kit.rank_above(s, p, _SVD_NULL_RTOL)
    if rank == 0:
        return -1
    var u = kit.take_cols(longer if tall else shorter, 0, rank)
    var v = kit.take_cols(shorter if tall else longer, 0, rank)
    var values = kit.take_cols(s, 0, rank)
    var squares = kit.ew(OP_MUL, values, values)
    var weights = kit.ew(OP_DIV, values, kit.ew(OP_ADDS, squares, scalar=alpha))
    var right = kit.borrow(y, rows, targets)
    var projected = kit.mm(right, u, ta=True)  # targets x rank
    return kit.mm(kit.ew(OP_MUL, projected, weights), v, tb=True)


def _normal(mut kit: LinKit, x: Int, y: Int, rows: Int, cols: Int, targets: Int, alpha: Float64, max_iter: Int,
            tol: Float64, coef: Int, mut steps: List[Float64]) raises:
    """'sparse_cg': the matrix of the smaller side with alpha on its diagonal, one cg a target."""
    var matrix = kit.borrow(x, rows, cols)
    var right = kit.borrow(y, rows, targets)
    var primal = cols <= rows
    var n = min(rows, cols)
    var gram = kit.mm(matrix, matrix, ta=primal, tb=not primal)
    var system = kit.ew(OP_AXPY, gram, kit.eye(n, n), scalar=alpha)
    # a target a row
    var sides = kit.mm(right, matrix, ta=True) if primal else kit.transpose(right)
    var a = kit.addr(system)
    var b = kit.addr(sides)
    if primal:
        for t in range(targets):  # driver-loop: over the targets, a solve each (scikit-learn's loop)
            _solve(SPARSE_SOLVE_CG, a, b + 4 * t * n, n, n, max_iter, tol, 0.0, n, coef + 4 * t * n, steps)
        return
    var dual = List[Float32](length=targets * n, fill=0.0)
    var c = Int(dual.unsafe_ptr())
    for t in range(targets):  # driver-loop: over the targets, a solve each; scikit-learn gives this side no max_iter
        _solve(SPARSE_SOLVE_CG, a, b + 4 * t * n, n, n, 0, tol, 0.0, n, c + 4 * t * n, steps)
    var answer = kit.mm(kit.borrow(c, targets, n), matrix)
    unsafe_memcpy(dest=f32_ptr(coef), src=kit.ptr(answer), count=targets * cols)
    _ = len(dual)  # read through its address by the kit above


def ridge_named_run(solver: Int, route: DeviceRoute, request: LinearFitRequest, targets: Int, intercepts: Int,
                    max_iter: Int, tol: Float64, mut iterations: List[Float64]) raises:
    """Ridge on `targets` targets (`request.y` rows x targets float32) by solver `solver` (one of the three): the targets
    x cols coefficients to `request.coef`, the float64 intercepts to the words at `intercepts`, 'lsqr''s iterations of
    each target to `iterations` (empty for the other two: scikit-learn's n_iter_ is None). `max_iter` 0: None. X is host
    words. Once per fit."""
    var rows = request.rows
    var cols = request.cols
    if rows <= 0 or cols <= 0 or targets < 1:
        raise Error("Ridge: rows, cols and targets must be positive")
    if request.alpha < 0.0:
        raise Error("alpha must be non-negative, got " + String(request.alpha))
    if request.x <= 0 or not request.y or not request.coef or not intercepts:
        raise Error("Ridge: null fit buffer")
    iterations = List[Float64]()
    if not route.has_fourth:
        raise Error("ImportError: mojolearn: Ridge's named solvers need the decomposition entry on its route")
    var ready = _Prepared(route, request, targets)
    var caps = entry_ref_call(route.fourth, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
    var kit = LinKit(route.fourth, caps)
    try:
        if solver == RIDGE_SOLVER_SVD:
            var found = _svd(kit, ready.x, ready.y, rows, cols, targets, request.alpha)
            if found >= 0:
                unsafe_memcpy(dest=f32_ptr(request.coef), src=kit.ptr(found), count=targets * cols)
        elif solver == RIDGE_SOLVER_SPARSE_CG:
            _normal(kit, ready.x, ready.y, rows, cols, targets, request.alpha, max_iter, tol, request.coef, iterations)
        else:
            var b = ready.y
            if targets > 1:
                # a target a row: its right side is `rows` consecutive words
                var right = kit.borrow(ready.y, rows, targets)
                var sides = kit.transpose(right)
                b = kit.addr(sides)
            var damp = sqrt(request.alpha)
            for t in range(targets):  # driver-loop: over the targets, a solve each (scikit-learn's loop)
                _solve(SPARSE_SOLVE_LSQR, ready.x, b + 4 * t * rows, rows, cols, max_iter, tol, damp, cols,
                       request.coef + 4 * t * cols, iterations)
    finally:
        kit.close()
    var icpt = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=intercepts)
    for t in range(targets):  # small-loop(the targets' intercepts)
        icpt[unsafe_offset=t] = 0.0
        if request.intercept:
            icpt[unsafe_offset=t] = lm_intercept(f32_ptr(Int(ready.x_mean.unsafe_ptr())), f32_ptr(request.coef + 4 * t * cols), cols,
                                   ready.y_mean[t])
    _ = len(kit.stores)  # its host words were read through their addresses above
    _ = ready^  # read through its addresses above
