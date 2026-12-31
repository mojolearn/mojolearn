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
  sag, saga  stochastic average gradient and its unbiased form, a row after another in an order drawn from the seed
             (scikit-learn's `sag_solver`), on the prepared X and y where they lie
  cd         cuML's word: cyclic coordinate descent, on the Gram matrix. The three are glm/impl/ridge_steps.mojo's

X and y are centred with an intercept and scaled by the square roots of the sample weights first, as scikit-learn's
`_preprocess_data` and `_rescale_data` do, by the family's own preparation (LF_PREP, LinearRegression's); the intercept is
the family's (core/lm_finish.mojo `lm_intercept`). 'cholesky' is not here: it is the weighted and several-target entry's
Cholesky solve (glm/linear_fit_run.mojo `linear_ridge_targets_run`), and the default route is untouched.

COLUMNS: the preparation, the products, the factorization and the solves run on the route's column (its LF_PREP entry, its
decomposition table, the sparse.linalg entry of this library); the host lays out the requests and finishes the d-sized
coefficients. COST: only a fit that names one of the three enters here. The targets of 'lsqr' and 'sparse_cg' are solved
one after another, as scikit-learn's, each solve parallel. State: none.

X, y AND THE WEIGHTS IN DEVICE SLOTS (lane w1090h; core/member_abi.mojo MEMBER_DEVICE_Y_FIT, MEMBER_DEVICE_W_FIT): each of
`request.x`, `request.y` and `request.weights` is a host address or THE FOLD X WORD of a slot (core/fold_x_device.mojo).
'svd' and 'sparse_cg' read a slot where it lies: the preparation's own slot forms keep the prepared X and Y on the device
(glm/impl/ols_prep_device.mojo), and the kit takes a word by one device copy (`_matrix`), so of 'svd' only the d-sized
coefficients come home and of 'sparse_cg' the matrix of the smaller side its conjugate gradients read. 'lsqr' (lane w1090i)
hands the sparse.linalg entry the words of the prepared X and of each target's column, which copies them into the solve's
own buffers on the device (spectral/sparse_lent.mojo `slot_words`) and applies X and X^T there: only the coefficients come
home. Every GPU build's decomposition table factors a matrix that lies on the device there (audit w1108a: `fast` on Apple
too); a route without such a table takes host words, and its callers say so in a fit notice when that brought a slot
home (`ridge_named_there`)."""
from std.math import sqrt
from std.memory import unsafe_memcpy
from core.d64_words import dsqrt64
from core.device_route import DeviceRoute
from core.entry_table import entry_ref_call
from core.fold_x_word import fold_x_slot
from core.hostptr import f32_ptr
from core.lm_finish import lm_intercept
# lane w1090i: 'lsqr' on several targets in a slot
from core.member_device_io import MemberHandoff, member_handoff_columns, member_handoff_new, member_word_view, member_x_word
from core.member_predict_dst import MemberLeft
from core.native_descriptor_call import native_descriptor_call
from core.prep_entry_table import xp_transport_call
from core.result_store import result_at, result_release
from core.store_entry_table import xp_store_ref
from core.transport_abi import XP_DEV_FREE
from checks.numerics import identical_sqrt
from glm.impl.ols_cells import OLS_PINV_EPS32
from glm.linear_fit_types import LinearFitRequest, LF_FLAGS, LF_PREP, LF_PAIRED_MEANS, LF_STEPS
from glm.impl.ridge_steps import RIDGE_STEPS_CD, RIDGE_STEPS_SAG, RIDGE_STEPS_SAGA
from glm.linear_fit_types import LinearFactor
from glm.linear_model_state import linear_factor_rows, LINEAR_FACTOR_EIGEN, LINEAR_FACTOR_R, LINEAR_FACTOR_VALUES
from spectral.seam_sparse_linalg import seam_sparse_linalg
from spectral.sparse_linalg_request import (
    SPARSE_SOLVE_CG, SPARSE_SOLVE_LSQR, SPARSE_SOLVE_LSQR_ITN, sparse_solve_addresses, sparse_solve_floats,
    sparse_solve_ints,
)
from x_decomp.descriptor_schema import XD_CAPABILITIES, XD_CAP_DEV_SVD, XD_CAP_RESIDENT
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADDS, OP_AXPY, OP_DIV, OP_MUL, lin_svd_tall_run

#: Ridge's solver codes: the schema's (core/schema/linear.json `solver`) and solver_'s text codes but for 0, which asks
#: for 'auto' and answers 'eig'
comptime RIDGE_SOLVER_AUTO = 0
comptime RIDGE_SOLVER_LBFGS = 1
comptime RIDGE_SOLVER_SVD = 2
comptime RIDGE_SOLVER_CHOLESKY = 3
comptime RIDGE_SOLVER_LSQR = 4
comptime RIDGE_SOLVER_SPARSE_CG = 5
comptime RIDGE_SOLVER_SAG = 6
comptime RIDGE_SOLVER_SAGA = 7
comptime RIDGE_SOLVER_CD = 8
#: the epochs, or sweeps, of the last three under max_iter=None: scikit-learn's for 'sag' and 'saga', cuML's for 'cd'
comptime _STEPS_MAX_ITER = 1000

#: linalg.svd's rank cut (gemm/linalg_fn_entry.mojo LINALG_FN_SVD_NULL_RTOL): 2^-20
comptime _SVD_NULL_RTOL = 9.5367431640625e-07


def ridge_solver_named(code: Int) -> Bool:
    """Whether solver code `code` is one of this module's. Once per fit."""
    return (code == RIDGE_SOLVER_SVD or code == RIDGE_SOLVER_LSQR or code == RIDGE_SOLVER_SPARSE_CG
            or code == RIDGE_SOLVER_SAG or code == RIDGE_SOLVER_SAGA or code == RIDGE_SOLVER_CD)


def ridge_named_there(solver: Int, route: DeviceRoute) raises -> Bool:
    """Whether the named solver `solver` reads an X, a y or weights in a device slot where it lies on `route` (module
    note): 'sparse_cg' and 'lsqr' wherever the decomposition table keeps its matrices on the device, 'svd' where it also
    factors there. Otherwise the caller brings the slot home, counted, and says so in a fit notice. Asked once, by a
    fit that names one of the three and was handed a slot; one capability call."""
    if not route.has_fourth:
        return False
    var caps = entry_ref_call(route.fourth, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
    if (caps & XD_CAP_RESIDENT) == 0:
        return False
    return solver != RIDGE_SOLVER_SVD or (caps & XD_CAP_DEV_SVD) != 0


def _slot_release(route: DeviceRoute, word: Int):
    """Free the slot a fold word of the preparation's names (0 or a host address: nothing). Never raises: the fit's own
    answer or refusal stands, and the store keeps a slot it could not free."""
    if word >= 0:
        return
    try:
        _ = xp_transport_call(xp_store_ref(route.mode, route.vendor), XP_DEV_FREE, List[Int](), [fold_x_slot(word)])
    except:
        pass


struct _Prepared(Movable):
    """X (rows x cols) and Y (rows x targets) ready to solve, float32 row-major at two address words (each a host address,
    or THE FOLD X WORD of a slot: module note), and the means that were taken out. The words are the caller's when there
    is nothing to prepare, else held here: host words in `held_x` / `held_y`, a prepared slot's word in `made`, freed by
    `release` after the kit has copied it."""
    var x: Int
    var y: Int
    var held_x: List[Float32]
    var held_y: List[Float32]
    var x_mean: List[Float32]
    var y_mean: List[Float64]
    #: the fold words of the slots the preparation made of an X or a y in a slot (0: none)
    var made: List[Int64]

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
        self.made = List[Int64]()
        if not center and not weighted:
            return
        # (lane w1090h) LF_PREP's slot forms: for an X in a slot its prepared-X address names ONE host Int64 that receives
        # the prepared X's fold word, and for a y in a slot the same of its prepared y (glm/impl/ols_prep_device.mojo); a
        # host X or y is prepared into host words, as before. Two compares a fit for host words
        var slot_x = request.x < 0
        var slot_y = request.y < 0
        # made[0] the prepared X's word, made[1] the prepared Y's, made[2] and made[3] the spare columns' of several targets
        self.made = List[Int64](length=4 if slot_x or slot_y else 0, fill=Int64(0))
        var words = Int(self.made.unsafe_ptr())
        if not slot_x:
            self.held_x = List[Float32](unsafe_uninit_length=rows * cols)
        if not slot_y:
            self.held_y = List[Float32](unsafe_uninit_length=rows * targets)
        var x_at = words if slot_x else Int(self.held_x.unsafe_ptr())
        var y_at = words + 8 if slot_y else Int(self.held_y.unsafe_ptr())
        var mode = 2
        if not weighted:
            var flags = native_descriptor_call(route.entry.call, LF_FLAGS, List[Int](), List[Int](), List[Float64]())
            mode = 1 if flags & LF_PAIRED_MEANS else 0
        var wide_mean = List[Float64](length=max(cols, targets), fill=0.0)
        var y32 = List[Float32](length=targets, fill=0.0)
        try:
            if targets == 1:
                _ = native_descriptor_call(route.entry.call, LF_PREP,
                    [request.x, request.y, request.weights, x_at, y_at, Int(wide_mean.unsafe_ptr()),
                     Int(self.x_mean.unsafe_ptr()), Int(self.y_mean.unsafe_ptr()), Int(y32.unsafe_ptr())],
                    [rows, cols, Int(center), mode], List[Float64]())
            else:
                # LF_PREP prepares one target beside a matrix: X with a spare column, then Y as the matrix (a spare column
                # of a y in a slot is a slot too: its word lands in made[2] / made[3], freed below)
                var spare = List[Float32](unsafe_uninit_length=1 if slot_y else rows)
                var spare64 = List[Float64](length=1, fill=0.0)
                var spare32 = List[Float32](length=1, fill=0.0)
                _ = native_descriptor_call(route.entry.call, LF_PREP,
                    [request.x, request.y, request.weights, x_at, words + 16 if slot_y else Int(spare.unsafe_ptr()),
                     Int(wide_mean.unsafe_ptr()), Int(self.x_mean.unsafe_ptr()), Int(spare64.unsafe_ptr()),
                     Int(spare32.unsafe_ptr())],
                    [rows, cols, Int(center), mode], List[Float64]())
                _ = native_descriptor_call(route.entry.call, LF_PREP,
                    [request.y, request.y, request.weights, y_at, words + 24 if slot_y else Int(spare.unsafe_ptr()),
                     Int(self.y_mean.unsafe_ptr()), Int(y32.unsafe_ptr()), Int(spare64.unsafe_ptr()),
                     Int(spare32.unsafe_ptr())],
                    [rows, targets, Int(center), mode], List[Float64]())
                _ = len(spare)  # written through their addresses above
                _ = len(spare64)
                _ = len(spare32)
        except problem:
            self.release(route)
            raise problem^
        _ = len(wide_mean)
        _ = len(y32)
        if len(self.made) > 0:
            _slot_release(route, Int(self.made[2]))
            _slot_release(route, Int(self.made[3]))
            self.made[2] = Int64(0)
            self.made[3] = Int64(0)
        self.x = Int(self.made[0]) if slot_x else Int(self.held_x.unsafe_ptr())
        self.y = Int(self.made[1]) if slot_y else Int(self.held_y.unsafe_ptr())
        if (slot_x and self.x >= 0) or (slot_y and self.y >= 0):
            self.release(route)
            raise Error("RuntimeError: mojolearn: Ridge's preparation left no slot for an X or a y in one")

    def release(mut self, route: DeviceRoute):
        """Free the prepared slots (none for host words). After the kit's copies of them; a second call is nothing."""
        for i in range(len(self.made)):  # small-loop(at most four words, once a fit)
            _slot_release(route, Int(self.made[i]))
            self.made[i] = Int64(0)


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


def _matrix(mut kit: LinKit, word: Int, rows: Int, cols: Int) raises -> Int:
    """The rows x cols float32 words `word` names as a kit matrix: host words read in place (`borrow`), or THE FOLD X WORD
    of a slot, copied device to device into the kit's own buffer here and now (the kit's upload reads the word:
    x_decomp/device.mojo `_up_into`), so no later statement reads the word as an address. One compare for host words."""
    var made = kit.borrow(word, rows, cols)
    if word < 0:
        if not kit.resident:
            raise Error("RuntimeError: mojolearn: Ridge's named solver was handed a device slot on a column whose "
                        + "decomposition table keeps no matrix on the device")
        _ = kit.device(made)
    return made


def _svd(mut kit: LinKit, x: Int, y: Int, rows: Int, cols: Int, targets: Int, alpha: Float64,
         mut singular: List[Float32]) raises -> Int:
    """The targets x cols coefficients (a kit matrix); -1 when X is zero to float32: they are zero. `singular` takes the
    kit's own host words of X's min(rows, cols) singular values, largest first, which the rank's count brought home
    (audit w1107a: a swap where the kit would free them)."""
    var matrix = _matrix(kit, x, rows, cols)
    var tall = rows >= cols
    if not tall:
        matrix = kit.transpose(matrix)
    var s = 0
    var vt = 0
    var longer = lin_svd_tall_run(kit, matrix, False, _SVD_NULL_RTOL, s, vt)
    var shorter = kit.transpose(vt)
    var p = min(rows, cols)
    var rank = kit.rank_above(s, p, _SVD_NULL_RTOL)
    var home = kit.matrices[len(kit.matrices) - 1].store  # the store of the view that `rank_above` read s through
    if rank == 0:
        swap(singular, kit.stores[home].words)
        return -1
    var u = kit.take_cols(longer if tall else shorter, 0, rank)
    var v = kit.take_cols(shorter if tall else longer, 0, rank)
    var values = kit.take_cols(s, 0, rank)
    var squares = kit.ew(OP_MUL, values, values)
    var weights = kit.ew(OP_DIV, values, kit.ew(OP_ADDS, squares, scalar=alpha))
    var right = _matrix(kit, y, rows, targets)
    var projected = kit.mm(right, u, ta=True)  # targets x rank
    var found = kit.mm(kit.ew(OP_MUL, projected, weights), v, tb=True)
    swap(singular, kit.stores[home].words)  # (on the host column s's own store: `values` above read it last)
    return found


def _normal(mut kit: LinKit, x: Int, y: Int, rows: Int, cols: Int, targets: Int, alpha: Float64, max_iter: Int,
            tol: Float64, coef: Int, mut steps: List[Float64]) raises:
    """'sparse_cg': the matrix of the smaller side with alpha on its diagonal, one cg a target."""
    var matrix = _matrix(kit, x, rows, cols)
    var right = _matrix(kit, y, rows, targets)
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


def _steps(route: DeviceRoute, method: Int, x: Int, y: Int, norms: List[Float32], rows: Int, cols: Int, targets: Int,
           max_iter: Int, seed: Int, alpha: Float64, tol: Float64, coef: Int, mut steps: List[Float64]) raises:
    """'sag', 'saga' and 'cd' (glm/impl/ridge_steps.mojo) through the route's fit entry: every target in one request, its
    epochs or sweeps appended to `steps`."""
    var ran = List[Int32](length=targets, fill=Int32(0))
    _ = native_descriptor_call(route.entry.call, LF_STEPS, [x, y, coef, Int(ran.unsafe_ptr()), Int(norms.unsafe_ptr())],
                               [rows, cols, targets, method, max_iter if max_iter > 0 else _STEPS_MAX_ITER, seed],
                               [alpha, tol])
    for t in range(targets):  # small-loop(the targets' iterations)
        steps.append(Float64(ran[t]))
    _ = len(norms)  # read through its address above


def ridge_steps_cut(solver: Int, iterations: List[Float64], max_iter: Int) -> Bool:
    """Whether a target's epochs of 'sag' or 'saga' reached max_iter (0: None), where scikit-learn's `sag_solver` warns.
    Once per fit by a named solver."""
    if solver != RIDGE_SOLVER_SAG and solver != RIDGE_SOLVER_SAGA:
        return False
    var most = Float64(max_iter if max_iter > 0 else _STEPS_MAX_ITER)
    for t in range(len(iterations)):  # small-loop(the targets)
        if iterations[t] >= most:
            return True
    return False


def _descent(mut kit: LinKit, route: DeviceRoute, x: Int, y: Int, rows: Int, cols: Int, targets: Int, alpha: Float64,
             max_iter: Int, tol: Float64, coef: Int, mut steps: List[Float64]) raises:
    """'cd': the Gram matrix, the right sides and the targets' squared norms formed by the kit, then the sweeps. The
    matrix has the features' square of words, whatever the shape of X."""
    var matrix = _matrix(kit, x, rows, cols)
    var right = _matrix(kit, y, rows, targets)
    var gram = kit.mm(matrix, matrix, ta=True)
    var sides = kit.mm(right, matrix, ta=True)  # a target a row
    var squares = kit.mm(right, right, ta=True)
    var held = kit.ptr(squares)
    var norms = List[Float32](capacity=targets)
    for t in range(targets):  # small-loop(the targets)
        norms.append(held[unsafe_offset=t * targets + t])
    _steps(route, RIDGE_STEPS_CD, kit.addr(gram), kit.addr(sides), norms, rows, cols, targets, max_iter, 0, alpha, tol,
           coef, steps)


def least_squares_spectrum(route: DeviceRoute, factor: LinearFactor) raises -> List[Float64]:
    """The singular values, largest first, of the X that a least squares fit solved, from what it worked by (audit
    w1107a; glm/linear_fit_types.mojo `LinearFactor`, laid out in `words`). LINEAR_FACTOR_VALUES: they are held.
    LINEAR_FACTOR_R: those of the TSQR's R without the target's column, which are X's (X = Q R, Q's columns orthonormal).
    LINEAR_FACTOR_EIGEN: the solve wrote S G S = Q L Q^T over the Gram matrix G, so G = M M^T for M = S^-1 Q L^(1/2),
    whose singular values are X's; an eigenvalue below 0 is rounding and counts as 0. One singular value decomposition of
    a matrix of the smaller side on the route's column, at the first read of rank_ or singular_."""
    var side = factor.side
    var eigen = factor.form == LINEAR_FACTOR_EIGEN
    var p = side - 1 if factor.form == LINEAR_FACTOR_R else side
    if p < 1 or len(factor.words) != linear_factor_rows(factor.form, side) * side:
        raise Error("RuntimeError: mojolearn: a least squares fit's factorization does not have the size it states")
    var values = List[Float64](capacity=p)
    if factor.form == LINEAR_FACTOR_VALUES:
        for k in range(p):  # small-loop(the singular values, once per fitted state that is asked)
            values.append(Float64(factor.words[k]))
        return values^
    var roots = List[Float32](capacity=p if eigen else 0)
    var unscale = List[Float32](capacity=p if eigen else 0)
    if eigen:
        for k in range(p):  # small-loop(the eigenvalues and the scales, once per fitted state that is asked)
            roots.append(identical_sqrt(max(factor.words[side * side + k], Float32(0.0))))
            unscale.append(Float32(1.0) / factor.words[(side + 1) * side + k])  # (a power of two: exact)
    var caps = entry_ref_call(route.fourth, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
    var kit = LinKit(route.fourth, caps)
    try:
        var matrix = kit.borrow(Int(factor.words.unsafe_ptr()), p, side)
        if eigen:
            # M^T, which has M's singular values: each operation scales the columns
            matrix = kit.ew(OP_MUL, matrix, kit.borrow(Int(roots.unsafe_ptr()), 1, p))
            matrix = kit.ew(OP_MUL, kit.transpose(matrix), kit.borrow(Int(unscale.unsafe_ptr()), 1, p))
        else:
            matrix = kit.take_cols(matrix, 0, p)
        var vt = 0
        var s = kit.svd(matrix, vt)
        var words = kit.ptr(s)
        for k in range(p):  # small-loop(as above)
            values.append(Float64(words[unsafe_offset=k]))
    finally:
        kit.close()
    _ = len(kit.stores)  # its host words were read through their addresses above, and these two lists' too
    _ = len(roots)
    _ = len(unscale)
    return values^


def least_squares_rank(values: List[Float64], gram: Bool, tol: Float64) -> Int:
    """scikit-learn's rank_ (audit w1107a; sklearn/linear_model/_base.py: scipy.linalg.lstsq with cond=tol, whose rank
    counts the singular values above cond times the largest). `tol` is not taken below float32's rounding of these values,
    which a direction that X does not have is left with: p 2^-23 of the largest for p of them, and the square root of that
    where they are roots of the Gram matrix's eigenvalues (the solve's own cut, glm/impl/ols_cells.mojo
    `ols_pinv_threshold`). Float64 products and one owned square root (core/d64_words.mojo): the same on every machine."""
    var p = len(values)
    if p == 0:
        return 0
    var noise = Float64(p) * OLS_PINV_EPS32
    if gram:
        noise = dsqrt64(noise)
    var cut = values[0] * max(tol, noise)
    var rank = 0
    for k in range(p):  # small-loop(the singular values)
        if values[k] > cut:
            rank += 1
    return rank


def ridge_named_run(solver: Int, route: DeviceRoute, request: LinearFitRequest, targets: Int, intercepts: Int,
                    max_iter: Int, tol: Float64, mut iterations: List[Float64], mut singular: List[Float32],
                    seed: Int = 0) raises:
    """Ridge on `targets` targets (`request.y` rows x targets float32) by solver `solver` (`ridge_solver_named`): the
    targets x cols coefficients to `request.coef`, the float64 intercepts to the words at `intercepts`, the iterations of
    each target by 'lsqr', 'sag', 'saga' and 'cd' to `iterations` (empty for the other two: scikit-learn's n_iter_ is
    None). `max_iter` 0: None. X, y and
    the weights: host words, or the fold words of slots (module note; `ridge_named_there` says where). `singular`
    takes the singular values 'svd' factors by (`_svd`); the others leave it. `seed`: the row order of 'sag' and 'saga'.
    Once per fit."""
    var rows = request.rows
    var cols = request.cols
    if rows <= 0 or cols <= 0 or targets < 1:
        raise Error("Ridge: rows, cols and targets must be positive")
    if request.alpha < 0.0:
        raise Error("alpha must be non-negative, got " + String(request.alpha))
    if not request.x or not request.y or not request.coef or not intercepts:
        raise Error("Ridge: null fit buffer")
    iterations = List[Float64]()
    var caps = entry_ref_call(route.fourth, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
    var kit = LinKit(route.fourth, caps)
    # (after the kit, so that nothing between the preparation's slots and the `finally` that frees them can raise)
    var ready = _Prepared(route, request, targets)
    try:
        if solver == RIDGE_SOLVER_SVD:
            var found = _svd(kit, ready.x, ready.y, rows, cols, targets, request.alpha, singular)
            if found >= 0:
                unsafe_memcpy(dest=f32_ptr(request.coef), src=kit.ptr(found), count=targets * cols)
        elif solver == RIDGE_SOLVER_SPARSE_CG:
            _normal(kit, ready.x, ready.y, rows, cols, targets, request.alpha, max_iter, tol, request.coef, iterations)
        elif solver == RIDGE_SOLVER_CD:
            _descent(kit, route, ready.x, ready.y, rows, cols, targets, request.alpha, max_iter, tol, request.coef,
                     iterations)
        elif solver == RIDGE_SOLVER_SAG or solver == RIDGE_SOLVER_SAGA:
            var unread = List[Float32](length=1, fill=Float32(0))
            _steps(route, RIDGE_STEPS_SAG if solver == RIDGE_SOLVER_SAG else RIDGE_STEPS_SAGA, ready.x, ready.y, unread,
                   rows, cols, targets, max_iter, seed, request.alpha, tol, request.coef, iterations)
        else:
            var b = ready.y
            var apart = ready.y < 0 and targets > 1  # (several targets in a slot: each one's column in a second one)
            if targets > 1 and not apart:
                # a target a row: its right side is `rows` consecutive words
                var right = kit.borrow(ready.y, rows, targets)
                var sides = kit.transpose(right)
                b = kit.addr(sides)
            var damp = sqrt(request.alpha)
            # one slot for every target's column (each solve copies it before the next is written; a target made its own)
            var column = MemberLeft(MemberHandoff())
            if apart:
                column = MemberLeft(member_handoff_new(route, rows, 1))
            for t in range(targets):  # driver-loop: over the targets, a solve each (scikit-learn's loop)
                var side = b + 4 * t * rows
                if apart:
                    var which: List[Int32] = [Int32(t)]
                    member_handoff_columns(route, member_word_view(ready.y, rows, targets), which, column.slot.view(), 0, 1.0)
                    side = member_x_word(column.slot.view())
                elif b < 0:
                    side = b  # (one target: the slot's own word)
                _solve(SPARSE_SOLVE_LSQR, ready.x, side, rows, cols, max_iter, tol, damp, cols,
                       request.coef + 4 * t * cols, iterations)
            _ = column.slot.given()  # read by the solves above
    finally:
        kit.close()
        ready.release(route)  # (the prepared slots: the kit copied each before its first operation on it)
    var icpt = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=intercepts)
    for t in range(targets):  # small-loop(the targets' intercepts)
        icpt[unsafe_offset=t] = 0.0
        if request.intercept:
            icpt[unsafe_offset=t] = lm_intercept(f32_ptr(Int(ready.x_mean.unsafe_ptr())), f32_ptr(request.coef + 4 * t * cols), cols,
                                   ready.y_mean[t])
    _ = len(kit.stores)  # its host words were read through their addresses above
    _ = ready^  # read through its addresses above
