# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of GraphicalLasso and GraphicalLassoCV (lane w734, 2026-12-23): scikit-learn 1.9.1
`sklearn/covariance/_graph_lasso.py`, as x_prep PROGRAMS on the caller's column (covariance/run.mojo's program model: the
same transport, arena and eigensolver). One caller, the member (covariance/covariance_member.mojo).

`cov_glasso_fit_run`   GraphicalLasso.fit, one program: the location and the empirical covariance (covariance/run.mojo
                       `cov_fit_program`, EmpiricalCovariance's own stages), or the caller's matrix
                       (covariance='precomputed'); the solve (`_solve_stages`); the precision's own eigenvalues, which
                       the member's score reads for log det(precision_). alpha = 0 is scikit-learn's early return: the
                       inverse of the covariance (ops 18 and 83), no sweep. A fit longer than GLASSO_SWEEPS sweeps goes
                       on in further programs (`_go_on_run`), so max_iter has no bound of ours.
`cov_glasso_cv_run`    GraphicalLassoCV.fit: one program for the location, the whole covariance, its largest
                       off-diagonal word (`alpha_max`) and each split's training and held-out covariance (the class
                       statistics and covariances of ops 16 and 40, a split's rows coded 0 train, 1 test, 2 neither;
                       a split that names a row twice has its rows gathered first, op 138, and codes of its own) with
                       the scores at alpha 0 (EmpiricalCovariance fitted on the training rows, scored on the held-out
                       ones); one program per refinement of the grid, every split a problem of each stage,
                       the alphas along the path one after another, each started from the last one's covariance; the
                       fit at the chosen alpha. A path whose solves may run more than GLASSO_SWEEPS sweeps (max_iter
                       above ten times that) takes programs of its own an alpha, cut as the plain fit is
                       (`_long_path_run`).

THE HOST'S PART is the plan: the splits' codes, the grid of a few alphas, the choice over their mean scores (float64),
the copies out. Every pass over rows or matrix cells is a stage.

THE GRID (host float64, products pinned): numpy.logspace(log10 a, log10 b, k) is a geometric grid; it is formed here in
the natural logarithm, its two ends the given values themselves.

Named differences: a grid of one alpha (alphas=1, or one explicit value) is served, where scikit-learn's refinement
reads the second entry of a path of one and raises IndexError; a covariance with nothing off its diagonal is refused with
its reason when the grid is ours to make (scikit-learn takes log10(0): its grid is alpha 0 and NaNs)."""
from std.math import inf, nan
from checks.numerics import identical_exp64, identical_log64, identical_mul, identical_mul64
from core.d64_words import dsqrt64
from x_prep.prep_classify_prog_run import (
    ClsProgram, ClsBorrowed, ClsRunPlan, CLS_NONE, cls_buffer, cls_scalar, cls_da_stats, cls_qda_cov, CLS_OP_EIGH,
    CLS_OP_SYM_FN, CLS_OP_DA_POOL,
)
from x_prep.cls_run_seam import cls_borrowed_run
from x_linear.lars import LARS_GRAM
from covariance.glasso_body import (
    cov_glasso_words, GLASSO_INFO, GLASSO_OK, GLASSO_ILL, GLASSO_NOT_SPD, GLASSO_LARS_STEPS,
)
from covariance.units import COV_ROWS_PRODUCT
from covariance.words import (
    COV_OP_ROWS, COV_OP_BLOCK_SUM, COV_OP_LOGLIK, COV_OP_GLASSO_START, COV_OP_GLASSO, COV_OP_ABSMAX,
    COV_ROWS_MAHALANOBIS, COV_KIND_EMPIRICAL, COV_BLOCK_ROWS,
)
from covariance.run import cov_fit_program, cov_mode, cov_blocks, cov_copy_out

#: the row codes of one split
comptime GLASSO_TRAIN = Float32(0)
comptime GLASSO_TEST = Float32(1)
comptime GLASSO_UNUSED = Float32(2)

#: the most sweeps one program runs: it keeps two words a sweep (costs_) and its solve is one device stage, which must
#: end in bounded time. A longer fit goes on in the next program from the covariance and the precision reached.
#: THE NUMBER (audit w742a): a solve that converges takes tens of sweeps (scikit-learn's max_iter is 100), so none is
#: cut; a solve that does not pays one more program (a read and an upload of five d x d matrices) for 4096 sweeps of at
#: least d^3 products each, under a thousandth of its work at every d; and the costs_ kept on the device stay at 32 KiB
comptime GLASSO_SWEEPS = 4096
#: a bound on iterations sent as an int32 word: one past it is never reached
comptime _INT32_MOST = 2147483647
#: the row count op 138 compares a gathered row's index with: past every index
comptime _EVERY_ROW = 2147483648.0
comptime _OP_GATHER_ROWS = 138

#: d log(2 pi) of the objective at alpha 0, formed on the host
comptime _LOG_2PI64 = 1.8378770664093453
comptime _F32_EPS = Float32(1.1920929e-07)


@fieldwise_init
struct GlassoOptions(ImplicitlyCopyable, Movable):
    """The solver's parameters of one fit."""
    var tol: Float64
    var enet_tol: Float64
    var eps: Float64
    var max_iter: Int
    var lars: Bool


struct CovGlassoFitted(Movable):
    """A fit's results, owned: location_ (d), covariance_ and precision_ (d x d), the precision's eigenvalues (d),
    costs_ (objective and dual gap of each sweep), n_iter_, whether the gap passed tol, and the last gap."""
    var location: List[Float32]
    var covariance: List[Float32]
    var precision: List[Float32]
    var eigenvalues: List[Float32]
    var costs: List[Float32]
    var n_iter: Int
    var passed: Bool
    var gap: Float64

    def __init__(out self):
        self.location = List[Float32]()
        self.covariance = List[Float32]()
        self.precision = List[Float32]()
        self.eigenvalues = List[Float32]()
        self.costs = List[Float32]()
        self.n_iter = 0
        self.passed = True
        self.gap = 0.0


# ---------------------------------------------------------------- the stages of one solve


@fieldwise_init
struct _Solver(ImplicitlyCopyable, Movable):
    """The arena words the solves of one program share (each stage writes them before it reads them): the
    eigendecomposition's copy, values and vectors, the problems' workspaces, the tolerances, the options, the info."""
    var spare: Int
    var e: Int
    var v: Int
    var ws: Int
    var tols: Int
    var opt: Int
    var info: Int
    var eps: Float64


def _solver(mut program: ClsProgram, batch: Int, d: Int, options: GlassoOptions, asked: Int, sweeps: Int,
            before: Int) -> _Solver:
    """`_Solver` for `batch` problems of d features and at most `sweeps` sweeps each in this program, `before` having
    run in earlier ones, of the `asked` whose inner descent is bounded by scikit-learn's max(20, max_iter)."""
    var dd = d * d
    var spare = program.alloc(batch * dd)
    var e = program.alloc(batch * d)
    var v = program.alloc(batch * dd)
    var ws = program.alloc(batch * cov_glasso_words(d, options.lars))
    var info = program.alloc(batch * GLASSO_INFO)
    var tols: List[Float64] = [options.tol, options.enet_tol, identical_mul64(1000.0, options.eps)]
    # after the sweeps, the inner bound, the mode and the sweeps before (glasso_body.mojo GLASSO_OPT_LARS): lars_fit's ip
    # (x_linear/lars.mojo): max_iter, no intercept, the Lasso modification, not positive, no path kept, the Gram given,
    # its sample count (scikit-learn's row.size)
    var opt: List[Int] = [min(sweeps, _INT32_MOST), min(max(20, asked), _INT32_MOST), 1 if options.lars else 0,
                          min(before, _INT32_MOST), GLASSO_LARS_STEPS, 0, 1, 0, 0, LARS_GRAM, d - 1, 0]
    return _Solver(spare, e, v, ws, program.put_list(tols), program.put_ints(opt), info, options.eps)


def _solve_stage(mut program: ClsProgram, w: _Solver, batch: Int, d: Int, s: Int, stride: Int, test: Int,
                 alpha: Float64, c: Int, pr: Int, keep: Int, costs: Int, score: Int):
    """The sweeps of `batch` problems from the covariances c and precisions pr, in place."""
    var penalty: List[Float64] = [alpha, alpha / Float64(d - 1), 0.0, w.eps]  # the last three: lars_fit's fp
    var solve: List[Int] = [s, stride, test, keep, c, pr, w.ws, d, program.put_list(penalty), w.tols, w.opt, costs,
                            w.info, score]
    program.stage(COV_OP_GLASSO, batch, solve)


def _solve_stages(mut program: ClsProgram, w: _Solver, batch: Int, d: Int, s: Int, stride: Int, test: Int, start: Int,
                  start_stride: Int, alpha: Float64, c: Int, pr: Int, keep: Int, costs: Int, score: Int):
    """`batch` graphical lassos at one alpha: the scaled start from the covariances at `start` into c, its pinvh into
    pr (ops 18 and 83, as EmpiricalCovariance's precision_), the solve in place. s, test: the empirical and the held-out
    covariances, `stride` words a problem (test CLS_NONE: none)."""
    var dd = d * d
    var begin: List[Int] = [s, stride, start, start_stride, d, c, w.spare, keep]
    program.stage(COV_OP_GLASSO_START, batch * dd, begin)
    var eigh: List[Int] = [w.spare, d, dd, w.e, w.v]
    program.stage(CLS_OP_EIGH, batch, eigh)
    var inverse: List[Int] = [w.e, w.v, d, 0, pr]
    program.stage(CLS_OP_SYM_FN, batch * dd, inverse)
    _solve_stage(program, w, batch, d, s, stride, test, alpha, c, pr, keep, costs, score)


def _copy_stage(mut program: ClsProgram, src: Int, d: Int, one: Int, dst: Int):
    """dst = the d x d matrix at src (op 82 with one weight 1, as covariance/run.mojo copies)."""
    var words: List[Int] = [src, 1, d, one, dst, CLS_NONE, CLS_NONE]
    program.stage(CLS_OP_DA_POOL, d * d, words)


# ---------------------------------------------------------------- GraphicalLasso.fit


def _refuse_status(status: Int) raises:
    """scikit-learn's FloatingPointErrors, with the sentence its handler appends."""
    if status == GLASSO_ILL:
        raise Error("FloatingPointError: The system is too ill-conditioned for this solver. The system is too "
                    + "ill-conditioned for this solver")
    if status == GLASSO_NOT_SPD:
        raise Error("FloatingPointError: Non SPD result: the system is too ill-conditioned for this solver. The system "
                    + "is too ill-conditioned for this solver")


def _eigenvalues_stages(mut program: ClsProgram, pr: Int, d: Int, one: Int) -> Int:
    """The eigenvalues (d words) of the precision at pr, from a copy (the eigendecomposition destroys its input)."""
    var copy = program.alloc(d * d)
    _copy_stage(program, pr, d, one, copy)
    var e = program.alloc(d)
    var vectors = program.alloc(d * d)
    var words: List[Int] = [copy, d, 0, e, vectors]
    program.stage(CLS_OP_EIGH, 1, words)
    return e


def _go_on_run(plan: ClsRunPlan, empirical: List[Float32], d: Int, alpha: Float64, options: GlassoOptions, sweeps: Int,
               mut fitted: CovGlassoFitted) raises:
    """The sweeps of a fit past its first program's `sweeps`: programs of at most `sweeps` more, each from the
    covariance_ and precision_ the last one reached, until the gap passes tol or max_iter is spent. The words are those
    of one long run: a sweep reads nothing of the one before but those two matrices."""
    var dd = d * d
    var ran = sweeps
    while not fitted.passed and ran < options.max_iter:  # driver-loop: over the programs of one long fit
        var now = min(sweeps, options.max_iter - ran)
        var program = ClsProgram(False)
        var s = cls_buffer(program, dd)
        var c_in = cls_buffer(program, dd)
        var pr_in = cls_buffer(program, dd)
        var one = cls_scalar(program, 1.0)
        var c = program.alloc(dd)
        var pr = program.alloc(dd)
        var costs = program.alloc(2 * now)
        _copy_stage(program, c_in, d, one, c)
        _copy_stage(program, pr_in, d, one, pr)
        var w = _solver(program, 1, d, options, options.max_iter, now, ran)
        _solve_stage(program, w, 1, d, s, dd, CLS_NONE, alpha, c, pr, CLS_NONE, costs, CLS_NONE)
        var e = _eigenvalues_stages(program, pr, d, one)
        var sources = List[ClsBorrowed](capacity=3)
        sources.append(ClsBorrowed(Int(empirical.unsafe_ptr()), dd, 0, 0, 0, 0))
        sources.append(ClsBorrowed(Int(fitted.covariance.unsafe_ptr()), dd, 0, 0, 0, 0))
        sources.append(ClsBorrowed(Int(fitted.precision.unsafe_ptr()), dd, 0, 0, 0, 0))
        var kept = 0
        var done = cls_borrowed_run(plan, program, sources, -1, kept)
        _ = len(empirical)  # the run read the three matrices through `sources`
        _ = len(fitted.covariance)
        _ = len(fitted.precision)
        var words = done.arena.f32(w.info)
        _refuse_status(Int(words[unsafe_offset=1]))
        var swept = Int(words[unsafe_offset=0])
        fitted.n_iter = ran + swept
        fitted.gap = Float64(words[unsafe_offset=2])
        fitted.passed = words[unsafe_offset=3] != 0
        var told = done.arena.f32(costs)
        for i in range(2 * swept):  # small-loop(two words a sweep: costs_ grows)
            fitted.costs.append(told[unsafe_offset=i])
        fitted.covariance = cov_copy_out(done.arena.f32(c), dd)
        fitted.precision = cov_copy_out(done.arena.f32(pr), dd)
        fitted.eigenvalues = cov_copy_out(done.arena.f32(e), d)
        _ = done^  # the copies read its arena
        ran += now


def cov_glasso_fit_run(plan: ClsRunPlan, x: ClsBorrowed, n: Int, d: Int, precomputed: Bool, assume_centered: Bool,
                       alpha: Float64, options: GlassoOptions, scope: Int, mut kept: Int,
                       sweeps: Int = GLASSO_SWEEPS) raises -> CovGlassoFitted:
    """One fit over the caller's words (`x`: n x d float32 rows, or the d x d covariance with `precomputed`). THE PIN
    RULE (core/member_abi.mojo): `kept` is written by the run. `sweeps`: the most one program runs."""
    var dd = d * d
    var first = min(options.max_iter, sweeps)
    var goes_on = alpha != 0.0 and options.max_iter > first
    var program = ClsProgram(False)
    var s: Int
    var location = CLS_NONE
    if precomputed:
        s = cls_buffer(program, dd)
    else:
        var o = cov_fit_program(program, n, d, COV_KIND_EMPIRICAL, assume_centered, 0.0, False)
        s = o.covariance
        location = o.location
    var one = cls_scalar(program, 1.0)
    var pr = program.alloc(dd)
    # the empirical covariance as the run answers it: an input record (the caller's matrix) may stay on the device
    var emp = s
    if precomputed and (alpha == 0.0 or goes_on):
        emp = program.alloc(dd)
        _copy_stage(program, s, d, one, emp)
    var c = emp
    var costs = CLS_NONE
    var info = CLS_NONE
    var part = CLS_NONE
    var inverted = CLS_NONE
    var ll = CLS_NONE
    var blocks = cov_blocks(d)
    if alpha == 0.0:
        # scikit-learn's early return: precision_ the inverse, one (objective, dual gap)
        var copy = program.alloc(dd)
        _copy_stage(program, s, d, one, copy)
        inverted = program.alloc(d)
        var v = program.alloc(dd)
        var eigh: List[Int] = [copy, d, 0, inverted, v]
        program.stage(CLS_OP_EIGH, 1, eigh)
        var inverse: List[Int] = [inverted, v, d, 0, pr]
        program.stage(CLS_OP_SYM_FN, dd, inverse)
        var rows = program.alloc(d)
        var product: List[Int] = [s, d, d, CLS_NONE, pr, COV_ROWS_PRODUCT, rows]
        program.stage(COV_OP_ROWS, d, product)
        part = program.alloc(blocks)
        var folded: List[Int] = [rows, d, COV_BLOCK_ROWS, part]
        program.stage(COV_OP_BLOCK_SUM, blocks, folded)
        ll = program.alloc(2)
        var value: List[Int] = [part, blocks, 1, d, inverted, 0, ll]
        program.stage(COV_OP_LOGLIK, 1, value)
    else:
        c = program.alloc(dd)
        costs = program.alloc(2 * first)
        var w = _solver(program, 1, d, options, options.max_iter, first, 0)
        info = w.info
        _solve_stages(program, w, 1, d, s, dd, CLS_NONE, s, dd, alpha, c, pr, CLS_NONE, costs, CLS_NONE)
    var e = _eigenvalues_stages(program, pr, d, one)
    var zeros = List[Float32](length=0 if precomputed else n, fill=Float32(0))
    var sources = List[ClsBorrowed](capacity=2)
    sources.append(x)
    if not precomputed:
        sources.append(ClsBorrowed(Int(zeros.unsafe_ptr()), n, 0, 0, 0, 0))
    var done = cls_borrowed_run(plan, program, sources, scope, kept)
    _ = len(zeros)  # the run read it through `sources`: named after the run (AGENTS.md part 6)
    var fitted = CovGlassoFitted()
    if alpha == 0.0:
        var values = done.arena.f32(inverted)
        var cut = identical_mul(identical_mul(Float32(d), _F32_EPS), abs(values[unsafe_offset=0]))
        for r in range(d):  # small-loop(the covariance's eigenvalues, once per fit: op 83's cutoff)
            if abs(values[unsafe_offset=r]) <= cut:
                raise Error("numpy.linalg.LinAlgError: singular matrix")
        var term = 0.0
        for b in range(blocks):  # small-loop(the blocks of d row sums)
            term += Float64(done.arena.f32(part)[unsafe_offset=b])
        fitted.gap = term - Float64(d)
        fitted.costs.append(Float32(identical_mul64(-2.0, Float64(done.arena.f32(ll)[unsafe_offset=0]))
                                    + identical_mul64(Float64(d), _LOG_2PI64)))
        fitted.costs.append(Float32(fitted.gap))
    else:
        var words = done.arena.f32(info)
        _refuse_status(Int(words[unsafe_offset=1]))
        fitted.n_iter = Int(words[unsafe_offset=0])
        fitted.gap = Float64(words[unsafe_offset=2])
        fitted.passed = words[unsafe_offset=3] != 0
        fitted.costs = cov_copy_out(done.arena.f32(costs), 2 * min(fitted.n_iter, first))
    if location == CLS_NONE:
        fitted.location = List[Float32](length=d, fill=Float32(0))
    else:
        fitted.location = cov_copy_out(done.arena.f32(location), d)
    fitted.covariance = cov_copy_out(done.arena.f32(c), dd)
    fitted.precision = cov_copy_out(done.arena.f32(pr), dd)
    fitted.eigenvalues = cov_copy_out(done.arena.f32(e), d)
    if goes_on and not fitted.passed:
        var empirical = cov_copy_out(done.arena.f32(emp), dd)
        _go_on_run(plan, empirical, d, alpha, options, sweeps, fitted)
    _ = done^  # the copies read its arena: named after them (freed at the last named use)
    return fitted^


# ---------------------------------------------------------------- the splits


struct GlassoSplits(Movable):
    """The cross-validation's splits: `codes`, folds x n row codes; and for a split that names a row more than once (on
    one side or on both), which one code a row cannot say, `taken[s]`: its training rows then its held-out ones,
    `train[s]` of them training (empty and 0 for every other split)."""
    var folds: Int
    var codes: List[Float32]
    var taken: List[List[Int]]
    var train: List[Int]

    def __init__(out self, folds: Int, n: Int, fill: Float32):
        self.folds = folds
        self.codes = List[Float32](length=folds * n, fill=fill)
        self.taken = List[List[Int]](capacity=folds)
        self.train = List[Int](length=folds, fill=0)
        for _ in range(folds):  # driver-loop: over the splits (model structure)
            self.taken.append(List[Int]())


def cov_glasso_kfold(n: Int, folds: Int) -> GlassoSplits:
    """KFold's contiguous folds: fold s holds n // folds rows, the first n % folds folds one row more."""
    var splits = GlassoSplits(folds, n, GLASSO_TRAIN)
    var q = n // folds
    var r = n % folds
    for s in range(folds):  # driver-loop: over the splits (model structure)
        var lo = s * q + min(s, r)
        for i in range(lo, lo + q + (1 if s < r else 0)):  # the fold's rows (plan words)
            splits.codes[s * n + i] = GLASSO_TEST
    return splits^


def cov_glasso_given(n: Int, d: Int, at: MutPointer[Int64, MutUntrackedOrigin], folds: Int) raises -> GlassoSplits:
    """A splitter's splits, or the caller's index lists: `at` holds four int64 words a split (train address, train
    count, test address, test count: core/member_abi.mojo MEMBER_SPLITS_GIVEN). The rows are taken as they are named,
    repeats included, as scikit-learn's X[train] takes them; an empty side is refused in the words of its covariance."""
    var splits = GlassoSplits(folds, n, GLASSO_UNUSED)
    for s in range(folds):  # driver-loop: over the splits (model structure)
        var repeated = False
        for side in range(2):  # the training side, then the held-out one
            var count = Int(at[unsafe_offset=4 * s + 2 * side + 1])
            if count < 1:
                raise Error("ValueError: Found array with 0 sample(s) (shape=(0, " + String(d) + ")) while a minimum of "
                            + "1 is required.")
            var rows = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(at[unsafe_offset=4 * s + 2 * side]))
            for i in range(count):  # the split's index list (plan words)
                var row = Int(rows[unsafe_offset=i])
                if row < 0 or row >= n:
                    raise Error("IndexError: index " + String(row) + " is out of bounds for axis 0 with size "
                                + String(n))
                if splits.codes[s * n + row] != GLASSO_UNUSED:
                    repeated = True
                splits.codes[s * n + row] = GLASSO_TRAIN if side == 0 else GLASSO_TEST
        if repeated:
            splits.train[s] = Int(at[unsafe_offset=4 * s + 1])
            var taken = List[Int](capacity=Int(at[unsafe_offset=4 * s + 1]) + Int(at[unsafe_offset=4 * s + 3]))
            for side in range(2):  # the training side, then the held-out one
                var rows = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(at[unsafe_offset=4 * s + 2 * side]))
                for i in range(Int(at[unsafe_offset=4 * s + 2 * side + 1])):  # the split's index list (plan words)
                    taken.append(Int(rows[unsafe_offset=i]))
            splits.taken[s] = taken^
    return splits^


# ---------------------------------------------------------------- GraphicalLassoCV.fit


struct _Prepared(Movable):
    """What the first program answers: location_, the whole covariance, its largest |off-diagonal word|, each split's
    training and held-out covariances (d x d each, in turn) and score at alpha 0."""
    var location: List[Float32]
    var covariance: List[Float32]
    var alpha_max: Float64
    var splits: List[Float32]
    var scores: List[Float32]

    def __init__(out self):
        self.location = List[Float32]()
        self.covariance = List[Float32]()
        self.alpha_max = 0.0
        self.splits = List[Float32]()
        self.scores = List[Float32]()


def _prepare(plan: ClsRunPlan, x: ClsBorrowed, n: Int, d: Int, assume_centered: Bool, splits: GlassoSplits, scope: Int,
             mut kept: Int) raises -> _Prepared:
    var dd = d * d
    var folds = splits.folds
    var program = ClsProgram(False)
    var o = cov_fit_program(program, n, d, COV_KIND_EMPIRICAL, assume_centered, 0.0, False)
    var xo = 0  # `cov_fit_program`'s first record: X
    var co = cls_buffer(program, folds * n)
    var one = cls_scalar(program, 1.0)
    var row_max = program.alloc(d)
    var top = program.alloc(1)
    var off_diagonal: List[Int] = [o.covariance, d, 1, row_max]
    program.stage(COV_OP_ABSMAX, d, off_diagonal)
    var of_rows: List[Int] = [row_max, d, 0, top]
    program.stage(COV_OP_ABSMAX, 1, of_rows)
    var cnt = program.alloc(2 * folds)
    var mean = program.alloc(2 * folds * d)
    var cov = program.alloc(2 * folds * dd)
    var copy = program.alloc(folds * dd)
    var e = program.alloc(folds * d)
    var v = program.alloc(folds * dd)
    var pr = program.alloc(folds * dd)
    # a split's d row products and one distance, folded together
    var terms = program.alloc(folds * (d + 1))
    var blocks = cov_blocks(d + 1)
    var part = program.alloc(folds * blocks)
    var ll = program.alloc(2 * folds)
    var mode = cov_mode()
    # a split that names a row twice: its row list and its codes (op 138's words: x_prep/iterative.mojo `ii_gather_unit`)
    var rows_at = List[Int](length=folds, fill=CLS_NONE)
    var codes_at = List[Int](length=folds, fill=CLS_NONE)
    var every = CLS_NONE
    var columns = CLS_NONE
    for s in range(folds):  # driver-loop: over the splits (model structure)
        var count = len(splits.taken[s])
        if count == 0:
            continue
        if every == CLS_NONE:
            every = cls_scalar(program, _EVERY_ROW)
            var names = List[Float64](capacity=d)
            for j in range(d):  # small-loop(the columns' numbers, once per fit)
                names.append(Float64(j))
            columns = program.put_list(names)
        rows_at[s] = program.put_ints(splits.taken[s])
        var sides = List[Float64](length=count, fill=Float64(GLASSO_TEST))
        for i in range(splits.train[s]):  # the split's training rows (plan words)
            sides[i] = Float64(GLASSO_TRAIN)
        codes_at[s] = program.put_list(sides)
    # the gathered rows and the partial sums of one split's statistics are read before the next split's are written: one
    # split's words serve them all (the two builders below allocate nothing else)
    var mark = program.size
    var size = mark
    for s in range(folds):  # driver-loop: over the splits (model structure)
        program.size = mark
        var from_rows = xo
        var count = n
        var code = co + s * n
        if rows_at[s] != CLS_NONE:
            count = len(splits.taken[s])
            from_rows = program.alloc(count * d)
            code = codes_at[s]
            var gather: List[Int] = [xo, d, rows_at[s], every, columns, d, from_rows]
            program.stage(_OP_GATHER_ROWS, count * d, gather)
        cls_da_stats(program, mode, from_rows, count, d, code, 2, cnt + 2 * s, mean + 2 * s * d, CLS_NONE, CLS_NONE,
                     -2)
        cls_qda_cov(program, mode, from_rows, count, d, code, 2, mean + 2 * s * d, cnt + 2 * s, cov + 2 * s * dd)
        size = max(size, program.size)
        _copy_stage(program, cov + 2 * s * dd, d, one, copy + s * dd)
    program.size = size
    var eigh: List[Int] = [copy, d, dd, e, v]
    program.stage(CLS_OP_EIGH, folds, eigh)
    var inverse: List[Int] = [e, v, d, 0, pr]
    program.stage(CLS_OP_SYM_FN, folds * dd, inverse)
    for s in range(folds):  # driver-loop: over the splits (model structure)
        # EmpiricalCovariance.score of the held-out rows about the training mean m: with C and m' their own covariance
        # and mean, mean_i (x_i - m)'P(x_i - m) = sum(C P) + (m' - m)'P(m' - m)
        var row = terms + s * (d + 1)
        var product: List[Int] = [cov + (2 * s + 1) * dd, d, d, CLS_NONE, pr + s * dd, COV_ROWS_PRODUCT, row]
        program.stage(COV_OP_ROWS, d, product)
        var shift: List[Int] = [mean + (2 * s + 1) * d, 1, d, mean + 2 * s * d, pr + s * dd, COV_ROWS_MAHALANOBIS,
                                row + d]
        program.stage(COV_OP_ROWS, 1, shift)
        var folded: List[Int] = [row, d + 1, COV_BLOCK_ROWS, part + s * blocks]
        program.stage(COV_OP_BLOCK_SUM, blocks, folded)
        var value: List[Int] = [part + s * blocks, blocks, 1, d, e + s * d, 0, ll + 2 * s]
        program.stage(COV_OP_LOGLIK, 1, value)
    var zeros = List[Float32](length=n, fill=Float32(0))
    var sources = List[ClsBorrowed](capacity=3)
    sources.append(x)
    sources.append(ClsBorrowed(Int(zeros.unsafe_ptr()), n, 0, 0, 0, 0))
    sources.append(ClsBorrowed(Int(splits.codes.unsafe_ptr()), folds * n, 0, 0, 0, 0))
    var done = cls_borrowed_run(plan, program, sources, scope, kept)
    _ = len(zeros)  # the run read it, and the codes, through `sources`
    _ = len(splits.codes)
    var found = _Prepared()
    found.location = cov_copy_out(done.arena.f32(o.location), d)
    found.covariance = cov_copy_out(done.arena.f32(o.covariance), dd)
    found.alpha_max = Float64(done.arena.f32(top)[unsafe_offset=0])
    found.splits = cov_copy_out(done.arena.f32(cov), 2 * folds * dd)
    for s in range(folds):  # small-loop(one score a split)
        found.scores.append(done.arena.f32(ll)[unsafe_offset=2 * s])
    _ = done^
    return found^


struct _PathPoint(Movable):
    """What the splits' solves at one alpha of a long path hold between its programs: the covariances, the precisions
    and the covariances the starts were scaled from (d x d a split), the splits' INFO words (glasso_body.mojo) and
    their held-out scores."""
    var c: List[Float32]
    var pr: List[Float32]
    var keep: List[Float32]
    var info: List[Float32]
    var scores: List[Float32]

    def __init__(out self):
        self.c = List[Float32]()
        self.pr = List[Float32]()
        self.keep = List[Float32]()
        self.info = List[Float32]()
        self.scores = List[Float32]()

    def unfinished(self, s: Int) -> Bool:
        """Split s ran every sweep of its program without the gap passing tol and without failing."""
        return self.info[s * GLASSO_INFO + 1] == Float32(GLASSO_OK) and self.info[s * GLASSO_INFO + 3] == Float32(0)


def _path_point_run(plan: ClsRunPlan, splits: List[Float32], folds: Int, d: Int, alpha: Float64,
                    options: GlassoOptions, max_iter: Int, sweeps: Int, mut point: _PathPoint) raises:
    """The first program of one alpha of a long path: every split's start (from the last alpha's covariances, `point.c`;
    the first alpha from the split's own) and at most `sweeps` sweeps."""
    var dd = d * d
    var first = len(point.c) == 0
    var program = ClsProgram(False)
    var cov = cls_buffer(program, 2 * folds * dd)
    var start = cov if first else cls_buffer(program, folds * dd)
    var c = program.alloc(folds * dd)
    var pr = program.alloc(folds * dd)
    var keep = program.alloc(folds * dd)
    var scores = program.alloc(folds)
    var w = _solver(program, folds, d, options, max_iter, sweeps, 0)
    _solve_stages(program, w, folds, d, cov, 2 * dd, cov + dd, start, 2 * dd if first else dd, alpha, c, pr, keep,
                  CLS_NONE, scores)
    var sources = List[ClsBorrowed](capacity=2)
    sources.append(ClsBorrowed(Int(splits.unsafe_ptr()), 2 * folds * dd, 0, 0, 0, 0))
    if not first:
        sources.append(ClsBorrowed(Int(point.c.unsafe_ptr()), folds * dd, 0, 0, 0, 0))
    var kept = 0
    var done = cls_borrowed_run(plan, program, sources, -1, kept)
    _ = len(splits)  # the run read both through `sources`
    _ = len(point.c)
    point.c = cov_copy_out(done.arena.f32(c), folds * dd)
    point.pr = cov_copy_out(done.arena.f32(pr), folds * dd)
    point.keep = cov_copy_out(done.arena.f32(keep), folds * dd)
    point.info = cov_copy_out(done.arena.f32(w.info), folds * GLASSO_INFO)
    point.scores = cov_copy_out(done.arena.f32(scores), folds)
    _ = done^  # the copies read its arena


def _path_point_go_on(plan: ClsRunPlan, splits: List[Float32], folds: Int, d: Int, alpha: Float64,
                      options: GlassoOptions, max_iter: Int, now: Int, ran: Int, live: List[Int],
                      mut point: _PathPoint) raises:
    """`now` more sweeps of the `live` splits (those `ran` sweeps left unfinished), one problem each of one stage, from
    the covariances and precisions they reached. A finished split is not swept again: its words stay."""
    var dd = d * d
    var count = len(live)
    var program = ClsProgram(False)
    var cov = cls_buffer(program, 2 * folds * dd)
    var c_in = cls_buffer(program, folds * dd)
    var pr_in = cls_buffer(program, folds * dd)
    var keep_in = cls_buffer(program, folds * dd)
    var one = cls_scalar(program, 1.0)
    var pairs = program.alloc(2 * count * dd)
    var c = program.alloc(count * dd)
    var pr = program.alloc(count * dd)
    var keep = program.alloc(count * dd)
    var scores = program.alloc(count)
    var c_all = program.alloc(folds * dd)
    var pr_all = program.alloc(folds * dd)
    for i in range(count):  # driver-loop: over the unfinished splits (model structure)
        var s = live[i]
        _copy_stage(program, cov + 2 * s * dd, d, one, pairs + 2 * i * dd)
        _copy_stage(program, cov + (2 * s + 1) * dd, d, one, pairs + (2 * i + 1) * dd)
        _copy_stage(program, c_in + s * dd, d, one, c + i * dd)
        _copy_stage(program, pr_in + s * dd, d, one, pr + i * dd)
        _copy_stage(program, keep_in + s * dd, d, one, keep + i * dd)
    var w = _solver(program, count, d, options, max_iter, now, ran)
    _solve_stage(program, w, count, d, pairs, 2 * dd, pairs + dd, alpha, c, pr, keep, CLS_NONE, scores)
    var at = 0  # `live` ascends
    for s in range(folds):  # driver-loop: over the splits (each one's matrices, swept or not, in its place)
        if at < count and live[at] == s:
            _copy_stage(program, c + at * dd, d, one, c_all + s * dd)
            _copy_stage(program, pr + at * dd, d, one, pr_all + s * dd)
            at += 1
        else:
            _copy_stage(program, c_in + s * dd, d, one, c_all + s * dd)
            _copy_stage(program, pr_in + s * dd, d, one, pr_all + s * dd)
    var sources = List[ClsBorrowed](capacity=4)
    sources.append(ClsBorrowed(Int(splits.unsafe_ptr()), 2 * folds * dd, 0, 0, 0, 0))
    sources.append(ClsBorrowed(Int(point.c.unsafe_ptr()), folds * dd, 0, 0, 0, 0))
    sources.append(ClsBorrowed(Int(point.pr.unsafe_ptr()), folds * dd, 0, 0, 0, 0))
    sources.append(ClsBorrowed(Int(point.keep.unsafe_ptr()), folds * dd, 0, 0, 0, 0))
    var kept = 0
    var done = cls_borrowed_run(plan, program, sources, -1, kept)
    _ = len(splits)  # the run read the four through `sources`
    _ = len(point.c)
    _ = len(point.pr)
    _ = len(point.keep)
    var told = done.arena.f32(w.info)
    var scored = done.arena.f32(scores)
    for i in range(count):  # small-loop(the unfinished splits: a score and GLASSO_INFO words each)
        point.scores[live[i]] = scored[unsafe_offset=i]
        for k in range(GLASSO_INFO):
            point.info[live[i] * GLASSO_INFO + k] = told[unsafe_offset=i * GLASSO_INFO + k]
    point.c = cov_copy_out(done.arena.f32(c_all), folds * dd)
    point.pr = cov_copy_out(done.arena.f32(pr_all), folds * dd)
    _ = done^  # the copies read its arena


def _long_path_run(plan: ClsRunPlan, splits: List[Float32], folds: Int, d: Int, alphas: List[Float64],
                   options: GlassoOptions, max_iter: Int, sweeps: Int) raises -> List[Float32]:
    """`_path_run` with more than `sweeps` sweeps to a solve: an alpha's programs of at most `sweeps` each, one after
    another until every split has finished or run max_iter, then the next alpha's from the covariances they reached.
    The words are `_path_run`'s: a sweep reads nothing of the one before but the covariance and the precision, and a
    split's score is taken where its last sweep ended."""
    var found = List[Float32](capacity=len(alphas) * folds)
    var point = _PathPoint()
    for a in range(len(alphas)):  # driver-loop: over the path's alphas (model structure)
        _path_point_run(plan, splits, folds, d, alphas[a], options, max_iter, sweeps, point)
        var ran = sweeps
        while ran < max_iter:  # driver-loop: over the programs of one alpha's long solves
            var live = List[Int](capacity=folds)
            for s in range(folds):  # small-loop(the splits)
                if point.unfinished(s):
                    live.append(s)
            if len(live) == 0:
                break
            var now = min(sweeps, max_iter - ran)
            _path_point_go_on(plan, splits, folds, d, alphas[a], options, max_iter, now, ran, live, point)
            ran += now
        for s in range(folds):  # small-loop(one score a split)
            found.append(point.scores[s])
    return found^


def _path_run(plan: ClsRunPlan, splits: List[Float32], folds: Int, d: Int, alphas: List[Float64],
              options: GlassoOptions, max_iter: Int, sweeps: Int) raises -> List[Float32]:
    """scikit-learn's graphical_lasso_path of every split at once, one program: the held-out score of each alpha and
    split (alphas x folds), -inf where the solve failed; each alpha starts from the covariance the last one that did
    not fail reached (the first from the split's own). A solve of more than `sweeps` sweeps is cut (`_long_path_run`)."""
    if max_iter > sweeps:
        return _long_path_run(plan, splits, folds, d, alphas, options, max_iter, sweeps)
    var dd = d * d
    var program = ClsProgram(False)
    var cov = cls_buffer(program, 2 * folds * dd)
    var c = program.alloc(folds * dd)
    var pr = program.alloc(folds * dd)
    var keep = program.alloc(folds * dd)
    var scores = program.alloc(len(alphas) * folds)
    var w = _solver(program, folds, d, options, max_iter, max_iter, 0)
    for a in range(len(alphas)):  # driver-loop: over the path's alphas (model structure)
        _solve_stages(program, w, folds, d, cov, 2 * dd, cov + dd, cov if a == 0 else c, 2 * dd if a == 0 else dd,
                      alphas[a], c, pr, keep, CLS_NONE, scores + a * folds)
    var sources = List[ClsBorrowed](capacity=1)
    sources.append(ClsBorrowed(Int(splits.unsafe_ptr()), 2 * folds * dd, 0, 0, 0, 0))
    var kept = 0
    var done = cls_borrowed_run(plan, program, sources, -1, kept)
    _ = len(splits)  # the run read it through `sources`
    var found = cov_copy_out(done.arena.f32(scores), len(alphas) * folds)
    _ = done^
    return found^


def _logspace(first: Float64, last: Float64, count: Int) -> List[Float64]:
    """numpy.logspace(log10(first), log10(last), count); one point: the first."""
    var grid = List[Float64](capacity=count)
    var lo = identical_log64(first)
    var step = (identical_log64(last) - lo) / Float64(max(count - 1, 1))
    for i in range(count):  # small-loop(the grid's few alphas)
        if i == 0:
            grid.append(first)
        elif i == count - 1:
            grid.append(last)
        else:
            grid.append(identical_exp64(lo + identical_mul64(step, Float64(i))))
    return grid^


def _mean(scores: List[Float64], row: Int, folds: Int) -> Float64:
    var total = 0.0
    for s in range(folds):  # small-loop(one alpha's splits)
        total += scores[row * folds + s]
    return total / Float64(folds)


struct CovGlassoSearch(Movable):
    """GraphicalLassoCV's answers beside the fit: alpha_, and cv_results_ as rows of one float64 table (`rows` x
    `cols`, a column an alpha, descending, 0 last): the alphas, each split's scores, their mean, their standard
    deviation."""
    var alpha: Float64
    var rows: Int
    var cols: Int
    var table: List[Float64]

    def __init__(out self):
        self.alpha = 0.0
        self.rows = 0
        self.cols = 0
        self.table = List[Float64]()


def cov_glasso_cv_run(plan: ClsRunPlan, x: ClsBorrowed, n: Int, d: Int, assume_centered: Bool, splits: GlassoSplits,
                      given: List[Float64], n_alphas: Int, n_refinements: Int, options: GlassoOptions, scope: Int,
                      mut kept: Int, mut search: CovGlassoSearch, sweeps: Int = GLASSO_SWEEPS) raises -> CovGlassoFitted:
    """`given`: the caller's alphas (empty: a grid of n_alphas between 0.01 and 1 times the largest off-diagonal
    covariance, refined n_refinements times around its best point). Reads of the device: one for the splits'
    covariances, one a refinement (every alpha's and split's score), one for the fit. `sweeps`: the most sweeps of a
    solve one program runs (a path whose solves may take more reads once per program of each alpha)."""
    var folds = splits.folds
    var prepared = _prepare(plan, x, n, d, assume_centered, splits, scope, kept)
    var alphas: List[Float64]
    var rounds = n_refinements
    if len(given) > 0:
        alphas = given.copy()
        rounds = 1
    else:
        if prepared.alpha_max == 0.0:
            raise Error("ValueError: GraphicalLassoCV: every off-diagonal covariance is 0, so there is no grid of "
                        + "alphas between 0.01 and 1 times the largest of them; give alphas as an array")
        # np.logspace(log10(0.01 alpha_max), log10(alpha_max), n_alphas)[::-1]
        var rising = _logspace(identical_mul64(0.01, prepared.alpha_max), prepared.alpha_max, n_alphas)
        alphas = List[Float64](capacity=n_alphas)
        for i in range(n_alphas):  # small-loop(the grid's few alphas)
            alphas.append(rising[n_alphas - 1 - i])
    var path = List[Float64]()   # every alpha explored, descending
    var scores = List[Float64]()  # their scores, `folds` a row
    var best = 0
    # scikit-learn runs the path with a tenth of the sweeps
    var path_iter = Int(identical_mul64(0.1, Float64(options.max_iter)))
    for turn in range(rounds):  # driver-loop: over the grid's refinements
        var found = _path_run(plan, prepared.splits, folds, d, alphas, options, path_iter, sweeps)
        for a in range(len(alphas)):  # small-loop(the round's alphas put in their places: a stable descending sort)
            var at = len(path)
            while at > 0 and path[at - 1] < alphas[a]:
                at -= 1
            path.insert(at, alphas[a])
            for s in range(folds):  # small-loop(one alpha's splits)
                scores.insert(at * folds + s, Float64(found[a * folds + s]))
        # the largest mean score, the smallest alpha on a tie; the last alpha whose score is finite
        var top = -inf[DType.float64]()
        var last_finite = 0
        for i in range(len(path)):  # small-loop(the alphas explored)
            var mean = _mean(scores, i, folds)
            if mean > -inf[DType.float64]() and mean < inf[DType.float64]():
                last_finite = i
            if mean >= top:
                top = mean
                best = i
        if turn == rounds - 1:  # (the caller's alphas: one round)
            break
        var hi = path[best]
        var lo: Float64
        if best == len(path) - 1 and (best > 0 or len(path) == 1):
            lo = identical_mul64(0.01, path[best])
        elif best == 0 or best == last_finite:
            lo = path[best + 1]
        else:
            hi = path[best - 1]
            lo = path[best + 1]
        var refined = _logspace(hi, lo, n_alphas + 2)
        alphas = List[Float64](capacity=n_alphas)
        for i in range(n_alphas):  # small-loop(the grid's few alphas)
            alphas.append(refined[i + 1])
    search.alpha = path[best]
    # cv_results_: the alphas explored, then alpha 0 (EmpiricalCovariance)
    path.append(0.0)
    for s in range(folds):  # small-loop(one score a split)
        scores.append(Float64(prepared.scores[s]))
    var cols = len(path)
    search.cols = cols
    search.rows = folds + 3
    search.table = List[Float64](length=search.rows * cols, fill=0.0)
    for i in range(cols):  # small-loop(the alphas explored)
        var mean = _mean(scores, i, folds)
        var spread = 0.0
        search.table[i] = path[i]
        for s in range(folds):  # small-loop(one alpha's splits)
            var v = scores[i * folds + s]
            search.table[(1 + s) * cols + i] = v
            spread += identical_mul64(v - mean, v - mean)
        search.table[(folds + 1) * cols + i] = mean
        # numpy's std of a row holding an infinite score is NaN: the one quiet NaN on every machine
        search.table[(folds + 2) * cols + i] = (dsqrt64(spread / Float64(folds)) if mean > -inf[DType.float64]()
                                                else nan[DType.float64]())
    var none = 0
    var fitted = cov_glasso_fit_run(plan, ClsBorrowed(Int(prepared.covariance.unsafe_ptr()), d * d, 0, 0, 0, 0), d, d,
                                    True, True, search.alpha, options, -1, none, sweeps)
    _ = len(prepared.covariance)  # the run read it through its address
    swap(fitted.location, prepared.location)  # `prepared` stays destructible
    return fitted^
