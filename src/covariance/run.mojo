# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the covariance family (lane new-finance, 2026-12-06): EmpiricalCovariance, ShrunkCovariance, LedoitWolf
and OAS (scikit-learn `sklearn.covariance`), and the functions empirical_covariance, shrunk_covariance, ledoit_wolf,
ledoit_wolf_shrinkage, oas and log_likelihood, as x_prep PROGRAMS (core/prep_classify_prog_run.mojo `ClsProgram`)
run by `cls_borrowed_run` on the x_prep transport of the caller's column: the program model the discriminant
analysis estimators use (core/discriminant_member.mojo), so the same units, arena, device route, resident cache and
round-robin eigensolver serve both families. Two callers: the member (core/covariance_member.mojo) and the function
entry (covariance/fn_entry.mojo). Python-free; no GPU import (the transport entry runs the program on its column).

WHAT IS REUSED, unchanged (file:line of the stage builders):
  * location_: the one-class statistics (`cls_da_stats`, core/prep_classify_prog_run.mojo:1089; x_prep op 16) over
    a code vector of n zero words, the form LinearDiscriminantAnalysis' eigen solver uses for its total covariance
    (core/prep_classify_prog_run.mojo:1372-1377);
  * the empirical covariance (divisor n, scikit-learn's `np.cov(X.T, bias=1)` / `X.T @ X / n`): the class
    covariance (`cls_qda_cov`, :1133; x_prep op 40 `qda_cov_unit`, blocked under the image's Gram words) about the
    location (zeros under `assume_centered`);
  * the precision (scipy's `pinvh`): a copy (op 82, as :1389-1392), the symmetric eigendecomposition (op 18) and
    its pseudo-inverse (op 83 mode 0, as :1403-1404);
  * error_norm's difference: op 82 with weights (1, -1) over the two matrices laid end to end;
  * the column sums of squares: op 71 `sqsum_cols_unit`.
WHAT IS NEW: x_prep ops 142-147 (covariance/units.mojo): the row terms (Ledoit-Wolf's |z|^4, Mahalanobis), the
blocked row fold, the shrinkage of every estimator, its application, the log-likelihood and error_norm's value.

BITS: the image's mode words (core/discriminant_member.mojo DA_MODE_*) lay the statistics and the covariance out
as the discriminant programs do on the same column; every new unit folds in a fixed order (covariance/units.mojo
THE FOLD ORDER). The same program on the host column and on every vendor gives the same words in `identical`.
`fast`: the same programs, run by the fast image's transport (its relaxed statistics and eigensolver); nothing
faster is obvious for d x d work of this size (the cost is the n d^2 covariance pass, already blocked).

`block_size` (LedoitWolf, ledoit_wolf, ledoit_wolf_shrinkage): scikit-learn splits the d x d sums of beta_ and
delta_ into blocks of that many features ONLY to bound its memory; the value is the same sum. Here beta_ is a fold
over rows (one word per row) and delta_ over the covariance's columns, so no d x d block is formed: the parameter
is accepted and checked (an int >= 1) and changes nothing, as the docstrings say.

Cost: per fit one program (X read for the statistics and the covariance, once more for Ledoit-Wolf's row terms;
one d x d eigendecomposition for the precision); per query one program over the query's rows. The program builder
is serial by nature (a handful of stage records).
"""
from std.memory import unsafe_memcpy
from x_prep.prep_classify_prog_run import (
    ClsProgram, ClsBorrowed, ClsBorrowedDone, ClsRunPlan, ClsDaMode, CLS_NONE, cls_buffer, cls_scalar,
    cls_da_stats, cls_qda_cov, CLS_OP_EIGH, CLS_OP_SYM_FN, CLS_OP_DA_POOL,
)
# the program run: the prep stack's (seam 502, once per program run; lane untangle2-map)
from x_prep.cls_run_seam import cls_borrowed_run
from naive_bayes.da_mode_words import DA_MODE_STATS_BLOCKED, DA_MODE_CLASS_ONEPASS, DA_MODE_GRAM  # lane untangle3: the leaf (O8)
from covariance.words import (
    COV_OP_ROWS, COV_OP_BLOCK_SUM, COV_OP_SHRINK, COV_OP_SHRINK_APPLY, COV_OP_LOGLIK, COV_OP_ERROR,
    COV_ROWS_FOURTH, COV_ROWS_MAHALANOBIS, COV_KIND_EMPIRICAL, COV_KIND_SHRUNK, COV_KIND_LEDOIT_WOLF, COV_KIND_OAS,
    COV_BLOCK_ROWS, COV_NORM_SPECTRAL,
)
from covariance.units import COV_ROWS_PRODUCT

#: x_prep op 71 (`sqsum_cols_unit`: the column sums of squares; x_prep/units.mojo)
comptime COV_X_OP_SQSUM = 71

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


@always_inline
def cov_mode() -> ClsDaMode:
    """The image's mode words (core/discriminant_member.mojo DA_MODE_*: this binary's compile-time switches), so the
    statistics and the covariance are laid out as the discriminant programs lay them out on this column."""
    return ClsDaMode(DA_MODE_STATS_BLOCKED, DA_MODE_CLASS_ONEPASS, DA_MODE_GRAM)


@always_inline
def cov_blocks(count: Int) -> Int:
    """The COV_BLOCK_SUM blocks of `count` rows (at least one)."""
    return max(1, (count + COV_BLOCK_ROWS - 1) // COV_BLOCK_ROWS)


def cov_copy_out(source: _F32P, count: Int) -> List[Float32]:
    """`count` float32 words out of a run's arena into a list the caller owns."""
    var words = List[Float32](unsafe_uninit_length=max(count, 0))  # unfilled: every word is copied below
    if count > 0:
        unsafe_memcpy(dest=words.unsafe_ptr(), src=source, count=count)
    return words^


@fieldwise_init
struct CovFitProgram(ImplicitlyCopyable, Movable):
    """The arena offsets a fit program answers at (CLS_NONE: not produced): the location (d), the covariance_
    (d x d), the precision (d x d) and the covariance's eigenvalues (d, descending: the score's log-determinant),
    the info words [lambda, mu, 1 - lambda, lambda mu]."""
    var location: Int
    var covariance: Int
    var precision: Int
    var eigenvalues: Int
    var info: Int


def cov_fit_program(mut program: ClsProgram, n: Int, d: Int, kind: Int, assume_centered: Bool,
                    shrinkage: Float64, precision: Bool) -> CovFitProgram:
    """The fit of estimator `kind` (COV_KIND_*). Buffer records, in order: X (n x d float32, row-major), n zero
    float32 words (the one-class code vector). `precision`: also stage `pinvh` (an estimator's precision_; the
    functions ask none)."""
    var mode = cov_mode()
    var xo = cls_buffer(program, n * d)
    var y0 = cls_buffer(program, n)
    var c1 = program.alloc(1)
    var m1 = program.alloc(d)
    cls_da_stats(program, mode, xo, n, d, y0, 1, c1, m1, CLS_NONE, CLS_NONE, -2)
    var loc = m1
    if assume_centered:
        loc = program.put_list(List[Float64](length=d, fill=0.0))
    var cov = program.alloc(d * d)
    cls_qda_cov(program, mode, xo, n, d, y0, 1, loc, c1, cov)
    var shrunk = cov
    var info = CLS_NONE
    if kind != COV_KIND_EMPIRICAL:
        var part = CLS_NONE
        var nb = 0
        var rowsq = CLS_NONE
        if kind == COV_KIND_LEDOIT_WOLF:
            var fourth = program.work(n)
            var rows_words: List[Int] = [xo, n, d, loc, CLS_NONE, COV_ROWS_FOURTH, fourth]
            program.stage(COV_OP_ROWS, n, rows_words)
            nb = cov_blocks(n)
            part = program.alloc(nb)
            var sum_words: List[Int] = [fourth, n, COV_BLOCK_ROWS, part]
            program.stage(COV_OP_BLOCK_SUM, nb, sum_words)
        if kind == COV_KIND_LEDOIT_WOLF or kind == COV_KIND_OAS:
            rowsq = program.alloc(d)
            var sq_words: List[Int] = [cov, d, d, rowsq]
            program.stage(COV_X_OP_SQSUM, d, sq_words)
        var shr = CLS_NONE
        if kind == COV_KIND_SHRUNK:
            shr = cls_scalar(program, shrinkage)
        info = program.alloc(4)
        var shrink_words: List[Int] = [cov, d, n, part, nb, rowsq, kind, shr, info]
        program.stage(COV_OP_SHRINK, 1, shrink_words)
        shrunk = program.alloc(d * d)
        var apply_words: List[Int] = [cov, d, info, shrunk]
        program.stage(COV_OP_SHRINK_APPLY, d * d, apply_words)
    var prec = CLS_NONE
    var e = CLS_NONE
    if precision:
        var one = cls_scalar(program, 1.0)
        var copy = program.alloc(d * d)
        var copy_words: List[Int] = [shrunk, 1, d, one, copy, CLS_NONE, CLS_NONE]
        program.stage(CLS_OP_DA_POOL, d * d, copy_words)
        e = program.alloc(d)
        var v = program.alloc(d * d)
        var eigh: List[Int] = [copy, d, 0, e, v]
        program.stage(CLS_OP_EIGH, 1, eigh)
        prec = program.alloc(d * d)
        var inverse: List[Int] = [e, v, d, 0, prec]
        program.stage(CLS_OP_SYM_FN, d * d, inverse)
    return CovFitProgram(loc, shrunk, prec, e, info)


struct CovFitted(Movable):
    """A fit's results, owned: location_ (d), covariance_ (d x d), precision_ (d x d; empty when not asked), the
    covariance's eigenvalues (d; empty likewise) and shrinkage_ (0 for the empirical covariance)."""
    var location: List[Float32]
    var covariance: List[Float32]
    var precision: List[Float32]
    var eigenvalues: List[Float32]
    var shrinkage: Float64

    def __init__(out self):
        self.location = List[Float32]()
        self.covariance = List[Float32]()
        self.precision = List[Float32]()
        self.eigenvalues = List[Float32]()
        self.shrinkage = 0.0


def cov_fit_run(plan: ClsRunPlan, x: ClsBorrowed, n: Int, d: Int, kind: Int, assume_centered: Bool,
                shrinkage: Float64, precision: Bool, scope: Int, mut kept: Int) raises -> CovFitted:
    """One fit program over the caller's X (`x`: n x d float32 host words, a member's view with its pin), its
    results copied out of the arena. THE PIN RULE (core/member_abi.mojo): `kept` is written by the run."""
    var program = ClsProgram(False)
    var o = cov_fit_program(program, n, d, kind, assume_centered, shrinkage, precision)
    var zeros = List[Float32](length=n, fill=Float32(0))
    var sources = List[ClsBorrowed](capacity=2)
    sources.append(x)
    sources.append(ClsBorrowed(Int(zeros.unsafe_ptr()), n, 0, 0, 0, 0))
    var done = cls_borrowed_run(plan, program, sources, scope, kept)
    _ = len(zeros)  # the run read it through `sources`: named after the run (AGENTS.md part 6)
    var fitted = CovFitted()
    fitted.location = cov_copy_out(done.arena.f32(o.location), d)
    fitted.covariance = cov_copy_out(done.arena.f32(o.covariance), d * d)
    if o.precision != CLS_NONE:
        fitted.precision = cov_copy_out(done.arena.f32(o.precision), d * d)
        fitted.eigenvalues = cov_copy_out(done.arena.f32(o.eigenvalues), d)
    if o.info != CLS_NONE:
        fitted.shrinkage = Float64(done.arena.f32(o.info)[0])
    _ = done^  # the copies read its arena: named after them (freed at the last named use)
    return fitted^


def cov_mahalanobis_run(plan: ClsRunPlan, x: ClsBorrowed, n: Int, d: Int, location: Int, precision: Int,
                        dst: Int, scope: Int, mut kept: Int) raises:
    """`mahalanobis(X)`: the n squared distances of X's rows from `location` (d float32 words at that address) under
    `precision` (d x d), written as float32 at `dst`."""
    var program = ClsProgram(False)
    var xo = cls_buffer(program, n * d)
    var lo = cls_buffer(program, d)
    var po = cls_buffer(program, d * d)
    var dist = program.alloc(n)
    var rows_words: List[Int] = [xo, n, d, lo, po, COV_ROWS_MAHALANOBIS, dist]
    program.stage(COV_OP_ROWS, n, rows_words)
    var sources = List[ClsBorrowed](capacity=3)
    sources.append(x)
    sources.append(ClsBorrowed(location, d, 0, 0, 0, 0))
    sources.append(ClsBorrowed(precision, d * d, 0, 0, 0, 0))
    var done = cls_borrowed_run(plan, program, sources, scope, kept)
    unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=done.arena.f32(dist), count=n)
    _ = done^


def cov_score_run(plan: ClsRunPlan, x: ClsBorrowed, n: Int, d: Int, location: Int, precision: Int,
                  eigenvalues: Int, scope: Int, mut kept: Int) raises -> Float64:
    """`score(X_test)`: scikit-learn's `log_likelihood(empirical_covariance(X_test - location_,
    assume_centered=True), precision_)`, its first term the mean of the rows' squared Mahalanobis distances
    (sum_ab C_ab P_ab = (1/n) sum_i (x_i - m)' P (x_i - m)); the log-determinant from the fitted covariance's d
    eigenvalues at `eigenvalues` (precision_ is their pinvh)."""
    var program = ClsProgram(False)
    var xo = cls_buffer(program, n * d)
    var lo = cls_buffer(program, d)
    var po = cls_buffer(program, d * d)
    var eo = cls_buffer(program, d)
    var dist = program.work(n)
    var rows_words: List[Int] = [xo, n, d, lo, po, COV_ROWS_MAHALANOBIS, dist]
    program.stage(COV_OP_ROWS, n, rows_words)
    var nb = cov_blocks(n)
    var part = program.alloc(nb)
    var sum_words: List[Int] = [dist, n, COV_BLOCK_ROWS, part]
    program.stage(COV_OP_BLOCK_SUM, nb, sum_words)
    var out = program.alloc(2)
    var ll_words: List[Int] = [part, nb, n, d, eo, 0, out]
    program.stage(COV_OP_LOGLIK, 1, ll_words)
    var sources = List[ClsBorrowed](capacity=4)
    sources.append(x)
    sources.append(ClsBorrowed(location, d, 0, 0, 0, 0))
    sources.append(ClsBorrowed(precision, d * d, 0, 0, 0, 0))
    sources.append(ClsBorrowed(eigenvalues, d, 0, 0, 0, 0))
    var done = cls_borrowed_run(plan, program, sources, scope, kept)
    var value = Float64(done.arena.f32(out)[0])
    _ = done^
    return value


def cov_error_norm_run(plan: ClsRunPlan, comp: Int, covariance: Int, d: Int, norm: Int, scaling: Bool,
                       squared: Bool) raises -> Float64:
    """`error_norm(comp_cov, norm, scaling, squared)` of the d x d float32 matrices at `comp` and `covariance`."""
    var program = ClsProgram(False)
    var co = cls_buffer(program, d * d)
    var vo = cls_buffer(program, d * d)  # laid right after `co`: the two matrices end to end for op 82
    _ = vo
    var pm: List[Float64] = [1.0, -1.0]
    var w = program.put_list(pm)
    var diff = program.alloc(d * d)
    var diff_words: List[Int] = [co, 2, d, w, diff, CLS_NONE, CLS_NONE]
    program.stage(CLS_OP_DA_POOL, d * d, diff_words)
    var v = CLS_NONE
    if norm == COV_NORM_SPECTRAL:
        v = program.alloc(d)
        var vecs = program.alloc(d * d)
        var eigh: List[Int] = [diff, d, 0, v, vecs]
        program.stage(CLS_OP_EIGH, 1, eigh)
    else:
        v = program.alloc(d)
        var sq_words: List[Int] = [diff, d, d, v]
        program.stage(COV_X_OP_SQSUM, d, sq_words)
    var out = program.alloc(1)
    var err_words: List[Int] = [v, d, norm, 1 if scaling else 0, 1 if squared else 0, out]
    program.stage(COV_OP_ERROR, 1, err_words)
    var sources = List[ClsBorrowed](capacity=2)
    sources.append(ClsBorrowed(comp, d * d, 0, 0, 0, 0))
    sources.append(ClsBorrowed(covariance, d * d, 0, 0, 0, 0))
    var kept = 0
    var done = cls_borrowed_run(plan, program, sources, -1, kept)
    var value = Float64(done.arena.f32(out)[0])
    _ = done^
    return value


def cov_shrunk_run(plan: ClsRunPlan, covariances: Int, batch: Int, d: Int, shrinkage: Float64, dst: Int) raises:
    """`shrunk_covariance(emp_cov, shrinkage)` of `batch` d x d float32 matrices at `covariances` (each its own mu),
    written as float32 at `dst`."""
    var program = ClsProgram(False)
    var co = cls_buffer(program, batch * d * d)
    var shr = cls_scalar(program, shrinkage)
    var info = program.alloc(4 * batch)
    var shrink_words: List[Int] = [co, d, 1, CLS_NONE, 0, CLS_NONE, COV_KIND_SHRUNK, shr, info]
    program.stage(COV_OP_SHRINK, batch, shrink_words)
    var out = program.alloc(batch * d * d)
    var apply_words: List[Int] = [co, d, info, out]
    program.stage(COV_OP_SHRINK_APPLY, batch * d * d, apply_words)
    var sources = List[ClsBorrowed](capacity=1)
    sources.append(ClsBorrowed(covariances, batch * d * d, 0, 0, 0, 0))
    var kept = 0
    var done = cls_borrowed_run(plan, program, sources, -1, kept)
    unsafe_memcpy(dest=_F32P(unsafe_from_address=dst), src=done.arena.f32(out), count=batch * d * d)
    _ = done^


def cov_loglik_run(plan: ClsRunPlan, emp_cov: Int, precision: Int, d: Int) raises -> Float64:
    """`log_likelihood(emp_cov, precision)` of two d x d float32 matrices: sum(emp_cov * precision) row by row,
    fast_logdet(precision) from its own eigenvalues (numpy's slogdet rule)."""
    var program = ClsProgram(False)
    var co = cls_buffer(program, d * d)
    var po = cls_buffer(program, d * d)
    var rowp = program.alloc(d)
    var rows_words: List[Int] = [co, d, d, CLS_NONE, po, COV_ROWS_PRODUCT, rowp]
    program.stage(COV_OP_ROWS, d, rows_words)
    var nb = cov_blocks(d)
    var part = program.alloc(nb)
    var sum_words: List[Int] = [rowp, d, COV_BLOCK_ROWS, part]
    program.stage(COV_OP_BLOCK_SUM, nb, sum_words)
    var one = cls_scalar(program, 1.0)
    var copy = program.alloc(d * d)
    var copy_words: List[Int] = [po, 1, d, one, copy, CLS_NONE, CLS_NONE]
    program.stage(CLS_OP_DA_POOL, d * d, copy_words)
    var e = program.alloc(d)
    var v = program.alloc(d * d)
    var eigh: List[Int] = [copy, d, 0, e, v]
    program.stage(CLS_OP_EIGH, 1, eigh)
    var out = program.alloc(2)
    var ll_words: List[Int] = [part, nb, 1, d, e, 1, out]
    program.stage(COV_OP_LOGLIK, 1, ll_words)
    var sources = List[ClsBorrowed](capacity=2)
    sources.append(ClsBorrowed(emp_cov, d * d, 0, 0, 0, 0))
    sources.append(ClsBorrowed(precision, d * d, 0, 0, 0, 0))
    var kept = 0
    var done = cls_borrowed_run(plan, program, sources, -1, kept)
    var value = Float64(done.arena.f32(out)[0])
    _ = done^
    return value
