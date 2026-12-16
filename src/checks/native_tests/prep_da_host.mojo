# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The host-column fits of LinearDiscriminantAnalysis and QuadraticDiscriminantAnalysis (moved out of
prep_discriminant.mojo by lane oracle-G5b, 2026-12-04, so checks/native_tests/oracle_classify.mojo runs the same
fits; a module with `main()` cannot be imported). Importable; no `main()`, no `test_*`.

The programs are the typed builders core/discriminant_member.mojo `_fit_lda`, `_fit_qda`, `_score`,
`_pair_decision` and `_transform` build (bindings/prep_classify_prog_run.mojo), with the public attributes read
where the door reads them (bindings/prep_classify_native_door.mojo), run by `prep_cls_host.cls_host_run`.
"""
from x_prep.prep_classify_prog_run import (
    ClsProgram, CLS_KIND_LDA, CLS_KIND_QDA, CLS_NONE,
    cls_lda_svd_program, cls_lda_cov_program, cls_qda_fit_program, cls_lda_transform_program, cls_lda_pair_program,
)
from checks.native_tests.prep_cls_host import (
    ClsAnswer, codes_words, arena_words, cls_host_run, da_host_mode, cls_scores,
)
from checks.native_tests.testsuite_cases import require

comptime DA_TOL = 1e-4  # tol, scikit-learn's default for both estimators
comptime SOLVER_SVD = 0
comptime SOLVER_LSQR = 1
comptime SOLVER_EIGEN = 2


@fieldwise_init
struct Lda(Movable):
    """A fitted LDA: the blocks the member keeps and the public reading of them."""
    var K: Int
    var coef: List[Float32]       # _coef, K x d
    var inter: List[Float32]      # _inter, K
    var pub_coef: List[Float32]   # coef_
    var pub_inter: List[Float32]  # intercept_
    var xbar: List[Float32]
    var scal: List[Float32]       # _scal_full (not 'lsqr')
    var evr: List[Float32]        # the first max-components words (not 'lsqr')
    var cov: List[Float32]        # covariance_ (empty: not stored)
    var width: Int                # transform's columns


def lda_fit(x: List[Float32], y: List[Int32], n: Int, d: Int, K: Int, solver: Int, has_shrinkage: Bool,
            shrinkage: Float64, store_covariance: Bool, priors: List[Float64], blocked: Bool) raises -> Lda:
    var program = ClsProgram(False)
    var mode = da_host_mode(blocked)
    var eigen = solver == SOLVER_EIGEN
    var o = cls_lda_svd_program(program, mode, n, d, K, DA_TOL, priors, store_covariance) if solver == SOLVER_SVD else (
        cls_lda_cov_program(program, mode, n, d, K, eigen, has_shrinkage, shrinkage, priors))
    var buffers = List[List[Float32]]()
    buffers.append(x.copy())
    buffers.append(codes_words(y))
    if eigen:
        buffers.append(List[Float32](length=n, fill=0))   # the one-class code vector
    var arena = cls_host_run(program, buffers)
    var components = min(K - 1, d)
    var rank = 0
    if solver == SOLVER_SVD:
        rank = Int(arena[o.meta + 2])
    elif eigen:
        for j in range(d):  # small-loop(oracle: the door's positive-definite refusal, feature count)
            require(arena[o.e + j] > 0, "the within-class covariance is not positive definite")
        rank = d
    var e = List[Float32]()
    var pub_coef = arena_words(arena, o.cd, d) if K == 2 else arena_words(arena, o.coef, K * d)
    var pub_inter = arena_words(arena, o.ci, 1) if K == 2 else arena_words(arena, o.inter, K)
    var scal = arena_words(arena, o.scal, d * d) if o.scal != CLS_NONE else e.copy()
    var evr = arena_words(arena, o.evr, components) if o.evr != CLS_NONE else e.copy()
    var cov = arena_words(arena, o.sw, d * d) if o.sw != CLS_NONE else e.copy()
    return Lda(K, arena_words(arena, o.coef, K * d), arena_words(arena, o.inter, K), pub_coef^, pub_inter^,
        arena_words(arena, o.xbar, d), scal^, evr^, cov^, min(components, rank))


def lda_transform(m: Lda, xh: List[Float32], n: Int, d: Int, eigen: Bool) raises -> List[Float32]:
    var program = ClsProgram(False)
    var dst = cls_lda_transform_program(program, n, d, m.width, eigen)
    var buffers = List[List[Float32]]()
    buffers.append(xh.copy())
    buffers.append(m.xbar.copy())
    buffers.append(m.scal.copy())
    var arena = cls_host_run(program, buffers)
    return arena_words(arena, dst, n * m.width)


def lda_decision(m: Lda, xh: List[Float32], n: Int, d: Int) raises -> List[Float32]:
    var program = ClsProgram(False)
    var dst = cls_lda_pair_program(program, n, d)
    var buffers = List[List[Float32]]()
    buffers.append(xh.copy())
    buffers.append(m.pub_coef.copy())
    buffers.append(m.pub_inter.copy())
    var arena = cls_host_run(program, buffers)
    return arena_words(arena, dst, n)


def lda_scores(m: Lda, xh: List[Float32], n: Int, d: Int) raises -> ClsAnswer:
    var records = List[List[Float32]]()
    records.append(m.coef.copy())
    records.append(m.inter.copy())
    return cls_scores(CLS_KIND_LDA, xh, n, d, m.K, records^, False, 0.0, False)


@fieldwise_init
struct Qda(Movable):
    var K: Int
    var mean: List[Float32]
    var rot: List[Float32]
    var logc: List[Float32]
    var scalings: List[Float32]
    var cov: List[Float32]


def qda_fit(x: List[Float32], y: List[Int32], n: Int, d: Int, K: Int, eigen: Bool, reg_param: Float64,
            has_shrinkage: Bool, shrinkage: Float64, store_covariance: Bool, priors: List[Float64],
            blocked: Bool) raises -> Qda:
    var program = ClsProgram(False)
    var o = cls_qda_fit_program(program, da_host_mode(blocked), n, d, K, eigen, reg_param, has_shrinkage, shrinkage,
        priors, store_covariance)
    var buffers = List[List[Float32]]()
    buffers.append(x.copy())
    buffers.append(codes_words(y))
    var arena = cls_host_run(program, buffers)
    for k in range(K):  # small-loop(oracle: the door's count and rank refusals, class count)
        require(arena[o.cnt + k] >= 2, "a class has one sample")
        for j in range(d):  # small-loop(oracle: one class's scalings)
            require(Float64(arena[o.s2 + k * d + j]) > DA_TOL, "class code " + String(k) + " is not full rank")
    var cov = arena_words(arena, o.keep, K * d * d) if o.keep != CLS_NONE else List[Float32]()
    return Qda(K, arena_words(arena, o.mean, K * d), arena_words(arena, o.rot, K * d * d),
        arena_words(arena, o.logc, K), arena_words(arena, o.s2, K * d), cov^)


def qda_scores(m: Qda, xh: List[Float32], n: Int, d: Int, pair: Bool) raises -> ClsAnswer:
    var records = List[List[Float32]]()
    records.append(m.mean.copy())
    records.append(m.rot.copy())
    records.append(m.logc.copy())
    return cls_scores(CLS_KIND_QDA, xh, n, d, m.K, records^, False, 0.0, pair)
