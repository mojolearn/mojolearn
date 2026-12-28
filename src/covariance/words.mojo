# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The covariance family's words (lane new-finance, 2026-12-06): its x_prep op ids, its estimator kinds, its
function table's operations and request layouts. No GPU import, no Python: read by the units (x_prep image), the
programs (covariance/run.mojo), the member (core/covariance_member.mojo) and the function entry
(covariance/fn_entry.mojo).

THE x_prep OPS (x_prep/units.mojo `run_unit`; ids 142-147 were empty since x_prep/calib.mojo was deleted, the
TOMBSTONE there): every one a unit of covariance/units.mojo, the same function on the host column and on every
device.

    142 COV_ROWS          t = row: its Ledoit-Wolf term or its squared Mahalanobis distance
    143 COV_BLOCK_SUM     t = block of rows: the block's sum, rows ascending
    144 COV_SHRINK        t = matrix: the shrinkage and mu of one covariance (folds the blocks, the row sums of C^2)
    145 COV_SHRINK_APPLY  t = entry of a batch of matrices: (1 - lambda) C + lambda mu I
    146 COV_LOGLIK        t = 0: the Gaussian log-likelihood from the distances' blocks and the eigenvalues
    147 COV_ERROR         t = 0: error_norm's value from the difference's row sums or eigenvalues

and the graphical lasso's (lane w734), units of covariance/glasso_body.mojo:

    148 COV_GLASSO_START  t = entry of a batch of matrices: the solve's scaled starting covariance
    149 COV_GLASSO        t = problem: one graphical lasso (a device runs one block of threads a problem)
    150 COV_ABSMAX        t = row: its largest |word|
"""

comptime COV_OP_ROWS = 142
comptime COV_OP_BLOCK_SUM = 143
comptime COV_OP_SHRINK = 144
comptime COV_OP_SHRINK_APPLY = 145
comptime COV_OP_LOGLIK = 146
comptime COV_OP_ERROR = 147
comptime COV_OP_GLASSO_START = 148
comptime COV_OP_GLASSO = 149
comptime COV_OP_ABSMAX = 150
#: The first id past the family's ops (x_prep/units.mojo N_OPS is at least this).
comptime COV_OPS_END = 151

#: COV_ROWS modes
comptime COV_ROWS_FOURTH = 0
comptime COV_ROWS_MAHALANOBIS = 1

#: The estimator kinds (NEW word 0 of the member; the `kind` int of the function table's FIT).
comptime COV_KIND_EMPIRICAL = 0
comptime COV_KIND_SHRUNK = 1
comptime COV_KIND_LEDOIT_WOLF = 2
comptime COV_KIND_OAS = 3
#: The kinds of the function table's FIT and of `cov_shrink_unit` (a covariance shrunk in closed form).
comptime COV_KINDS = 4
#: The member's kinds past them (lane w734): the graphical lasso, fitted by covariance/glasso_run.mojo.
comptime COV_KIND_GLASSO = 4
comptime COV_KIND_GLASSO_CV = 5
comptime COV_MEMBER_KINDS = 6

#: Rows one COV_BLOCK_SUM unit folds (a function of nothing but this constant: the fold order is the same on every
#: column and for every row count, rows ascending inside a block, blocks ascending after).
comptime COV_BLOCK_ROWS = 1024

#: error_norm's `norm`
comptime COV_NORM_FROBENIUS = 0
comptime COV_NORM_SPECTRAL = 1


def cov_kind_name(kind: Int) -> String:
    """The scikit-learn class name of a kind (the refusal words)."""
    if kind == COV_KIND_SHRUNK:
        return String("ShrunkCovariance")
    if kind == COV_KIND_LEDOIT_WOLF:
        return String("LedoitWolf")
    if kind == COV_KIND_OAS:
        return String("OAS")
    if kind == COV_KIND_GLASSO:
        return String("GraphicalLasso")
    if kind == COV_KIND_GLASSO_CV:
        return String("GraphicalLassoCV")
    return String("EmpiricalCovariance")


# ------------------------------------------------------------------------------------------- the function table
#: "mojolearn.covariance.v1": the typed function entry (covariance/fn_entry.mojo) of the public functions
#: empirical_covariance, shrunk_covariance, ledoit_wolf, ledoit_wolf_shrinkage, oas and log_likelihood.
comptime COVARIANCE_FN_ABI = "mojolearn.covariance.v1"

comptime COV_FN_FIT = 0          # X -> covariance, location, shrinkage (empirical_covariance, ledoit_wolf, oas, ...)
comptime COV_FN_SHRUNK = 1       # a batch of covariances -> shrunk_covariance
comptime COV_FN_LOGLIK = 2       # emp_cov, precision -> log_likelihood
comptime COVARIANCE_FN_OPERATION_COUNT = 3

#: THE REQUEST of every operation (descriptor layout; all words borrowed until return):
#:   addresses (COVARIANCE_FN_ADDRESSES):
#:     0 the input matrix: X (n x d float32) for FIT; the covariances (batch x d x d) for SHRUNK; emp_cov (d x d)
#:       for LOGLIK
#:     1 the second input: precision (d x d float32) for LOGLIK; not read otherwise (0)
#:     2 the matrix out (d x d float32; batch x d x d for SHRUNK; 0: not written, ledoit_wolf_shrinkage)
#:     3 the scalar out: one float64, the shrinkage (FIT) or the log-likelihood (LOGLIK); 0: not written
#:   ints (COVARIANCE_FN_INTS): 0 n (rows of X; the batch for SHRUNK; 1 for LOGLIK), 1 d, 2 kind (COV_KIND_*; FIT only),
#:     3 assume_centered (0 / 1), 4 block_size (accepted for scikit-learn's signature; see covariance/run.mojo),
#:     5 6 the dtype words of the matrices at addresses 0 and 1 (lane w911: read for their device bit alone,
#:     core/device_write.mojo: a matrix lent where it lies on the device), 7 1 when the function answers the matrix of
#:     address 2 (lane w928: lent its input and given no buffer, it stays on the device; 0 ledoit_wolf_shrinkage)
#:   floats (COVARIANCE_FN_FLOATS): 0 shrinkage (SHRUNK, and FIT of COV_KIND_SHRUNK)
comptime COVARIANCE_FN_ADDRESSES = 4
comptime COVARIANCE_FN_INTS = 8
comptime COVARIANCE_FN_FLOATS = 1


# ------------------------------------------------------------------------------------------- error_norm (one body)
# lane w520-s3a (2026-12-20): moved here unchanged from covariance/run.mojo (which imports it back), so that every
# member with a covariance_ runs ONE body for scikit-learn's EmpiricalCovariance.error_norm: the covariance members
# (covariance/covariance_member.mojo) and MinCovDet / EllipticEnvelope (decomposition/xdecomp_member.mojo), whose
# family may import this leaf but not covariance/run.mojo. A typed call through the x_prep program entry the caller's
# route holds (`plan`); imports only the floor and leaves (x_prep's program words and its run seam).
from x_prep.prep_classify_prog_run import ClsProgram, ClsBorrowed, ClsRunPlan, CLS_NONE, cls_buffer, CLS_OP_EIGH
from x_prep.prep_classify_prog_run import CLS_OP_DA_POOL
from x_prep.cls_run_seam import cls_borrowed_run

#: x_prep op 71 (`sqsum_cols_unit`: the column sums of squares; x_prep/units.mojo)
comptime COV_X_OP_SQSUM = 71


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
    var value = Float64(done.arena.f32(out)[unsafe_offset=0])
    _ = done^
    return value
