# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed host solver bodies moved word for word from bindings/_mojolearn_solver_host.mojo."""
from core.hostptr import f32_ptr, i32_ptr, read_f32
from checks.kernel_matrix import (
    COLUMN_CPU,
    TARGET_COLUMN,
    column_name,
)
from checks.numerics import GLOBAL_NUMERIC_MODE, ftz
from gemm.host.identical_gemm import (
    GEMM_ORACLE_HOST_SABOTAGE,
    OP_TN,
    gemm_oracle,
)
from solver.host.cd_oracle import CdOracleResult, cd_oracle_fit, cd_oracle_fit_weighted
from solver.impl.cd_gram_rule import CD_PRECOMPUTE_AUTO, cd_idn_gram_shape
from std.os import getenv


# `linkage_fit_host_into` moved whole to hierarchy/linkage_fit_host_impl.mojo
# (lane binding-split-1, 2026-11-28).


def cd_predict_host_into(
    x_address: Int, coef_address: Int, op: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int, n_cols: Int, intercept: Float32,
) raises:
    # `cd_predict_host`'s guard, then `cd_predict`'s, in their words.
    if n_rows < 1 or n_cols < 1:
        raise Error(
            "cd_predict_host needs n_rows and n_cols >= 1: got "
            + String(n_rows) + ", " + String(n_cols)
        )
    if n_cols <= 0:
        raise Error(
            "Parameter n_cols: number of columns cannot be less than one"
        )
    # A prediction takes any row count >= 1 (scikit-learn predicts one
    # row); cuML's two-row floor belongs to the fit (cdFit), not cdPredict.
    var x = read_f32(x_address, n_rows * n_cols)
    var coef = read_f32(coef_address, n_cols)
    # `identical_gemm(ctx, pred, x, coef, n_rows, 1, n_cols, OP_TN)`:
    # A is k x m row-major (the column-major design read as
    # n_cols x n_rows), B is k x 1.
    var pred = gemm_oracle(x, coef, OP_TN, n_rows, 1, n_cols)
    for i in range(n_rows):
        var v = pred[i]
        if intercept != Float32(0.0):
            v = ftz(v + intercept)
        op[i] = v


def cd_fit_host_into(
    x_address: Int, y_address: Int, sw_address: Int,
    cp: MutPointer[Float32, MutUntrackedOrigin], ip: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int, n_cols: Int, fit_intercept: Bool, epochs: Int, alpha: Float32, l1_ratio: Float32,
    tol: Float32, shuffle: Bool, has_sw: Bool, row_major: Bool, positive: Bool = False,
    precompute: Int = CD_PRECOMPUTE_AUTO, warm: Bool = False,
) raises -> Int:
    var n_iter = 0
    # `cd_fit_host`'s guards, then `cd_fit_traced`'s, in their order and
    # words, before anything is read.
    if n_rows < 1 or n_cols < 1:
        raise Error(
            "cd_fit_host needs n_rows and n_cols >= 1: got "
            + String(n_rows) + ", " + String(n_cols)
        )
    if epochs < 0:
        raise Error(
            "cd_fit_host: max_iter cannot be negative, got " + String(epochs)
        )
    if n_cols <= 0:
        raise Error(
            "Parameter n_cols: number of columns cannot be less than one"
        )
    if n_rows <= 1:
        raise Error("Parameter n_rows: number of rows cannot be less than two")
    if shuffle:
        raise Error(
            "Parameter shuffle: REFUSED BY NAME (cuML selection='random')."
            " A random coordinate order would not give the same result on"
            " every machine; only the cyclic order (shuffle=False,"
            " selection='cyclic') is implemented, so pass shuffle=False."
        )
    if alpha < Float32(0.0):
        raise Error("Expected alpha >= 0, got " + String(alpha))
    if l1_ratio < Float32(0.0) or l1_ratio > Float32(1.0):
        raise Error(
            "Expected 0.0 <= l1_ratio <= 1.0, got " + String(l1_ratio)
        )
    if alpha != alpha or alpha - alpha != Float32(0.0):
        raise Error(
            "Parameter alpha: must be a finite number, got " + String(alpha)
        )
    if l1_ratio != l1_ratio:
        raise Error("Parameter l1_ratio: must not be NaN")
    if tol != tol:
        raise Error("Parameter tol: must not be NaN")
    var x = read_f32(x_address, n_rows * n_cols)
    if row_major:
        # C-order in, the oracle's column-major layout out: a copy of
        # the same float32 words, no arithmetic.
        var xc = x.copy()
        for i in range(n_rows):
            for j in range(n_cols):
                xc[j * n_rows + i] = x[i * n_cols + j]
        x = xc^
    var y = read_f32(y_address, n_rows)
    # THE ONE CALL THAT COMPUTES ANYTHING. `coef` starts at zero inside
    # the oracle, as `cd_fit_host` zeroes it on the device (or, under `warm`, at the caller's words, as
    # `cd_fit_host` uploads them).
    # lane/fam-linear: the device's rule (solver/impl/cd_gram_rule.mojo):
    # the Gram sweeps for the shapes the device takes them, the row
    # sweeps under a trace, as `cd_fit_traced` keeps them.
    # lane w643b / w643a: `precompute` (False never, True always, 'auto' the work rule) by the same one rule
    var gram = cd_idn_gram_shape(n_rows, n_cols, precompute) and String(getenv("MOJOLEARN_IDENTITY_TRACE")) == ""
    # lane w659 (warm_start=True): the oracle starts from the words at `cp` (the member's previous coefficients,
    # read once inside before anything is written there); a cold fit passes 0 and starts from zero
    var start = Int(cp) if warm else 0
    var out: CdOracleResult
    if has_sw:
        # lane sk-kernels: the weighted fit (solver/impl/cd_weighted.mojo)
        var w = read_f32(sw_address, n_rows)
        out = cd_oracle_fit_weighted(
            x, y, w, n_rows, n_cols, fit_intercept, epochs, alpha,
            l1_ratio, tol, gram, positive, start,
        )
    else:
        # lane w643: `positive` (scikit-learn's positive=True), the device's rule on the host column
        out = cd_oracle_fit(
            x, y, n_rows, n_cols, fit_intercept, epochs, alpha, l1_ratio, tol, True, False, gram, positive, start
        )
    if len(out.coef) != n_cols:
        raise Error("cd_fit: the host oracle returned coef of an unexpected length; nothing written")
    for j in range(n_cols):
        cp[j] = out.coef[j]
    ip[0] = out.intercept
    # (lane w695) info[1]: scikit-learn's dual_gap_, the last duality gap over the rows, as the device column writes it
    # (solver/estimator.mojo `cd_fit_host`: float32 of gap / n_rows; lane w520-s1a, every caller sends two info words).
    # The host column wrote none, so every CPU fit answered dual_gap_ 0.0 (the first verify run, local-units-r9:
    # identity.cd-precompute.worked / .false, their hand-worked gaps 9.17e-09 / 9.13e-09) and a CPU and a GPU fit
    # differed. One store per fit
    ip[1] = Float32(out.gap / Float64(n_rows))
    n_iter = out.n_iter
    return n_iter
