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
)
from gemm.host.gemm_host_rows import gemm_host_rows
from solver.host.cd_oracle import CdOracleResult, cd_oracle_fit, cd_oracle_fit_weighted
from solver.impl.cd_gram_rule import CD_PRECOMPUTE_AUTO, CD_PRECOMPUTE_GIVEN, cd_idn_gram_shape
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
    # n_cols x n_rows), B is k x 1. Over the host's cores (audit w742a:
    # the serial oracle before), the same words.
    var pred = gemm_host_rows(x, coef, OP_TN, n_rows, 1, n_cols)
    for i in range(n_rows):
        var v = pred[i]
        if intercept != Float32(0.0):
            v = ftz(v + intercept)
        op[unsafe_offset=i] = v


def cd_fit_host_into(
    x_address: Int, y_address: Int, sw_address: Int,
    cp: MutPointer[Float32, MutUntrackedOrigin], ip: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int, n_cols: Int, fit_intercept: Bool, epochs: Int, alpha: Float32, l1_ratio: Float32,
    tol: Float32, shuffle: Bool, has_sw: Bool, row_major: Bool, positive: Bool = False,
    precompute: Int = CD_PRECOMPUTE_AUTO, warm: Bool = False, seed: Int = 0, gram_address: Int = 0,
) raises -> Int:
    # lane w732: `gram_address`, the n_cols x n_cols words of a given Gram matrix (precompute 3; 0 none): the oracle
    # reads it by the device's rule (solver/impl/cd_gram_rule.mojo), and `ip` then holds a third word, 1 when the
    # fit put the matrix aside
    # lane w689: `shuffle` / `seed` (selection='random', random_state) go to the oracle as they are; it draws each
    # visit's coordinate with the device's draw (solver/impl/cd_selection.mojo)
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
    # lane w689: shuffle (selection='random') is served; the refusal that stood here is gone (the device's too)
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
    var untraced = String(getenv("MOJOLEARN_IDENTITY_TRACE")) == ""
    var gram = cd_idn_gram_shape(n_rows, n_cols, precompute) and untraced
    var given: Optional[List[Float32]] = None
    if precompute == CD_PRECOMPUTE_GIVEN:
        if gram_address == 0:
            raise Error("cd_fit: a given Gram matrix holds n_cols x n_cols float32 words")
        given = read_f32(gram_address, n_cols * n_cols)
    # the route of a fit that puts the matrix aside: 'auto' by the same rule
    var auto_gram = cd_idn_gram_shape(n_rows, n_cols, CD_PRECOMPUTE_AUTO) and untraced
    # lane w659 (warm_start=True): the oracle starts from the words at `cp` (the member's previous coefficients,
    # read once inside before anything is written there); a cold fit passes 0 and starts from zero
    var start = Int(cp) if warm else 0
    var out: CdOracleResult
    if has_sw:
        # lane sk-kernels: the weighted fit (solver/impl/cd_weighted.mojo)
        var w = read_f32(sw_address, n_rows)
        out = cd_oracle_fit_weighted(
            x, y, w, n_rows, n_cols, fit_intercept, epochs, alpha,
            l1_ratio, tol, gram, positive, start, shuffle, seed, given, auto_gram,
        )
    else:
        # lane w643: `positive` (scikit-learn's positive=True), the device's rule on the host column
        if shuffle:
            # lane w689 (selection='random'): the drawing instantiation, chosen once per fit
            out = cd_oracle_fit[True](
                x, y, n_rows, n_cols, fit_intercept, epochs, alpha, l1_ratio, tol, True, False, gram, positive, start,
                seed, given, auto_gram,
            )
        else:
            out = cd_oracle_fit(
                x, y, n_rows, n_cols, fit_intercept, epochs, alpha, l1_ratio, tol, True, False, gram, positive, start,
                0, given, auto_gram,
            )
    if out.refusal.byte_length() > 0:
        raise Error(out.refusal)
    if len(out.coef) != n_cols:
        raise Error("cd_fit: the host oracle returned coef of an unexpected length; nothing written")
    for j in range(n_cols):
        cp[unsafe_offset=j] = out.coef[j]
    ip[unsafe_offset=0] = out.intercept
    # lane w689 (found while plumbing the seed): the second info word, dual_gap_, the device column writes
    # (solver/estimator.mojo `cd_fit_host`: the last gap over the rows) and the host column left unwritten, so a CPU
    # fit's dual_gap_ read the caller's zero fill; the same expression as the device's. Audit w689a: written after
    # the length check with the other outputs (the refusal says "nothing written")
    ip[unsafe_offset=1] = Float32(out.gap / Float64(n_rows))
    if precompute == CD_PRECOMPUTE_GIVEN:
        ip[unsafe_offset=2] = Float32(1.0) if out.put_aside else Float32(0.0)
    n_iter = out.n_iter
    return n_iter
