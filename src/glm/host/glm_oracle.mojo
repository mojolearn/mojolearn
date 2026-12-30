# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# SHIPS: compiled into a CPU host binding (bindings/mojolearn/host_surface.py names which); product, not only a check.
"""OLS and ridge TRAINING on the host, for a box with no GPU (workstream E,
the lanes ols and ridge, 2026-09-14).

HOST ONLY. Nothing here imports `max.gpu`, `std.gpu` or a `DeviceContext`,
and no GPU binding imports this file. The Gram and the Jacobi are the PCA
host restatement (`decomposition/host/pca_oracle.mojo`, the same two
stages `lstsq_eig` and `svd_eig` reach on the device), the small dense
products are `core/classical_host_predict.mojo::host_gemm_nt` (the pinned
`gemm_nt` and `gemv_n` cell), and every elementwise kernel is spelled a
second time here from `core/column_stats.mojo` and
`glm/impl/matrix/math.mojo`, line for line.

WHAT IS RESTATED, AND WHERE THE ORIGINAL IS.

  `host_xty`               `xty_kernel`, `core/column_stats.mojo:207`: one
                           STATS_TPB block per column, lane `t` chains rows
                           `t, t + STATS_TPB, ...` through
                           `identical_mul_add` with no flush inside, the
                           halving tree of `pinned_block_sum`, the total
                           flushed and stored.
  `ols_equilibration_scale`, `ols_pinv_threshold`
                           glm/impl/ols_cells.mojo, the device's own bodies
                           (DEVIATIONS 2620, 2621; lane one-body).
  `host_lstsq_eig`         `lstsq_eig_traced`, `lstsq.mojo:269`, in its
                           order: `gemm_tn` (the split-K Gram), `xty`, the
                           diagonal, the equilibration scales, `G <- S G S`
                           by `row_vector_binary_mult_kernel` then
                           `matrix_vector_binary_mult_kernel` (`ftz(a * b)`
                           each, row scale first), `Ab <- S Ab`
                           (`vector_binary_mult_kernel`), the Jacobi at the
                           device's settings with the convergence refusal
                           in its words, `max|lam|` under a strict `>`, the
                           threshold, `divide_columns_by_nonzero_kernel`
                           (`ftz(q / lam)` where `lam > thresh or lam <
                           -thresh`, else 0), `inv <- QS Q^T` by `gemm_nt`,
                           `w <- inv Ab` by `gemv_n`, `w <- S w`.
  `host_lstsq_min_norm`    `lstsq_min_norm_traced`, `glm/impl/linalg/
                           detail/lstsq_min_norm.mojo` (DEVIATIONS 550,
                           2622), in its order: `G <- A A^T` by
                           `gemm_nt_gram` (the pinned cell, `host_gemm_nt`
                           with both operands A), the row scales from the
                           diagonal's bits, `G <- S G S` rows then columns,
                           the Jacobi with the convergence refusal in its
                           words, `max|lam|`, the threshold at `n_rows`,
                           `QS <- Q invS`, `inv <- QS Q^T`, `inv <- S inv
                           S` rows then columns, `z <- inv b` by `gemv_n`,
                           `w <- A^T z` by `xty_launch`.
  `host_ols_fit`           `ols_fit_host` then `ols_fit_weighted_traced`,
                           `glm/impl/ols.mojo:298`, unweighted: the guards
                           in their words, the dispatch (`n_cols >
                           n_rows` is `lstsq_min_norm`; `n_cols == 1` and
                           every other shape is `lstsq_eig`).
  `host_svd_eig`           `svd_eig_traced`, `glm/impl/linalg/detail/svd.mojo:
                           89`: the Gram, the Jacobi, the descending
                           selection sort of indices under a strict `>`
                           (`_descending_order_kernel`), the gathered basis and
                           its transpose, `seq_root_kernel` with
                           `set_neg_zero` (`a < 0 -> 0`, else
                           `ftz(identical_sqrt(ftz(a * 1.0)))`), `U <- A V`
                           by `gemm_nt(u, a, vt)`, then
                           `matrix_vector_binary_div_skip_zero_kernel` at
                           `return_zero = 0` (`|s| < 1e-10` leaves the
                           column as is, else `ftz(u / s)`).
  `host_ridge_solve`       `ridge_solve_traced`, `glm/impl/ridge.mojo:69`:
                           `set_small_values_zero_kernel` (`a <= thres and
                           -a <= thres -> 0`, a NaN kept), `power_kernel`
                           (`sa = ftz(1.0 * a)`, `ftz(sa * a)`),
                           `add_scalar_kernel` (`ftz(s + alpha)`),
                           `matrix_vector_binary_div_skip_zero_kernel` at
                           `return_zero = 1` on the row vector `S`, `V[:, j]
                           *= S[j]` (`ftz(v * s)`), `U^T b` by `xty`, `w <-
                           V S_nnz` by `gemv_n`.
  `host_ridge_fit`         `ridge_fit_host` then `ridge_fit_traced` and
                           `ridge_eig_traced`, `ridge.mojo:189, 240`: the
                           guards and the dispatch in their words.

The restatement is a prediction until measured. The CPU column of the
core verify (tools/ops/core_verify_column.sh, lanes core/schema/verify_lanes*.json;
the old tools/identity_break.py lanes ols, ridge are at 838ad63a2e) is the
measurement.
"""
from std.memory import bitcast
from glm.impl.ols_cells import ols_equilibration_scale, ols_pinv_threshold
from glm.linear_fit_types import LinearFactor  # audit w1107a
from glm.linear_model_state import LINEAR_FACTOR_EIGEN

from checks.numerics import ftz, identical_mul_add, identical_mul_add_simd, identical_sqrt
from core.classical_host_predict import host_gemm_nt
from x_decomp.eigh_scale import host_es_scale, host_es_unscale
from x_decomp.spectrum_order_device import spectrum_rank_desc
from core.host_predict_threads import HostF32Ptr, host_list_ptr
from core.host_tile_fold import IDN_XTY_TILED, host_xty_tiled
from decomposition.host.jacobi_select_host import host_symmetric_eigh
from x_decomp.pca_oracle import (
    JACOBI_SWEEPS,
    JACOBI_TOL,
    STATS_TPB,
    host_gemm_tn,
    host_halving_sum,
    host_jacobi_eigh,
)



#: `RIDGE_SMALL_THRESH` (`ridge.mojo:63`) and the `1e-10` of
#: `matrix_vector_binary_div_skip_zero_kernel`, one literal each there.
comptime RIDGE_SMALL_THRESH = Float32(1.0e-10)
comptime DIV_SKIP_ZERO_THRESH = Float32(1.0e-10)


comptime _XTY_LANES = 8


@always_inline
def host_fma_row_into(acc: HostF32Ptr, x: HostF32Ptr, s: Float32, count: Int):
    """acc[k] = identical_mul_add(x[k], s, acc[k]) for k in [0, count):
    count independent accumulators, one term each, so the vector form is
    the scalar loop bit for bit (lane linear-cpu)."""
    var sv = SIMD[DType.float32, _XTY_LANES](s)
    var k = 0
    while k + _XTY_LANES <= count:
        acc.unsafe_store[width=_XTY_LANES](k, identical_mul_add_simd[_XTY_LANES](
            x.unsafe_load[width=_XTY_LANES](k), sv, acc.unsafe_load[width=_XTY_LANES](k)))
        k += _XTY_LANES
    while k < count:
        acc.unsafe_store(k, identical_mul_add(x.unsafe_load(k), s, acc.unsafe_load(k)))
        k += 1


def host_xty(
    x: List[Float32], y: List[Float32], n_rows: Int, n_cols: Int,
) -> List[Float32]:
    """`xty_kernel`: `A^T b`, one STATS_TPB block per column. Lane t of
    column c folds rows t, t + STATS_TPB, ... ascending, then the halving
    tree. Walked row by row (lane linear-cpu): row r feeds lane r mod
    STATS_TPB of EVERY column, each (lane, column) its own accumulator, so
    every accumulator sees the same terms in the same order as the
    column-by-column walk, in one pass over the rows."""
    var out = List[Float32](length=n_cols, fill=Float32(0.0))
    var part = List[Float32](length=STATS_TPB * n_cols, fill=Float32(0.0))
    var pp = host_list_ptr(part)
    var xp = host_list_ptr(x)
    for r in range(n_rows):
        host_fma_row_into(pp.unsafe_offset((r % STATS_TPB) * n_cols), xp.unsafe_offset(r * n_cols), y[r], n_cols)
    var partials = List[Float32](length=STATS_TPB, fill=Float32(0.0))
    for col in range(n_cols):
        for t in range(STATS_TPB):
            partials[t] = part[t * n_cols + col]
        out[col] = ftz(host_halving_sum(partials))
    return out^


def host_xty_launch(
    x: List[Float32], y: List[Float32], n_rows: Int, n_cols: Int,
) -> List[Float32]:
    """`core/xtdz_coalesced.mojo::xty_launch`'s value: the tile order under
    IDN_XTY_TILED (lane fam2-shared), else `xty_kernel`'s (`host_xty`)."""
    comptime if IDN_XTY_TILED:
        if n_rows >= 1 and n_cols >= 1:
            return host_xty_tiled(x, y, n_rows, n_cols)
    return host_xty(x, y, n_rows, n_cols)


def _diagonal(a: List[Float32], n: Int) -> List[Float32]:
    """`diagonal_to_vector_kernel`: a copy, no arithmetic."""
    var out = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):
        out[i] = a[i * n + i]
    return out^


def _factor_kept(
    mut factor: LinearFactor, side: Int, mut q: List[Float32], mut s_vec: List[Float32], mut scale: List[Float32],
):
    """The solve's eigendecomposition into the caller's `factor` (audit
    w1107a; glm/linear_fit_types.mojo), its three lists moved after their last
    read, as the device's `_factor_kept` (glm/estimator.mojo) moves its buffers."""
    factor.form = LINEAR_FACTOR_EIGEN
    factor.side = side
    swap(factor.words, q)
    swap(factor.values, s_vec)
    swap(factor.scale, scale)


def host_lstsq_eig(
    a: List[Float32], b: List[Float32], n_rows: Int, n_cols: Int,
    mut factor: LinearFactor,
) raises -> List[Float32]:
    """`lstsq_eig_traced` without the DeviceContext: `w = inv(A^T A) A^T b`
    through the equilibrated pseudo-inverse. `factor`: `_factor_kept`."""
    # covA <- A^T A, Ab <- A^T b.
    var cov = host_gemm_tn(a, n_cols, n_rows)
    var ab = host_xty_launch(a, b, n_rows, n_cols)

    # Step 2b: S from the diagonal's bits; G <- S G S (rows first, then
    # columns, each `ftz(a * b)`); Ab <- S Ab.
    var diag0 = _diagonal(cov, n_cols)
    var scale = List[Float32](length=n_cols, fill=Float32(0.0))
    for i in range(n_cols):
        scale[i] = ols_equilibration_scale(diag0[i])
    var cells = n_cols * n_cols
    for idx in range(cells):
        cov[idx] = ftz(cov[idx] * scale[idx // n_cols])
    for idx in range(cells):
        cov[idx] = ftz(cov[idx] * scale[idx % n_cols])
    for i in range(n_cols):
        ab[i] = ftz(ab[i] * scale[i])

    # Q S Q* <- covA.
    # lane fg-linear L1: the cyclic replay, or the round-robin rounds under
    # IDN_JACOBI_ROUND_ROBIN, default on (_OFF: cyclic; decomposition/host/jacobi_select_host.mojo)
    var jac = host_symmetric_eigh(cov, n_cols, JACOBI_SWEEPS, Float32(JACOBI_TOL))
    var q = jac.vectors.copy()
    var s_vec = _diagonal(cov, n_cols)
    if not jac.converged:
        raise Error(
            "lstsq_eig: the device Jacobi did not converge in "
            + String(JACOBI_SWEEPS)
            + " sweeps on the "
            + String(n_cols)
            + " x "
            + String(n_cols)
            + " Gram matrix; ||offdiag(A^T A)||_F / ||A^T A||_F is still "
            + String(jac.rel)
            + ". A rank-deficient or badly scaled design produces this."
        )

    # Step 3b: the relative cutoff.
    var max_abs = Float32(0.0)
    for i in range(n_cols):
        var mag = abs(s_vec[i])
        if mag > max_abs:
            max_abs = mag
    var thresh = ols_pinv_threshold(max_abs, n_cols)

    # QS <- Q invS, with DivideByNonZero.
    var qs = List[Float32](length=cells, fill=Float32(0.0))
    for idx in range(cells):
        var col = idx % n_cols
        var lam = s_vec[col]
        if lam > thresh or lam < -thresh:
            qs[idx] = ftz(q[idx] / lam)
        else:
            qs[idx] = Float32(0.0)

    # inv <- QS Q^T, then w <- inv Ab, then w <- S w.
    var inv = host_gemm_nt(qs, q, n_cols, n_cols, n_cols)
    var w = host_gemm_nt(inv, ab, n_cols, 1, n_cols)
    for i in range(n_cols):
        w[i] = ftz(w[i] * scale[i])
    _factor_kept(factor, n_cols, q, s_vec, scale)
    return w^


def host_lstsq_min_norm(
    a: List[Float32], b: List[Float32], n_rows: Int, n_cols: Int,
    mut factor: LinearFactor,
) raises -> List[Float32]:
    """`lstsq_min_norm_traced` (`glm/impl/linalg/detail/lstsq_min_norm.mojo`,
    DEVIATIONS 550 and 2622) without the DeviceContext: `w = A^T (A A^T)^+ b`
    through the Gram of the ROWS, step for step in the device's order."""
    if n_rows <= 1:
        raise Error(
            "least squares: n_rows must be at least 2; pass X with at least"
            " two rows"
        )
    if n_cols <= n_rows:
        raise Error(
            "lstsq_min_norm: this route is for n_cols > n_rows only (got"
            " n_rows " + String(n_rows) + ", n_cols " + String(n_cols)
            + "). At n_cols <= n_rows the Gram of the COLUMNS is the smaller"
            " and better-conditioned one and lstsq_eig is the route; taking"
            " this one there would form an n_rows x n_rows matrix that is"
            " singular by construction, i.e. the exact defect this file"
            " exists to avoid, mirrored."
        )

    # STEP 1. G <- A A^T: `gemm_nt_gram` under IDENTICAL is the pinned Gram
    # kernel (core/gram_multi_gpu.mojo, or its row-sharded owners), whose cell
    # is `core/pinned_nt_cell.mojo::pinned_nt_cell`: one chain per cell over
    # k = n_cols ascending, `rtf_mul_add(ftz(x[i,p]), ftz(x[j,p]), acc)`
    # closed by `ftz(0 + ftz(acc))`. `host_gemm_nt` calls that same body,
    # with both operands A.
    var gram = host_gemm_nt(a, a, n_rows, n_rows, n_cols)

    # STEP 1b (DEVIATION 2622): S from the diagonal's bits
    # (`ols_equilibration_scale`, the device kernel's body); G <- S G S, rows first
    # (`row_vector_binary_mult_kernel`) then columns
    # (`matrix_vector_binary_mult_kernel`), `ftz(a * b)` each.
    var diag0 = _diagonal(gram, n_rows)
    var scale = List[Float32](length=n_rows, fill=Float32(0.0))
    for i in range(n_rows):
        scale[i] = ols_equilibration_scale(diag0[i])
    var cells = n_rows * n_rows
    for idx in range(cells):
        gram[idx] = ftz(gram[idx] * scale[idx // n_rows])
    for idx in range(cells):
        gram[idx] = ftz(gram[idx] * scale[idx % n_rows])

    # STEP 2. Q S Q^T <- G, consumed in place (the eigenvalues on its
    # diagonal). lane fg-linear L1: the round-robin rounds under
    # IDN_JACOBI_ROUND_ROBIN (`_eig_rr_device`), else the cyclic replay of
    # `jacobi_eigh_kernel` (decomposition/host/jacobi_select_host.mojo).
    var jac = host_symmetric_eigh(gram, n_rows, JACOBI_SWEEPS, Float32(JACOBI_TOL))
    var q = jac.vectors.copy()
    var s_vec = _diagonal(gram, n_rows)
    if not jac.converged:
        raise Error(
            "lstsq_min_norm: the device Jacobi did not converge in "
            + String(JACOBI_SWEEPS)
            + " sweeps on the "
            + String(n_rows)
            + " x "
            + String(n_rows)
            + " row Gram A A^T; ||offdiag||_F / ||A A^T||_F is still "
            + String(jac.rel)
            + ". An unconverged eigendecomposition is a wrong answer with"
            " no error, which is why this is checked and not assumed."
        )

    # STEP 2b (DEVIATION 2622): `ols_device_abs_max` (an order-free max; NaN
    # and zero never raise it) and `ols_pinv_threshold` at n = n_rows.
    var max_abs = Float32(0.0)
    for i in range(n_rows):
        var mag = abs(s_vec[i])
        if mag > max_abs:
            max_abs = mag
    var thresh = ols_pinv_threshold(max_abs, n_rows)

    # STEP 3. QS <- Q invS, `divide_columns_by_nonzero_kernel`.
    var qs = List[Float32](length=cells, fill=Float32(0.0))
    for idx in range(cells):
        var lam = s_vec[idx % n_rows]
        if lam > thresh or lam < -thresh:
            qs[idx] = ftz(q[idx] / lam)
        else:
            qs[idx] = Float32(0.0)

    # STEP 4. inv <- QS Q^T (`gemm_nt`); STEP 4b: inv <- S inv S, rows then
    # columns, `ftz(a * b)` each.
    var inv = host_gemm_nt(qs, q, n_rows, n_rows, n_rows)
    for idx in range(cells):
        inv[idx] = ftz(inv[idx] * scale[idx // n_rows])
    for idx in range(cells):
        inv[idx] = ftz(inv[idx] * scale[idx % n_rows])
    _factor_kept(factor, n_rows, q, s_vec, scale)

    # STEP 5. z <- inv b (`gemv_n`, the pinned chain per row).
    var z = host_gemm_nt(inv, b, n_rows, 1, n_rows)

    # STEP 6. w <- A^T z (`xty_launch`, the kernel `lstsq_eig` uses for A^T b).
    return host_xty_launch(a, z, n_rows, n_cols)


def host_ols_fit(
    a: List[Float32], b: List[Float32], n_rows: Int, n_cols: Int,
    mut factor: LinearFactor,
) raises -> List[Float32]:
    """`ols_fit_host` through `ols_fit_weighted_traced`'s guards and
    dispatch, unweighted (the Python layer applies sample weights on the
    host before the call, `linear_model.py`), `fit_intercept = False`.
    `factor` takes the solve's eigendecomposition (`_factor_kept`)."""
    if n_cols <= 0:
        raise Error("olsFit: number of columns cannot be less than one")
    if n_rows <= 1:
        raise Error("olsFit: number of rows cannot be less than two")
    if n_cols > n_rows:
        return host_lstsq_min_norm(a, b, n_rows, n_cols, factor)
    return host_lstsq_eig(a, b, n_rows, n_cols, factor)


@fieldwise_init
struct SVDHostResult(Movable):
    """`svd_eig`'s three outputs: `s` (n_cols, descending), `u` (n_rows x
    n_cols) and `v` (n_cols x n_cols, right singular vectors as COLUMNS)."""

    var s: List[Float32]
    var u: List[Float32]
    var v: List[Float32]


def host_svd_eig(
    a: List[Float32], n_rows: Int, n_cols: Int,
) raises -> SVDHostResult:
    """`svd_eig_traced` with `gen_left_vec = True`."""
    var cov = host_gemm_tn(a, n_cols, n_rows)
    # the device's power-of-two range scale (x_decomp/eigh_scale.mojo)
    var fac = host_es_scale(cov, n_cols)
    # lane fg-linear L1: the cyclic replay, or the round-robin rounds under
    # IDN_JACOBI_ROUND_ROBIN, default on (_OFF: cyclic; decomposition/host/jacobi_select_host.mojo)
    var jac = host_symmetric_eigh(cov, n_cols, JACOBI_SWEEPS, Float32(JACOBI_TOL))
    var v_raw = jac.vectors.copy()
    var s_raw = _diagonal(cov, n_cols)
    host_es_unscale(s_raw, fac)
    if not jac.converged:
        raise Error(
            "the eigendecomposition did not converge in "
            + String(JACOBI_SWEEPS)
            + " sweeps on the "
            + String(n_cols)
            + " x "
            + String(n_cols)
            + " Gram matrix (relative off-diagonal norm still "
            + String(jac.rel)
            + "); check X for constant, duplicated or extreme columns"
        )

    # `_descending_order_kernel`: each index at its rank in the descending
    # spectrum order, ties to the lower index (lane/apple-fast-purity2).
    var order = List[Int](length=n_cols, fill=0)
    var skp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(s_raw.unsafe_ptr()))
    for i in range(n_cols):
        order[spectrum_rank_desc(skp, n_cols, i)] = i

    # the device's two gather kernels (glm/impl/matrix/math.mojo): data movement, no arithmetic.
    var cells = n_cols * n_cols
    var v = List[Float32](length=cells, fill=Float32(0.0))
    var vt = List[Float32](length=cells, fill=Float32(0.0))
    for idx in range(cells):
        var p = idx // n_cols
        var j = idx % n_cols
        var val = v_raw[p * n_cols + order[j]]
        v[p * n_cols + j] = val
        vt[j * n_cols + p] = val
    var s = List[Float32](length=n_cols, fill=Float32(0.0))
    for i in range(n_cols):
        s[i] = s_raw[order[i]]

    # `seq_root_kernel(s, 1.0, set_neg_zero = 1)`.
    for i in range(n_cols):
        var av = s[i]
        if av < Float32(0.0):
            s[i] = Float32(0.0)
        else:
            var p = ftz(av * Float32(1.0))
            s[i] = ftz(identical_sqrt(p))

    # U <- A V by `gemm_nt(u, a, vt, n_rows, n_cols, n_cols)`, then
    # `matrix_vector_binary_div_skip_zero_kernel` at return_zero = 0.
    var u = host_gemm_nt(a, vt, n_rows, n_cols, n_cols)
    for idx in range(n_rows * n_cols):
        var bv = s[idx % n_cols]
        if abs(bv) < DIV_SKIP_ZERO_THRESH:
            pass
        else:
            u[idx] = ftz(u[idx] / bv)
    return SVDHostResult(s^, u^, v^)


def host_ridge_solve(
    mut s: List[Float32],
    mut v: List[Float32],
    u: List[Float32],
    n_rows: Int,
    n_cols: Int,
    b: List[Float32],
    alpha: Float32,
) -> List[Float32]:
    """`ridge_solve_traced`: `s` and `v` are consumed in place, as theirs."""
    # setSmallValuesZero(S, thres)
    for i in range(n_cols):
        var av = s[i]
        if av <= RIDGE_SMALL_THRESH and -av <= RIDGE_SMALL_THRESH:
            s[i] = Float32(0.0)
    # S_nnz = power(S, 1.0); S_nnz += alpha
    var s_nnz = List[Float32](length=n_cols, fill=Float32(0.0))
    for i in range(n_cols):
        var av = s[i]
        var sa = ftz(Float32(1.0) * av)
        s_nnz[i] = ftz(sa * av)
    for i in range(n_cols):
        s_nnz[i] = ftz(s_nnz[i] + alpha)
    # matrixVectorBinaryDivSkipZero(S, S_nnz, 1, n_cols, return_zero = TRUE)
    for i in range(n_cols):
        var bv = s_nnz[i]
        if abs(bv) < DIV_SKIP_ZERO_THRESH:
            s[i] = Float32(0.0)
        else:
            s[i] = ftz(s[i] / bv)
    # matrixVectorBinaryMult(V, S): column j times S[j]
    for idx in range(n_cols * n_cols):
        v[idx] = ftz(v[idx] * s[idx % n_cols])
    # S_nnz <- U^T b (xty), w <- V S_nnz (gemv)
    var utb = host_xty_launch(u, b, n_rows, n_cols)
    return host_gemm_nt(v, utb, n_cols, 1, n_cols)


def host_ridge_fit(
    a: List[Float32], b: List[Float32], n_rows: Int, n_cols: Int, alpha: Float32,
) raises -> List[Float32]:
    """`ridge_fit_host` through `ridge_fit_traced`'s guards and dispatch at
    `RIDGE_ALGO_EIG`, `fit_intercept = False`, then `ridge_eig_traced`."""
    if n_cols <= 0:
        raise Error("ridgeFit: number of columns cannot be less than one")
    if n_rows <= 1:
        raise Error("ridgeFit: number of rows cannot be less than two")
    if alpha < Float32(0.0):
        raise Error("ridgeFit: alpha must be non-negative")
    if n_cols == 1:
        # (glm/linear_fit_run.mojo linear_ridge_run sends one column there)
        raise Error("RuntimeError: ridgeFit: one column is solved by the Cholesky solver, not by the eigenvalue solver")
    var svd = host_svd_eig(a, n_rows, n_cols)
    var s = svd.s.copy()
    var v = svd.v.copy()
    return host_ridge_solve(s, v, svd.u, n_rows, n_cols, b, alpha)
