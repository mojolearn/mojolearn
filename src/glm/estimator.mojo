# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Host-pointer surfaces for the GLM section: OLS, Ridge, logistic regression.

**THIS IS THE ENTRY THE PYTHON PACKAGE USES.** `bindings/
_mojolearn_estimators.mojo:198` calls `ols_fit_host` and
`python/mojolearn/linear_model.py` calls that, so everything below is what a
`mojolearn.LinearRegression().fit(X, y)` actually runs.

DEVIATION 527 -- THE GUARD WAS BYPASSED ON EXACTLY THIS PATH
-------------------------------------------------------------
`ols_fit_host` called `lstsq_eig` DIRECTLY. `glm/impl/ols.mojo` exists
because that is not safe: `ols.cuh:112-113` switches away from the
normal-equations solver when `n_cols > n_rows` or `n_cols == 1`, because
`A^T A` is singular by construction in the first case and cuML's own Python
layer refuses the second by name (`linear_regression.pyx:390`). That file's
docstring records the bypass as a defect that was found and closed --
**and it was closed only for the Mojo callers.** The host surface, the one
with a Python user on the other end, still went around it and returned a
plausible vector of garbage from a singular inverse, with no error.

It now goes through `ols_fit_traced` (the same guards and dispatch as
`ols_fit`, carrying the identity card -- DEVIATION 517 below), so the host
surface takes the same dispatch every other caller does.

CORRECTED 2026-09-01. The sentence that stood here said the host surface now
gets "the same REFUSAL every other caller already got" at both shapes. There
is no refusal at either shape any more: `n_cols == 1` takes `lstsq_eig`
(DEVIATION 551) and `n_cols > n_rows` takes `lstsq_min_norm` (DEVIATION 550),
and `glm/impl/ols.mojo`'s docstring carries why. What the gate
`check_ols_host_surface_takes_the_guard` asserts is therefore no longer that
those shapes raise; it is that the host surface takes the same DISPATCH --
that a wide fit through this door lands on the min-norm route and leaves the
min-norm card, which a bypass to `lstsq_eig` cannot do.
"""
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632


from core.fold_x_device import fold_x_fill, fold_x_fill_i32, fold_x_store_into
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.identity_trace import IdentityTrace
from glm.impl.ols import (
    OLS_ALGO_EIG,
    ols_fit_traced,
    ols_fit_weighted_traced,
)
from glm.linear_fit_types import LinearFactor  # audit w1107a
from glm.linear_model_state import LINEAR_FACTOR_EIGEN
from glm.impl.qn.multi_gpu import GradientColumnShard
from glm.impl.qn.qn import qn_fit_x, qn_fit_x_shared
from glm.qn_resident import qn_loss_name, qn_check_loss_args, qn_fit_resident
from core.admitted_finite_status import enqueue_finite_word
from core.fit_history import history_at
from glm.qn_infer import (
    qn_x_status, qn_scores_resident, qn_codes_resident, qn_scores_sparse, qn_codes_of_scores,
)
from glm.qn_resident import qn_sparse_ready
from glm.impl.qn.sparse_x import QnSparseX
from glm.impl.ridge import RIDGE_ALGO_EIG, ridge_eig_scratch_traced, ridge_fit_traced
from glm.impl.linear_model.qn import (
    QN_LOSS_ABS,
    QN_LOSS_LOGISTIC,
    QN_LOSS_SOFTMAX,
    QN_LOSS_SQUARED,
    QN_LOSS_SVC_L1,
    QN_LOSS_SVC_L2,
    QN_LOSS_SVR_L1,
    QN_LOSS_SVR_L2,
    QNParams,
    qn_check_solver,
)
from checks.numerics import ftz
from std.memory import bitcast, unsafe_memcpy
from gemm.gram_splitk import (
    gram_splitk_applies,
    gram_splitk_chunk_count,
    gram_splitk_scratch_covers,
)
from gemm.fast_matrix_units import GEMM_FAST_MAX_MATMUL
from x_decomp.center_device import center_buf, col_means_buf, col_sums_buf, col_sums_pair_buf


# _add_scalar_kernel (the intercept epilogue, DEVIATION 527) and ols_predict_host
# moved into glm/p3_linear_impl.mojo ols_predict_device's one epilogue launch
# (lane ols-regression, 2026-11-14); no other caller.


def _solve_side(n_rows: Int, n_features: Int) -> Int:
    """The side of the Gram matrix `olsFit` solves by, the smaller one of X (`ols_fit_weighted_traced`'s dispatch): the
    size of every square buffer of the solve, two of which the state keeps (audit w1107a; they had n_features)."""
    return min(n_rows, n_features)


def _factor_kept(
    mut factor: LinearFactor, side: Int, var q: DeviceBuffer[DType.float32], var s: DeviceBuffer[DType.float32],
    mut scales: Optional[DeviceBuffer[DType.float32]],
):
    """The solve's eigendecomposition into the caller's `factor` (audit w1107a; glm/linear_fit_types.mojo): the three
    buffers are moved where the fit let them go. After the fit's last wait."""
    factor.form = LINEAR_FACTOR_EIGEN
    factor.side = side
    factor.q_there = Optional[DeviceBuffer[DType.float32]](q^)
    factor.values_there = Optional[DeviceBuffer[DType.float32]](s^)
    swap(factor.scale_there, scales)


def ols_factor_home(ctx: DeviceContext, mut factor: LinearFactor) raises:
    """LF_FACTOR (audit w1107a): Q, the eigenvalues and the scales of `factor` from the device into its `words`, in that
    order, and the buffers released. Once per state whose rank_, singular_ or factor block is asked; no fit runs it."""
    if not factor.q_there or not factor.values_there or not factor.scale_there:
        raise Error("RuntimeError: mojolearn: a least squares fit's factorization is not on the device")
    var side = factor.side
    var words = List[Float32](unsafe_uninit_length=(side + 2) * side)
    var at = words.unsafe_ptr()
    ctx.enqueue_copy(dst_ptr=at, src_buf=factor.q_there.value().create_sub_buffer[DType.float32](0, side * side))
    ctx.enqueue_copy(dst_ptr=at + side * side, src_buf=factor.values_there.value().create_sub_buffer[DType.float32](0, side))
    ctx.enqueue_copy(dst_ptr=at + (side + 1) * side,
                     src_buf=factor.scale_there.value().create_sub_buffer[DType.float32](0, side))
    ctx.synchronize()
    factor.words = words^
    factor.q_there = Optional[DeviceBuffer[DType.float32]]()
    factor.values_there = Optional[DeviceBuffer[DType.float32]]()
    factor.scale_there = Optional[DeviceBuffer[DType.float32]]()


def ols_fit_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    mut factor: LinearFactor,
) raises:
    """`factor` takes the solve's eigendecomposition (`_factor_kept`)."""
    var side = _solve_side(n_rows, n_features)
    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    var y = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var w = ctx.enqueue_create_buffer[DType.float32](n_features)
    var cov = ctx.enqueue_create_buffer[DType.float32](side * side)
    var q = ctx.enqueue_create_buffer[DType.float32](side * side)
    var qs = ctx.enqueue_create_buffer[DType.float32](side * side)
    var s = ctx.enqueue_create_buffer[DType.float32](side)
    var ab = ctx.enqueue_create_buffer[DType.float32](side)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C05_OLS_PHASE (unmeasured opt-in arm; owner lane/expdel2-07-base) folded here 2026-11-15 by lane/expdel2-20-linear; code recoverable at 3c2a7a6d60.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C05_OLS_PHASE.expdel2-20-linear.patch; record in docs/TOMBSTONES.md.
    var inv = ctx.enqueue_create_buffer[DType.float32](side * side)
    var xa = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    var xa2 = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    fold_x_fill(ctx, y, Int(y_ptr), n_rows)  # (lane w1090: y too)
    ctx.synchronize()
    # THROUGH `olsFit`'s DISPATCH (`ols.cuh:112`), NOT AROUND IT. See the
    # module docstring: this line used to call `lstsq_eig` and that is the
    # DEVIATION 527 defect.
    #
    # AND THROUGH THE TRACED ENTRY (DEVIATION 517, 2026-08-23). This is the
    # path `mojolearn.LinearRegression().fit` takes, and until now it called
    # `ols_fit`, whose trace is constructed DISABLED -- so the one OLS path
    # with a Python user on the other end was the one path that could not
    # leave an identity card, while `glm/ols_trace_main.mojo` carded a path
    # no user takes. `IdentityTrace()` reads `MOJOLEARN_IDENTITY_TRACE` and
    # is off unless it is set, so the shipping behaviour is unchanged; set,
    # `tools/e2u_matrix_fit.py` gets the same `ols.step*` stages the Mojo
    # driver does.
    var trace = IdentityTrace()
    if trace.enabled:
        trace.header(
            String("ols n=") + String(n_rows) + " d=" + String(n_features)
            + " algo=" + String(OLS_ALGO_EIG)
        )
    var scales = Optional[DeviceBuffer[DType.float32]]()
    ols_fit_traced(
        ctx, x, y, w, cov, q, qs, s, ab, inv, xa, xa2,
        n_rows, n_features, trace, scales, OLS_ALGO_EIG,
    )
    var hw = ctx.enqueue_create_host_buffer[DType.float32](n_features)
    ctx.enqueue_copy(dst_ptr=hw.unsafe_ptr(), src_buf=w)
    ctx.synchronize()
    _ = w^  # past the drain: the queued download reads it (lane w697c)
    for i in range(n_features):
        coef_ptr.unsafe_store(i, hw.unsafe_ptr().unsafe_load(i))
    _factor_kept(factor, side, q^, s^, scales)


def ols_fit_resident_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mu_ptr: MutPointer[Float32, MutUntrackedOrigin],
    ymean_ptr: MutPointer[Float64, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    center: Bool,
    mut factor: LinearFactor,
) raises:
    """LinearRegression's unweighted normal-equations fit with X and y
    uploaded ONCE (lane apple-fast-olsne, 2026-10-03). `factor`:
    `ols_fit_host`'s.

    The Python route it replaces made four trips over the rows: `lm_col_sums`
    of X and of y, `lm_center` of X and of y (each an upload and a download)
    and `ols_fit` (another upload of the centered X). Here X and y go up once
    and stay: the exact column sums (`col_sums_buf`), the means, the center
    (`center_buf`) and `ols_fit_traced` all read the resident buffers. Same
    kernels, launch shapes and inputs as that route, so the same words.

    The means are what `linear_model._column_means` computes: the float64
    sum / rows (one binary64 division) rounded once to float32 (round to
    nearest even); the y mean is returned in float64 (`ymean_ptr[0]`) for
    the intercept and shifts y after its float32 rounding, as `_shift` does.
    These are `n_features + 1` scalar divisions, the same host arithmetic the
    Python route did (no float64 on the Apple GPU). `mu_ptr` gets the float32
    means; with `center` False neither is written and X, y are solved raw.

    The raw X buffer, dead after the center, is handed to the solve as
    `gemm_tn`'s `xt` scratch (its `k * m` contract), so the route allocates
    one fewer rows x cols buffer; the second alias is full size only on a
    shape where `gemm_tn` can reach it (no split-K)."""
    var cells = n_rows * n_features
    var d_x = ctx.enqueue_create_buffer[DType.float32](cells)
    var d_y = ctx.enqueue_create_buffer[DType.float32](n_rows)
    fold_x_fill(ctx, d_x, Int(x_ptr), n_rows * n_features)  # THE FOLD X WORD (lane vdf-scope-linear3): host X, or a fold slot
    fold_x_fill(ctx, d_y, Int(y_ptr), n_rows)  # (lane w1090: y too)
    var side = _solve_side(n_rows, n_features)
    var scales = Optional[DeviceBuffer[DType.float32]]()
    var w = ctx.enqueue_create_buffer[DType.float32](n_features)
    var cov = ctx.enqueue_create_buffer[DType.float32](side * side)
    var q = ctx.enqueue_create_buffer[DType.float32](side * side)
    var qs = ctx.enqueue_create_buffer[DType.float32](side * side)
    var s = ctx.enqueue_create_buffer[DType.float32](side)
    var ab = ctx.enqueue_create_buffer[DType.float32](side)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C05_OLS_PHASE (unmeasured opt-in arm; owner lane/expdel2-07-base) folded here 2026-11-15 by lane/expdel2-20-linear; code recoverable at 3c2a7a6d60.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C05_OLS_PHASE.expdel2-20-linear.patch; record in docs/TOMBSTONES.md.
    var inv = ctx.enqueue_create_buffer[DType.float32](side * side)
    var splitk = gram_splitk_applies(n_features, n_features, n_rows)
    var alias2_n = 1 if splitk else cells
    var xa2 = ctx.enqueue_create_buffer[DType.float32](alias2_n)
    var trace = IdentityTrace()
    if trace.enabled:
        trace.header(
            String("ols n=") + String(n_rows) + " d=" + String(n_features)
            + " algo=" + String(OLS_ALGO_EIG)
        )
    if center:
        var d_sx = ctx.enqueue_create_buffer[DType.uint64](n_features)
        var d_sy = ctx.enqueue_create_buffer[DType.uint64](1)
        col_sums_pair_buf(ctx, d_x, d_y, d_sx, d_sy, n_rows, n_features)
        var d_mx = ctx.enqueue_create_buffer[DType.float32](n_features)
        var d_my = ctx.enqueue_create_buffer[DType.float32](1)
        var h_s = ctx.enqueue_create_host_buffer[DType.uint64](n_features + 1)
        # TOMBSTONE: MOJOLEARN_PURITY_1_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at a3181ec16f.
        # Restore: git apply experiments/removed/MOJOLEARN_PURITY_1_OFF.patch; record in docs/TOMBSTONES.md.
        # lane apple-fast-purity: the means on the device (soft binary64,
        # center_device.col_means_buf), downloaded once as the fit's outputs.
        var d_m64 = ctx.enqueue_create_buffer[DType.uint64](n_features + 1)
        col_means_buf(ctx, d_sx, d_sy, d_mx, d_my, d_m64, n_rows, n_features)
        ctx.enqueue_copy(dst_ptr=h_s.unsafe_ptr(), src_buf=d_m64)
        ctx.synchronize()
        for j in range(n_features + 1):
            var mean = bitcast[DType.float64](h_s.unsafe_ptr().unsafe_load(j))
            if j < n_features:
                mu_ptr.unsafe_store(j, mean.cast[DType.float32]())
            else:
                ymean_ptr.unsafe_store(0, mean)
        _ = d_m64^
        var d_cx = ctx.enqueue_create_buffer[DType.float32](cells)
        var d_cy = ctx.enqueue_create_buffer[DType.float32](n_rows)
        center_buf(ctx, d_x, d_mx, d_cx, n_rows, n_features)
        center_buf(ctx, d_y, d_my, d_cy, n_rows, 1)
        ctx.synchronize()
        # d_x is dead from here: gemm_tn's xt scratch (k * m floats).
        ols_fit_traced(
            ctx, d_cx, d_cy, w, cov, q, qs, s, ab, inv, d_x, xa2,
            n_rows, n_features, trace, scales, OLS_ALGO_EIG,
        )
        _ = h_s^
        _ = d_sx^
        _ = d_sy^
        _ = d_mx^
        _ = d_my^
        _ = d_cx^
        _ = d_cy^
    else:
        var xa_n = cells
        # lane max-kernels-ab (2026-12-08): a `fast` build on NVIDIA / AMD runs gemm_tn's Gram on MAX's matmul over
        # the transpose of X (core/gemm.mojo, GEMM_FAST_MAX_MATMUL), which needs the full k m transpose buffer.
        comptime if not GEMM_FAST_MAX_MATMUL:
            if splitk and gram_splitk_scratch_covers(n_features, n_rows):
                xa_n = gram_splitk_chunk_count() * n_features * n_features
        var xa = ctx.enqueue_create_buffer[DType.float32](xa_n)
        ctx.synchronize()
        ols_fit_traced(
            ctx, d_x, d_y, w, cov, q, qs, s, ab, inv, xa, xa2,
            n_rows, n_features, trace, scales, OLS_ALGO_EIG,
        )
        _ = xa^
    var hw = ctx.enqueue_create_host_buffer[DType.float32](n_features)
    ctx.enqueue_copy(dst_ptr=hw.unsafe_ptr(), src_buf=w)
    ctx.synchronize()
    _ = w^  # past the drain: the queued download reads it (lane w697c)
    for i in range(n_features):
        coef_ptr.unsafe_store(i, hw.unsafe_ptr().unsafe_load(i))
    _factor_kept(factor, side, q^, s^, scales)
    _ = hw^
    _ = d_x^
    _ = d_y^
    _ = xa2^


def ols_fit_weighted_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    weight_ptr: MutPointer[Float32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
) raises:
    """`olsFit` with `sample_weight != nullptr` (`ols.cuh:99-110`, `:129-141`),
    through the same dispatch `ols_fit_host` takes.

    `glm/checks/ols_check.mojo` calls it (`check_ols_sample_weight_host_
    rescale_matches_device`: the weighted fit is the unweighted one of the
    rescaled rows). LinearRegression's weighted fit is the member's own
    (`glm/linear_member.mojo`).

    The weights are copied into a device buffer this function owns, so
    `olsFit`'s in-place mutation of them (their documented behaviour) is not
    visible to the caller through this surface.
    """
    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    var y = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var sw = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var w = ctx.enqueue_create_buffer[DType.float32](n_features)
    var cov = ctx.enqueue_create_buffer[DType.float32](n_features * n_features)
    var q = ctx.enqueue_create_buffer[DType.float32](n_features * n_features)
    var qs = ctx.enqueue_create_buffer[DType.float32](n_features * n_features)
    var s = ctx.enqueue_create_buffer[DType.float32](n_features)
    var ab = ctx.enqueue_create_buffer[DType.float32](n_features)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C05_OLS_PHASE (unmeasured opt-in arm; owner lane/expdel2-07-base) folded here 2026-11-15 by lane/expdel2-20-linear; code recoverable at 3c2a7a6d60.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C05_OLS_PHASE.expdel2-20-linear.patch; record in docs/TOMBSTONES.md.
    var inv = ctx.enqueue_create_buffer[DType.float32](n_features * n_features)
    var xa = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    var xa2 = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    ctx.enqueue_copy(dst_buf=y, src_ptr=y_ptr)
    ctx.enqueue_copy(dst_buf=sw, src_ptr=weight_ptr)
    ctx.synchronize()
    var trace = IdentityTrace()
    if trace.enabled:
        trace.header(
            String("ols n=") + String(n_rows) + " d=" + String(n_features)
            + " algo=" + String(OLS_ALGO_EIG) + " weighted"
        )
    var scales = Optional[DeviceBuffer[DType.float32]]()
    ols_fit_weighted_traced(
        ctx, x, y, w, cov, q, qs, s, ab, inv, xa, xa2, sw, True,
        n_rows, n_features, trace, scales, OLS_ALGO_EIG,
    )
    var hw = ctx.enqueue_create_host_buffer[DType.float32](n_features)
    ctx.enqueue_copy(dst_ptr=hw.unsafe_ptr(), src_buf=w)
    ctx.synchronize()
    _ = w^  # past the drain: the queued download reads it (lane w697c)
    for i in range(n_features):
        coef_ptr.unsafe_store(i, hw.unsafe_ptr().unsafe_load(i))
    _ = hw^
    _ = sw^


# ===========================================================================
# RIDGE (DEVIATION 545) -- the entry `mojolearn.Ridge` reaches
# ===========================================================================


def ridge_fit_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    alpha: Float32,
) raises:
    """`ridgeFit` through `ridge_fit_traced`'s guards and dispatch, with the
    identity card when `MOJOLEARN_IDENTITY_TRACE` is set (the same shape as
    `ols_fit_host`, DEVIATION 517). `fit_intercept` is the HOST centering
    `python/mojolearn/linear_model.py` does, exactly as for
    `LinearRegression`; the implemented `ridge_fit` sees a centered design and
    `fit_intercept=False`."""
    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    var y = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var w = ctx.enqueue_create_buffer[DType.float32](n_features)
    # TOMBSTONE: MOJOLEARN_IDN_LINEAR_PINNED_UPLOAD_OFF (pinned stage slower) deleted 2026-10-11 by 47a3af928; code recoverable at 47a3af928^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_LINEAR_PINNED_UPLOAD.patch; record in docs/TOMBSTONES.md.
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    fold_x_fill(ctx, y, Int(y_ptr), n_rows)  # (lane w1090: y too)
    ctx.synchronize()
    var trace = IdentityTrace()
    if trace.enabled:
        trace.header(
            String("ridge n=") + String(n_rows) + " d=" + String(n_features)
            + " algo=" + String(RIDGE_ALGO_EIG)
        )
    ridge_fit_traced(ctx, x, y, w, n_rows, n_features, alpha, trace, RIDGE_ALGO_EIG)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](n_features)
    ctx.enqueue_copy(dst_ptr=hw.unsafe_ptr(), src_buf=w)
    ctx.synchronize()
    _ = w^  # past the drain: the queued download reads it (lane w697c)
    for i in range(n_features):
        coef_ptr.unsafe_store(i, hw.unsafe_ptr().unsafe_load(i))
    _ = hw^


def ridge_fit_resident_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mu_ptr: MutPointer[Float32, MutUntrackedOrigin],
    ymean_ptr: MutPointer[Float64, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    alpha: Float32,
    center: Bool,
) raises:
    """Ridge's fit with X and y uploaded ONCE (lane apple-fast-ridgespeed,
    2026-10-03; `ols_fit_resident_host`'s shape).

    The Python route it replaces made four trips over the rows: `lm_col_sums`
    of X and of y, `lm_center` of X and of y (each an upload and a download
    of the full design) and `ridge_fit` (another upload of the centered X).
    Here X and y go up once and stay: the exact column sums (`col_sums_buf`),
    the means, the center (`center_buf`) and `ridgeEig` read the resident
    buffers. Same kernels, launch shapes and inputs as that route, so the
    same words. The means are `linear_model._column_means`' (float64 sum /
    rows, rounded once to float32); the y mean is returned in float64
    (`ymean_ptr[0]`) and y is shifted by its float32 rounding, as `_shift`
    does. The raw X, dead after the center, is the Gram's scratch."""
    if n_features <= 0:
        raise Error("ridgeFit: number of columns cannot be less than one")
    if n_rows <= 1:
        raise Error("ridgeFit: number of rows cannot be less than two")
    if n_features == 1:
        # (glm/linear_fit_run.mojo linear_ridge_run sends one column there)
        raise Error("RuntimeError: ridgeFit: one column is solved by the Cholesky solver, not by the eigenvalue solver")
    if alpha < Float32(0.0):
        raise Error("ridgeFit: alpha must be non-negative")
    var cells = n_rows * n_features
    var d_x = ctx.enqueue_create_buffer[DType.float32](cells)
    var d_y = ctx.enqueue_create_buffer[DType.float32](n_rows)
    fold_x_fill(ctx, d_x, Int(x_ptr), cells)  # THE FOLD X WORD (lane vdf-scope-linear4): host X, or a fold slot
    fold_x_fill(ctx, d_y, Int(y_ptr), n_rows)  # (lane w1090: y too)
    var w = ctx.enqueue_create_buffer[DType.float32](n_features)
    var trace = IdentityTrace()
    if trace.enabled:
        trace.header(
            String("ridge n=") + String(n_rows) + " d=" + String(n_features)
            + " algo=" + String(RIDGE_ALGO_EIG)
        )
    if center:
        var d_sx = ctx.enqueue_create_buffer[DType.uint64](n_features)
        var d_sy = ctx.enqueue_create_buffer[DType.uint64](1)
        col_sums_pair_buf(ctx, d_x, d_y, d_sx, d_sy, n_rows, n_features)
        var d_mx = ctx.enqueue_create_buffer[DType.float32](n_features)
        var d_my = ctx.enqueue_create_buffer[DType.float32](1)
        var h_s = ctx.enqueue_create_host_buffer[DType.uint64](n_features + 1)
        # TOMBSTONE: MOJOLEARN_PURITY_1_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear; code recoverable at a3181ec16f.
        # Restore: git apply experiments/removed/MOJOLEARN_PURITY_1_OFF.patch; record in docs/TOMBSTONES.md.
        # lane apple-fast-purity: the means on the device (soft binary64,
        # center_device.col_means_buf), downloaded once as the fit's outputs.
        var d_m64 = ctx.enqueue_create_buffer[DType.uint64](n_features + 1)
        col_means_buf(ctx, d_sx, d_sy, d_mx, d_my, d_m64, n_rows, n_features)
        ctx.enqueue_copy(dst_ptr=h_s.unsafe_ptr(), src_buf=d_m64)
        ctx.synchronize()
        for j in range(n_features + 1):
            var mean = bitcast[DType.float64](h_s.unsafe_ptr().unsafe_load(j))
            if j < n_features:
                mu_ptr.unsafe_store(j, mean.cast[DType.float32]())
            else:
                ymean_ptr.unsafe_store(0, mean)
        _ = d_m64^
        var d_cx = ctx.enqueue_create_buffer[DType.float32](cells)
        var d_cy = ctx.enqueue_create_buffer[DType.float32](n_rows)
        center_buf(ctx, d_x, d_mx, d_cx, n_rows, n_features)
        center_buf(ctx, d_y, d_my, d_cy, n_rows, 1)
        ctx.synchronize()
        trace.record_device[DType.float32](ctx, "ridge.input.A", d_cx, cells)
        trace.record_device[DType.float32](ctx, "ridge.input.b", d_cy, n_rows)
        trace.record_scalar_f32("ridge.input.alpha", alpha)
        # d_x is dead from here: the Gram's gemm_tn scratch.
        ridge_eig_scratch_traced(ctx, d_cx, n_rows, n_features, d_cy, alpha, w, d_x, trace)
        _ = h_s^
        _ = d_sx^
        _ = d_sy^
        _ = d_mx^
        _ = d_my^
        _ = d_cx^
        _ = d_cy^
    else:
        var xa = ctx.enqueue_create_buffer[DType.float32](cells)
        ctx.synchronize()
        trace.record_device[DType.float32](ctx, "ridge.input.A", d_x, cells)
        trace.record_device[DType.float32](ctx, "ridge.input.b", d_y, n_rows)
        trace.record_scalar_f32("ridge.input.alpha", alpha)
        ridge_eig_scratch_traced(ctx, d_x, n_rows, n_features, d_y, alpha, w, xa, trace)
        _ = xa^
    trace.record_device[DType.float32](ctx, "ridge.coef", w, n_features)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](n_features)
    ctx.enqueue_copy(dst_ptr=hw.unsafe_ptr(), src_buf=w)
    ctx.synchronize()
    for i in range(n_features):
        coef_ptr.unsafe_store(i, hw.unsafe_ptr().unsafe_load(i))
    _ = hw^
    _ = w^
    _ = d_x^
    _ = d_y^


# ===========================================================================
# LOGISTIC REGRESSION (DEVIATIONS 546-549) -- the entry
# `mojolearn.LogisticRegression` reaches
# ===========================================================================


def qn_fit_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    info_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    n_classes: Int,
    penalty_l1: Float64,
    penalty_l2: Float64,
    grad_tol: Float64,
    change_tol: Float64,
    max_iter: Int,
    linesearch_max_iter: Int,
    lbfgs_memory: Int,
    fit_intercept: Bool,
    penalty_normalized: Bool,
    has_sample_weight: Bool,
    sw_ptr: MutPointer[Float32, MutUntrackedOrigin],
    loss: Int = QN_LOSS_LOGISTIC,
    svr_eps: Float64 = 0.0,
    status: Int = 0,
    warm: Bool = False,
    history: Int = 0,
    intercept_scaling: Float64 = 0.0,
    csr: Bool = False,
    solver: Int = 0,
) raises -> Int:
    """`csr`: `x_ptr` is the address of a CSR block (core/member_abi.mojo
    MEMBER_X_CSR); its stored entries alone are uploaded, tested and read
    (glm/impl/qn/sparse_x.mojo). One choice a fit, here.
    `solver`: QNParams.solver (glm/impl/linear_model/qn.mojo QN_SOLVER_*).
    `warm` (lane w520-s1, LogisticRegression's warm_start): the solver
    starts from the `coef_ptr` words (its own layout) instead of zeros.
    `history` (lane w530-t11, store_history): the state's core FitHistory
    address for the solver loop; 0 keeps none.
    `intercept_scaling`: QNParams.intercept_scaling; 0 penalizes no intercept.
    `qnFit` (`qn.cuh:176-193`) for a dense row-major `X`, through
    `qn_fit_x`'s loss switch. `loss` is QN_LOSS_LOGISTIC (the default) with
    `n_classes == 2`, QN_LOSS_SOFTMAX with `n_classes > 2`, the two SVC
    losses with `n_classes == 2`, or one of the four regression losses
    (squared, absolute, the two SVR) with `n_classes == 1`
    (lane/expose-qn-objectives, 2026-09-20); `svr_eps` is the SVR
    sensitivity, non-negative, and must be 0 for every other loss. An
    unknown id or a mismatched `n_classes` is refused here by name before a
    buffer exists. `coef_ptr` holds `n_targets * (n_features
    + fit_intercept)` floats, cuML's column-major `W` (`w[c + C*j]`, the
    bias column last; `n_targets` is 1 for the logistic loss), zero-
    initialized here as `solvers/qn.pyx:552-554` does (no warm start).
    `info_ptr[0]` receives the final objective, `info_ptr[1]` the
    `OPT_RETCODE`; the return value is `num_iters`. Carries the identity
    card (`qn.*`); the logistic header line is the string it always was.

    `has_sample_weight` (lane sk-kernels): `sw_ptr` holds `n_rows` per-row
    weights, uploaded here and installed into the objective; unset, `sw_ptr`
    is never read (any valid pointer will do)."""
    qn_check_loss_args(loss, n_classes, svr_eps)
    qn_check_solver(solver, loss, penalty_l1, intercept_scaling)
    if csr:
        var held = QnSparseX(ctx, Int(x_ptr), n_rows, n_features)
        var word = qn_x_status(ctx, held.val, held.nnz, status)
        var unread = ctx.enqueue_create_buffer[DType.float32](1)
        var solved = qn_fit_resident[True](
            ctx, unread^, y_ptr, coef_ptr, info_ptr, n_rows, n_features, n_classes, penalty_l1, penalty_l2,
            grad_tol, change_tol, max_iter, linesearch_max_iter, lbfgs_memory, fit_intercept,
            penalty_normalized, has_sample_weight, sw_ptr, loss, svr_eps, status, 1, warm, history,
            intercept_scaling, held^, solver,
        )
        _ = word^
        return solved
    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    # TOMBSTONE: MOJOLEARN_IDN_LINEAR_PINNED_UPLOAD_OFF (pinned stage slower) deleted 2026-10-11 by 47a3af928; code recoverable at 47a3af928^.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_LINEAR_PINNED_UPLOAD.patch; record in docs/TOMBSTONES.md.
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    # `status` (lane a7c): the host address of the deferred finite status
    # word of X (core/admitted_finite_status.mojo; 0 when the door tested X
    # itself): the words just uploaded are tested on the device and the
    # word comes back under qn_fit_resident's first synchronize. A
    # non-finite X fits nothing (0 iterations, coef_ptr untouched); the
    # door refuses.
    var dstat = ctx.enqueue_create_buffer[DType.int32](1)
    if status != 0:
        enqueue_finite_word(ctx, x.unsafe_ptr(), n_rows * n_features, dstat, 0)
        ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=status), src_buf=dstat)
    var iters = qn_fit_resident(
        ctx, x^, y_ptr, coef_ptr, info_ptr, n_rows, n_features, n_classes, penalty_l1, penalty_l2,
        grad_tol, change_tol, max_iter, linesearch_max_iter, lbfgs_memory, fit_intercept,
        penalty_normalized, has_sample_weight, sw_ptr, loss, svr_eps, status, 1, warm, history,
        intercept_scaling, solver=solver,
    )
    _ = dstat^
    return iters


#: lane fam2-linear (2026-10-04): LinearSVC one-vs-rest crossed the bus with
#: X once per class (`svm.py` called `qn_fit` per class, each uploading the
#: whole design and a host-built 0/1 target). `qn_fit_ovr_host` uploads X and
#: the int32 class codes once, builds every 0/1 target on the device and
#: hands each class's solver a device copy of X. Same fits, same bits.
# TOMBSTONE: MOJOLEARN_QN_OVR_ONE_UPLOAD_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear; the MOJOLEARN_IDN_ALL_OFF term goes with it here; code recoverable at 021105e119.
# Restore: git apply experiments/removed/MOJOLEARN_QN_OVR_ONE_UPLOAD_OFF.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime QN_OVR_ONE_UPLOAD removed with its readers in bindings/_mojolearn_estimators.mojo and glm/logistic_native_device.mojo.)


def _ovr_target_kernel(
    codes: MutPointer[Int32, MutAnyOrigin],
    y: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    cls: Int32,
):
    """y[i] = 1.0 where codes[i] == cls, else 0.0 (`OvrSelector`,
    `linear.cu:50-54`). Integer compare; both stored values are exact."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        var hit = codes.unsafe_load(i) == cls
        y.unsafe_store(i, Float32(1.0) if hit else Float32(0.0))


def qn_fit_ovr_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    codes_ptr: MutPointer[Int32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    info_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    first_class: Int,
    n_fits: Int,
    penalty_l1: Float64,
    penalty_l2: Float64,
    grad_tol: Float64,
    change_tol: Float64,
    max_iter: Int,
    linesearch_max_iter: Int,
    lbfgs_memory: Int,
    fit_intercept: Bool,
    penalty_normalized: Bool,
    loss: Int,
    has_sample_weight: Bool,
    sw_ptr: MutPointer[Float32, MutUntrackedOrigin],
    history: Int = 0,
    intercept_scaling: Float64 = 0.0,
    csr: Bool = False,
) raises:
    """`csr`: `x_ptr` is the address of a CSR block (`qn_fit_host`), uploaded
    and transposed once for every machine.
    `history` (lane w530-t11, store_history): the member state's core
    FitHistory address; each fit's solver appends its rows (QNParams.history)
    and the fit's group is closed after it. 0 keeps none.
    `intercept_scaling`: QNParams.intercept_scaling; 0 penalizes no intercept.
    One-vs-rest `qnFit` for the binary classification losses: `n_fits`
    independent fits, fit `k` on the target `codes == first_class + k`, each
    exactly `qn_fit_host(..., n_classes=2, loss)` on that target. X and the
    codes cross the bus once. `coef_ptr` receives `n_fits` rows of
    `n_features + fit_intercept` floats (row k = fit k); `info_ptr` receives
    three floats per fit: objective, OPT_RETCODE, num_iters.
    `has_sample_weight` (lane sk-kernels): `sw_ptr` holds `n_rows` per-row
    weights, uploaded once and shared by every fit. Unset, `sw_ptr` is
    never read."""
    qn_check_loss_args(loss, 2, 0.0)
    if n_fits <= 0 or n_rows <= 0:
        raise Error("qn_fit_ovr: n_rows and n_fits must be positive")
    var n_param = n_features + (1 if fit_intercept else 0)
    var x = ctx.enqueue_create_buffer[DType.float32](1 if csr else n_rows * n_features)
    var codes = ctx.enqueue_create_buffer[DType.int32](n_rows)
    var sparse = Optional[QnSparseX]()
    if csr:
        sparse = Optional[QnSparseX](QnSparseX(ctx, Int(x_ptr), n_rows, n_features))
        qn_sparse_ready(ctx, sparse.value())
        sparse.value().shard_room(1)
    else:
        fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    # (lane w1090: the codes too, host words as before or a slot's; audit w1090b: as int32 words, never through a float view)
    fold_x_fill_i32(ctx, codes, Int(codes_ptr), n_rows)
    var sw_all = ctx.enqueue_create_buffer[DType.float32](n_rows if has_sample_weight else 1)
    if has_sample_weight:
        fold_x_fill(ctx, sw_all, Int(sw_ptr), n_rows)  # host weights, or THE FOLD X WORD of a slot (lane w1090c)
    ctx.synchronize()
    var pams = QNParams.default()
    pams.loss = loss
    pams.penalty_l1 = penalty_l1
    pams.penalty_l2 = penalty_l2
    pams.grad_tol = grad_tol
    pams.change_tol = change_tol
    pams.max_iter = max_iter
    pams.linesearch_max_iter = linesearch_max_iter
    pams.lbfgs_memory = lbfgs_memory
    pams.fit_intercept = fit_intercept
    pams.penalty_normalized = penalty_normalized
    pams.history = history
    pams.intercept_scaling = intercept_scaling
    # lane n2-cd-qn-glm-loops: every fit's weights land in one device block
    # (row k = fit k) and come home once after the last fit, where each fit
    # used to download its row behind its own wait
    var w_all = ctx.enqueue_create_buffer[DType.float32](n_fits * n_param)
    var hw = ctx.enqueue_create_host_buffer[DType.float32](n_fits * n_param)
    # one weight buffer for every fit: fit k's row is copied out (stream
    # order) before fit k + 1's memset clears it
    var w = ctx.enqueue_create_buffer[DType.float32](n_param)
    # X's columns on the devices of a plan of several, made by the first fit's first gradient and lent from fit to fit
    # (each fit packed X and sent it again); empty on one device
    var column_shards = List[GradientColumnShard]()
    for k in range(n_fits):  # driver-loop: over the one-vs-rest fits, X shared
        # the solver takes X and y by transfer. X is the one resident upload
        # shared by every class: the handle is copied (a reference count), not
        # the n_rows x n_features words. The QN objective only reads X
        # (`GLMWithData`: gemv / gemm / the fused gradient kernels take it as
        # an input; nothing stores into it), so fit k sees the same bytes the
        # per-class device-to-device copy gave it (lane consol-n0-readmission:
        # that copy was n_rows x n_features words per class). The target is
        # built on the device per class, nothing over the bus.
        var xk = x
        var yk = ctx.enqueue_create_buffer[DType.float32](n_rows)
        ctx.enqueue_function[_ovr_target_kernel](
            codes.unsafe_ptr(), yk.unsafe_ptr(), Int32(n_rows), Int32(first_class + k),
            grid_dim=((n_rows + 255) // 256, 1, 1), block_dim=(256, 1, 1),
        )
        ctx.enqueue_memset(w, Float32(0.0))
        var swk = Optional[DeviceBuffer[DType.float32]]()
        if has_sample_weight:
            # shared like X: the weighted arm only reads the weights
            # (`qn_row_weight_kernel`)
            var swb = sw_all
            swk = Optional[DeviceBuffer[DType.float32]](swb^)
        # no wait here: the target kernel and the memset are ordered before
        # the solver's launches on the same context (lane n2-cd-qn-glm-loops)
        var trace = IdentityTrace()
        if trace.enabled:
            trace.header(
                qn_loss_name(loss) + " n=" + String(n_rows) + " d=" + String(n_features)
                + " loss=" + String(loss)
            )
        var fx = Float32(0.0)
        var iters = 0
        var ret = 0
        if csr:  # (one test a machine's fit; the handles of the one upload are shared, as X's)
            ret = qn_fit_x[True](
                ctx, pams, xk^, yk^, n_rows, n_features, 2, w, fx, iters,
                has_sample_weight, trace, Float32(0.0), swk^, sparse.copy(),
            )
        else:
            ret = qn_fit_x_shared[False](
                ctx, pams, xk^, yk^, n_rows, n_features, 2, w, fx, iters,
                has_sample_weight, trace, Float32(0.0), swk^, None, column_shards,
            )
        ctx.enqueue_copy(
            dst_buf=w_all.create_sub_buffer[DType.float32](k * n_param, n_param), src_buf=w
        )
        info_ptr.unsafe_store(3 * k, fx)
        info_ptr.unsafe_store(3 * k + 1, Float32(ret))
        info_ptr.unsafe_store(3 * k + 2, Float32(iters))
        if history != 0:
            history_at(history)[].end_group()  # store_history: this machine's rows end here (lane w530-t11)
    ctx.enqueue_copy(dst_ptr=hw.unsafe_ptr(), src_buf=w_all)
    ctx.synchronize()
    unsafe_memcpy(dest=coef_ptr, src=hw.unsafe_ptr(), count=n_fits * n_param)
    _ = w^
    _ = w_all^
    _ = hw^
    _ = sw_all^
    _ = codes^
    _ = x^
    _ = sparse^
    _ = column_shards^


def qn_decision_function_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    fit_intercept: Bool,
    n_classes: Int = 1,
    status: Int = 0,
    csr: Bool = False,
) raises:
    """`qnDecisionFunction` (`qn.cuh:231-243`): `scores = X w + b` on the
    device, the fitted `W` layout in. `n_classes` (lane/logistic-multiclass,
    2026-09-14) is 1 for the binary logistic shape, the default and the
    only value until that day: `n_targets = 1`, `scores` is `n_rows`
    floats, `predict` is `z > 0` and `predict_proba` the sigmoid, both in
    the Python layer. `n_classes > 2` is the softmax shape: `w` is the
    column-major `C x dims` block, `n_targets = C`, and `scores` is
    `n_rows * C` floats, `scores[i*C + c]` (row-major, which IS cuML's
    column-major `z[c + C*i]`, `glm_base.mojo::linear_fwd`); `predict` is
    the row argmax and `predict_proba` the softmax (`qn_softmax_host`).
    `status` (lane a8c): the host address of the deferred finite status
    word of X (glm/qn_infer.mojo `qn_x_status`), 0 when the door tested X.
    `csr`: `x_ptr` is the address of a CSR block (`qn_fit_host`)."""
    var n_targets = n_classes if n_classes > 2 else 1
    var scores = ctx.enqueue_create_buffer[DType.float32](n_rows * n_targets)
    qn_decision_function_device(ctx, x_ptr, coef_ptr, scores, n_rows, n_features, fit_intercept, n_classes, status, csr)
    if Int(out_ptr) < 0:
        # a hand-off slot (lane w1041; core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT): the scores stay on the device
        fold_x_store_into(ctx, Int(out_ptr), scores, n_rows * n_targets)
        _ = scores^
        return
    var hs = ctx.enqueue_create_host_buffer[DType.float32](n_rows * n_targets)
    ctx.enqueue_copy(dst_ptr=hs.unsafe_ptr(), src_buf=scores)
    ctx.synchronize()
    # lane a8c: one copy of the downloaded scores (was a per-word host loop)
    unsafe_memcpy(dest=out_ptr, src=hs.unsafe_ptr(), count=n_rows * n_targets)
    _ = hs^
    _ = scores^


def qn_decision_function_device(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    mut scores: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_features: Int,
    fit_intercept: Bool,
    n_classes: Int,
    status: Int = 0,
    csr: Bool = False,
) raises:
    """`qn_decision_function_host` with the scores left in the caller's
    device buffer (`n_rows * n_targets` floats, the same layout): the same
    uploads, the same `qn_decision_function` launch, no download. The fused
    `qn_proba` entry applies the link to this buffer on the device.
    `status`: as `qn_decision_function_host`'s, delivered by this call's
    synchronize."""
    # ne2-g-linear (N357): split out of qn_decision_function_host so the
    # scores of predict_proba stay on the device; the host entry above is
    # this call plus its download, statement for statement as before.
    # Lane a8c: the decision over the resident X is glm/qn_infer.mojo's.
    var n_targets = n_classes if n_classes > 2 else 1
    if csr:
        qn_scores_sparse(ctx, Int(x_ptr), coef_ptr, scores, n_rows, n_features, fit_intercept, n_targets, status)
        return
    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    var dstat = qn_x_status(ctx, x, n_rows * n_features, status)
    var w = qn_scores_resident(ctx, x, coef_ptr, scores, n_rows, n_features, fit_intercept, n_targets)
    ctx.synchronize()
    _ = x^
    _ = w^
    _ = dstat^


def qn_predict_sparse_host(
    ctx: DeviceContext,
    block: Int,
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Int64, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    fit_intercept: Bool,
    n_classes: Int,
    status: Int = 0,
) raises:
    """`qn_predict` of the CSR block at `block`: the class codes of
    `qn_predict_binary_host` (`n_classes` at most 2) or
    `qn_predict_multiclass_host`, by their kernels, over the sparse scores."""
    if n_rows <= 0:
        return
    var n_targets = n_classes if n_classes > 2 else 1
    var scores = ctx.enqueue_create_buffer[DType.float32](n_rows * n_targets)
    qn_scores_sparse(ctx, block, coef_ptr, scores, n_rows, n_features, fit_intercept, n_targets, status)
    qn_codes_of_scores(ctx, scores, out_ptr, n_rows, n_targets)
    _ = scores^


def qn_predict_binary_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Int64, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    fit_intercept: Bool,
    status: Int = 0,
) raises:
    """Binary `qn_predict`, retaining the score and threshold boundary in
    native code so Python never materializes scalar score/code objects.
    `status`: as `qn_decision_function_host`'s."""
    # lane cgr4-download-loop: the threshold runs on the device and the codes
    # download straight into the caller's buffer (was a host loop over rows);
    # lane a8c: over the resident X (glm/qn_infer.mojo qn_codes_resident).
    if n_rows <= 0:
        return
    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    var dstat = qn_x_status(ctx, x, n_rows * n_features, status)
    qn_codes_resident(ctx, x, coef_ptr, out_ptr, n_rows, n_features, fit_intercept, 1)
    _ = x^
    _ = dstat^
# TOMBSTONE: MOJOLEARN_OLS_FAST_DEVICE_CENTER (DROPPED-semantics) deleted 2026-10-03 by dd83da010; code recoverable at dd83da010^.
# Restore: git apply experiments/removed/MOJOLEARN_OLS_FAST_DEVICE_CENTER.patch; record in docs/TOMBSTONES.md.


#: lane fam2-linear (2026-10-04): multiclass `LogisticRegression.predict`
#: took the row argmax on the host (`_labels.argmax_rows`) after the device
#: scored. The argmax now runs on the device (one thread per row) and the
#: int64 codes download straight into the caller's buffer.
#: No bit moves: the same strict `>` from column 0.
# TOMBSTONE: MOJOLEARN_QN_DEV_ARGMAX_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-20-linear; the MOJOLEARN_IDN_ALL_OFF term goes with it here; code recoverable at 4218560b53.
# Restore: git apply experiments/removed/MOJOLEARN_QN_DEV_ARGMAX_OFF.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: comptime QN_DEV_ARGMAX removed with its readers in bindings/_mojolearn_estimators.mojo and glm/logistic_native_device.mojo.)


# Lane a8c: the code kernels (`_positive_code_kernel`, `_argmax_key`,
# `_row_argmax_code_kernel`) moved, unchanged, to glm/qn_infer.mojo
# (`qn_positive_code_kernel`, `qn_row_argmax_code_kernel`).


def qn_predict_multiclass_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Int64, MutUntrackedOrigin],
    n_rows: Int,
    n_features: Int,
    fit_intercept: Bool,
    n_classes: Int,
    status: Int = 0,
) raises:
    """Multiclass `qn_predict` (`n_classes > 2`): the softmax decision
    function and the row argmax both on the device; the int64 class codes
    are the only download. `status`: as `qn_decision_function_host`'s."""
    if n_classes <= 2:
        raise Error("qn_predict_multiclass: n_classes must exceed 2, got " + String(n_classes))
    if n_rows <= 0:
        return
    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_features)
    fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_features)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
    var dstat = qn_x_status(ctx, x, n_rows * n_features, status)
    qn_codes_resident(ctx, x, coef_ptr, out_ptr, n_rows, n_features, fit_intercept, n_classes)
    _ = x^
    _ = dstat^
