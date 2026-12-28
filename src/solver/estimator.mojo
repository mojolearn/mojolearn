# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Host-pointer surfaces for the coordinate-descent section: Lasso, ElasticNet.

**THIS IS THE ENTRY THE PYTHON PACKAGE USES.**
`bindings/_mojolearn_solver.mojo` calls `cd_fit_host` and `cd_predict_host`,
and `python/mojolearn/_solver_impl.py` calls those, so everything below is
what a `mojolearn.Lasso().fit(X, y)` actually runs. The shape is
`dbscan/estimator.mojo`'s and `glm/estimator.mojo`'s: host pointers in,
device buffers owned here for exactly one call, results read back, nothing
retained.

The implemented solver is `solver/impl/cd.mojo` (cuML
`cpp/src/solver/cd.cuh`, pinned at `v26.08.00` = `265b9da`); the lane's
README, `NOT_IMPLEMENTED.tsv` are the record of what is and is
not in it. Nothing here re-decides any of that: every guard cdFit carries is
reached through `cd_fit_traced`, and this file adds no guard of its own
beyond the two shape checks below.

THE DESIGN MATRIX IS COLUMN-MAJOR
---------------------------------
`cdFit` takes `input` in cuML's `F` order: element `(i, j)` of an
`n_rows x n_cols` design lives at `j * n_rows + i`. `x_ptr` here is that
layout, NOT the row-major layout every other host surface in this repository
takes. The Python layer does the conversion with `np.asfortranarray` and
names the copy, because doing it here would be a scalar host loop over
`n_rows * n_cols` elements in Mojo where numpy has a blocked one.
`cd_predict_host`'s `x_ptr` is column-major for the same reason
(`linearRegH` reads the same layout, `solver/impl/functions/linear_reg.mojo`).

==========================================================================
DEVIATION 880 -- THE CALLER'S DESIGN MATRIX IS NOT MUTATED
==========================================================================
WHAT THEIRS DOES: `cdFit` centers `input` and `labels` IN PLACE under
`fit_intercept` (`preProcessData`) and un-centers them at the end
(`postProcessData`), and the un-centering does not restore the original
bits -- `x + mu` after `x - mu` is not `x` in float32. cuML's Python hands
the user's own device array to that function, so a cuML `ElasticNet.fit`
leaves the caller's `X` and `y` subtly changed.

WHAT OURS DOES: `cd_fit_host` copies `x_ptr` and `y_ptr` into device
buffers it owns and the centering happens there, so the caller's arrays
come back byte for byte as they went in. This is a DEPARTURE from theirs
and it is recorded here rather than being silently better, because the
difference is observable: a caller who fits twice on the same array gets
the same answer here and does not there.

The cost is one device-resident copy of `X`, which the host-pointer
boundary requires anyway (there is no way to hand a numpy buffer to a
kernel without it), so the deviation is free.

WHAT IS REFUSED, AND WHERE
--------------------------
Every refusal below is `cd.mojo`'s, reached from here, not re-implemented:
`loss != SQRD_LOSS`, `n_cols <= 0`, `n_rows <= 1`,
`alpha < 0`, `l1_ratio` outside `[0, 1]`, and DEVIATION 613's non-finite
`alpha` / NaN `l1_ratio` / NaN `tol`. `shuffle=true` (`selection='random'`)
is served since lane w689 with `seed` (the estimator's random_state): the
coordinate of each visit is drawn by solver/impl/cd_selection.mojo on every
route and both columns. `has_sample_weight` with `sw_ptr` (lane sk-kernels) runs the
weighted fit of `solver/impl/cd_weighted.mojo`; `sw_ptr` is not read when
it is False (callers pass any valid float pointer).

THE IDENTITY CARD
-----------------
`cd_fit_host` calls `cd_fit_traced` with a live `IdentityTrace()`, so
`MOJOLEARN_IDENTITY_TRACE=<path>` set around a Python fit writes the same
20-record `cd.*` card `solver/cd_main.mojo` writes for the same problem.
That is DEVIATION 517's lesson applied here before it could be repeated:
the one path with a Python user on the other end must not be the one path
that cannot leave a card. The trace is off unless the variable is set.
"""

from max.gpu.host import DeviceContext

from core.fold_x_device import fold_x_emit, fold_x_fill
from core.identity_trace import IdentityTrace
from core.column_stats import CUDA_MAX_GRID_YZ, TRANSPOSE_TILE, transpose_kernel
from solver.impl.cd import CD_FAST_ROWMAJOR, CdLaunch, cd_fast_rowmajor_serves, cd_fit_traced, cd_predict
from solver.impl.solvers.params import LOSS_SQRD_LOSS
from solver.impl.cd_weighted import cd_fit_weighted
from solver.impl.cd_gram_rule import CD_PRECOMPUTE_AUTO, CD_PRECOMPUTE_FALSE, CD_PRECOMPUTE_GIVEN


def cd_fit_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    info_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_cols: Int,
    fit_intercept: Bool,
    epochs: Int,
    alpha: Float32,
    l1_ratio: Float32,
    tol: Float32,
    shuffle: Bool,
    has_sample_weight: Bool,
    sw_ptr: MutPointer[Float32, MutUntrackedOrigin],
    row_major: Bool = False,
    positive: Bool = False,
    precompute: Int = CD_PRECOMPUTE_AUTO,
    warm: Bool = False,
    seed: Int = 0,
    given_gram: Optional[List[Float32]] = None,
) raises -> Int:
    """`cdFit` over host pointers. Returns `n_iter` (the epochs actually run).

    `given_gram` (lane w732, scikit-learn's precompute given as an array; with precompute = CD_PRECOMPUTE_GIVEN only):
    `cd_fit_traced`'s n_cols x n_cols matrix. A caller that gives one gives THREE info words: `info_ptr[2]` receives 1
    when the matrix was put aside (the caller warns), else 0; every other caller's two words are as before.

    `shuffle` / `seed` (lane w689, scikit-learn's selection='random' and random_state): `cd_fit_traced`'s (the weighted
    fit's too); a cyclic fit never reads `seed`.

    `warm` (lane w659, scikit-learn's warm_start=True): the `n_cols` words at `coef_ptr` are the starting
    coefficients, uploaded once in place of the zero fill below; `cd_fit_traced` (and the weighted fit) set the
    residual up from them. A cold fit (the default) never reads `coef_ptr` and fills zeros as before.

    `positive` (lane w643, scikit-learn's positive=True): every coefficient is kept >= 0 (`cd_fit_traced`'s
    `positive`, the weighted fit's too). `precompute` (lane w643b; three-valued, lane w643a: CD_PRECOMPUTE_FALSE,
    _TRUE, _AUTO of solver/impl/cd_gram_rule.mojo): the route rule's word (`cd_fit_traced`'s `precompute`, the
    weighted fit's too).

    `row_major` (lane/gap-nv-classical2): `x_ptr` is the caller's C-ORDER
    design and is transposed on the device below. Under FAST on Apple with
    `-D MOJOLEARN_CD_FAST_ROWMAJOR` (lane/apple-fast-linear, 2026-10-02) a
    shape the grid Gram serves skips that transpose: `cd_fit_traced` reads
    the row-major tiles as they are (no centering passes either).

    `x_ptr` is COLUMN-MAJOR `n_rows x n_cols` float32 (see the module
    docstring); `y_ptr` is `n_rows`; `coef_ptr` receives `n_cols` floats;
    `info_ptr[0]` receives the intercept (0.0 when `fit_intercept` is False,
    which is the literal `cd_fit_traced` returns, not a computed zero) and
    `info_ptr[1]` the duality gap of the last check over the rows
    (scikit-learn's dual_gap_; lane w520-s1a): `info_ptr` holds two words.

    THE COEFFICIENT VECTOR IS ZEROED HERE UNLESS `warm` SAYS OTHERWISE.
    A cold fit is a pure function of `(X, y, params)` and not of whatever was in the caller's output array; a warm
    fit (lane w659) is a pure function of `(X, y, params, the starting coefficients)`, which the member passes
    explicitly (its own fitted coef_), so neither reads stale words.
    """
    if n_rows < 1 or n_cols < 1:
        raise Error(
            "cd_fit_host needs n_rows and n_cols >= 1: got "
            + String(n_rows) + ", " + String(n_cols)
        )
    if epochs < 0:
        raise Error(
            "cd_fit_host: max_iter cannot be negative, got " + String(epochs)
        )

    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_cols)
    var y = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var coef = ctx.enqueue_create_buffer[DType.float32](n_cols)
    # `want_residual` is False below, so this never receives a copy; it
    # exists because `cd_fit_traced` takes the destination by `mut`.
    var residual_out = ctx.enqueue_create_buffer[DType.float32](1)
    ctx.synchronize()

    var rm_grid = False
    comptime if CD_FAST_ROWMAJOR:
        # the weighted fit scales column-major rows; it never takes the grid. Lane w643a: nor does precompute=False
        # (the grid is a Gram path; that fit is transposed and takes the row sweeps)
        rm_grid = (
            row_major and not has_sample_weight
            and precompute != CD_PRECOMPUTE_FALSE
            and precompute != CD_PRECOMPUTE_GIVEN  # lane w732: a given matrix is checked on the column-major design
            and cd_fast_rowmajor_serves(n_rows, n_cols)
        )
    if rm_grid:
        # lane/apple-fast-linear: the C-order design goes up AS IT IS and the
        # FAST Apple grid Gram reads its row-major tiles (no transpose pass)
        fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_cols)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
        fold_x_fill(ctx, y, Int(y_ptr), n_rows)  # THE FOLD WORD for y too (lane vdf-scope-linear3): host y, or a fold slot
        ctx.enqueue_memset(coef, Float32(0.0))
        ctx.synchronize()
    elif row_major:
        # lane/gap-nv-classical2: a C-order design crosses as it is and is
        # transposed ON THE DEVICE (`transpose_kernel` moves words, no
        # arithmetic), instead of a host transpose inside the fit's clock.
        var xr = ctx.enqueue_create_buffer[DType.float32](n_rows * n_cols)
        fold_x_fill(ctx, xr, Int(x_ptr), n_rows * n_cols)  # THE FOLD X WORD: host X as before, or a fold slot (C order)
        ctx.enqueue_function[transpose_kernel](
            x.unsafe_ptr(), xr.unsafe_ptr(), Int32(n_rows), Int32(n_cols),
            grid_dim=(
                (n_cols + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE,
                min((n_rows + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE, CUDA_MAX_GRID_YZ),
                1,
            ),
            block_dim=(TRANSPOSE_TILE, TRANSPOSE_TILE, 1),
        )
        fold_x_fill(ctx, y, Int(y_ptr), n_rows)  # THE FOLD WORD for y too (lane vdf-scope-linear3): host y, or a fold slot
        ctx.enqueue_memset(coef, Float32(0.0))
        ctx.synchronize()
        _ = xr^
    else:
        # A fold slot is C order; this branch reads F order, which is the same
        # words only for one column (the member sends a fold word with
        # row_major for more than one column, core/cd_member.mojo).
        if Int(x_ptr) < 0 and n_cols > 1:
            raise Error("cd_fit_host: a fold X word is C order; pass row_major for more than one column")
        fold_x_fill(ctx, x, Int(x_ptr), n_rows * n_cols)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
        fold_x_fill(ctx, y, Int(y_ptr), n_rows)  # THE FOLD WORD for y too (lane vdf-scope-linear3): host y, or a fold slot
        ctx.enqueue_memset(coef, Float32(0.0))
        ctx.synchronize()
    if warm:
        # lane w659 (warm_start=True): the starting coefficients over the zero fill, one upload of n_cols words per
        # fit on every branch above (the caller's buffer, read once); a cold fit skips this one Bool test
        ctx.enqueue_copy(dst_buf=coef, src_ptr=coef_ptr)
        ctx.synchronize()

    # The trace reads MOJOLEARN_IDENTITY_TRACE and is disabled unless it is
    # set. `cd_fit_traced` writes its own header line, so none is written
    # here (`glm/estimator.mojo` writes one because `ols_fit_traced` does
    # not; the two are not the same shape and copying that line would put
    # two headers on one card).
    var trace = IdentityTrace()
    var n_iter = 0
    var intercept = Float32(0.0)
    var gap = 0.0  # the last duality gap (cd_fit_traced; lane w520-s1a)
    var put_aside = False  # a given Gram matrix the fit put aside (lane w732)
    if has_sample_weight:
        # lane sk-kernels: `sw_ptr` holds n_rows checked weights
        # (`solver/impl/cd_weighted.mojo`); the guards `cd_fit_traced` owns
        # (alpha, l1_ratio, tol) run inside it on the transformed problem.
        # Lane w689: shuffle (selection='random') is served there too (it was refused here).
        var sw = ctx.enqueue_create_buffer[DType.float32](n_rows)
        fold_x_fill(ctx, sw, Int(sw_ptr), n_rows)  # THE FOLD WORD for the weights (lane vdf-scope-linear3)
        ctx.synchronize()
        var wout = cd_fit_weighted(
            ctx, x, n_rows, n_cols, y, coef, sw, fit_intercept, epochs,
            LOSS_SQRD_LOSS, alpha, l1_ratio, tol, trace, "cd",
            CdLaunch.default(), positive, precompute, warm, shuffle, seed, given_gram,
        )
        n_iter = wout[0]
        intercept = wout[1]
        gap = wout[2]
        put_aside = wout[3]
        _ = sw^
    else:
        var out = cd_fit_traced(
            ctx, x, n_rows, n_cols, y, coef,
            fit_intercept, epochs, LOSS_SQRD_LOSS, alpha, l1_ratio, shuffle,
            tol, has_sample_weight, trace, "cd", CdLaunch.default(),
            residual_out, False, rm_grid, positive, precompute, warm, seed, given_gram,
        )
        n_iter = out[0]
        intercept = out[1]
        gap = out[2]
        put_aside = out[3]

    var hc = ctx.enqueue_create_host_buffer[DType.float32](n_cols)
    ctx.synchronize()
    ctx.enqueue_copy(dst_ptr=hc.unsafe_ptr(), src_buf=coef)
    ctx.synchronize()
    for i in range(n_cols):
        coef_ptr.unsafe_store(i, hc.unsafe_ptr().unsafe_load(i))
    info_ptr.unsafe_store(0, intercept)
    # info[1]: scikit-learn's dual_gap_, the last duality gap over the rows (lane w520-s1a: every caller sends two
    # info words)
    info_ptr.unsafe_store(1, Float32(gap / Float64(n_rows)))
    if precompute == CD_PRECOMPUTE_GIVEN:
        info_ptr.unsafe_store(2, Float32(1.0) if put_aside else Float32(0.0))

    # [[mojo-buffer-freed-at-last-use]]: every buffer outlives the queue.
    _ = hc^
    _ = x^
    _ = y^
    _ = coef^
    _ = residual_out^
    return n_iter


def cd_predict_host(
    ctx: DeviceContext,
    x_ptr: MutPointer[Float32, MutUntrackedOrigin],
    coef_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n_rows: Int,
    n_cols: Int,
    intercept: Float32,
) raises:
    """`cdPredict` over host pointers (`cd.cuh:331-346` in the
    `upstream/cuml-v26.08.00` checkout, 265b9da). `x_ptr` is COLUMN-MAJOR `n_rows x n_cols`; `out_ptr` receives
    `n_rows` floats.

    `cdPredict` REFUSES `n_rows <= 1` exactly as `cdFit` does (their
    `ASSERT(n_rows > 1, ...)`), so predicting on a single row raises by
    name rather than returning one number. That is theirs, carried, and the
    Python layer says so on the class.
    """
    if n_rows < 1 or n_cols < 1:
        raise Error(
            "cd_predict_host needs n_rows and n_cols >= 1: got "
            + String(n_rows) + ", " + String(n_cols)
        )

    var x = ctx.enqueue_create_buffer[DType.float32](n_rows * n_cols)
    var coef = ctx.enqueue_create_buffer[DType.float32](n_cols)
    var preds = ctx.enqueue_create_buffer[DType.float32](n_rows)
    ctx.synchronize()

    if Int(x_ptr) < 0:
        # THE FOLD X WORD (core/fold_x_device.mojo, lane vdf-scope-linear2):
        # a model-selection fold's rows in a device store slot, C order. One
        # device copy, then the fit's own `transpose_kernel` into the F order
        # `cd_predict` reads (it moves words, no arithmetic: the same bytes
        # the member's host transpose of a gathered fold hands this entry).
        var xr = ctx.enqueue_create_buffer[DType.float32](n_rows * n_cols)
        fold_x_fill(ctx, xr, Int(x_ptr), n_rows * n_cols)
        ctx.enqueue_function[transpose_kernel](
            x.unsafe_ptr(), xr.unsafe_ptr(), Int32(n_rows), Int32(n_cols),
            grid_dim=(
                (n_cols + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE,
                min((n_rows + TRANSPOSE_TILE - 1) // TRANSPOSE_TILE, CUDA_MAX_GRID_YZ),
                1,
            ),
            block_dim=(TRANSPOSE_TILE, TRANSPOSE_TILE, 1),
        )
        ctx.enqueue_copy(dst_buf=coef, src_ptr=coef_ptr)
        ctx.synchronize()
        _ = xr^
    else:
        ctx.enqueue_copy(dst_buf=x, src_ptr=x_ptr)
        ctx.enqueue_copy(dst_buf=coef, src_ptr=coef_ptr)
        ctx.synchronize()

    cd_predict(ctx, x, n_rows, n_cols, coef, intercept, preds, LOSS_SQRD_LOSS)

    # straight into the caller's words, or its hand-off slot (lane w1041; core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT):
    # it came through a pinned buffer and a host loop over the rows, with a wait before the copy; waits once
    fold_x_emit(ctx, preds, Int(out_ptr), n_rows)

    # [[mojo-buffer-freed-at-last-use]]
    _ = x^
    _ = coef^
    _ = preds^
