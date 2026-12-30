# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Opt-in nonseasonal AutoARIMA order fits batched by Kalman dimension.

Orders keep separate parameter vectors, Jones transforms and GPU L-BFGS
state. Their gradient members share a contiguous Kalman workspace and one
filter launch per dimension, improving occupancy for the small board batch.
Output rows retain input grid order, so Python's first-minimum IC tie rule
is unchanged. No order pruning or approximation is performed.

lane/fam2-timeseries (2026-10-04), IDENTICAL on every vendor, each with its
own `_OFF` (FAST builds unchanged):

ARIMA_ORDER_CAP (its `_OFF` deleted 2026-11-15). The group's held
workspace was unbounded under IDENTICAL (members = batch x sum over the
group's orders of N + 1, four float32 arrays of members x n_obs). A group is
now split, in grid order, into chunks whose members x n_obs stay under
`eval_ws_fits`' bound; a search holding ONE order that alone exceeds it
returns 0 before any device work, and the caller takes the per-order fits
(whose evaluation has its own bound). Chunking moves no bit: every order
keeps its own parameters and every member is its own filter thread.

ARIMA_ORDER_DEVICE (its `_OFF` deleted 2026-11-15). The search
stays on the device between the upload and one final download: each order's
starting point goes from `pack` straight into its optimizer (was a download,
a host finite walk and a re-upload per order; the finite test is a device
flag read with the first poll), and the log-likelihood at each optimum is
ONE more grouped evaluation at `x` (member 0 of each order: the same unpack,
Jones transform and filter recurrence `_loglike_at` ran one order at a time
after downloading and re-uploading `x`), marked -inf on a refusal code by
`order_ll_kernel`.

ARIMA_ORDER_SEASONAL (its `_OFF` deleted 2026-11-15; needs
ORDER_DEVICE). Seasonal grids (P, Q, one D, one s) take the grouped search:
orders are grouped by r = max(p + s P, q + s Q + 1) and k after one shared
differencing (d, D, s), r <= 5. The orders of a grid that are wider run beside each other, an evaluation each
(`_wide_orders`, lane w1180c; before, one of them sent the whole grid to per-order fits), and so do the conditional
optima of a 'css' or 'css-ml' search, whatever their width (arima/impl/css_order_set.mojo).

ARIMA_ORDER_IC_DEVICE (its `_OFF` deleted 2026-11-15; needs
ORDER_DEVICE). The information criterion and the first-minimum order choice
run on the device (`order_ic_argmin_kernel`): ic = fma(-2, loglike, penalty)
in float32, one rounding (the product is exact, so no contraction choice
exists), `np.argmin`'s rule. Only the chosen index and its criterion cross
back. BITS: the criterion was float64 on the host from the float32
log-likelihood; it is now that value rounded once to float32, on every
vendor, and the host column takes the same formula
(`bindings/hotpath_helpers.mojo::ic_running_min_f32_host_binding`).
"""
from core.classical_fast_nvamd import CF_ARIMA_FAST_SEARCH_REUSE
from std.math import inf, isfinite
from max.gpu import block_dim, block_idx, thread_idx
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from max.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from core.neural_context import process_ctx
from arima.estimator import _DEVCTX_SLOT, _series_on, _write_list_f32, _write_list_i32
from arima.impl.css_body import ARIMA_METHOD_CSS_RANKED, ARIMA_METHOD_MLE, css_refuse
from arima.impl.css_order_set import css_order_optima, order_set_run
from arima.impl.wide_body import arima_wide_words
from arima.impl.batched_arima import canonical_nan
from arima.impl.fit_words import ARIMA_FIT_H, arima_fit_params
from arima.impl.batched_kalman import (
    KalmanWorkspace, eval_ws_fits, fast_kalman_init_into, _launch_loop_ll_only,
)
from arima.impl.estimate_x0 import estimate_x0_x
from arima.impl.fast_eval_ws import FastEvalWS
# TOMBSTONE: MOJOLEARN_ARIMA_FAST_ROOT_CHECK (opt-in FAST arm: a candidate with a root of modulus < 1.01 loses the search, EXP:559 READY-AB, no A/B recorded) deleted 2026-12-30 by lane/w1140; code recoverable at 817c7d385c.
# Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_ROOT_CHECK.patch; record in docs/TOMBSTONES.md.
from arima.impl.fast_lbfgs_async import ASYNC_READ_EVERY, F_FX, I_ACTIVE, I_NITER, I_RETCODE
from arima.impl.fast_order_state import ARIMA_ORDER_BATCH, OrderOptimizer
from arima.impl.timeSeries.arima_helpers import batched_jones_transform
from arima.impl.tsa.arima_common import ARIMAOrder, ARIMAParams, pack, unpack, validate_order
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL, ftz, identical_mul_add
from tsa.impl.timeSeries.arima_helpers import prepare_data
from core.lbfgs_words import LBFGSParam


# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-37-series (owner);
# this term folded by lane/expdel2-47-promote; code recoverable at 6f7dab47a2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-47-promote.patch; record in docs/TOMBSTONES.md.
comptime _ORDER_IDN = ARIMA_ORDER_BATCH and GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
# TOMBSTONE: MOJOLEARN_IDN_ARIMA_ORDER_CAP_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-47-promote; code recoverable at 7cbcdf1758.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ARIMA_ORDER_CAP_OFF.patch; record in docs/TOMBSTONES.md.
comptime ARIMA_ORDER_CAP = _ORDER_IDN
# TOMBSTONE: MOJOLEARN_IDN_ARIMA_ORDER_DEVICE_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-47-promote; code recoverable at 1b2ff989e2.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ARIMA_ORDER_DEVICE_OFF.patch; record in docs/TOMBSTONES.md.
comptime ARIMA_ORDER_DEVICE = _ORDER_IDN
# TOMBSTONE: MOJOLEARN_IDN_ARIMA_ORDER_SEASONAL_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-47-promote; code recoverable at 63fd8bf564.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ARIMA_ORDER_SEASONAL_OFF.patch; record in docs/TOMBSTONES.md.
comptime ARIMA_ORDER_SEASONAL = (
    ARIMA_ORDER_DEVICE
)
# TOMBSTONE: MOJOLEARN_IDN_ARIMA_IC_DEVICE_OFF (old path, no A/B recorded) deleted 2026-11-15 by lane/expdel2-47-promote; code recoverable at f25113893d.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ARIMA_IC_DEVICE_OFF.patch; record in docs/TOMBSTONES.md.
comptime ARIMA_ORDER_IC_DEVICE = (
    ARIMA_ORDER_DEVICE
)
comptime ORDER_TPB = 128

# TOMBSTONE: MOJOLEARN_ARIMA_FAST_GROUPS_CONCURRENT and MOJOLEARN_ARIMA_FAST_D_CONCURRENT (DROPPED-slower) deleted 2026-10-09
# on lane/owed-deletions-D1 (one round loop over every Kalman group / every d group); code recoverable at b639a2bd2.
# Verdicts batch 6 (M3, 1 run per arm): autoarima +14-16% (GROUPS) and +5-7% (D) slower.
# Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_GROUPS_CONCURRENT.patch; record in docs/TOMBSTONES.md.

#: MOJOLEARN_ARIMA_FAST_SEARCH_REUSE (FAST+Apple via ARIMA_ORDER_BATCH; the
#: default since verdicts batch 6). The search already runs every candidate order to
#: the fit's own optimizer (same estimate_x0 start, same per-series device
#: L-BFGS, same h, same scale); AutoARIMA.fit then refitted every chosen
#: order from scratch, the same work again. With this switch the search also
#: returns each order's fitted parameters, optimum x, start x0, fx, n_iter and
#: retcode (`order_search_fit`'s fit buffers, copied device to caller by
#: `_enqueue_fit_block`), and AutoARIMA.fit reuses them when the fit's maxiter
#: equals the search's (the only case where the refit is the same
#: optimization). Python side: _x_sequence_autoarima.py.
#: SEARCH_REUSE OUTCOME (M3 afc_ab_def, full board size, 1 run per arm,
#: 2026-10-05, rab16-arimareuse): autoarima synthetic 18229.7 -> 13688.1 ms,
#: taxi-hourly 16386.5 -> 9872.2 ms, forecast_rmse identical. KEEP: the
#: OFF again 2026-10-05 to 2026-11-15 (was opt-in): the reuse path adopts the search's fit without the
#: device-written aic/bic (ARIMA._adopt_fit got no `ics`), so FAST AutoARIMA failed on main (NameError, then TypeError on M3 rab23/rab24).
#: Computing aic/bic in Python is not allowed (no-host-routes). Lane arima-ics (2026-10-05): ARIMA._adopt_fit now gets them from the
#: plain fit's device kernel (`arima_ic_kernel` via `arima_ic_from_loglike`) over the adopted log-likelihood; still opt-in pending the M3 A/B.
#: The bundle with GROUPS/D_CONCURRENT (rab16-arimaall, both deleted) was slower than this
#: alone, so only this one is on.
#: PROMOTED 2026-11-15 (lane/expdel2-47-promote, plan EXPERIMENT_DELETIONS_V2_2026-11-15 (git history) "PROMOTE"):
#: the default on its measured column only, FAST + Apple GPU.
#: A/B rab16-arimareuse (M3 Ultra, afc_ab_def, full board size, 1 run per arm, 2026-10-05; EXPERIMENTS.md
#: ARIMA_FAST_SEARCH_REUSE row, KEEP): autoarima synthetic 18229.7 -> 13688.1 ms (0.751x), taxi-hourly
#: 16386.5 -> 9872.2 ms (0.602x), forecast_rmse identical. Apple only, NVIDIA/AMD never measured (FAST is Apple
#: only). IDENTICAL is untouched on every vendor and the host column (the mode term below is False there): no
#: IDENTICAL bit changes. The old positive define is refused in core/experiment_guards_series.mojo.
# lane fast-2-classical (2026-12-02): `or CF_ARIMA_FAST_SEARCH_REUSE` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
# TOMBSTONE: MOJOLEARN_ARIMA_FAST_SEARCH_REUSE_OFF (old path beside the measured FAST + Apple default, A/B
# rab16-arimareuse KEEP) deleted 2026-12-03 by lane/purge-classical; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_ARIMA_FAST_SEARCH_REUSE_OFF.purge-classical.patch; record in docs/TOMBSTONES.md.
comptime ARIMA_FAST_SEARCH_REUSE = (
    ARIMA_ORDER_BATCH and GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
) or CF_ARIMA_FAST_SEARCH_REUSE



# TOMBSTONE: MOJOLEARN_ARIMA_FAST_CSS_SEARCH (DROPPED-quality) and MOJOLEARN_ARIMA_FAST_STEPWISE (DROPPED-slower) deleted
# 2026-10-09 on lane/owed-deletions-D1 (order_search_css, order_search_stepwise, _run_orders, the sw_* kernels); code
# recoverable at b639a2bd2. rab26: CSS -45%/-31% ms but forecast_rmse 2.465 -> 3.485 / 75.71 -> 76.06; STEPWISE +52%/+103% ms.
# Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_CSS_SEARCH.patch; record in docs/TOMBSTONES.md.


def order_fit_f32_offset(orders: List[ARIMAOrder], i: Int, bs: Int) -> Int:
    """Float32 offset of order `i`'s fit block: per order, params, x, x0
    (bs * N each) then fx (bs), N = complexity()."""
    var off = 0
    for j in range(i):  # small-loop(i: a position in the AutoARIMA order grid, a few dozen entries): plan offsets, no series data
        off += bs * (3 * orders[j].complexity() + 1)
    return off


def order_search_caps() -> Int:
    """What this build's grouped search does, for the Python glue: bit 0 the
    device search entry (`order_search_device`), bit 1 seasonal grids, bit 2
    the criterion and order choice on the device (float32 criterion)."""
    var caps = 0
    comptime if ARIMA_ORDER_DEVICE:
        caps |= 1
    comptime if ARIMA_ORDER_SEASONAL:
        caps |= 2
    comptime if ARIMA_ORDER_IC_DEVICE:
        caps |= 4
    return caps


def order_x0_flag_kernel(
    flag: MutPointer[Int32, MutAnyOrigin],
    x: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """flag[0] = 1 when any packed starting parameter is non-finite. Every
    such thread writes the same word; the flag starts 0."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    if not isfinite(x.unsafe_load(i)):
        flag.unsafe_store(0, Int32(1))


def order_ll_kernel(
    output: MutPointer[Float32, MutAnyOrigin],
    ll: MutPointer[Float32, MutAnyOrigin],
    info0: MutPointer[Int32, MutAnyOrigin],
    info1: MutPointer[Int32, MutAnyOrigin],
    bs_in: Int32,
    row_in: Int32,
):
    """One thread per series: row `row` of the (order, series) table takes
    the base member's log-likelihood, or the constant -inf when either Kalman
    refusal code is set (`_mark_infeasible`'s rule on member 0)."""
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var bs = Int(bs_in)
    if b >= bs:
        return
    var v = ll.unsafe_load(b)
    if info0.unsafe_load(b) != Int32(0) or info1.unsafe_load(b) != Int32(0):
        v = -inf[DType.float32]()
    output.unsafe_store(Int(row_in) * bs + b, v)


def order_ic_argmin_kernel(
    best: MutPointer[Int32, MutAnyOrigin],
    best_ic: MutPointer[Float32, MutAnyOrigin],
    ll: MutPointer[Float32, MutAnyOrigin],
    pen: MutPointer[Float32, MutAnyOrigin],
    bs_in: Int32,
    n_orders_in: Int32,
):
    """One thread per series: ic = fma(-2, loglike, penalty) for every order
    in grid order and the running first minimum, `np.argmin`'s rule (a NaN
    is the minimum, the first NaN wins), as `ic_running_min_f64` folds it on
    the host. A NaN criterion is stored as the canonical NaN."""
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var bs = Int(bs_in)
    if b >= bs:
        return
    var cur = Float32(0.0)
    var at = Int32(0)
    for t in range(Int(n_orders_in)):
        var v = ftz(identical_mul_add(Float32(-2.0), ftz(ll.unsafe_load(t * bs + b)), pen.unsafe_load(t)))
        if t == 0:
            cur = v
        else:
            var take = False
            if cur == cur:
                take = (v != v) or v < cur
            if take:
                cur = v
                at = Int32(t)
    if cur != cur:
        cur = canonical_nan()
    best.unsafe_store(b, at)
    best_ic.unsafe_store(b, cur)


def _initial_x_device(ctx: DeviceContext, mut y: DeviceBuffer[DType.float32],
                      mut exog: DeviceBuffer[DType.float32], bs: Int, nobs: Int,
                      order: ARIMAOrder,
                      mut flag: DeviceBuffer[DType.int32]) raises -> DeviceBuffer[DType.float32]:
    """`_initial_x` with the packed starting point left on the device and
    the finite test raised into `flag` by a kernel (read by the caller with
    its first poll). One wait, so the temporaries outlive their launches."""
    var params = ARIMAParams(ctx, order, bs)
    var info = ctx.enqueue_create_buffer[DType.int32](bs)
    var start = estimate_x0_x(ctx, params, y, exog, bs, nobs, order, info)
    var inv = ARIMAParams(ctx, order, bs)
    batched_jones_transform(ctx, order, bs, True, params, inv)
    var n = order.complexity() * bs
    var x = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    pack(ctx, inv, order, bs, x)
    ctx.enqueue_function[order_x0_flag_kernel](
        flag.unsafe_ptr(), x.unsafe_ptr(), Int32(n),
        grid_dim=((n + ORDER_TPB - 1) // ORDER_TPB, 1, 1), block_dim=(ORDER_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = start^
    _ = params^
    _ = inv^
    _ = info^
    return x^


def _order_chunks(orders: List[ARIMAOrder], r: Int, k: Int, bs: Int,
                  nkf: Int) -> List[List[Int]]:
    """The grid positions of the orders with state dimension `r` and
    intercept flag `k`, in grid order, split into chunks whose stacked
    members fit the held-workspace bound (ARIMA_ORDER_CAP; one chunk
    otherwise). An order always lands in a chunk, alone if need be: the
    caller has already refused a search whose single order exceeds the
    bound."""
    var chunks = List[List[Int]]()
    var cur = List[Int]()
    var members = 0
    for i in range(len(orders)):  # small-loop(orders: the AutoARIMA order grid, a few dozen entries): plan entries, no series data
        if orders[i].r() != r or orders[i].k != k:
            continue
        var add = bs * (orders[i].complexity() + 1)
        var split = False
        comptime if ARIMA_ORDER_CAP:
            split = len(cur) > 0 and not eval_ws_fits(members + add, nkf)
        if split:
            chunks.append(cur.copy())
            cur = List[Int]()
            members = 0
        cur.append(i)
        members += add
    if len(cur) > 0:
        chunks.append(cur.copy())
    return chunks^


def _enqueue_fit_block(
    ctx: DeviceContext, mut state: OrderOptimizer, order: ARIMAOrder, bs: Int,
    mut x0: DeviceBuffer[DType.float32], fit_f32: Int, fit_i32: Int,
    f_off: Int, row: Int,
) raises:
    """ARIMA_FAST_SEARCH_REUSE: order `row`'s fit block, copied from the
    device straight into the caller's arrays: f32 at `f_off` the packed
    fitted parameters (batched_fit_x's t_x: unpack, forward Jones, pack on
    the device), the optimum x, the start x0, then fx; i32 at row * 2 * bs
    n_iter then retcode. One wait, so the temporaries outlive their copies."""
    var n = bs * order.complexity()
    var fp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=fit_f32)
    var ip = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=fit_i32)
    var raw = ARIMAParams(ctx, order, bs)
    var fitted = ARIMAParams(ctx, order, bs)
    var t_x = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    unpack(ctx, raw, order, bs, state.x)
    batched_jones_transform(ctx, order, bs, False, raw, fitted)
    pack(ctx, fitted, order, bs, t_x)
    var s_tx = t_x.create_sub_buffer[DType.float32](0, max(1, n))
    var s_x = state.x.create_sub_buffer[DType.float32](0, max(1, n))
    var s_x0 = x0.create_sub_buffer[DType.float32](0, max(1, n))
    if n > 0:
        ctx.enqueue_copy(dst_ptr=fp.unsafe_offset(f_off), src_buf=s_tx)
        ctx.enqueue_copy(dst_ptr=fp.unsafe_offset(f_off).unsafe_offset(n), src_buf=s_x)
        ctx.enqueue_copy(dst_ptr=fp.unsafe_offset(f_off).unsafe_offset(2 * n), src_buf=s_x0)
    var s_fx = state.fst.create_sub_buffer[DType.float32](F_FX * bs, bs)
    var s_ni = state.ist.create_sub_buffer[DType.int32](I_NITER * bs, bs)
    var s_rc = state.ist.create_sub_buffer[DType.int32](I_RETCODE * bs, bs)
    ctx.enqueue_copy(dst_ptr=fp.unsafe_offset(f_off).unsafe_offset(3 * n), src_buf=s_fx)
    ctx.enqueue_copy(dst_ptr=ip.unsafe_offset(row * 2 * bs), src_buf=s_ni)
    ctx.enqueue_copy(dst_ptr=ip.unsafe_offset(row * 2 * bs).unsafe_offset(bs), src_buf=s_rc)
    ctx.synchronize()
    _ = s_tx^
    _ = s_x^
    _ = s_x0^
    _ = s_fx^
    _ = s_ni^
    _ = s_rc^
    _ = t_x^
    _ = raw^
    _ = fitted^


def _keep_x0(ctx: DeviceContext, want_fit: Bool, n: Int,
             mut x_dev: DeviceBuffer[DType.float32]) raises -> DeviceBuffer[DType.float32]:
    """A device copy of the packed start for the fit block (want_fit), else a
    one-word placeholder; the start itself moves into the optimizer."""
    if not want_fit:
        return ctx.enqueue_create_buffer[DType.float32](1)
    var keep = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    ctx.enqueue_copy(dst_buf=keep, src_buf=x_dev)
    return keep^


# TOMBSTONE: MOJOLEARN_ARIMA_FAST_GROUPS_CONCURRENT and MOJOLEARN_ARIMA_FAST_D_CONCURRENT (DROPPED-slower) deleted 2026-10-09
# on lane/owed-deletions-D1 (one round loop over every Kalman group / every d group); code recoverable at b639a2bd2.
# Verdicts batch 6 (M3, 1 run per arm): autoarima +14-16% (GROUPS) and +5-7% (D) slower.
# Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_GROUPS_CONCURRENT.patch; record in docs/TOMBSTONES.md.


#: the widest state max(p + s P, q + s Q + 1) that the orders' joint filter launch holds
comptime _JOINT_R = 5


def _wide_cells(o: ARIMAOrder, nkf: Int) -> Int:
    """The words one member of a wider order's own evaluation holds: a value an observation and, where the filter is
    arima/impl/wide_body.mojo's, that filter's (the count of arima/impl/batched_fit.mojo `batched_min_lbfgs`)."""
    var okf = o.without_diff()
    return nkf + (arima_wide_words(okf.r(), 0) if okf.wide() else 0)


def _wide_orders(
    ctx: DeviceContext, mut y: DeviceBuffer[DType.float32], mut exog: DeviceBuffer[DType.float32],
    mut ykf: DeviceBuffer[DType.float32], orders: List[ARIMAOrder], bs: Int, nobs: Int, nkf: Int, hp: LBFGSParam,
    ranked: Bool, optima: List[DeviceBuffer[DType.float32]], mut x0_flag: DeviceBuffer[DType.int32],
    mut x0_flag_host: HostBuffer[DType.int32], mut ll_all: DeviceBuffer[DType.float32],
) raises:
    """The orders wider than the joint launch holds (lane w1180c; before, one such order sent the whole grid to fits made
    one after another): each with an evaluation of its own, all of them queued together round by round
    (arima/impl/css_order_set.mojo `order_set_run`), in sets whose workspaces fit the held bound. Their rows of the
    (order, series) table `ll_all`. `optima`: the conditional optima of a 'css' or 'css-ml' search, else empty; `ranked`:
    the likelihood there, with no second maximization. Nothing for a grid without one: one compare an order."""
    var ids = List[Int]()
    for i in range(len(orders)):  # small-loop(orders: a few dozen)
        if orders[i].r() > _JOINT_R:
            ids.append(i)
    var first = 0
    while first < len(ids):  # driver-loop: over the sets of wider orders
        var last = first
        var members = 0
        var cells = 0
        while last < len(ids):  # small-loop(the wider orders)
            var add = bs * (orders[ids[last]].complexity() + 1)
            var widest = max(cells, _wide_cells(orders[ids[last]], nkf))
            if last > first and not eval_ws_fits(members + add, widest):
                break
            members += add
            cells = widest
            last += 1
        var evals = List[FastEvalWS]()
        var states = List[OrderOptimizer]()
        var points = List[DeviceBuffer[DType.float32]]()
        var refused = List[DeviceBuffer[DType.int32]]()
        for i in range(first, last):  # small-loop(the set's orders)
            var at = ids[i]
            var okf = orders[at].without_diff()
            var x_dev = optima[at].copy() if len(optima) > 0 else _initial_x_device(
                ctx, y, exog, bs, nobs, orders[at], x0_flag)
            var ew = FastEvalWS(ctx, ykf, bs, nkf, okf)
            if ranked:
                points.append(x_dev^)
                refused.append(ctx.enqueue_create_buffer[DType.int32](max(1, bs)))
            else:
                var state = OrderOptimizer(ctx, ew, bs, Float32(nobs - 1), okf, x_dev^, hp, ARIMA_FIT_H)
                points.append(state.x.copy())
                refused.append(state.bad.copy())
                states.append(state^)
            evals.append(ew^)
        if not ranked:
            ctx.enqueue_copy(dst_ptr=x0_flag_host.unsafe_ptr(), src_buf=x0_flag)
            order_set_run(ctx, evals, states)  # (its first wait brings the flag home too)
            if x0_flag_host.unsafe_ptr().unsafe_load(0) != Int32(0):
                raise Error("AutoARIMA: non-finite initial parameter")
        for i in range(first, last):  # small-loop(the set's orders)
            ref ew = evals[i - first]
            ew.loglike_at(ctx, orders[ids[i]].without_diff(), ARIMA_FIT_H, points[i - first], refused[i - first])
            ctx.enqueue_function[order_ll_kernel](
                ll_all.unsafe_ptr(), ew.ws.loglike.unsafe_ptr(), ew.ws.info_init.unsafe_ptr(),
                ew.ws.info_loop.unsafe_ptr(), Int32(bs), Int32(ids[i]),
                grid_dim=((bs + ORDER_TPB - 1) // ORDER_TPB, 1, 1), block_dim=(ORDER_TPB, 1, 1),
            )
        ctx.synchronize()
        _ = points^
        _ = refused^
        _ = states^
        _ = evals^
        first = last


def _order_search_core(
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    orders: List[ARIMAOrder], bs: Int, nobs: Int, maxiter: Int,
    pen: List[Float32], want_ic: Bool,
    mut ll_out: List[Float32], mut best_out: List[Int32], mut ic_out: List[Float32],
    want_fit: Bool = False, fit_f32: Int = 0, fit_i32: Int = 0, method: Int = ARIMA_METHOD_MLE,
) raises -> Int:
    """`method` (lane w1180c; ARIMA_ORDER_DEVICE builds): ARIMA_METHOD_CSS_RANKED, each order's exact likelihood at its
    conditional optimum, or ARIMA_METHOD_CSS_ML, its exact maximum from there; the conditional optima of every order are
    found together (arima/impl/css_order_set.mojo). The grouped search. Returns 0 before any device work when the grid is
    not one this build groups (the caller takes the per-order fits), else
    the count of results: `len(orders) * bs` log-likelihoods in `ll_out`
    (grid order), or with `want_ic` (ARIMA_ORDER_IC_DEVICE) `bs` chosen grid
    positions in `best_out` and their criteria in `ic_out`."""
    if bs < 1 or nobs < 3 or maxiter < 1 or len(orders) < 1:
        raise Error("AutoARIMA grouped orders: invalid shape or iteration count")
    var first = orders[0]
    var seasonal = False
    comptime if ARIMA_ORDER_SEASONAL:
        seasonal = True
    var device = False
    comptime if ARIMA_ORDER_DEVICE:
        device = True
    var nkf = nobs - first.n_diff()
    if nkf < 3:
        return 0
    var css = method != ARIMA_METHOD_MLE
    var ranked = method == ARIMA_METHOD_CSS_RANKED
    if css and (not seasonal or want_fit):
        return 0  # (a build whose search does not stay on the device: the per-order fits)
    for i in range(len(orders)):  # small-loop(orders: the AutoARIMA order grid, a few dozen entries): plan entries, no series data
        var o = orders[i]
        validate_order(o)
        if o.n_exog != 0 or o.d != first.d or o.D != first.D:
            raise Error("AutoARIMA grouped orders require one d, one D and no exogenous regressors")
        if seasonal:
            # one differencing for the whole grid: with D > 0 every order
            # carries the period; the shared launch holds states up to
            # _JOINT_R wide, and the wider orders run beside each other
            # (`_wide_orders`)
            if o.n_diff() != first.n_diff():
                return 0
            if o.r() > _JOINT_R and not eval_ws_fits(bs * (o.complexity() + 1), _wide_cells(o, nkf)):
                return 0
            if css:  # what the conditional likelihood does not hold for, in the per-order fit's words
                css_refuse(nkf, o.p, o.q, o.P, o.Q, o.s, 0, False, False)
        elif o.P != 0 or o.D != 0 or o.Q != 0 or o.s != 0 or o.r() > 4:
            if device:
                return 0
            raise Error("AutoARIMA grouped orders require a nonseasonal same-d grid with r <= 4")
        comptime if ARIMA_ORDER_CAP:
            if not eval_ws_fits(bs * (o.complexity() + 1), nkf):
                return 0
    if want_ic and (not device or len(pen) != len(orders)):
        raise Error("AutoARIMA grouped orders: the device criterion needs one penalty per order")
    if want_fit and (want_ic or fit_f32 == 0 or fit_i32 == 0):
        raise Error("AutoARIMA grouped orders: fit output needs its buffers and no device criterion")
    var n_orders = len(orders)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    # y is finite: a grouped search is reached only by tsa/auto_arima_search.mojo, whose `_refuse_missing` read every
    # value of the caller's series before the first group
    var y = _series_on(ctx, y_ptr, bs * nobs)  # (host words, or the slot a word below 0 names)
    var exog = ctx.enqueue_create_buffer[DType.float32](1)
    var ykf = ctx.enqueue_create_buffer[DType.float32](bs * nkf)
    if first.need_diff():
        prepare_data(ctx, ykf, y, bs, nobs, first.d, first.D, first.s)
    else:
        ctx.enqueue_copy(dst_buf=ykf, src_buf=y)
    # the (order, series) log-likelihood table, grid order (ORDER_DEVICE)
    var ll_all = ctx.enqueue_create_buffer[DType.float32](n_orders * bs)
    var x0_flag = ctx.enqueue_create_buffer[DType.int32](1)
    var x0_flag_host = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_memset(x0_flag, Int32(0))
    ctx.synchronize()
    x0_flag_host.unsafe_ptr().unsafe_store(0, Int32(0))
    var hp = arima_fit_params(maxiter)
    var ll_grid = (bs + ORDER_TPB - 1) // ORDER_TPB
    # the conditional optimum of every order, found as a set (empty for 'ml')
    var optima = List[DeviceBuffer[DType.float32]]()
    if css:
        var plain = List[ARIMAOrder]()
        for i in range(n_orders):  # small-loop(orders: a few dozen)
            optima.append(_initial_x_device(ctx, y, exog, bs, nobs, orders[i], x0_flag))
            plain.append(orders[i].without_diff())
        ctx.enqueue_copy(dst_ptr=x0_flag_host.unsafe_ptr(), src_buf=x0_flag)
        ctx.synchronize()
        if x0_flag_host.unsafe_ptr().unsafe_load(0) != Int32(0):
            raise Error("AutoARIMA: non-finite initial parameter")
        css_order_optima(ctx, ykf, bs, nkf, Float32(nobs - 1), plain, optima, hp)
    # TOMBSTONE: MOJOLEARN_ARIMA_FAST_GROUPS_CONCURRENT (DROPPED-slower, +14-16%) deleted 2026-10-09 on
    # lane/owed-deletions-D1 (the concurrent group loop here); code recoverable at b639a2bd2.
    # Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_GROUPS_CONCURRENT.patch.
    # Grouping never changes the output index. k is uniform within a
    # filter launch, as are rd and observation count after differencing.
    for rd in range(1, 6):
        for k in range(2):
            var chunks = _order_chunks(orders, rd, k, bs, nkf)
            for c in range(len(chunks)):
                var ids = chunks[c].copy()
                var members = 0
                for j in range(len(ids)):  # small-loop(ids: orders in one chunk of the grid): member-count plan arithmetic, no data
                    members += bs * (orders[ids[j]].complexity() + 1)
                var group_order = ARIMAOrder(rd, 0, 0, 0, 0, 0, 0, 1, 0)
                var group_ws = KalmanWorkspace(ctx, group_order, members, nkf, 0)
                var group_y = ctx.enqueue_create_buffer[DType.float32](members * nkf)
                var group_params = ARIMAParams(ctx, group_order, members)
                var evals = List[FastEvalWS]()
                var states = List[OrderOptimizer]()
                var x0s = List[DeviceBuffer[DType.float32]]()
                # where each order's likelihood is read: its optimizer's own point, or a ranked order's conditional one
                var points = List[DeviceBuffer[DType.float32]]()
                var refused = List[DeviceBuffer[DType.int32]]()
                var offset = 0
                for j in range(len(ids)):
                    var order = orders[ids[j]]
                    var okf = order.without_diff()
                    # lane cpu3-seq (2026-10-04): every build takes the
                    # device start (was a download, a host finite walk and a
                    # re-upload per order outside ARIMA_ORDER_DEVICE)
                    var x_dev = optima[ids[j]].copy() if css else _initial_x_device(
                        ctx, y, exog, bs, nobs, order, x0_flag)
                    # ARIMA_FAST_SEARCH_REUSE: the start, kept for the fit block
                    x0s.append(_keep_x0(ctx, want_fit, bs * order.complexity(), x_dev))
                    var ew = FastEvalWS(ctx, ykf, bs, nkf, okf,
                                        group_ws, group_y, group_params.mu, offset)
                    offset += ew.eb
                    if ranked:  # (no second maximization: the optimum is the point)
                        points.append(x_dev^)
                        refused.append(ctx.enqueue_create_buffer[DType.int32](max(1, bs)))
                        evals.append(ew^)
                        continue
                    var state = OrderOptimizer(ctx, ew, bs, Float32(nobs - 1), okf,
                                               x_dev^, hp, ARIMA_FIT_H)
                    points.append(state.x.copy())
                    refused.append(state.bad.copy())
                    evals.append(ew^)
                    states.append(state^)
                ctx.enqueue_copy(dst_ptr=x0_flag_host.unsafe_ptr(), src_buf=x0_flag)
                var rounds = 0
                var max_rounds = hp.max_iterations * max(1, hp.max_linesearch) + 1
                while rounds < max_rounds:
                    if rounds % ASYNC_READ_EVERY == 0:
                        for j in range(len(states)):
                            states[j].enqueue_poll(ctx)
                        ctx.synchronize()
                        if x0_flag_host.unsafe_ptr().unsafe_load(0) != Int32(0):
                            raise Error("AutoARIMA: non-finite initial parameter")
                        var running = False
                        for j in range(len(states)):
                            running = running or states[j].running()
                        if not running:
                            break
                    for j in range(len(states)):
                        ref state = states[j]
                        ref ew = evals[j]
                        ew.prepare(ctx, state.order, state.h, state.cand, state.bad)
                        fast_kalman_init_into(ctx, ew.t_params, state.order, ew.eb, ew.ws)
                    # The actual joint GPU work: all gradient members of
                    # all same-rd orders in a single specialized filter.
                    _launch_loop_ll_only(ctx, group_y, group_params, group_ws,
                                         rd, nkf, members, k, 0, 32)
                    for j in range(len(states)):
                        ref state = states[j]
                        ref ew = evals[j]
                        ew.finish(ctx, state.h, state.scale, state.cand, state.d_grad,
                                  state.d_x_pert, state.f_fxc, state.gradc, state.bad)
                        state.advance(ctx)
                    rounds += 1
                # lane cpu3-seq (2026-10-04): every build re-evaluates on the
                # device (was, outside ARIMA_ORDER_DEVICE, a download, a
                # re-upload and a host copy of each order's log-likelihoods)
                # The fitted log-likelihood, re-evaluated as ARIMA.fit
                # does (never recovered by rescaling fx): one more
                # grouped evaluation AT x; member 0 of each order is the
                # unperturbed point.
                for j in range(len(evals)):
                    var okf = orders[ids[j]].without_diff()
                    ref ew = evals[j]
                    ew.prepare(ctx, okf, ARIMA_FIT_H, points[j], refused[j])
                    fast_kalman_init_into(ctx, ew.t_params, okf, ew.eb, ew.ws)
                _launch_loop_ll_only(ctx, group_y, group_params, group_ws,
                                     rd, nkf, members, k, 0, 32)
                for j in range(len(evals)):
                    ref ew = evals[j]
                    ctx.enqueue_function[order_ll_kernel](
                        ll_all.unsafe_ptr(), ew.ws.loglike.unsafe_ptr(),
                        ew.ws.info_init.unsafe_ptr(), ew.ws.info_loop.unsafe_ptr(),
                        Int32(bs), Int32(ids[j]),
                        grid_dim=(ll_grid, 1, 1), block_dim=(ORDER_TPB, 1, 1),
                    )
                ctx.synchronize()
                if want_fit:
                    for j in range(len(states)):  # small-loop(states: one optimizer per order): device-to-caller copies
                        _enqueue_fit_block(ctx, states[j], orders[ids[j]], bs, x0s[j], fit_f32, fit_i32,
                                           order_fit_f32_offset(orders, ids[j], bs), ids[j])
                _ = x0s^
                _ = points^
                _ = refused^
                _ = states^
                _ = evals^
                _ = group_params^
                _ = group_y^
                _ = group_ws^
    if seasonal:
        _wide_orders(ctx, y, exog, ykf, orders, bs, nobs, nkf, hp, ranked, optima, x0_flag, x0_flag_host, ll_all)
    _ = optima^
    var written = n_orders * bs
    # lane cpu3-seq (2026-10-04): the results land straight in the caller's
    # lists, one copy each (no download-and-walk); `want_ic` is refused above
    # in a build without ARIMA_ORDER_DEVICE
    if want_ic:
        var d_pen = ctx.enqueue_create_buffer[DType.float32](n_orders)
        var h_pen = pen.copy()
        ctx.enqueue_copy(dst_buf=d_pen, src_ptr=h_pen.unsafe_ptr())
        var d_best = ctx.enqueue_create_buffer[DType.int32](bs)
        var d_ic = ctx.enqueue_create_buffer[DType.float32](bs)
        ctx.enqueue_function[order_ic_argmin_kernel](
            d_best.unsafe_ptr(), d_ic.unsafe_ptr(), ll_all.unsafe_ptr(), d_pen.unsafe_ptr(),
            Int32(bs), Int32(n_orders),
            grid_dim=(ll_grid, 1, 1), block_dim=(ORDER_TPB, 1, 1),
        )
        ctx.enqueue_copy(dst_ptr=best_out.unsafe_ptr(), src_buf=d_best)
        ctx.enqueue_copy(dst_ptr=ic_out.unsafe_ptr(), src_buf=d_ic)
        ctx.synchronize()
        _ = h_pen^
        _ = d_pen^
        _ = d_best^
        _ = d_ic^
        written = bs
    else:
        ctx.enqueue_copy(dst_ptr=ll_out.unsafe_ptr(), src_buf=ll_all)
        ctx.synchronize()
    _ = x0_flag_host^
    _ = x0_flag^
    _ = ll_all^
    _ = ykf^
    _ = exog^
    _ = y^
    _ = ctx^
    return written


def order_search_loglike(
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    orders: List[ARIMAOrder], bs: Int, nobs: Int, maxiter: Int,
) raises -> Int:
    """Every (order, series) fitted log-likelihood into `out_ptr`, grid
    order. Returns the count written; 0 (nothing written) when the grid is
    one this build does not group (ARIMA_ORDER_CAP / ARIMA_ORDER_DEVICE)."""
    comptime if not ARIMA_ORDER_BATCH:
        raise Error("AutoARIMA grouped orders were not compiled")
    else:
        var n = len(orders) * bs
        var ll = List[Float32](length=n, fill=Float32(0.0))
        var best = List[Int32](length=1, fill=Int32(0))
        var ic = List[Float32](length=1, fill=Float32(0.0))
        var pen = List[Float32]()
        var written = _order_search_core(y_ptr, orders, bs, nobs, maxiter, pen, False, ll, best, ic)
        if written > 0:
            _write_list_f32(out_ptr, ll, 0)
        return written


def order_search_device(
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    best_ptr: MutPointer[Int32, MutUntrackedOrigin],
    orders: List[ARIMAOrder], pen: List[Float32],
    bs: Int, nobs: Int, maxiter: Int, want_ic: Bool, method: Int = ARIMA_METHOD_MLE,
) raises -> Int:
    """lane/fam2-timeseries: the grouped search for a grid of full orders
    (seasonal under ARIMA_ORDER_SEASONAL). `want_ic` (ARIMA_ORDER_IC_DEVICE
    builds): `best_ptr` takes `bs` chosen grid positions and `out_ptr` their
    `bs` float32 criteria, `pen` holding one penalty per order; otherwise
    `out_ptr` takes `len(orders) * bs` log-likelihoods. Returns the count
    written to `out_ptr`, 0 when the caller must take the per-order fits."""
    comptime if not ARIMA_ORDER_DEVICE:
        raise Error("AutoARIMA device order search was not compiled")
    else:
        var n = len(orders) * bs
        var ll = List[Float32](length=(1 if want_ic else n), fill=Float32(0.0))
        var best = List[Int32](length=bs, fill=Int32(0))
        var ic = List[Float32](length=bs, fill=Float32(0.0))
        var written = _order_search_core(y_ptr, orders, bs, nobs, maxiter, pen, want_ic, ll, best, ic, method=method)
        if written > 0:
            if want_ic:
                _write_list_f32(out_ptr, ic, 0)
                _write_list_i32(best_ptr, best, 0)
            else:
                _write_list_f32(out_ptr, ll, 0)
        return written


def order_search_fit(
    y_ptr: MutPointer[Float32, MutUntrackedOrigin],
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    orders: List[ARIMAOrder], bs: Int, nobs: Int, maxiter: Int,
    fit_f32: Int, fit_i32: Int,
) raises -> Int:
    """ARIMA_FAST_SEARCH_REUSE: `order_search_loglike` that also writes every
    order's fit block: f32 at `fit_f32` + order_fit_f32_offset (params, x,
    x0, fx) and i32 at `fit_i32` + row * 2 * bs (n_iter, retcode). Returns
    the count written to `out_ptr`, 0 (nothing written) as
    `order_search_loglike`."""
    comptime if not ARIMA_FAST_SEARCH_REUSE:
        raise Error("AutoARIMA search fit output was not compiled")
    else:
        var n = len(orders) * bs
        var ll = List[Float32](length=n, fill=Float32(0.0))
        var best = List[Int32](length=1, fill=Int32(0))
        var ic = List[Float32](length=1, fill=Float32(0.0))
        var pen = List[Float32]()
        var written = _order_search_core(y_ptr, orders, bs, nobs, maxiter, pen, False, ll, best, ic,
                                         True, fit_f32, fit_i32)
        if written > 0:
            _write_list_f32(out_ptr, ll, 0)
        return written


# TOMBSTONE: MOJOLEARN_ARIMA_FAST_CSS_SEARCH (DROPPED-quality) and MOJOLEARN_ARIMA_FAST_STEPWISE (DROPPED-slower) deleted
# 2026-10-09 on lane/owed-deletions-D1 (order_search_css, order_search_stepwise, _run_orders, the sw_* kernels); code
# recoverable at b639a2bd2. rab26: CSS -45%/-31% ms but forecast_rmse 2.465 -> 3.485 / 75.71 -> 76.06; STEPWISE +52%/+103% ms.
# Restore: git apply experiments/removed/MOJOLEARN_ARIMA_FAST_CSS_SEARCH.patch; record in docs/TOMBSTONES.md.
