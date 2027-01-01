# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The batched ARIMA fit, predict and forecast on the host, a SECOND spelling
of the device lane (workstream E, the arima, arima-011 and arima-seasonal-c
lanes, 2026-09-14).

HOST ONLY. Nothing here imports `max.gpu`, `std.gpu`, a `DeviceContext` or
any module under `arima/`. The only library imports are the
`checks/numerics.mojo` seams (`ftz`, `identical_mul_add`, `identical_exp`,
`identical_log`, `identical_sqrt`) and the host thread split
(`core/host_parallel.mojo`, `core/host_predict_threads.mojo`: the Kalman
passes run series ranges on threads, which moves no bit). Every construct the device path reaches
is RESTATED below with the file and line of the routine it MIRRORS, so a
disagreement between the two is a finding and not a shared bug. The
existing oracles under `arima/checks/` are not imported either: they share
`param_to_poly` and the matrix host replays with the device files, and a
host binding must not move when a device helper is edited.

WHAT IS MIRRORED, IN THE ORDER `arima_fit_ptr_host`
(`arima/estimator.mojo:282-401`) REACHES IT

  1. `batched_fit` (`arima/impl/batched_fit.mojo:586-717`): the non-finite
     refusal (`batched_arima.mojo:149-169`), then
  2. `estimate_x0` (`arima/impl/estimate_x0.mojo:591-618`): `prepare_data`
     (`tsa/impl/timeSeries/arima_helpers.mojo:32-76`, the one-difference
     kernel `tsa/impl/linalg/batched/matrix.mojo:28-46` or the copy),
     `start_params` (`:540-588`, its three arms), `arma_least_squares`
     (`:445-513`, the degenerate arm `:214-238`, the LS_MAX_COLS refusal)
     and its per-series kernel (`:241-428`: the AR pre-fit, the lagged
     residual, the intercept and lag columns, the target, the ARMA solve,
     the sigma2 fold starting at q, `test_invparams` `:171-206` with its ONE
     rounding association), over `householder_qr_solve`
     (`arima/impl/linalg/batched/least_squares.mojo:111-210`, DEVIATION
     678's reflector sign, folds and rank test);
  3. the INVERSE Jones transform and the sigma2 floor
     (`arima/impl/timeSeries/arima_helpers.mojo:202-230`,
     `jones_transform.mojo:129-183` with DEVIATION 675's `tanh_half` and
     `two_atanh` `:97-120`), `pack` (`arima_common.mojo:162-201`) and the
     initial-vector finiteness refusal (`batched_fit.mojo:666-673`);
  4. the differencing again (`batched_fit.mojo:676-687`) and
     `batched_min_lbfgs` (`:290-555`) with `arima_fit_params` (`:151-175`):
     the shared line search at one batched evaluation per candidate, the
     non-searching series proposing its own `x`; the settings are
     arima/impl/fit_words.mojo's and the decisions core/lbfgs_words.mojo's,
     the device's own; the folds and the two-loop recursion are written here
     over Lists (`arima/impl/lbfgs_device.mojo` has them over pointers);
  5. `eval_batch` (`batched_fit.mojo:219-264`) over `batched_loglike_grad`
     (`batched_arima.mojo:413-469`: the base pass, the perturbation
     `ftz(ftz(x) + h)` of `:357-371`, the gradient `:396-410`, the reset by
     COPY of `:374-393`), each pass `batched_loglike` (`:104-146`) through
     `unpack` (`arima_common.mojo:204-241`), the forward Jones transform and
     `batched_kalman_filter` (`arima/impl/batched_kalman.mojo:722-789`): the
     matrices kernel (`:149-235`, `param_to_poly`, `reduced_polynomial` and
     `reduced_poly_indices` of `arima_helpers.mojo:49-73`), the initial
     state kernel (`:243-373`, `kron_minus_identity` and `lu_inverse` of
     `arima/impl/linalg/batched/matrix.mojo:79-180`, the matvec into a
     local, the r == 1 intercept nudge by sign bit), the two refusals by
     name, and the loop kernel (`:425-604`, `_mv`, `_mm`,
     `_numerical_stability` `:382-422`, the log-likelihood and the forecast
     loop);
  6. the forward transform, `pack` into `t_x`, and `_loglike_at`
     (`arima/estimator.mojo:232-274`), one more filter pass on the fitted
     parameters with `trans = false`.

EXOGENOUS REGRESSORS (lane/arima-exog, 2026-09-15), restated where the device
reaches them: `exog_regression_kernel` (`estimate_x0.mojo`, the exog block of
`_start_params`) before the ARMA least squares, the regressors differenced
beside `y` (`batched_fit_x`), `beta` packed after `mu` and copied through the
Jones transform, `obs_intercept_kernel` and the `has_exog` arms of the loop
kernel (`batched_kalman.mojo`, DEVIATION 995's fold), and
`prepare_future_data` (`arima_helpers.mojo`). The
regressors arrive in the filter's layout, `[bid*n_exog*n + i*n + t]`
(`arima/exog_layout.mojo`).

`arima_forecast_ptr_host` and `arima_predict_ptr_host`
(`arima/estimator.mojo:409-545`, `batched_arima.mojo:287-348`) are mirrored
for `start == n_obs`: the differencing, the non-finite refusal on the filter
input, the untransformed copy of the parameters, the filter with
`fc_steps`, `finalize_forecast`'s `undiff_kernel`
(`arima_helpers.mojo`) and `copy_forecast_kernel`
(`batched_arima.mojo:261-277`).

A WIDE ORDER, a series with a missing value and an order that keeps its
differences in the state (`ArimaHostOrder.wide`) run the filter of
arima/impl/wide_body.mojo, the device kernel's own body (`_wide_into`).

EVERY OTHER FILTER PASS IS ON A DIFFERENCED ORDER (`n_diff = 0`). The fit
optimizes on `order.without_diff()` and `predict` runs with `pre_diff =
true`, so the device loop kernel's `n_diff > 0` arms (the Z products, the
diffuse kappa, DEVIATION 677's negative code) are unreachable from the
public door. They are not restated; `_kalman` raises by name if a caller
ever hands it `n_diff != 0`.

EVERY ORDER THE DEVICE SERVES IS SERVED HERE (`validate_order` bounds both), `d + D == 2` included: the second
difference, its undifferencing and the regressors' future, in the device kernels' own statements
(`_second_difference`, `_finalize_forecast`, `_prepare_future`, `arima_host_predict`). `p + q + k == 0` is served: a seasonal
model's sigma2 comes from the seasonal least squares, and a model of
regressors alone (a trend) from what their regression leaves.

`p`, `q`, `P` AND `Q` ABOVE 1 ARE SERVED (lane sfix-ts, 2026-12-06), up to
the device's own bounds (`validate_order`: each at most 8). Their arms were restated here
from the start (422a1b9e5b) as general loops: the Jones recursion of
`_jones_transform` (`while j > 0` over every coefficient, both directions),
`_test_invparams` over `pq` values, the AR(p_ar) pre-fit and the p + q + k
column least squares of `_arma_least_squares`, the matrices and initial
state through the device's own one-body helpers and the loop kernel over
`rd`; only the refusal held them off the host column. AutoARIMA's default
search (p and q in 1 .. 3, tsa/auto_arima_search.mojo) fits those orders, so
the refusal refused every default AutoARIMA search on the CPU column. The
four-column diff of the release verify holds them to the GPU columns.

`Q == 1` IS SERVED (lane cpu-surface-defects, 2026-11-16). Its arms were
already restated here: the seasonal MA column of the matrices kernel
(`_kalman`, `sma` through `_param_to_poly` at `idx // s`, mirroring
`batched_kalman.mojo:337`), the one-coefficient MA Jones transform
(`_batched_jones`, the same routine as `q == 1`), and the seasonal least
squares with its AR(max(P s, 2 Q s)) pre-fit (`_arma_least_squares` at
`s = order.s`, mirroring `estimate_x0.mojo:357-374`). The refusal had held a
GPU-supported order off the host column, so verify's `ARIMA.sma_` read failed
there; the GPU and host columns now both answer it.

The restatement is a prediction until measured. The four-column diff of
the core verify (core/schema/verify_lanes*.json; the old tools/identity_break.py
lanes are at 838ad63a2e) on the three ARIMA lanes is the measurement.
"""
from std.math import inf, isfinite, isinf
from std.memory import bitcast

from core.host_parallel import host_parallelize, host_in_region
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from arima.impl.css_body import (
    ARIMA_METHOD_CSS, ARIMA_METHOD_CSS_ML, ARIMA_METHOD_MLE, CSS_RING, CSS_RING_WIDE, css_body, css_refuse,
    css_takes_wide_ring,
)
from arima.impl.wide_body import (
    arima_missing, arima_takes_wide, arima_wide_words, fill_missing_body, wide_kalman_body,
)
from arima.impl.fit_words import (  # the settings as compile-time words: no field read, no division in a series' loop
    ARIMA_FIT_DELTA, ARIMA_FIT_EPSILON, ARIMA_FIT_FTOL, ARIMA_FIT_H, ARIMA_FIT_LS_DEC, ARIMA_FIT_M,
    ARIMA_FIT_MAX_LINESEARCH, ARIMA_FIT_MAX_STEP, ARIMA_FIT_MIN_STEP, ARIMA_FIT_PAST,
)
from arima.impl.kalman_init_body import init_kalman_matrices_body, kalman_init_state_body
from arima.impl.linalg.batched.matrix import LYAP_R2_MAX
from arima.impl.timeSeries.jones_body import jones_transform_body, test_invparams
from checks.numerics import (
    ftz,
    identical_log,
    identical_mul_add,
    identical_sqrt,
)
from core.lbfgs_words import (
    FLOAT_EPSILON, LS_INVALID_DIR, LS_INVALID_STEP, LS_INVALID_STEP_MAX, LS_INVALID_STEP_MIN,
    LS_MAX_ITERS_REACHED, LS_SUCCESS, OPT_MAX_ITERS_REACHED, OPT_NUMERIC_ERROR, OPT_SUCCESS, lbfgs_armijo_ok,
    lbfgs_change_small, lbfgs_gradient_small, lbfgs_stop, lbfgs_value_ok,
)


#: `MIN_SIGMA2` (`arima_helpers.mojo:45`).
comptime AH_MIN_SIGMA2 = Float32(1e-6)

#: `batched_kalman.mojo:132-135`.
comptime AH_RD_MAX = 8
comptime AH_RD2_MAX = 64
comptime AH_LOG_2PI = Float32(1.8378770664093453)


#: `LS_RANK_TOL` (`least_squares.mojo`).
comptime AH_LS_RANK_TOL = Float32(1.0e-5)


@always_inline
def arima_host_fit_h() -> Float32:
    """The finite-difference step this build uses."""
    return ARIMA_FIT_H


# ===========================================================================
# THE ORDER AND THE PARAMETERS (`arima/impl/tsa/arima_common.mojo`)
# ===========================================================================


struct ArimaHostOrder(Copyable, Movable, ImplicitlyCopyable):
    """`ARIMAOrder` (`arima_common.mojo`), validated by the binding
    through the device's `validate_order`."""

    var p: Int
    var d: Int
    var q: Int
    var P: Int
    var D: Int
    var Q: Int
    var s: Int
    var k: Int
    var n_exog: Int
    var integrated: Bool
    var missing: Bool
    var truncate: Int
    var variance: Bool
    var free_ar: Bool
    var free_ma: Bool
    var concentrates: Bool

    def __init__(
        out self, p: Int, d: Int, q: Int, P: Int, D: Int, Q: Int, s: Int, k: Int, n_exog: Int, integrated: Bool = False,
        missing: Bool = False, truncate: Int = 0, variance: Bool = False, free_ar: Bool = False, free_ma: Bool = False,
        concentrates: Bool = False,
    ):
        self.p = p
        self.d = d
        self.q = q
        self.P = P
        self.D = D
        self.Q = Q
        self.s = s
        self.k = k
        self.n_exog = n_exog
        self.integrated = integrated
        self.missing = missing
        self.truncate = truncate
        self.variance = variance
        self.free_ar = free_ar
        self.free_ma = free_ma
        self.concentrates = concentrates

    def wide(self) -> Bool:
        return (self.rd() > 8 or self.variance or self.free_ar or self.concentrates
                or arima_takes_wide(self.r(), self.missing, self.integrated))

    def n_diff(self) -> Int:
        return self.d + self.s * self.D

    def n_phi(self) -> Int:
        return self.p + self.s * self.P

    def n_theta(self) -> Int:
        return self.q + self.s * self.Q

    def r(self) -> Int:
        var a = self.n_phi()
        var b = self.n_theta() + 1
        return a if a > b else b

    def rd(self) -> Int:
        return self.n_diff() + self.r()

    def complexity(self) -> Int:
        return self.p + self.P + self.q + self.Q + self.k + self.n_exog + 1

    def need_diff(self) -> Bool:
        return self.d + self.D != 0 and not self.integrated

    def without_diff(self) -> Self:
        return ArimaHostOrder(self.p, 0, self.q, self.P, 0, self.Q, self.s, self.k, self.n_exog, False, self.missing,
                              self.truncate, free_ar=self.free_ar, free_ma=self.free_ma, concentrates=self.concentrates)


def _zeros(n: Int) -> List[Float32]:
    return List[Float32](length=n, fill=Float32(0.0))


def _series_tasks(batch_size: Int, work_per_series: Int) -> Int:
    """How many contiguous series ranges a per-series host loop splits into:
    the one grain rule (`core/host_predict_threads.mojo`) over the series'
    observations x state cells. It decides WHICH THREAD runs a series,
    never what the series computes."""
    return host_predict_task_count_work(batch_size, batch_size * max(work_per_series, 1))


@always_inline
def _i32_ptr(x: List[Int32]) -> MutPointer[Int32, MutUntrackedOrigin]:
    """A List's storage as an untracked pointer, the `host_list_ptr` rebind
    for the per-series status words; the List outlives the join."""
    return rebind[MutPointer[Int32, MutUntrackedOrigin]](x.unsafe_ptr())


@fieldwise_init
struct ArimaHostParams(Copyable, Movable):
    """`ARIMAParams` (`arima_common.mojo:140-159`) on the host: one list per
    kind, laid out `[bid * n_kind + i]`, at least one value long."""

    var mu: List[Float32]
    var beta: List[Float32]
    var ar: List[Float32]
    var ma: List[Float32]
    var sar: List[Float32]
    var sma: List[Float32]
    var sigma2: List[Float32]


def _new_params(order: ArimaHostOrder, batch_size: Int) -> ArimaHostParams:
    return ArimaHostParams(
        mu=_zeros(max(1, order.k * batch_size)),
        beta=_zeros(max(1, order.n_exog * batch_size)),
        ar=_zeros(max(1, order.p * batch_size)),
        ma=_zeros(max(1, order.q * batch_size)),
        sar=_zeros(max(1, order.P * batch_size)),
        sma=_zeros(max(1, order.Q * batch_size)),
        sigma2=_zeros(max(1, batch_size)),
    )


def _pack(params: ArimaHostParams, order: ArimaHostOrder, batch_size: Int) -> List[Float32]:
    """`pack_kernel` (`arima_common.mojo:162-201`): `[mu, beta, ar, ma, sar,
    sma, sigma2]` per series, a copy."""
    var N = order.complexity()
    var out = _zeros(N * batch_size)
    for bid in range(batch_size):
        var o = bid * N
        if order.k != 0:
            out[o] = params.mu[bid]
            o += 1
        for i in range(order.n_exog):
            out[o + i] = params.beta[order.n_exog * bid + i]
        o += order.n_exog
        for i in range(order.p):
            out[o + i] = params.ar[order.p * bid + i]
        o += order.p
        for i in range(order.q):
            out[o + i] = params.ma[order.q * bid + i]
        o += order.q
        for i in range(order.P):
            out[o + i] = params.sar[order.P * bid + i]
        o += order.P
        for i in range(order.Q):
            out[o + i] = params.sma[order.Q * bid + i]
        o += order.Q
        out[o] = params.sigma2[bid]
    return out^


def _unpack(x: List[Float32], order: ArimaHostOrder, batch_size: Int) -> ArimaHostParams:
    """`unpack_kernel` (`arima_common.mojo:204-241`), the inverse copy."""
    var params = _new_params(order, batch_size)
    var N = order.complexity()
    for bid in range(batch_size):
        var o = bid * N
        if order.k != 0:
            params.mu[bid] = x[o]
            o += 1
        for i in range(order.n_exog):
            params.beta[order.n_exog * bid + i] = x[o + i]
        o += order.n_exog
        for i in range(order.p):
            params.ar[order.p * bid + i] = x[o + i]
        o += order.p
        for i in range(order.q):
            params.ma[order.q * bid + i] = x[o + i]
        o += order.q
        for i in range(order.P):
            params.sar[order.P * bid + i] = x[o + i]
        o += order.P
        for i in range(order.Q):
            params.sma[order.Q * bid + i] = x[o + i]
        o += order.Q
        params.sigma2[bid] = x[o]
    return params^


# ===========================================================================
# DIFFERENCING AND UNDIFFERENCING
# ===========================================================================


def _two_periods(order: ArimaHostOrder) -> Tuple[Int, Int]:
    """The two differences' periods when `d + D == 2`, as the device names them."""
    return (1 if order.d != 0 else order.s, 1 if order.d == 2 else order.s)


def _second_difference(y: List[Float32], batch_size: Int, n_obs: Int, order: ArimaHostOrder) -> List[Float32]:
    """`batched_second_diff_kernel` (`tsa/impl/linalg/batched/matrix.mojo`), statement for statement: `in[i + p1 + p2] -
    in[i + p1] - in[i + p2] + in[i]`, left to right, each operand and each intermediate flushed. The series are
    independent: contiguous ranges of them across the workers."""
    var periods = _two_periods(order)
    var p1 = periods[0]
    var p2 = periods[1]
    var n_out = n_obs - p1 - p2
    var out = _zeros(max(1, n_out * batch_size))
    var src = host_list_ptr(y)
    var dst = host_list_ptr(out)
    var tasks = _series_tasks(batch_size, n_out)
    var chunk = host_predict_chunk(batch_size, tasks)

    def _series(task: Int) {imm src, imm dst, imm chunk, imm batch_size, imm n_obs, imm n_out, imm p1, imm p2}:
        for b in range(task * chunk, min(batch_size, (task + 1) * chunk)):
            var at = b * n_obs
            for i in range(n_out):
                var t0 = ftz(ftz(src[unsafe_offset=at + i + p1 + p2]) - ftz(src[unsafe_offset=at + i + p1]))
                var t1 = ftz(t0 - ftz(src[unsafe_offset=at + i + p2]))
                dst[unsafe_offset=b * n_out + i] = ftz(t1 + ftz(src[unsafe_offset=at + i]))

    if tasks <= 1:
        _series(0)
    else:
        host_parallelize(_series, tasks)
    _ = len(y)  # read and written through their pointers above
    _ = len(out)
    return out^


@always_inline
def _past_or_step(past: List[Float32], at: Int, n_past: Int, steps: List[Float32], base: Int, idx: Int) -> Float32:
    """`_select_read` (`arima/impl/timeSeries/arima_helpers.mojo`): the past where the index is negative, else the step."""
    if idx < 0:
        return ftz(past[at + n_past + idx])
    return ftz(steps[base + idx])


def _prepare_data(
    y: List[Float32], batch_size: Int, n_obs: Int, order: ArimaHostOrder
) raises -> List[Float32]:
    """`prepare_data` (`tsa/impl/timeSeries/arima_helpers.mojo:32-76`):
    `batched_diff_kernel` (`tsa/impl/linalg/batched/
    matrix.mojo:28-46`, `out[i] = ftz(ftz(in[i + period]) - ftz(in[i]))`, one
    cell per thread, no fold), the raw COPY when `d + D == 0` (no flush), or
    `_second_difference` when `d + D == 2`."""
    var dD = order.d + order.D
    if dD == 0:
        return y.copy()
    if dD == 2:
        return _second_difference(y, batch_size, n_obs, order)
    var period = 1 if order.d != 0 else order.s
    var n_out = n_obs - period
    var out = _zeros(max(1, n_out * batch_size))
    for b in range(batch_size):
        var batch_in = b * n_obs
        var batch_out = b * n_out
        for i in range(n_out):
            var hi = ftz(y[batch_in + i + period])
            var lo = ftz(y[batch_in + i])
            out[batch_out + i] = ftz(hi - lo)
    return out^


def _finalize_forecast(
    mut fc: List[Float32], y: List[Float32], num_steps: Int, batch_size: Int,
    in_ld: Int, n_in: Int, order: ArimaHostOrder,
) raises:
    """`finalize_forecast` (`arima_helpers.mojo:124-152`):
    `undiff_kernel[False]` (`:76-111`) for one difference, `[True]` for two,
    serial over the steps, the forecast
    read back through `_select_read` (`:115-121`) after its own update."""
    var dD = order.d + order.D
    if dD == 0:
        return
    if dD == 2:
        var periods = _two_periods(order)
        var p1 = periods[0]
        var p2 = periods[1]
        for bid in range(batch_size):
            var fb = bid * num_steps
            var ib = bid * in_ld
            for i in range(num_steps):
                var x0 = _past_or_step(y, ib, n_in, fc, fb, i - p1 - p2)
                var acc = ftz(-x0 + _past_or_step(y, ib, n_in, fc, fb, i - p1))
                acc = ftz(acc + _past_or_step(y, ib, n_in, fc, fb, i - p2))
                fc[fb + i] = ftz(ftz(fc[fb + i]) + acc)
        return
    var s0 = 1 if order.d != 0 else order.s
    for bid in range(batch_size):
        var fc_base = bid * num_steps
        var in_base = bid * in_ld
        for i in range(num_steps):
            var cur = ftz(fc[fc_base + i])
            var idx = i - s0
            var x: Float32
            if idx < 0:
                x = ftz(y[in_base + n_in + idx])
            else:
                x = ftz(fc[fc_base + idx])
            fc[fc_base + i] = ftz(cur + x)


def _prepare_future(
    past: List[Float32], fut: List[Float32], n_series: Int, n_past: Int, n_fut: Int,
    order: ArimaHostOrder,
) raises -> List[Float32]:
    """`prepare_future_data` (`arima_helpers.mojo`):
    `future_diff_kernel`'s one-difference arm, `ftz(ftz(fut[i]) -
    sel(i - period))` with `_select_read` flushing its load, its
    two-difference arm, or the COPY."""
    var dD = order.d + order.D
    if dD == 0:
        return fut.copy()
    var out = _zeros(max(1, n_fut * n_series))
    if dD == 2:
        var periods = _two_periods(order)
        var p1 = periods[0]
        var p2 = periods[1]
        for sid in range(n_series):
            var pb = sid * n_past
            var fb = sid * n_fut
            for i in range(n_fut):
                var t0 = ftz(ftz(fut[fb + i]) - _past_or_step(past, pb, n_past, fut, fb, i - p1))
                var t1 = ftz(t0 - _past_or_step(past, pb, n_past, fut, fb, i - p2))
                out[fb + i] = ftz(t1 + _past_or_step(past, pb, n_past, fut, fb, i - p1 - p2))
        return out^
    var period = 1 if order.d != 0 else order.s
    for sid in range(n_series):
        var pb = sid * n_past
        var fb = sid * n_fut
        for i in range(n_fut):
            var a = ftz(fut[fb + i])
            var idx = i - period
            var b: Float32
            if idx < 0:
                b = ftz(past[pb + n_past + idx])
            else:
                b = ftz(fut[fb + idx])
            out[fb + i] = ftz(a - b)
    return out^


def _obs_intercept(
    exog: List[Float32], beta: List[Float32], batch_size: Int, n: Int, n_exog: Int
) -> List[Float32]:
    """`obs_intercept_kernel` (`batched_kalman.mojo`): `sum_i exog * beta_i`,
    DEVIATION 995's serial ascending fma from 0, series major."""
    var out = _zeros(max(1, n * batch_size))
    for bid in range(batch_size):
        var xb = bid * n_exog * n
        var bb = bid * n_exog
        for t in range(n):
            var acc = Float32(0.0)
            for i in range(n_exog):
                var xv = ftz(exog[xb + i * n + t])
                var bv = ftz(beta[bb + i])
                acc = ftz(identical_mul_add(xv, bv, acc))
            out[bid * n + t] = acc
    return out^


def _series_missing(y: List[Float32], n: Int, n_obs: Int) raises -> Bool:
    """`series_missing` (`batched_arima.mojo`), its words: whether y holds a NaN; an infinite value is refused."""
    var missing = False
    for i in range(n):
        var v = y[i]
        if not isfinite(v):
            if not arima_missing(v):
                raise Error("ARIMA: series " + String(i // n_obs)
                            + " of y holds an infinite value; a missing observation is NaN")
            missing = True
    return missing


def _canonical_missing(mut y: List[Float32]):
    """`canonical_missing_kernel` (`batched_arima.mojo`)."""
    for i in range(len(y)):
        if arima_missing(y[i]):
            y[i] = bitcast[DType.float32](UInt32(0x7FC00000))


# ===========================================================================
# THE JONES TRANSFORM (`arima/impl/timeSeries/jones_transform.mojo`)
# ===========================================================================


# `_tanh_half` and `_two_atanh` (this file's restatements of the device helpers' IDENTICAL arms) are removed (lane
# design-choices, decision 4): `_jones_transform` runs the device body of arima/impl/timeSeries/jones_body.mojo.


def _jones_transform(
    params: List[Float32], batch_size: Int, parameter: Int, is_ar: Bool, is_inv: Bool
) -> List[Float32]:
    """`jones_transform_kernel` (`jones_transform.mojo`) with `clamp` on, per
    series: the kernel's own body (arima/impl/timeSeries/jones_body.mojo
    `jones_transform_body`; lane design-choices, decision 4: this file
    restated it line by line until then)."""
    var out = _zeros(max(1, parameter * batch_size))
    var src = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(params.unsafe_ptr()))
    var dst = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(out.unsafe_ptr()))
    for model in range(batch_size):  # driver-loop: over the series (the host column's one-thread-per-series walk)
        jones_transform_body(model, dst, src, parameter, is_ar, is_inv, True)
    _ = len(params)
    return out^


def _batched_jones(
    order: ArimaHostOrder, batch_size: Int, is_inv: Bool, params: ArimaHostParams
) -> ArimaHostParams:
    """`batched_jones_transform` (`arima_helpers.mojo:202-230`): AR, MA, SAR,
    SMA when present, `sigma2_floor_kernel` (`:189-199`, `max(ftz(v),
    1e-6)`) on BOTH directions, `mu` and `beta` copied."""
    var t = _new_params(order, batch_size)
    # (terms searched as they are, enforce_stationarity / enforce_invertibility False, are copied both ways)
    if order.p != 0:
        t.ar = params.ar.copy() if order.free_ar else _jones_transform(params.ar, batch_size, order.p, True, is_inv)
    if order.q != 0:
        t.ma = params.ma.copy() if order.free_ma else _jones_transform(params.ma, batch_size, order.q, False, is_inv)
    if order.P != 0:
        t.sar = params.sar.copy() if order.free_ar else _jones_transform(params.sar, batch_size, order.P, True, is_inv)
    if order.Q != 0:
        t.sma = params.sma.copy() if order.free_ma else _jones_transform(params.sma, batch_size, order.Q, False, is_inv)
    for i in range(batch_size):
        t.sigma2[i] = max(ftz(params.sigma2[i]), AH_MIN_SIGMA2)
    if order.k != 0:
        for i in range(batch_size):
            t.mu[i] = params.mu[i]
    for i in range(order.n_exog * batch_size):
        t.beta[i] = params.beta[i]
    return t^


# ===========================================================================
# THE KALMAN FILTER (`arima/impl/batched_kalman.mojo`), n_diff = 0
# ===========================================================================


@always_inline
@always_inline
def _af(p: MutPointer[Float32, MutUntrackedOrigin]) -> MutPointer[Float32, MutAnyOrigin]:
    """A host list pointer as the device bodies' pointer type (the same address)."""
    return MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(p))


# `_param_to_poly`, `_reduced_polynomial` and `_lu_inverse`, this file's restatements of the device helpers, are
# removed (lane one-body, 2026-12-02): the init runs the device bodies of arima/impl/kalman_init_body.mojo.


@always_inline
def _mv(
    n: Int, alpha: Float32, a: Array[Float32, AH_RD2_MAX],
    v: Array[Float32, AH_RD_MAX], mut out_v: Array[Float32, AH_RD_MAX],
):
    """`_mv` (`batched_kalman.mojo:382-394`)."""
    for i in range(n):
        var acc = Float32(0.0)
        for j in range(n):
            acc = ftz(identical_mul_add(a[i + j * n], v[j], acc))
        out_v[i] = ftz(alpha * acc)


@always_inline
def _mm(
    n: Int, a: Array[Float32, AH_RD2_MAX], b: Array[Float32, AH_RD2_MAX],
    bT: Bool, mut out_v: Array[Float32, AH_RD2_MAX],
):
    """`_mm` (`batched_kalman.mojo:398-409`)."""
    for i in range(n):
        for j in range(n):
            var acc = Float32(0.0)
            for k in range(n):
                var bkj = b[j + k * n] if bT else b[k + j * n]
                acc = ftz(identical_mul_add(a[i + k * n], bkj, acc))
            out_v[i + j * n] = acc


@always_inline
def _numerical_stability(n: Int, mut a: Array[Float32, AH_RD2_MAX]):
    """`_numerical_stability` (`batched_kalman.mojo:413-422`)."""
    for i in range(n - 1):
        for j in range(i + 1, n):
            var s = ftz(a[j * n + i] + a[i * n + j])
            var new_val = ftz(Float32(0.5) * s)
            a[j * n + i] = new_val
            a[i * n + j] = new_val
    for i in range(n):
        a[i * n + i] = abs(a[i * n + i])


@fieldwise_init
struct KalmanHostOut(Movable):
    var loglike: List[Float32]
    var fc: List[Float32]
    #: `d_pred` (`batched_kalman.mojo:496-502`), the one-step prediction at
    #: every observation, series major at `bid * nobs + it`.
    var pred: List[Float32]


@always_inline
def _refill_f32(mut v: List[Float32], n: Int):
    """`v` as n zeros: emptied and refilled within its capacity (an allocation only when it grows)."""
    v.clear()
    v.resize(n, Float32(0.0))


@always_inline
def _refill_i32(mut v: List[Int32], n: Int):
    v.clear()
    v.resize(n, Int32(0))


@always_inline
def _refill_u8(mut v: List[UInt8], n: Int):
    v.clear()
    v.resize(n, UInt8(0))


struct KalmanHostWork(Copyable, Movable):
    """Lane design-choices (decision 3; care-series design choice 3): the Kalman filter's workspaces, kept by the fit
    (`_batched_min_lbfgs`: one per concurrent pass) and REUSED by every pass, each pass zero-filling them within their
    capacity. Was about twenty lists allocated by every `_kalman` call: (N + 1) passes per objective evaluation, many
    evaluations per fit. The time steps themselves never allocated (fixed stack arrays per series)."""
    var T_all: List[Float32]
    var RQR_all: List[Float32]
    var P_all: List[Float32]
    var alpha_all: List[Float32]
    var info0: List[Int32]
    var z_all: List[Float32]
    var r_all: List[Float32]
    var rq_all: List[Float32]
    var imaa_all: List[Float32]
    var imaa_inv_all: List[Float32]
    var vecq_all: List[Float32]
    var imt_all: List[Float32]
    var imt_inv_all: List[Float32]
    var piv_all: List[Int32]
    var guards: List[UInt8]
    var loglike: List[Float32]
    var fc: List[Float32]
    var pred_all: List[Float32]
    var info1: List[Int32]
    var sigma2: List[Float32]
    """The best sigma2 of each series, of an order that concentrates it out alone (`_wide_into`)."""

    def __init__(out self):
        self.T_all = List[Float32]()
        self.RQR_all = List[Float32]()
        self.P_all = List[Float32]()
        self.alpha_all = List[Float32]()
        self.info0 = List[Int32]()
        self.z_all = List[Float32]()
        self.r_all = List[Float32]()
        self.rq_all = List[Float32]()
        self.imaa_all = List[Float32]()
        self.imaa_inv_all = List[Float32]()
        self.vecq_all = List[Float32]()
        self.imt_all = List[Float32]()
        self.imt_inv_all = List[Float32]()
        self.piv_all = List[Int32]()
        self.guards = List[UInt8]()
        self.loglike = List[Float32]()
        self.fc = List[Float32]()
        self.pred_all = List[Float32]()
        self.info1 = List[Int32]()
        self.sigma2 = List[Float32]()

    def size(mut self, rd: Int, r: Int, batch_size: Int, nobs: Int, fc_steps: Int):
        """Every workspace as zeros of the pass's size (the old `_zeros` / fill values), once per pass."""
        var rd2 = rd * rd
        var r2 = r * r
        _refill_f32(self.T_all, rd2 * batch_size)
        _refill_f32(self.RQR_all, rd2 * batch_size)
        _refill_f32(self.P_all, rd2 * batch_size)
        _refill_f32(self.alpha_all, rd * batch_size)
        _refill_i32(self.info0, batch_size)
        _refill_f32(self.z_all, rd * batch_size)
        _refill_f32(self.r_all, rd * batch_size)
        _refill_f32(self.rq_all, rd * batch_size)
        _refill_f32(self.imaa_all, r2 * r2 * batch_size)
        _refill_f32(self.imaa_inv_all, r2 * r2 * batch_size)
        _refill_f32(self.vecq_all, r2 * batch_size)
        _refill_f32(self.imt_all, r2 * batch_size)
        _refill_f32(self.imt_inv_all, r2 * batch_size)
        _refill_i32(self.piv_all, LYAP_R2_MAX * batch_size)
        _refill_u8(self.guards, batch_size)
        _refill_f32(self.loglike, batch_size)
        _refill_f32(self.fc, max(1, fc_steps * batch_size))
        _refill_f32(self.pred_all, max(1, nobs * batch_size))
        _refill_i32(self.info1, batch_size)


def _kalman(
    ys: List[Float32],
    exog: List[Float32],
    exog_fut: List[Float32],
    nobs: Int,
    t: ArimaHostParams,
    order: ArimaHostOrder,
    batch_size: Int,
    fc_steps: Int,
    refuse: Bool = True,
) raises -> KalmanHostOut:
    """One filter run with workspaces of its own (a forecast, a predict, the fit's final pass: once per call); the
    optimizer's passes call `_kalman_into` with the fit's kept workspaces."""
    var work = KalmanHostWork()
    _kalman_into(ys, exog, exog_fut, nobs, t, order, batch_size, fc_steps, refuse, work)
    var loglike = List[Float32]()
    var fc = List[Float32]()
    var pred = List[Float32]()
    swap(loglike, work.loglike)
    swap(fc, work.fc)
    swap(pred, work.pred_all)
    return KalmanHostOut(loglike=loglike^, fc=fc^, pred=pred^)


def _kalman_into(
    ys: List[Float32],
    exog: List[Float32],
    exog_fut: List[Float32],
    nobs: Int,
    t: ArimaHostParams,
    order: ArimaHostOrder,
    batch_size: Int,
    fc_steps: Int,
    refuse: Bool,
    mut work: KalmanHostWork,
) raises:
    """`refuse = False` is `batched_loglike_x`'s `infeasible_inf`: a series
    with either refusal code reads log-likelihood -inf instead of raising.

    `batched_kalman_filter` (`batched_kalman.mojo:722-789`) on TRANSFORMED
    parameters and a differenced order: every series' matrices and initial
    state, the initial-state refusal by name, every series' loop, the
    innovation-variance refusal by name, in that order. The outputs land in
    `work.loglike`, `work.fc` and `work.pred_all` (lane design-choices,
    decision 3: the workspaces are the caller's, reused)."""
    var n_diff = order.n_diff()
    if order.wide():
        _wide_into(ys, exog, exog_fut, nobs, t, order, batch_size, fc_steps, refuse, work)
        return
    if n_diff != 0:
        raise Error(
            "arima host: the Kalman filter was handed n_diff = " + String(n_diff)
            + "; the public door filters differenced series only and the"
            " n_diff > 0 arms are not restated"
        )
    var p = order.p
    var q = order.q
    var P = order.P
    var Q = order.Q
    var s = order.s
    var n_phi = order.n_phi()
    var n_theta = order.n_theta()
    var r = order.r()
    var rd = order.rd()
    var rd2 = rd * rd
    work.size(rd, r, batch_size, nobs, fc_steps)
    ref T_all = work.T_all
    ref RQR_all = work.RQR_all
    ref P_all = work.P_all
    ref alpha_all = work.alpha_all
    ref info0 = work.info0
    var has_exog = order.n_exog != 0
    # read only when has_exog (and fc_steps > 0 for obs_fut): empty lists allocate nothing (lane design-choices)
    var obs = List[Float32]()
    var obs_fut = List[Float32]()
    if has_exog:
        obs = _obs_intercept(exog, t.beta, batch_size, nobs, order.n_exog)
        if fc_steps > 0:
            obs_fut = _obs_intercept(exog_fut, t.beta, batch_size, fc_steps, order.n_exog)

    # THE SERIES SPLIT (lane sequence-cpu, 2026-09-28): both per-series
    # loops below are the device's one-thread-per-series kernels; a series
    # reads its own parameters and writes its own slots, so contiguous
    # series ranges run on `host_parallelize` (the caller's FP environment,
    # DEVIATION 5900) and every bit is the serial walk's at any thread
    # count. `_series_tasks` keeps small batches on the calling thread.
    # per observation: the rd x rd x rd products plus the fixed step cost
    var tasks = _series_tasks(batch_size, nobs * (rd2 * rd + 32))
    var chunk = host_predict_chunk(batch_size, tasks)
    # Every List and struct the closures read is handed over as an
    # untracked pointer or a plain Int: a task captures values only.
    var ma_p = host_list_ptr(t.ma)
    var sma_p = host_list_ptr(t.sma)
    var ar_p = host_list_ptr(t.ar)
    var sar_p = host_list_ptr(t.sar)
    var sigma2_p = host_list_ptr(t.sigma2)
    var mu_p = host_list_ptr(t.mu)
    var ys_p = host_list_ptr(ys)
    var obs_p = host_list_ptr(obs)
    var obs_fut_p = host_list_ptr(obs_fut)
    var k_trend = order.k
    var T_all_p = host_list_ptr(T_all)
    var RQR_all_p = host_list_ptr(RQR_all)
    var P_all_p = host_list_ptr(P_all)
    var alpha_all_p = host_list_ptr(alpha_all)
    var info0_p = _i32_ptr(info0)

    # The device's two init kernels' bodies per series (arima/impl/batched_kalman.mojo
    # `init_kalman_matrices_body`, `kalman_init_state_body`; lane one-body, 2026-12-02):
    # the same workspaces, one slot per series, so a series reads and writes its own.
    ref z_all = work.z_all
    ref r_all = work.r_all
    ref rq_all = work.rq_all
    ref imaa_all = work.imaa_all
    ref imaa_inv_all = work.imaa_inv_all
    ref vecq_all = work.vecq_all
    ref imt_all = work.imt_all
    ref imt_inv_all = work.imt_inv_all
    ref piv_all = work.piv_all
    ref guards = work.guards
    var a_ar = _af(ar_p)
    var a_ma = _af(ma_p)
    var a_sar = _af(sar_p)
    var a_sma = _af(sma_p)
    var a_z = _af(host_list_ptr(z_all))
    var a_r = _af(host_list_ptr(r_all))
    var a_t = _af(T_all_p)
    var a_g = MutPointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(guards.unsafe_ptr()))
    var a_s2 = _af(sigma2_p)
    var a_mu = _af(mu_p)
    var a_rq = _af(host_list_ptr(rq_all))
    var a_rqr = _af(RQR_all_p)
    var a_p = _af(P_all_p)
    var a_al = _af(alpha_all_p)
    var a_imaa = _af(host_list_ptr(imaa_all))
    var a_imaai = _af(host_list_ptr(imaa_inv_all))
    var a_piv = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(piv_all.unsafe_ptr()))
    var a_vq = _af(host_list_ptr(vecq_all))
    var a_imt = _af(host_list_ptr(imt_all))
    var a_imti = _af(host_list_ptr(imt_inv_all))
    var a_info = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(info0_p))
    var intercept = k_trend != 0

    def _init_series(c: Int) {imm}:
        for bid in range(c * chunk, min((c + 1) * chunk, batch_size)):
            init_kalman_matrices_body(bid, a_ar, a_ma, a_sar, a_sma, a_z, a_r, a_t, a_g, p, 0, q, P, 0, Q, s)
            kalman_init_state_body(
                bid, a_r, a_t, a_s2, a_mu, a_rq, a_rqr, a_p, a_al, a_imaa, a_imaai, a_piv, a_vq, a_imt, a_imti,
                a_info, a_g, rd, r, n_diff, intercept,
            )

    if tasks <= 1:
        _init_series(0)
    else:
        host_parallelize(_init_series, tasks)
    _ = len(z_all)  # the pointers above read these lists through the tasks
    _ = len(r_all)
    _ = len(rq_all)
    _ = len(imaa_all)
    _ = len(imaa_inv_all)
    _ = len(vecq_all)
    _ = len(imt_all)
    _ = len(imt_inv_all)
    _ = len(piv_all)
    _ = len(guards)

    if refuse:
        _refuse_starts(info0)

    ref loglike = work.loglike
    ref fc = work.fc
    ref pred_all = work.pred_all
    ref info1 = work.info1
    var loglike_p = host_list_ptr(loglike)
    var fc_p = host_list_ptr(fc)
    var pred_p = host_list_ptr(pred_all)
    var info1_p = _i32_ptr(info1)

    def _loop_series(c: Int) {imm}:
        for bid in range(c * chunk, min((c + 1) * chunk, batch_size)):
            # -- batched_kalman_loop_kernel (:425-604), n_diff = 0
            var l_RQR = Array[Float32, AH_RD2_MAX](fill=Float32(0.0))
            var l_T = Array[Float32, AH_RD2_MAX](fill=Float32(0.0))
            var l_P = Array[Float32, AH_RD2_MAX](fill=Float32(0.0))
            var l_alpha = Array[Float32, AH_RD_MAX](fill=Float32(0.0))
            var l_K = Array[Float32, AH_RD_MAX](fill=Float32(0.0))
            var l_tmp = Array[Float32, AH_RD2_MAX](fill=Float32(0.0))
            var l_TP = Array[Float32, AH_RD2_MAX](fill=Float32(0.0))
            var l_v = Array[Float32, AH_RD_MAX](fill=Float32(0.0))
            var b_rd = bid * rd
            var b_rd2 = bid * rd2
            for i in range(rd2):
                l_RQR[i] = ftz(RQR_all_p[unsafe_offset=b_rd2 + i])
                l_T[i] = ftz(T_all_p[unsafe_offset=b_rd2 + i])
                l_P[i] = ftz(P_all_p[unsafe_offset=b_rd2 + i])
            for i in range(rd):
                l_alpha[i] = ftz(alpha_all_p[unsafe_offset=b_rd + i])
            var b_sum_logFs = Float32(0.0)
            var b_ll_s2 = Float32(0.0)
            var n_obs_ll = 0
            var info = Int32(0)
            var b_ys = bid * nobs
            var mu = ftz(mu_p[unsafe_offset=bid]) if k_trend != 0 else Float32(0.0)
            for it in range(nobs):
                # 1. v = y - Z*alpha
                var pred = Float32(0.0)
                if has_exog:
                    pred = ftz(pred + ftz(obs_p[unsafe_offset=b_ys + it]))
                pred = ftz(pred + l_alpha[0])
                pred_p[unsafe_offset=b_ys + it] = pred
                var yt = ftz(ys_p[unsafe_offset=b_ys + it])
                var vs_it = ftz(yt - pred)
                # 2. F = Z*P*Z'
                var _Fs = l_P[0]
                if _Fs <= Float32(0.0) and info == Int32(0):
                    info = Int32(it + 1) if it >= n_diff else Int32(-(it + 1))
                if it >= n_diff:
                    if _Fs > Float32(0.0):
                        b_sum_logFs = ftz(b_sum_logFs + ftz(identical_log(_Fs)))
                        var v2 = ftz(vs_it * vs_it)
                        b_ll_s2 = ftz(b_ll_s2 + ftz(v2 / _Fs))
                    n_obs_ll += 1
                # 3. K = 1/Fs * T*P*Z'
                _mm(rd, l_T, l_P, False, l_TP)
                var _1_Fs = ftz(Float32(1.0) / _Fs)
                for i in range(rd):
                    l_K[i] = ftz(_1_Fs * l_TP[i])
                # 4. alpha = T*alpha + K*vs + c
                _mv(rd, Float32(1.0), l_T, l_alpha, l_v)
                for i in range(rd):
                    l_alpha[i] = ftz(identical_mul_add(l_K[i], vs_it, l_v[i]))
                l_alpha[n_diff] = ftz(l_alpha[n_diff] + mu)
                # 5. L = T - K*Z
                for i in range(rd2):
                    l_tmp[i] = l_T[i]
                for i in range(rd):
                    l_tmp[i] = ftz(l_tmp[i] - l_K[i])
                # 6. P = T*P*L' + R*Q*R'
                _mm(rd, l_TP, l_tmp, True, l_P)
                for i in range(rd2):
                    l_P[i] = ftz(l_P[i] + l_RQR[i])
                _numerical_stability(rd, l_P)
            var n_obs_ll_f = Float32(n_obs_ll)
            b_ll_s2 = ftz(b_ll_s2 / n_obs_ll_f)
            var inner = ftz(b_ll_s2 + AH_LOG_2PI)
            var tot = ftz(identical_mul_add(n_obs_ll_f, inner, b_sum_logFs))
            loglike_p[unsafe_offset=bid] = ftz(Float32(-0.5) * tot)
            info1_p[unsafe_offset=bid] = info
            var b_fc = bid * fc_steps
            for it in range(fc_steps):
                var pred = Float32(0.0)
                if has_exog:
                    pred = ftz(pred + ftz(obs_fut_p[unsafe_offset=b_fc + it]))
                pred = ftz(pred + l_alpha[0])
                fc_p[unsafe_offset=b_fc + it] = pred
                _mv(rd, Float32(1.0), l_T, l_alpha, l_v)
                for i in range(rd):
                    l_alpha[i] = l_v[i]
                l_alpha[n_diff] = ftz(l_alpha[n_diff] + mu)

    if tasks <= 1:
        _loop_series(0)
    else:
        host_parallelize(_loop_series, tasks)
    # The Lists the tasks reached only through pointers live to the join
    # (Mojo ends a value at its last use, and a pointer is not a use; the
    # workspaces are the caller's `work`, alive past this call).
    _ = obs^
    _ = obs_fut^

    if not refuse:
        for b in range(batch_size):
            if info0[b] != Int32(0) or info1[b] != Int32(0):
                loglike[b] = -inf[DType.float32]()
        return
    _refuse_steps(info1, n_diff)


def _refuse_starts(info0: List[Int32]) raises:
    """`kalman_raise_info_init` (`batched_kalman.mojo`)."""
    for b in range(len(info0)):
        if info0[b] != Int32(0):
            raise Error(
                "batched_kalman_filter: series " + String(b) + ": the initial-state system (I - T (x) T, or I - T* for the intercept) is singular at column "
                + String(info0[b]) + "; a unit-root parameter set is refused by name rather than filtered with a non-finite P0"
            )


def _wide_range[VARIANCE: Bool, FREE: Bool, CONCENTRATED: Bool](
    first: Int, last: Int, order: ArimaHostOrder, nobs: Int, fc_steps: Int, has_exog: Bool,
    w_p: MutPointer[Float32, MutAnyOrigin], y_p: MutPointer[Float32, MutAnyOrigin],
    obs_p: MutPointer[Float32, MutAnyOrigin], fut_p: MutPointer[Float32, MutAnyOrigin],
    mu_p: MutPointer[Float32, MutAnyOrigin], ar_p: MutPointer[Float32, MutAnyOrigin],
    ma_p: MutPointer[Float32, MutAnyOrigin], sar_p: MutPointer[Float32, MutAnyOrigin],
    sma_p: MutPointer[Float32, MutAnyOrigin], s2_p: MutPointer[Float32, MutAnyOrigin],
    pred_p: MutPointer[Float32, MutAnyOrigin], ll_p: MutPointer[Float32, MutAnyOrigin],
    fc_p: MutPointer[Float32, MutAnyOrigin], i0_p: MutPointer[Int32, MutAnyOrigin], i1_p: MutPointer[Int32, MutAnyOrigin],
):
    """The wide filter of the series first .. last - 1: one task's turn of `_wide_into`."""
    for bid in range(first, last):  # driver-loop: over one task's series
        wide_kalman_body[VARIANCE, FREE, CONCENTRATED](
            bid, w_p, y_p, obs_p, fut_p, mu_p, ar_p, ma_p, sar_p, sma_p, s2_p, pred_p, ll_p, fc_p, i0_p, i1_p, nobs,
            fc_steps, order.p, order.q, order.P, order.Q, order.s, order.d, order.D, order.k != 0, has_exog, True,
        )


def _wide_into(
    ys: List[Float32], exog: List[Float32], exog_fut: List[Float32], nobs: Int, t: ArimaHostParams, order: ArimaHostOrder,
    batch_size: Int, fc_steps: Int, refuse: Bool, mut work: KalmanHostWork,
) raises:
    """`_launch_wide` (`batched_kalman.mojo`): the wide filter's one body (arima/impl/wide_body.mojo) per series, contiguous
    ranges of them across the workers. Its words live in the fit's kept `P_all`; the outputs land as `_kalman_into`'s."""
    var per = arima_wide_words(order.r(), order.n_diff(), order.free_ar)
    _refill_f32(work.P_all, per * batch_size)
    _refill_i32(work.info0, batch_size)
    _refill_i32(work.info1, batch_size)
    _refill_f32(work.loglike, batch_size)
    _refill_f32(work.fc, max(1, fc_steps * batch_size))
    _refill_f32(work.pred_all, max(1, nobs * batch_size))
    var has_exog = order.n_exog != 0
    var obs = List[Float32]()
    var obs_fut = List[Float32]()
    if has_exog:
        obs = _obs_intercept(exog, t.beta, batch_size, nobs, order.n_exog)
        if fc_steps > 0:
            obs_fut = _obs_intercept(exog_fut, t.beta, batch_size, fc_steps, order.n_exog)
    var w_p = _af(host_list_ptr(work.P_all))
    var y_p = _af(host_list_ptr(ys))
    var obs_p = _af(host_list_ptr(obs))
    var fut_p = _af(host_list_ptr(obs_fut))
    var mu_p = _af(host_list_ptr(t.mu))
    var ar_p = _af(host_list_ptr(t.ar))
    var ma_p = _af(host_list_ptr(t.ma))
    var sar_p = _af(host_list_ptr(t.sar))
    var sma_p = _af(host_list_ptr(t.sma))
    if order.concentrates:
        _refill_f32(work.sigma2, batch_size)
    # (a filter that concentrates sigma2 out reads none and writes its best one, into the pass's own words)
    var s2_p = _af(host_list_ptr(work.sigma2)) if order.concentrates else _af(host_list_ptr(t.sigma2))
    var pred_p = _af(host_list_ptr(work.pred_all))
    var ll_p = _af(host_list_ptr(work.loglike))
    var fc_p = _af(host_list_ptr(work.fc))
    var i0_p = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(_i32_ptr(work.info0)))
    var i1_p = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(_i32_ptr(work.info1)))
    var tasks = _series_tasks(batch_size, _filter_work(order, nobs))
    var chunk = host_predict_chunk(batch_size, tasks)

    def _series(task: Int) {imm chunk, imm batch_size, imm nobs, imm fc_steps, imm order, imm has_exog, imm w_p, imm y_p,
                            imm obs_p, imm fut_p, imm mu_p, imm ar_p, imm ma_p, imm sar_p, imm sma_p, imm s2_p, imm pred_p,
                            imm ll_p, imm fc_p, imm i0_p, imm i1_p}:
        var first = task * chunk
        var last = min(batch_size, (task + 1) * chunk)
        # (`_launch_wide`'s choice of the body, once a task)
        if order.free_ar:
            if order.variance:
                _wide_range[True, True, False](first, last, order, nobs, fc_steps, has_exog, w_p, y_p, obs_p, fut_p, mu_p,
                                               ar_p, ma_p, sar_p, sma_p, s2_p, pred_p, ll_p, fc_p, i0_p, i1_p)
            elif order.concentrates:
                _wide_range[False, True, True](first, last, order, nobs, fc_steps, has_exog, w_p, y_p, obs_p, fut_p, mu_p,
                                               ar_p, ma_p, sar_p, sma_p, s2_p, pred_p, ll_p, fc_p, i0_p, i1_p)
            else:
                _wide_range[False, True, False](first, last, order, nobs, fc_steps, has_exog, w_p, y_p, obs_p, fut_p, mu_p,
                                                ar_p, ma_p, sar_p, sma_p, s2_p, pred_p, ll_p, fc_p, i0_p, i1_p)
        elif order.variance:
            _wide_range[True, False, False](first, last, order, nobs, fc_steps, has_exog, w_p, y_p, obs_p, fut_p, mu_p,
                                            ar_p, ma_p, sar_p, sma_p, s2_p, pred_p, ll_p, fc_p, i0_p, i1_p)
        elif order.concentrates:
            _wide_range[False, False, True](first, last, order, nobs, fc_steps, has_exog, w_p, y_p, obs_p, fut_p, mu_p,
                                            ar_p, ma_p, sar_p, sma_p, s2_p, pred_p, ll_p, fc_p, i0_p, i1_p)
        else:
            _wide_range[False, False, False](first, last, order, nobs, fc_steps, has_exog, w_p, y_p, obs_p, fut_p, mu_p,
                                             ar_p, ma_p, sar_p, sma_p, s2_p, pred_p, ll_p, fc_p, i0_p, i1_p)

    if tasks <= 1:
        _series(0)
    else:
        host_parallelize(_series, tasks)
    _ = len(ys) + len(obs) + len(obs_fut)  # read through their addresses to the join
    _ = len(t.mu) + len(t.ar) + len(t.ma) + len(t.sar) + len(t.sma) + len(t.sigma2)
    if refuse:
        _refuse_starts(work.info0)
        _refuse_steps(work.info1, order.n_diff())
        return
    for b in range(batch_size):
        if work.info0[b] != Int32(0) or work.info1[b] != Int32(0):
            work.loglike[b] = -inf[DType.float32]()


def _filter_work(order: ArimaHostOrder, nobs: Int) -> Int:
    """One series' work in the filter, the split's measure: products of rd x rd matrices, or the wide filter's passes over
    one."""
    var rd = order.rd()
    return nobs * ((4 * rd * rd if order.wide() else rd * rd * rd) + 32)


def _refuse_steps(info1: List[Int32], n_diff: Int) raises:
    """`kalman_raise_info_loop` (`batched_kalman.mojo`)."""
    for b in range(len(info1)):
        if info1[b] > Int32(0):
            raise Error(
                "batched_kalman_filter: series " + String(b) + ": innovation variance F <= 0 at step "
                + String(info1[b] - 1) + "; refused by name rather than carrying log(F) into the likelihood"
            )
        if info1[b] < Int32(0):
            raise Error(
                "batched_kalman_filter: series " + String(b)
                + ": innovation variance F <= 0 at DIFFUSE step " + String(-info1[b] - 1)
                + " (before it >= n_diff = " + String(n_diff) + ", so it contributes no term to the "
                + "log-likelihood); refused rather than carrying 1/F = inf into the gain; check the "
                + "series for constant or degenerate stretches, or lower the differencing order"
            )


def _css_at(
    y_kf: List[Float32], exog_kf: List[Float32], batch_size: Int, n_obs_kf: Int,
    order_kf: ArimaHostOrder, mut t: ArimaHostParams,
) raises -> List[Float32]:
    """The conditional log-likelihood of each series at the transformed parameters `t`, whose sigma2 it writes (lane
    w777): `css_device.mojo::css_launch` on the host, the device kernel's own body (`css_body.mojo`), the series split
    across the workers as the filter's are."""
    var loglike = _zeros(batch_size)
    var n_exog = order_kf.n_exog
    var tasks = _series_tasks(batch_size, _css_work(order_kf, n_obs_kf))
    var chunk = host_predict_chunk(batch_size, tasks)
    var y_p = _af(host_list_ptr(y_kf))
    var ex_p = _af(host_list_ptr(exog_kf))
    var mu_p = _af(host_list_ptr(t.mu))
    var beta_p = _af(host_list_ptr(t.beta))
    var ar_p = _af(host_list_ptr(t.ar))
    var ma_p = _af(host_list_ptr(t.ma))
    var sar_p = _af(host_list_ptr(t.sar))
    var sma_p = _af(host_list_ptr(t.sma))
    var s2_p = _af(host_list_ptr(t.sigma2))
    var ll_p = _af(host_list_ptr(loglike))

    var wide_ring = css_takes_wide_ring(order_kf.p, order_kf.q, order_kf.P, order_kf.Q, order_kf.s)

    def _css_series(task: Int) {imm chunk, imm batch_size, imm n_obs_kf, imm n_exog, imm order_kf, imm y_p, imm ex_p,
                                imm mu_p, imm beta_p, imm ar_p, imm ma_p, imm sar_p, imm sma_p, imm s2_p, imm ll_p,
                                imm wide_ring}:
        for bid in range(task * chunk, min(batch_size, (task + 1) * chunk)):
            var r: Tuple[Float32, Float32]
            if wide_ring:  # once a series
                r = css_body[CSS_RING_WIDE](
                    bid, bid, y_p, ex_p, mu_p, beta_p, ar_p, ma_p, sar_p, sma_p, n_obs_kf, order_kf.p, order_kf.q, order_kf.P,
                    order_kf.Q, order_kf.s, order_kf.k, n_exog, order_kf.truncate,
                )
            else:
                r = css_body[CSS_RING](
                    bid, bid, y_p, ex_p, mu_p, beta_p, ar_p, ma_p, sar_p, sma_p, n_obs_kf, order_kf.p, order_kf.q, order_kf.P,
                    order_kf.Q, order_kf.s, order_kf.k, n_exog, order_kf.truncate,
                )
            ll_p[unsafe_offset=bid] = r[0]
            s2_p[unsafe_offset=bid] = r[1]

    if tasks <= 1:
        _css_series(0)
    else:
        host_parallelize(_css_series, tasks)
    _ = len(y_kf)  # read through their addresses to the join
    _ = len(exog_kf)
    _ = len(t.mu) + len(t.beta) + len(t.ar) + len(t.ma) + len(t.sar) + len(t.sma) + len(t.sigma2)
    return loglike^


def _css_work(order_kf: ArimaHostOrder, n_obs_kf: Int) -> Int:
    """One series' products in the conditional recursion, the split's measure."""
    return n_obs_kf * (order_kf.p + order_kf.s * (order_kf.P + order_kf.Q) + order_kf.q + order_kf.n_exog + 4)


def _loglike_packed[CSS: Bool = False](
    y_kf: List[Float32], exog_kf: List[Float32], batch_size: Int, n_obs_kf: Int,
    order_kf: ArimaHostOrder, x: List[Float32], mut work: KalmanHostWork,
) raises -> List[Float32]:
    """`batched_loglike_packed` (`batched_arima.mojo:186-203`) with `trans =
    true` and `check_finite = false`: unpack, the forward transform, the
    filter on the fit's kept workspaces, the host copy of the log-likelihood.
    CSS: the conditional recursion in the filter's place (`css_ws_packed`)."""
    var raw = _unpack(x, order_kf, batch_size)
    var t = _batched_jones(order_kf, batch_size, False, raw)
    comptime if CSS:
        return _css_at(y_kf, exog_kf, batch_size, n_obs_kf, order_kf, t)
    _kalman_into(y_kf, exog_kf, List[Float32](), n_obs_kf, t, order_kf, batch_size, 0, False, work)
    return work.loglike.copy()


# ===========================================================================
# THE OBJECTIVE AND ITS FORWARD DIFFERENCE
# ===========================================================================


def _eval_batch[CSS: Bool = False](
    y_kf: List[Float32], exog_kf: List[Float32], batch_size: Int, n_obs_kf: Int,
    order_kf: ArimaHostOrder,
    h: Float32, scale: Float32, xin: List[Float32],
    mut fout: List[Float32], mut gout: List[Float32], mut works: List[KalmanHostWork],
) raises:
    """`eval_batch` (`batched_fit.mojo:219-264`) over `batched_loglike_grad`
    (`batched_arima.mojo:413-469`): the base pass on `x`, then for each
    parameter `i` the pass on `x` with cell `N*bid + i` replaced by
    `ftz(ftz(x) + h)` (`perturb_kernel` `:357-371`), the gradient
    `ftz(ftz(ftz(pert) - ftz(base)) / h)` (`grad_kernel` `:396-410`), the
    reset by COPY (`reset_param_kernel` `:374-393`); then `f = ftz(ftz(-ll) /
    scale)` and `g = ftz(ftz(-grad) / scale)`."""
    var N = order_kf.complexity()
    # lane design-choices (decision 3): the fit's kept Kalman workspaces, one per concurrent pass (made at the fit's
    # first evaluation, reused by every later one)
    while len(works) < max(N, 1):  # small-loop(the parameters: one workspace each, once per fit)
        works.append(KalmanHostWork())
    var base = _loglike_packed[CSS](y_kf, exog_kf, batch_size, n_obs_kf, order_kf, xin, works[0])
    var bad = List[Bool](length=batch_size, fill=False)
    for b in range(batch_size):
        if isinf(base[b]) and base[b] < Float32(0.0):
            bad[b] = True
    var grad = _zeros(N * batch_size)
    # THE PASSES SPLIT (care-series, 2026-12-06): the N perturbed passes are independent (each reads `xin` with its
    # own cell moved and writes its own log-likelihoods), so when the batch is too small for `_kalman` to split its
    # series (`_series_tasks` 1: a one-series ARIMA fit, every AutoARIMA candidate of one series) they run across the
    # host's workers, one pass per task, each on its own copy of x; else one after another as before, each pass
    # splitting its series. Every pass computes the same words either way (bits unchanged); the gradient below folds
    # nothing across passes.
    var perts = List[List[Float32]](length=N, fill=List[Float32]())
    # (not inside an open host region: an AutoARIMA search already splits its candidates across the workers, and a
    # split inside a pool task takes one task, core/host_parallel.mojo NESTED REGIONS)
    var series_work = _css_work(order_kf, n_obs_kf) if CSS else _filter_work(order_kf, n_obs_kf)
    if N > 1 and not host_in_region() and _series_tasks(batch_size, series_work) <= 1:
        var failed = List[Int](length=N, fill=0)
        var errors = List[String](length=N, fill=String(""))
        var perts_at = perts.unsafe_ptr()
        var failed_at = failed.unsafe_ptr()
        var errors_at = errors.unsafe_ptr()
        var y_at = Pointer(to=y_kf)
        var ex_at = Pointer(to=exog_kf)
        var xin_at = Pointer(to=xin)
        var works_at = works.unsafe_ptr()

        def _pass(i: Int) {imm perts_at, imm failed_at, imm errors_at, imm y_at, imm ex_at, imm xin_at,
                           imm works_at, imm batch_size, imm n_obs_kf, imm order_kf, imm h, imm N}:
            try:
                var x_one = xin_at[].copy()
                for bid in range(batch_size):
                    var idx = N * bid + i
                    x_one[idx] = ftz(ftz(xin_at[][idx]) + h)
                # pass i's own kept workspace (lane design-choices, decision 3)
                perts_at[unsafe_offset=i] = _loglike_packed[CSS](y_at[], ex_at[], batch_size, n_obs_kf, order_kf, x_one, works_at[unsafe_offset=i])
            except error:
                failed_at[unsafe_offset=i] = 1
                errors_at[unsafe_offset=i] = String(error)

        host_parallelize(_pass, N, N * batch_size * series_work)  # one pass over every series a parameter
        for i in range(N):  # the earliest pass's refusal, as the serial walk raised it
            if failed[i] != 0:
                raise Error(errors[i])
        _ = len(errors)
    else:
        var x_pert = xin.copy()
        for i in range(N):
            for bid in range(batch_size):
                var idx = N * bid + i
                x_pert[idx] = ftz(ftz(xin[idx]) + h)
            perts[i] = _loglike_packed[CSS](y_kf, exog_kf, batch_size, n_obs_kf, order_kf, x_pert, works[0])
            for bid in range(batch_size):
                var idx = N * bid + i
                x_pert[idx] = xin[idx]
    for i in range(N):
        ref pert = perts[i]
        for bid in range(batch_size):
            if isinf(pert[bid]) and pert[bid] < Float32(0.0):
                bad[bid] = True
        for bid in range(batch_size):
            var diff = ftz(ftz(pert[bid]) - ftz(base[bid]))
            grad[N * bid + i] = ftz(diff / h)
    for b in range(batch_size):
        fout[b] = ftz(ftz(-base[b]) / scale)
    for i in range(len(xin)):
        gout[i] = ftz(ftz(-grad[i]) / scale)
    # `_infeasible_fg` (`batched_fit.mojo`): f = +inf, zero gradient
    for b in range(batch_size):
        if bad[b]:
            fout[b] = inf[DType.float32]()
            for i in range(N):
                gout[b * N + i] = Float32(0.0)


# ===========================================================================
# THE L-BFGS FOLDS (arima/impl/lbfgs_device.mojo `d_nrm_max`, `d_dot`, `d_nrm2`, `_search_dir`, over Lists)
# ===========================================================================


def _nrm_max_at(v: List[Float32], base: Int, n: Int) -> Float32:
    """`d_nrm_max`."""
    var acc = Float32(0.0)
    for i in range(n):
        var x = abs(v[base + i])
        if x > acc:
            acc = x
    return acc


def _dot_at(u: List[Float32], ub: Int, v: List[Float32], vb: Int, n: Int) -> Float32:
    """`d_dot`, serial ascending."""
    var acc = Float32(0.0)
    for i in range(n):
        acc = ftz(identical_mul_add(u[ub + i], v[vb + i], acc))
    return acc


def _nrm2_at(v: List[Float32], base: Int, n: Int) -> Float32:
    """`d_nrm2`."""
    return ftz(identical_sqrt(_dot_at(v, base, v, base, n)))


def _check_convergence(k: Int, fx: Float32, gnorm: Float32, mut fx_hist: List[Float32], hist_base: Int) -> Bool:
    """`d_check_convergence` over a List: the walk over a series' history, its two tests core/lbfgs_words.mojo's (the
    device's own). The settings are compile-time words, so the remainder by `past` is not a division."""
    if lbfgs_gradient_small(fx, gnorm, ARIMA_FIT_EPSILON):
        return True
    if ARIMA_FIT_PAST > 0:
        var at = hist_base + k % ARIMA_FIT_PAST
        if k >= ARIMA_FIT_PAST and lbfgs_change_small(fx_hist[at], fx, ARIMA_FIT_EPSILON, ARIMA_FIT_DELTA):
            return True
        fx_hist[at] = fx
    return False


def _lbfgs_search_dir(
    mut n_vec: Int,
    end_prev: Int,
    S: List[Float32],
    Y: List[Float32],
    g: List[Float32],
    mut drt: List[Float32],
    mut yhist: List[Float32],
    mut alpha: List[Float32],
    bid: Int,
    n: Int,
) -> Int:
    """`_search_dir` (arima/impl/lbfgs_device.mojo): the skipping test
    `ys <= eps * yy`, then the two-loop recursion for series `bid`."""
    var end = end_prev
    var m = ARIMA_FIT_M
    var sb = (bid * m + end) * n
    var yb = (bid * m + end) * n
    var gb = bid * n
    var ys = _dot_at(S, sb, Y, yb, n)
    var yy = _dot_at(Y, yb, Y, yb, n)
    if ys <= FLOAT_EPSILON * yy:
        return end
    n_vec += 1
    yhist[bid * m + end] = ys

    for i in range(n):
        drt[gb + i] = ftz(Float32(-1.0) * g[gb + i])
    var bound = min(m, n_vec)
    end = (end + 1) % m
    var j = end
    for _ in range(bound):
        j = (j + m - 1) % m
        var a = ftz(_dot_at(S, (bid * m + j) * n, drt, gb, n) / yhist[bid * m + j])
        alpha[bid * m + j] = a
        for i in range(n):
            drt[gb + i] = ftz(
                identical_mul_add(ftz(-a), Y[(bid * m + j) * n + i], drt[gb + i])
            )

    var scale = ftz(ys / yy)
    for i in range(n):
        drt[gb + i] = ftz(scale * drt[gb + i])

    for _ in range(bound):
        var beta = ftz(_dot_at(Y, (bid * m + j) * n, drt, gb, n) / yhist[bid * m + j])
        var c = ftz(alpha[bid * m + j] - beta)
        for i in range(n):
            drt[gb + i] = ftz(
                identical_mul_add(c, S[(bid * m + j) * n + i], drt[gb + i])
            )
        j = (j + 1) % m

    return end


@fieldwise_init
struct LbfgsHostOut(Movable):
    var x: List[Float32]
    var fx: List[Float32]
    var n_iter: List[Int32]
    var retcode: List[Int32]


def _batched_min_lbfgs[CSS: Bool = False](
    y_kf: List[Float32], exog_kf: List[Float32], batch_size: Int, n_obs_kf: Int, scale: Float32,
    order_kf: ArimaHostOrder, x0: List[Float32], max_iterations: Int, h: Float32,
) raises -> LbfgsHostOut:
    """`batched_min_lbfgs` (`batched_fit.mojo:290-555`), statement for
    statement without the trace records (no arithmetic)."""
    var n = order_kf.complexity()
    var b_n = batch_size * n
    var m = ARIMA_FIT_M
    var past = ARIMA_FIT_PAST

    var x = x0.copy()
    var xp = _zeros(b_n)
    var cand = _zeros(b_n)
    var grad = _zeros(b_n)
    var gradp = _zeros(b_n)
    var gradc = _zeros(b_n)
    var drt = _zeros(b_n)
    var S = _zeros(b_n * m)
    var Y = _zeros(b_n * m)
    var yhist = _zeros(batch_size * m)
    var alpha = _zeros(batch_size * m)
    var fx_hist = _zeros(batch_size * (past if past > 0 else 1))
    var fx = _zeros(batch_size)
    var fxc = _zeros(batch_size)
    var fxp = _zeros(batch_size)
    var fx_init = _zeros(batch_size)
    var dg_init = _zeros(batch_size)
    var dg_test = _zeros(batch_size)
    var gnorm = _zeros(batch_size)
    # lane design-choices (decision 3): the Kalman workspaces of every objective evaluation of this fit
    var works = List[KalmanHostWork]()
    var step = _zeros(batch_size)

    var active = List[Bool]()
    var searching = List[Bool]()
    var endv = List[Int]()
    var n_vec = List[Int]()
    var lsret = List[Int]()
    var ls_iters = List[Int]()
    var n_iter = List[Int32]()
    var retcode = List[Int32]()
    for _ in range(batch_size):
        active.append(True)
        searching.append(False)
        endv.append(0)
        n_vec.append(0)
        lsret.append(LS_SUCCESS)
        ls_iters.append(0)
        n_iter.append(Int32(0))
        retcode.append(Int32(OPT_MAX_ITERS_REACHED))

    # `:389-409`: evaluate at x0, exit early per series at a minimizer.
    _eval_batch[CSS](y_kf, exog_kf, batch_size, n_obs_kf, order_kf, h, scale, x, fx, grad, works)
    for b in range(batch_size):
        gnorm[b] = _nrm_max_at(grad, b * n, n)
        if past > 0:
            fx_hist[b * past] = fx[b]
        if isinf(fx[b]):
            # `batched_min_lbfgs`: an infeasible start stops, NUMERIC_ERROR
            retcode[b] = Int32(OPT_NUMERIC_ERROR)
            active[b] = False
            n_iter[b] = Int32(0)
        elif _check_convergence(0, fx[b], gnorm[b], fx_hist, b * past):
            retcode[b] = Int32(OPT_SUCCESS)
            active[b] = False
            n_iter[b] = Int32(0)
        else:
            for i in range(n):
                drt[b * n + i] = ftz(Float32(-1.0) * grad[b * n + i])
            step[b] = ftz(Float32(1.0) / _nrm2_at(drt, b * n, n))
            fxp[b] = fx[b]

    var k = 1
    while k <= max_iterations:
        var any_active = False
        for b in range(batch_size):
            if active[b]:
                any_active = True
        if not any_active:
            break

        # `:421-427`: save x, grad, fx
        for b in range(batch_size):
            if not active[b]:
                continue
            for i in range(n):
                xp[b * n + i] = x[b * n + i]
                gradp[b * n + i] = grad[b * n + i]
            fxp[b] = fx[b]

        # `:430-446`: the line search's preamble
        for b in range(batch_size):
            searching[b] = False
            if not active[b]:
                continue
            if step[b] <= Float32(0.0):
                lsret[b] = LS_INVALID_STEP
                continue
            fx_init[b] = fx[b]
            dg_init[b] = _dot_at(grad, b * n, drt, b * n, n)
            if dg_init[b] > Float32(0.0):
                lsret[b] = LS_INVALID_DIR
                continue
            dg_test[b] = ftz(ARIMA_FIT_FTOL * dg_init[b])
            ls_iters[b] = 0
            lsret[b] = LS_MAX_ITERS_REACHED
            searching[b] = True

        # `:449-490`: the shared line search
        for _t in range(ARIMA_FIT_MAX_LINESEARCH):
            var any_s = False
            for b in range(batch_size):
                if searching[b]:
                    any_s = True
            if not any_s:
                break
            for b in range(batch_size):
                if searching[b]:
                    for i in range(n):
                        cand[b * n + i] = ftz(
                            identical_mul_add(step[b], drt[b * n + i], xp[b * n + i])
                        )
                else:
                    for i in range(n):
                        cand[b * n + i] = x[b * n + i]
            _eval_batch[CSS](y_kf, exog_kf, batch_size, n_obs_kf, order_kf, h, scale, cand, fxc, gradc, works)
            for b in range(batch_size):
                if not searching[b]:
                    continue
                for i in range(n):
                    x[b * n + i] = cand[b * n + i]
                    grad[b * n + i] = gradc[b * n + i]
                fx[b] = fxc[b]
                ls_iters[b] += 1
                if lbfgs_armijo_ok(fx[b], fx_init[b], step[b], dg_test[b]):
                    lsret[b] = LS_SUCCESS
                    searching[b] = False
                elif step[b] < ARIMA_FIT_MIN_STEP:
                    lsret[b] = LS_INVALID_STEP_MIN
                    searching[b] = False
                elif step[b] > ARIMA_FIT_MAX_STEP:
                    lsret[b] = LS_INVALID_STEP_MAX
                    searching[b] = False
                else:
                    step[b] = ftz(step[b] * ARIMA_FIT_LS_DEC)

        # `:493-529`: verdict, history update, new direction
        for b in range(batch_size):
            if not active[b]:
                continue
            gnorm[b] = _nrm_max_at(grad, b * n, n)
            var code = Int(retcode[b])
            var restore = False
            var valid = lbfgs_value_ok(fx[b])
            var converged = valid and _check_convergence(k, fx[b], gnorm[b], fx_hist, b * past)
            var stop = lbfgs_stop(valid, lsret[b], fx[b], fxp[b], ARIMA_FIT_FTOL, converged, code, restore)
            retcode[b] = Int32(code)
            if restore:
                fx[b] = fxp[b]
                for i in range(n):
                    x[b * n + i] = xp[b * n + i]
                    grad[b * n + i] = gradp[b * n + i]
            n_iter[b] = Int32(k)
            if stop:
                active[b] = False
                continue
            var e = endv[b]
            for i in range(n):
                S[(b * m + e) * n + i] = ftz(
                    identical_mul_add(Float32(-1.0), xp[b * n + i], x[b * n + i])
                )
                Y[(b * m + e) * n + i] = ftz(
                    identical_mul_add(Float32(-1.0), gradp[b * n + i], grad[b * n + i])
                )
            var nv = n_vec[b]
            endv[b] = _lbfgs_search_dir(nv, e, S, Y, grad, drt, yhist, alpha, b, n)
            n_vec[b] = nv
            step[b] = Float32(1.0)
        k += 1

    return LbfgsHostOut(x=x^, fx=fx^, n_iter=n_iter^, retcode=retcode^)


# ===========================================================================
# THE STARTING POINT (`arima/impl/estimate_x0.mojo`)
# ===========================================================================


@always_inline
def _ls_p_ar(p: Int, q: Int, s: Int) -> Int:
    """`ls_p_ar` (`estimate_x0.mojo:113-117`)."""
    var ps = p * s
    var qs2 = 2 * q * s
    return ps if ps > qs2 else qs2


@always_inline
def _ls_r(p: Int, q: Int, s: Int) -> Int:
    """`ls_r` (`estimate_x0.mojo:121-125`)."""
    var ps = p * s
    var a = _ls_p_ar(p, q, s) + q * s
    return a if a > ps else ps


def _qr_solve(mut a: List[Float32], m: Int, n: Int, mut b: List[Float32]) -> Int32:
    """`householder_qr_solve` (`least_squares.mojo:111-210`) over one system
    at offset 0, `a` destroyed, the solution in `b[0..n)`. The two in-place
    subtractions read the raw cell, as the device's do (`:169`, `:184`)."""
    for j in range(n):
        var sigma = Float32(0.0)
        for i in range(j, m):
            var v = ftz(a[i + j * m])
            sigma = ftz(identical_mul_add(v, v, sigma))
        if sigma == Float32(0.0):
            return Int32(j + 1)
        var normx = ftz(identical_sqrt(sigma))
        var ajj = ftz(a[j + j * m])
        var s = Float32(-1.0) if ajj >= Float32(0.0) else Float32(1.0)
        var r_jj = ftz(s * normx)
        var u1 = ftz(ajj - r_jj)
        if u1 == Float32(0.0):
            return Int32(j + 1)
        for i in range(j + 1, m):
            a[i + j * m] = ftz(ftz(a[i + j * m]) / u1)
        var tau = ftz(ftz(ftz(-s) * u1) / normx)
        a[j + j * m] = r_jj  # R's diagonal in the place of a_jj, which nothing reads again
        for c in range(j + 1, n):
            var acc = ftz(a[j + c * m])
            for i in range(j + 1, m):
                var w = ftz(a[i + j * m])
                var x = ftz(a[i + c * m])
                acc = ftz(identical_mul_add(w, x, acc))
            var td = ftz(tau * acc)
            a[j + c * m] = ftz(a[j + c * m] - td)
            for i in range(j + 1, m):
                var w = ftz(a[i + j * m])
                var cur = ftz(a[i + c * m])
                a[i + c * m] = ftz(identical_mul_add(-td, w, cur))
        var accb = ftz(b[j])
        for i in range(j + 1, m):
            var w = ftz(a[i + j * m])
            var x = ftz(b[i])
            accb = ftz(identical_mul_add(w, x, accb))
        var tdb = ftz(tau * accb)
        b[j] = ftz(b[j] - tdb)
        for i in range(j + 1, m):
            var w = ftz(a[i + j * m])
            var cur = ftz(b[i])
            b[i] = ftz(identical_mul_add(-tdb, w, cur))
    var rmax = Float32(0.0)
    for j in range(n):
        var v = abs(a[j + j * m])
        if v > rmax:
            rmax = v
    if rmax == Float32(0.0):
        return Int32(1)
    for j in range(n):
        if abs(a[j + j * m]) <= ftz(AH_LS_RANK_TOL * rmax):
            return Int32(j + 1)
    var i = n - 1
    while i >= 0:
        var acc = ftz(b[i])
        for c in range(i + 1, n):
            var u = ftz(a[i + c * m])
            var xc = ftz(b[c])
            acc = ftz(identical_mul_add(-u, xc, acc))
        b[i] = ftz(acc / a[i + i * m])
        i -= 1
    return Int32(0)


def _test_invparams(params: List[Float32], base: Int, pq: Int, is_ar: Bool) -> Bool:
    """`test_invparams` of the device column: its one body (arima/impl/timeSeries/jones_body.mojo; lane
    design-choices, decision 4: restated here until then)."""
    return test_invparams(MutPointer[Float32, MutAnyOrigin](unsafe_from_address=Int(params.unsafe_ptr())), base,
                          pq, is_ar)


def _ls_refusal_fill(
    bid: Int, p: Int, q: Int, k: Int, est_sigma2: Bool,
    mut ar: List[Float32], mut ma: List[Float32],
    mut sigma2: List[Float32], mut mu: List[Float32],
):
    """The fill of a refused solve (`estimate_x0.mojo:320-328`, `:377-385`)
    and of the degenerate arm (`:225-238`): zeros, and 1 for sigma2."""
    if k != 0:
        mu[bid] = Float32(0.0)
    for i in range(p):
        ar[p * bid + i] = Float32(0.0)
    for i in range(q):
        ma[q * bid + i] = Float32(0.0)
    if est_sigma2:
        sigma2[bid] = Float32(1.0)


def _arma_least_squares(
    mut ar: List[Float32], mut ma: List[Float32],
    mut sigma2: List[Float32], mut mu: List[Float32],
    yd: List[Float32], batch_size: Int, n_obs_d: Int,
    p: Int, q: Int, s: Int, est_sigma2: Bool, k: Int, free_ar: Bool, free_ma: Bool,
) raises:
    """`arma_least_squares` (`estimate_x0.mojo:445-513`) and its kernel
    (`:241-428`) one series at a time."""
    var p_ar = _ls_p_ar(p, q, s)
    var r_ls = _ls_r(p, q, s)
    if (q != 0 and p_ar >= n_obs_d - p_ar) or (p + q + k >= n_obs_d - r_ls):
        for bid in range(batch_size):
            _ls_refusal_fill(bid, p, q, k, est_sigma2, ar, ma, sigma2, mu)
        return
    # TOMBSTONE: MOJOLEARN_IDN_X0_PAR_LS and MOJOLEARN_IDN_X0_PAR_LS_MIN256 (opt-in arms, no A/B recorded) and the MOJOLEARN_IDN_ALL_OFF term deleted 2026-11-15 by lane/expdel2-37-series; code recoverable at 713890f21c.
    # Restore: git apply experiments/removed/MOJOLEARN_IDN_X0_PAR_LS.patch and experiments/removed/MOJOLEARN_IDN_X0_PAR_LS_MIN256.patch; record in docs/TOMBSTONES.md.
    # (Sweep 2026-11-15: the always-False X0_IDN_PAR_LS branch, _arma_least_squares_par, _ils_tree_solve, _ils_resid, arima/impl/idn_arma_ls.mojo (idn_arma_ls_kernel, never launched) and arima/impl/idn_ls_math.mojo removed.)
    var ps = p * s
    var qs = q * s
    var m1 = n_obs_d - r_ls
    var ncols = p + q + k
    for bid in range(batch_size):
        var yb = bid * n_obs_d
        var lsar = _zeros(max(1, m1 * ncols))
        var afit = _zeros(max(1, m1))
        var fres = _zeros(max(1, m1))

        # -- 1. residuals of an AR(p_ar) fit (:290-349)
        if q != 0:
            var m2 = n_obs_d - p_ar
            var pre = _zeros(max(1, m2 * p_ar))
            for lag in range(p_ar):
                var src = yb + (p_ar - lag - 1)
                for i in range(m2):
                    pre[lag * m2 + i] = ftz(yd[src + i])
            var arfit = _zeros(max(1, m2))
            var resid = _zeros(max(1, m2))
            for i in range(m2):
                var v = ftz(yd[yb + p_ar + i])
                arfit[i] = v
                resid[i] = v
            var preq = pre.copy()
            var inf_pre = _qr_solve(preq, m2, p_ar, arfit)
            if inf_pre != Int32(0):
                _ls_refusal_fill(bid, p, q, k, est_sigma2, ar, ma, sigma2, mu)
                continue
            for i in range(m2):
                var acc = ftz(resid[i])
                for c in range(p_ar):
                    var av = ftz(pre[c * m2 + i])
                    var xv = ftz(arfit[c])
                    acc = ftz(identical_mul_add(-av, xv, acc))
                resid[i] = acc
            var res_offset = r_ls - p_ar - qs
            for lag in range(q):
                var src = res_offset + s * (q - lag - 1)
                var dst = m1 * (k + p) + lag * m1
                for i in range(m1):
                    lsar[dst + i] = resid[src + i]

        # -- 2. the intercept column (:352-354)
        if k != 0:
            for i in range(m1):
                lsar[i] = Float32(1.0)

        # -- 3. lags of y (:357-362)
        var ar_offset = r_ls - ps
        for lag in range(p):
            var src = yb + ar_offset + s * (p - lag - 1)
            var dst = m1 * k + lag * m1
            for i in range(m1):
                lsar[dst + i] = ftz(yd[src + i])

        # -- 4. the target and the residual it seeds (:365-369)
        for i in range(m1):
            var v = ftz(yd[yb + r_ls + i])
            afit[i] = v
            if est_sigma2:
                fres[i] = v

        # -- 5. the ARMA fit (:372-385)
        var lsarq = lsar.copy()
        var inf = _qr_solve(lsarq, m1, ncols, afit)
        if inf != Int32(0):
            _ls_refusal_fill(bid, p, q, k, est_sigma2, ar, ma, sigma2, mu)
            continue

        # -- 6. the solution into the parameter vectors (:388-393)
        if k != 0:
            mu[bid] = afit[0]
        for i in range(p):
            ar[p * bid + i] = afit[i + k]
        for i in range(q):
            ma[q * bid + i] = afit[i + p + k]

        # -- 7. sigma2 from the final residual (:396-410)
        if est_sigma2:
            for i in range(m1):
                var acc = ftz(fres[i])
                for c in range(ncols):
                    var av = ftz(lsar[c * m1 + i])
                    var xv = ftz(afit[c])
                    acc = ftz(identical_mul_add(-av, xv, acc))
                fres[i] = acc
            var acc2 = Float32(0.0)
            for i in range(q, m1):
                var res = ftz(fres[i])
                acc2 = ftz(identical_mul_add(res, res, acc2))
            sigma2[bid] = ftz(acc2 / Float32(m1 - q))

        # -- 8. zero what the inverse transform would reject (:413-427)
        if p != 0:
            if not (free_ar or _test_invparams(ar, p * bid, p, True)):
                for ip in range(p):
                    ar[p * bid + ip] = Float32(0.0)
        if q != 0:
            if not (free_ma or _test_invparams(ma, q * bid, q, False)):
                for iq in range(q):
                    ma[q * bid + iq] = Float32(0.0)


def _exog_regression(
    xd: List[Float32], mut yd: List[Float32], mut beta: List[Float32],
    batch_size: Int, m: Int, n_exog: Int,
):
    """`exog_regression_kernel` (`estimate_x0.mojo`) one series at a time:
    the QR solve of the differenced `y` on the differenced regressors, `beta
    = 0` when it refuses, then `y - exog * beta` with DEVIATION 995's fold
    over the original regressors."""
    for bid in range(batch_size):
        var xb = bid * n_exog * m
        var yb = bid * m
        var a = _zeros(m * n_exog)
        for i in range(n_exog):
            for t in range(m):
                a[i * m + t] = ftz(xd[xb + i * m + t])
        var b = _zeros(m)
        for t in range(m):
            b[t] = ftz(yd[yb + t])
        var inf = _qr_solve(a, m, n_exog, b)
        for i in range(n_exog):
            beta[bid * n_exog + i] = b[i] if inf == Int32(0) else Float32(0.0)
        for t in range(m):
            var acc = Float32(0.0)
            for i in range(n_exog):
                var xv = ftz(xd[xb + i * m + t])
                var bv = ftz(beta[bid * n_exog + i])
                acc = ftz(identical_mul_add(xv, bv, acc))
            var yv = ftz(yd[yb + t])
            yd[yb + t] = ftz(yv - acc)


def _estimate_x0(
    y: List[Float32], exog: List[Float32], batch_size: Int, n_obs: Int, order: ArimaHostOrder
) raises -> ArimaHostParams:
    """`estimate_x0` (`estimate_x0.mojo:591-618`) then `start_params`
    (`:540-588`): the non-seasonal call estimates sigma2; the seasonal call
    (P, Q at period s, no intercept) does not when the first ran."""
    var d_sD = order.n_diff()
    if n_obs <= d_sD:
        raise Error(
            "estimate_x0: n_obs (" + String(n_obs)
            + ") must be greater than d + s*D (" + String(d_sD)
            + ") for differencing"
        )
    var n_obs_d = n_obs - d_sD
    var yd = _prepare_data(y, batch_size, n_obs, order)
    var params = _new_params(order, batch_size)
    if order.n_exog > 0:
        # `estimate_x0_x`: the regressors differenced over `n_exog *
        # batch_size` series, the regression when there are more rows than
        # regressors, else beta = 0 and y untouched.
        var xd = _prepare_data(exog, order.n_exog * batch_size, n_obs, order)
        if n_obs_d > order.n_exog:
            _exog_regression(xd, yd, params.beta, batch_size, n_obs_d, order.n_exog)
    # `start_params`' arms: a model of regressors alone runs the first call with no column; the seasonal call estimates
    # sigma2 when the first does not run
    var seasonal_run = order.P + order.Q != 0
    var ns_run = order.p + order.q + order.k != 0 or not seasonal_run
    if ns_run:
        _arma_least_squares(
            params.ar, params.ma, params.sigma2, params.mu, yd, batch_size, n_obs_d,
            order.p, order.q, 1, True, order.k, order.free_ar, order.free_ma,
        )
    if seasonal_run:
        _arma_least_squares(
            params.sar, params.sma, params.sigma2, params.mu, yd, batch_size,
            n_obs_d, order.P, order.Q, order.s, not ns_run, 0, order.free_ar, order.free_ma,
        )
    return params^


# ===========================================================================
# THE PUBLIC ENTRIES
# ===========================================================================


@fieldwise_init
struct ArimaHostFit(Movable):
    """`FitResult` (`batched_fit.mojo:563-583`) plus `_loglike_at`'s value."""

    var t_x: List[Float32]
    var x: List[Float32]
    var x0: List[Float32]
    var loglike: List[Float32]
    var fx: List[Float32]
    var n_iter: List[Int32]
    var retcode: List[Int32]


def arima_host_fit(
    y: List[Float32], exog: List[Float32], batch_size: Int, n_obs: Int, asked: ArimaHostOrder,
    max_iterations: Int, starts: List[Float32], method: Int = ARIMA_METHOD_MLE,
) raises -> ArimaHostFit:
    """`batched_fit` (`batched_fit.mojo:586-717`) and `_loglike_at`
    (`arima/estimator.mojo:232-274`). The caller has run the entry's
    validation (`arima_fit_ptr_host:361-368`)."""
    if n_obs < 2:
        raise Error("batched_fit: n_obs must be at least 2 (got " + String(n_obs) + ")")
    var order = asked
    if n_obs <= order.n_diff():
        raise Error("batched_fit: n_obs (" + String(n_obs) + ") must be greater than d + s*D (" + String(order.n_diff())
                    + ") for differencing")
    order.missing = _series_missing(y, batch_size * n_obs, n_obs)
    if method != ARIMA_METHOD_MLE:
        css_refuse(n_obs - order.n_diff(), order.p, order.q, order.P, order.Q, order.s, order.truncate, order.missing,
                   order.integrated)

    # 1. the starting parameters (`_starts`)
    var start: ArimaHostParams
    if len(starts) > 0:
        start = _unpack(starts, order, batch_size)
    elif order.missing:
        var filled = _zeros(batch_size * n_obs)
        var y_p = _af(host_list_ptr(y))
        var f_p = _af(host_list_ptr(filled))
        for b in range(batch_size):  # small-loop(one pass over each series with a gap, once per fit)
            fill_missing_body(b, y_p, f_p, n_obs)
        _ = len(y)  # read through its address above
        start = _estimate_x0(filled, exog, batch_size, n_obs, order)
    else:
        start = _estimate_x0(y, exog, batch_size, n_obs, order)

    # 2. into the unconstrained coordinates
    var N = order.complexity()
    var inv = _batched_jones(order, batch_size, True, start)
    var x0 = _pack(inv, order, batch_size)
    for i in range(N * batch_size):
        if not isfinite(x0[i]):
            raise Error(
                "batched_fit: the initial parameter vector has a non-finite"
                " value at index " + String(i)
                + "; estimate_x0 produced a parameter the inverse Jones"
                " transform could not map; check the series for NaN, infinity or a constant stretch"
            )

    # 3. difference once, then optimize on the differenced series
    var diff = order.need_diff()
    var n_obs_kf = n_obs - order.n_diff() if diff else n_obs
    var order_kf = order.without_diff() if diff else order
    var y_kf = _filter_input(y, batch_size, n_obs, order)
    var exog_kf = _zeros(1)
    if order.n_exog > 0:
        exog_kf = _filter_input(exog, order.n_exog * batch_size, n_obs, order)
    # (the methods: `batched_fit_x`, lane w777)
    var res: LbfgsHostOut
    if method == ARIMA_METHOD_MLE:
        res = _batched_min_lbfgs(
            y_kf, exog_kf, batch_size, n_obs_kf, Float32(n_obs - 1), order_kf, x0,
            max_iterations, arima_host_fit_h(),
        )
    else:
        var conditional = _batched_min_lbfgs[True](
            y_kf, exog_kf, batch_size, n_obs_kf, Float32(n_obs - 1), order_kf, x0,
            max_iterations, arima_host_fit_h(),
        )
        # `_css_sigma2`: the concentrated variance into the word the solver never moves
        var at_css = _batched_jones(order_kf, batch_size, False, _unpack(conditional.x, order_kf, batch_size))
        _ = _css_at(y_kf, exog_kf, batch_size, n_obs_kf, order_kf, at_css)
        for b in range(batch_size):
            conditional.x[b * N + N - 1] = at_css.sigma2[b]
        if method != ARIMA_METHOD_CSS_ML:
            res = conditional^
        else:
            res = _batched_min_lbfgs(
                y_kf, exog_kf, batch_size, n_obs_kf, Float32(n_obs - 1), order_kf, conditional.x,
                max_iterations, arima_host_fit_h(),
            )

    if order.concentrates and method != ARIMA_METHOD_CSS:
        # `_exact_sigma2`: the best variance at the optimum into the word the solver never moves
        var at_best = _batched_jones(order_kf, batch_size, False, _unpack(res.x, order_kf, batch_size))
        var best = KalmanHostWork()
        _kalman_into(y_kf, exog_kf, List[Float32](), n_obs_kf, at_best, order_kf, batch_size, 0, False, best)
        for b in range(batch_size):  # small-loop(one word a series, once per fit)
            res.x[b * N + N - 1] = best.sigma2[b]

    # 4 and 5. forward-transform the answer
    var raw = _unpack(res.x, order, batch_size)
    var fitted = _batched_jones(order, batch_size, False, raw)
    var t_x = _pack(fitted, order, batch_size)

    # `_loglike_at`: one more pass at the fitted point, trans = false (the
    # `_copy_params` arm, no transform and no floor)
    var loglike: List[Float32]
    if method == ARIMA_METHOD_CSS:
        loglike = _css_at(y_kf, exog_kf, batch_size, n_obs_kf, order_kf, fitted)  # `_css_loglike_at`
    else:
        var at = _kalman(y_kf, exog_kf, _zeros(1), n_obs_kf, fitted, order_kf, batch_size, 0, False)
        loglike = at.loglike.copy()
    return ArimaHostFit(
        t_x=t_x^, x=res.x.copy(), x0=x0^, loglike=loglike^,
        fx=res.fx.copy(), n_iter=res.n_iter.copy(), retcode=res.retcode.copy(),
    )


def _filter_exog(
    exog: List[Float32], exog_fut: List[Float32], batch_size: Int, n_obs: Int,
    num_steps: Int, order: ArimaHostOrder,
) raises -> Tuple[List[Float32], List[Float32]]:
    """`predict_x`'s regressors for the filter (`batched_arima.mojo`): the
    past differenced like `y` and the future through `prepare_future_data`,
    or both as they are when nothing is differenced; placeholders when
    `n_exog = 0`."""
    if order.n_exog == 0:
        return (_zeros(1), _zeros(1))
    var n_ser = order.n_exog * batch_size
    var past = _filter_input(exog, n_ser, n_obs, order)
    var fut = _zeros(1)
    if num_steps > 0:
        fut = exog_fut.copy() if order.integrated else _prepare_future(exog, exog_fut, n_ser, n_obs, num_steps, order)
    return (past^, fut^)


def _filter_input(x: List[Float32], n_series: Int, n_obs: Int, order: ArimaHostOrder) raises -> List[Float32]:
    """What the filter reads of n_series columns: them differenced, or as they are when its state holds the differences."""
    if order.integrated:
        return x.copy()
    return _prepare_data(x, n_series, n_obs, order)


def arima_host_forecast(
    y: List[Float32], exog: List[Float32], exog_fut: List[Float32],
    params_packed: List[Float32], batch_size: Int, n_obs: Int,
    n_steps: Int, order: ArimaHostOrder,
) raises -> List[Float32]:
    """`predict` (`batched_arima.mojo:287-348`) with `start == n_obs`, `end =
    n_obs + n_steps` and `pre_diff = true`: the differencing or the copy, the
    filter's non-finite refusal on its input (`batched_loglike:129-130`),
    `unpack` and the `trans = false` copy, the filter with `fc_steps`,
    `finalize_forecast`, and `copy_forecast_kernel` (`:261-277`) at offset
    `n_obs - start = 0`. Series major, `n_steps * batch_size` values. The
    caller has run `_predict_into`'s checks (`arima/estimator.mojo:422-433`)."""
    var diff = order.need_diff()
    var n_obs_kf = n_obs - order.n_diff() if diff else n_obs
    var order_kf = order.without_diff() if diff else order
    var y_kf = _filter_input(y, batch_size, n_obs, order)
    order_kf.missing = _series_missing(y_kf, n_obs_kf * batch_size, n_obs_kf)
    var params = _unpack(params_packed, order, batch_size)
    var xs = _filter_exog(exog, exog_fut, batch_size, n_obs, n_steps, order)
    var kf = _kalman(y_kf, xs[0], xs[1], n_obs_kf, params, order_kf, batch_size, n_steps)
    var fc = kf.fc.copy()
    if diff:
        _finalize_forecast(fc, y, n_steps, batch_size, n_obs, n_obs, order)
    var out = _zeros(n_steps * batch_size)
    for bid in range(batch_size):
        for i in range(n_steps):
            out[bid * n_steps + i] = fc[n_steps * bid + i]
    if diff and order_kf.missing:
        _canonical_missing(out)
    return out^


def arima_host_predict(
    y: List[Float32], exog: List[Float32], exog_fut: List[Float32],
    params_packed: List[Float32], batch_size: Int, n_obs: Int,
    start: Int, end: Int, order: ArimaHostOrder,
) raises -> List[Float32]:
    """`predict` (`batched_arima.mojo:287-348`) with `pre_diff = true` for
    any `0 <= start < end` with `start <= n_obs` (lane/inference-forecast-umap-pca,
    2026-09-15): the differencing or the copy, the filter's non-finite refusal
    on its input, `unpack`, the filter with `num_steps = max(end - n_obs, 0)`
    forecast steps, then `in_sample_prediction_kernel` (`:211-250`) over
    `[start, min(n_obs, end))`: the canonical quiet NaN (DEVIATION 676) before
    `res_offset = d + s * D`, the filter's one-step prediction when nothing
    was differenced, `ftz(y[i - period1] + pred[i - res_offset])` after
    one difference and `((y[i - p1] + y[i - p2]) - y[i - p1 - p2]) + pred`
    after two; then `finalize_forecast` and `copy_forecast_kernel`
    (`:261-277`) at offset `n_obs - start`. Series major, `(end - start) *
    batch_size` values."""
    var diff = order.need_diff()
    var n_obs_kf = n_obs - order.n_diff() if diff else n_obs
    var order_kf = order.without_diff() if diff else order
    var num_steps = end - n_obs if end > n_obs else 0
    var y_kf = _filter_input(y, batch_size, n_obs, order)
    order_kf.missing = _series_missing(y_kf, n_obs_kf * batch_size, n_obs_kf)
    var params = _unpack(params_packed, order, batch_size)
    var xs = _filter_exog(exog, exog_fut, batch_size, n_obs, num_steps, order)
    var kf = _kalman(y_kf, xs[0], xs[1], n_obs_kf, params, order_kf, batch_size, num_steps)
    var ld = end - start
    var out = _zeros(ld * batch_size)
    if start < n_obs:
        var res_offset = order.n_diff() if diff else 0
        var p_start = start if start > res_offset else res_offset
        var p_end = n_obs if n_obs < end else end
        var dD = order.d + order.D if diff else 0
        var period1 = 1 if order.d != 0 else order.s
        for bid in range(batch_size):
            for i in range(res_offset - start):
                out[bid * ld + i] = bitcast[DType.float32](UInt32(0x7FC00000))
            if dD == 2:
                var periods = _two_periods(order)
                var at = bid * n_obs
                for i in range(p_start, p_end):
                    var t0 = ftz(ftz(y[at + i - periods[0]]) + ftz(y[at + i - periods[1]]))
                    var t1 = ftz(t0 - ftz(y[at + i - periods[0] - periods[1]]))
                    out[bid * ld + i - start] = ftz(t1 + ftz(kf.pred[bid * n_obs_kf + i - res_offset]))
                continue
            for i in range(p_start, p_end):
                var v: Float32
                if dD == 0:
                    v = ftz(kf.pred[bid * n_obs + i])
                else:
                    var a = ftz(y[bid * n_obs + i - period1])
                    var b = ftz(kf.pred[bid * n_obs_kf + i - res_offset])
                    v = ftz(a + b)
                out[bid * ld + i - start] = v
    if num_steps > 0:
        var fc = kf.fc.copy()
        if diff:
            _finalize_forecast(fc, y, num_steps, batch_size, n_obs, n_obs, order)
        var off = n_obs - start
        for bid in range(batch_size):
            for i in range(num_steps):
                out[bid * ld + off + i] = fc[num_steps * bid + i]
    if diff and order_kf.missing:
        _canonical_missing(out)
    return out^
