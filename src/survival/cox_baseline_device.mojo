# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CoxPHFitter's spline and piecewise baselines on the GPU column (lane w988): survival/cox_baseline.mojo step for step,
its bodies one row (or one time and stratum) a thread, the sums survival/survival_device.mojo `dev_colsum`, so both
columns write the same words.

THE HOST, per fit: one upload of the admitted words; per evaluation the P parameters up and the 1 + P + P(P + 1) / 2 sums
down, the Newton driver and its P x P solve between (survival/cox_baseline.mojo `cox_baseline_fit`, the form of the Cox
fit's `cox_newton`); the moments, the start's sums and the knots down once; the covariates' medians (one sort a
covariate, two with strata) and the tables down once. No host loop over rows, events or times. A curve: the inputs up,
one launch over the times and strata, one over the rows, the curve down.
Module state: survival/survival_device.mojo's DeviceContext slot.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from survival.common import F64P
from survival.scan import chunk_count
from survival.w64 import WP64, IP32
from survival.metrics import PC_WORDS
from survival.cox import CoxStep, cox_step_from_sums, tri_count
from survival.w64 import wp
from survival.run import (
    WordReader, fp, check_moments, COX_OUT_EVENTS, COX_OUT_TIMES, COX_OUT_CINDEX,
)
from survival.survival_device import (
    Scratch, Sorter, SURV_TPB, SURV_DEVCTX_SLOT, surv_up_w, surv_up_i, surv_new_w, surv_down_w, dev_colsum,
    dev_sandwich_rows, k_cox_moment, k_cox_square, k_take_times, _new_i, _unique_segments, _dev_pairs, _dev_pairs_seg,
)
from survival.cox_baseline import (
    BaselineColumn, CoxBaselineRequest, CoxCurveRequest, cox_baseline_fit, cb_model_knots, cb_check_knots,
    cb_time_width, cb_time_body, cb_row_body, cb_start_body, cb_event_key_body, cb_knot_body, cb_table_body,
    cb_log_cumulative_body, cb_curve_body, cb_standardize_body, cb_eta_body, cb_score_body, cb_column_body,
    cb_median_body, cb_knot_rows, cb_stratum_places, cb_shifts, cb_parameters, COX_BASELINE_SPLINE,
    RUN_COX_BASELINE_FIT, RUN_COX_BASELINE_CURVE,
)


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(total: Int) -> Int:
    return (max(total, 1) + SURV_TPB - 1) // SURV_TPB


def k_cb_standardize(x: WP64, mean: WP64, std: WP64, z: WP64, p: Int32, n: Int32):
    var i = _tid()
    if i < Int(n):
        cb_standardize_body(i, x, mean, std, z, Int(p))


def k_cb_start(t: WP64, entry: WP64, has_entry: Int32, e: WP64, w: WP64, codes: IP32, has_strata: Int32, k: Int32,
               dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        cb_start_body(i, t, entry, has_entry != 0, e, w, codes, has_strata != 0, Int(k), dst)


def k_cb_event_key(t: WP64, e: WP64, every: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        cb_event_key_body(i, t, e, every != 0, dst)


def k_cb_column(z: WP64, p: Int32, j: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        cb_column_body(i, z, Int(p), Int(j), dst)


def k_cb_median(bounds: IP32, keys: WP64, ids: IP32, dst: WP64, strata: Int32):
    var s = _tid()
    if s < Int(strata):
        cb_median_body(s, bounds, keys, ids, dst)


def k_cb_knot(k: Int32, events: Int32, keys: WP64, ids: IP32, dst: WP64):
    var j = _tid()
    if j < Int(k):
        cb_knot_body(j, Int(k), Int(events), keys, ids, dst)


def k_cb_time(model: Int32, t: WP64, entry: WP64, has_entry: Int32, knots: WP64, k: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        cb_time_body(i, Int(model), t, entry, has_entry != 0, knots, Int(k), dst)


def k_cb_rows(model: Int32, z: WP64, p: Int32, time: WP64, k: Int32, codes: IP32, has_strata: Int32, e: WP64, w: WP64,
              b: WP64, big_p: Int32, width: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        cb_row_body(i, Int(model), z, Int(p), time, Int(k), codes, has_strata != 0, e, w, b, Int(big_p), Int(width), dst)


def k_cb_score(rows: WP64, width: Int32, big_p: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        cb_score_body(i, rows, Int(width), Int(big_p), dst)


def k_cb_eta(z: WP64, b: WP64, p: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        cb_eta_body(i, z, b, Int(p), dst)


def k_cb_table(model: Int32, times: WP64, strata: Int32, knots: WP64, k: Int32, b: WP64, p: Int32, shifts: WP64,
               hazard: WP64, cumulative: WP64, survival: WP64, cells: Int32):
    var c = _tid()
    if c < Int(cells):
        cb_table_body(c, Int(model), times, Int(strata), knots, Int(k), b, Int(p), shifts, hazard, cumulative, survival)


def k_cb_level(model: Int32, times: WP64, strata: Int32, knots: WP64, k: Int32, params: WP64, p: Int32, dst: WP64,
               cells: Int32):
    var c = _tid()
    if c < Int(cells):
        var s = Int(strata)
        dst[unsafe_offset=c] = cb_log_cumulative_body(times[unsafe_offset=c // s], Int(model), knots, Int(k), params,
                                                      Int(p), c % s)


def k_cb_curve(x: WP64, params: WP64, p: Int32, codes: IP32, strata: Int32, levels: WP64, nt: Int32, m: Int32,
               want_survival: Int32, dst: WP64):
    var i = _tid()
    if i < Int(m):
        cb_curve_body(i, x, params, Int(p), codes, Int(strata), levels, Int(nt), Int(m), want_survival != 0, dst)


@always_inline
def _any(mut buf: DeviceBuffer[DType.uint64]) -> WP64:
    return buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


struct DeviceBaseline(BaselineColumn, Movable):
    """The fit's device column (survival/cox_baseline.mojo `HostBaseline`): the uploaded inputs, the prepared rows and
    the work words, created once per fit."""
    var ctx: DeviceContext
    var r: CoxBaselineRequest
    var t: DeviceBuffer[DType.uint64]
    var e: DeviceBuffer[DType.uint64]
    var w: DeviceBuffer[DType.uint64]
    var entry: DeviceBuffer[DType.uint64]
    var codes: DeviceBuffer[DType.int32]
    var z: DeviceBuffer[DType.uint64]
    var time: DeviceBuffer[DType.uint64]
    var knots: DeviceBuffer[DType.uint64]
    var rows: DeviceBuffer[DType.uint64]
    var sums: DeviceBuffer[DType.uint64]
    var scratch: Scratch
    var sorter: Sorter
    var start: List[Float64]  # the start's sums, home

    def __init__(out self, ctx: DeviceContext, var r: CoxBaselineRequest) raises:
        var n = r.fit.n
        var big_p = r.parameters()
        var width = 1 + big_p + tri_count(big_p)
        var columns = 3 * r.strata() + 1
        self.ctx = ctx
        self.t = surv_up_w(ctx, r.fit.t, n)
        self.e = surv_up_w(ctx, r.fit.e, n)
        self.w = surv_up_w(ctx, r.fit.w, n)
        self.entry = surv_up_w(ctx, r.fit.entry, n if r.fit.has_entry else 1)
        self.codes = surv_up_i(ctx, r.fit.codes, n if r.fit.has_strata else 1)
        self.z = surv_new_w(ctx, n * r.fit.p)
        self.time = surv_new_w(ctx, n * cb_time_width(r.k))
        self.knots = surv_new_w(ctx, 2 * r.k)  # `cb_knot_body`'s words
        self.rows = surv_new_w(ctx, n * max(width, columns))
        self.sums = surv_new_w(ctx, max(width, columns))
        self.scratch = Scratch(ctx, chunk_count(n) * max(width, columns), chunk_count(n))
        self.sorter = Sorter(ctx, n)
        self.start = List[Float64](length=columns, fill=0.0)
        self.r = r^

    def prepare(mut self) raises:
        var ctx = self.ctx
        var f = self.r.fit.copy()
        var n = f.n
        var p = f.p
        var k = self.r.k
        var strata = self.r.strata()
        # the moments and the standardized rows (survival/survival_device.mojo `_cox_fit_on`)
        var x = surv_up_w(ctx, f.x, n * p)
        var mean = surv_new_w(ctx, p)
        var std = surv_new_w(ctx, p)
        dev_colsum(ctx, _any(x), n, p, _any(mean), self.scratch)
        ctx.enqueue_function[k_cox_moment](
            mean.unsafe_ptr(), Int32(p), Int32(n), Int32(0), grid_dim=(_grid(p), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        ctx.enqueue_function[k_cox_square](
            x.unsafe_ptr(), mean.unsafe_ptr(), self.z.unsafe_ptr(), Int32(n), Int32(p),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        dev_colsum(ctx, _any(self.z), n, p, _any(std), self.scratch)
        ctx.enqueue_function[k_cox_moment](
            std.unsafe_ptr(), Int32(p), Int32(n), Int32(1), grid_dim=(_grid(p), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        surv_down_w(ctx, mean, p, f.out_mean)
        surv_down_w(ctx, std, p, f.out_std)
        check_moments(fp(f.out_std), p)
        ctx.enqueue_function[k_cb_standardize](
            x.unsafe_ptr(), mean.unsafe_ptr(), std.unsafe_ptr(), self.z.unsafe_ptr(), Int32(p), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        # the start's sums and the weights' total
        var has_entry = Int32(1) if f.has_entry else Int32(0)
        var has_strata = Int32(1) if f.has_strata else Int32(0)
        var columns = 3 * strata + 1
        ctx.enqueue_function[k_cb_start](
            self.t.unsafe_ptr(), self.entry.unsafe_ptr(), has_entry, self.e.unsafe_ptr(), self.w.unsafe_ptr(),
            self.codes.unsafe_ptr(), has_strata, Int32(strata), self.rows.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        dev_colsum(ctx, _any(self.rows), n, columns, _any(self.sums), self.scratch)
        surv_down_w(ctx, self.sums, columns, Int(self.start.unsafe_ptr()))
        dev_colsum(ctx, _any(self.w), n, 1, _any(self.sums), self.scratch)
        surv_down_w(ctx, self.sums, 1, f.out_scalars + 8 * COX_OUT_EVENTS)
        # the knots: the caller's, or the percentiles of the event times (one sort, one thread a knot)
        var knots = List[Float64](length=2 * k, fill=0.0)
        if self.r.knots_given:
            knots = cb_model_knots(self.r.model, k, self.r.knots)
            self.knots = surv_up_w(ctx, Int(knots.unsafe_ptr()), len(knots))
        elif self.r.model == COX_BASELINE_SPLINE:
            var events = Int(self.start[3 * strata])
            if events < 1:
                raise Error("ValueError: CoxPHFitter: a spline or piecewise baseline needs an observed event in every "
                            + "stratum")
            var placed = cb_knot_rows(events, n)
            var keys = surv_new_w(ctx, n)
            ctx.enqueue_function[k_cb_event_key](
                self.t.unsafe_ptr(), self.e.unsafe_ptr(), Int32(1) if placed != events else Int32(0), keys.unsafe_ptr(),
                Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            self.sorter.by_words(ctx, _any(keys), False)
            ctx.enqueue_function[k_cb_knot](
                Int32(k), Int32(placed), keys.unsafe_ptr(), self.sorter.order(), self.knots.unsafe_ptr(),
                grid_dim=(_grid(k), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            surv_down_w(ctx, self.knots, 2 * k, Int(knots.unsafe_ptr()))
            _ = keys^
            for j in range(k):  # small-loop(the knots)
                fp(self.r.knots)[unsafe_offset=j] = knots[k + j]
        cb_check_knots(self.r.model, k, F64P(unsafe_from_address=Int(knots.unsafe_ptr())))
        _ = len(knots)
        ctx.enqueue_function[k_cb_time](
            Int32(self.r.model), self.t.unsafe_ptr(), self.entry.unsafe_ptr(), has_entry, self.knots.unsafe_ptr(),
            Int32(k), self.time.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        ctx.synchronize()  # x, mean and std are read by the queued standardization
        _ = x^
        _ = mean^
        _ = std^

    def _rows(mut self, mut b: DeviceBuffer[DType.uint64], p: Int, big_p: Int) raises:
        var n = self.r.fit.n
        self.ctx.enqueue_function[k_cb_rows](
            Int32(self.r.model), self.z.unsafe_ptr(), Int32(p), self.time.unsafe_ptr(), Int32(self.r.k),
            self.codes.unsafe_ptr(), Int32(1) if self.r.fit.has_strata else Int32(0), self.e.unsafe_ptr(),
            self.w.unsafe_ptr(), b.unsafe_ptr(), Int32(big_p), Int32(1 + big_p + tri_count(big_p)),
            self.rows.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )

    def evaluate(mut self, theta: List[Float64], covariates: Bool) raises -> CoxStep:
        var ctx = self.ctx
        var big_p = len(theta)
        var width = 1 + big_p + tri_count(big_p)
        var b = surv_up_w(ctx, Int(theta.unsafe_ptr()), big_p)
        self._rows(b, self.r.fit.p if covariates else 0, big_p)
        dev_colsum(ctx, _any(self.rows), self.r.fit.n, width, _any(self.sums), self.scratch)
        var home = List[Float64](length=width, fill=0.0)
        surv_down_w(ctx, self.sums, width, Int(home.unsafe_ptr()))
        _ = b^
        _ = len(theta)
        var step = cox_step_from_sums(wp(Int(home.unsafe_ptr())), big_p)
        _ = len(home)
        return step^

    def sandwich(mut self, theta: List[Float64], naive: List[Float64]) raises -> List[Float64]:
        var ctx = self.ctx
        var f = self.r.fit.copy()
        var n = f.n
        var big_p = len(theta)
        var b = surv_up_w(ctx, Int(theta.unsafe_ptr()), big_p)
        self._rows(b, f.p, big_p)
        var scores = surv_new_w(ctx, n * big_p)
        ctx.enqueue_function[k_cb_score](
            self.rows.unsafe_ptr(), Int32(1 + big_p + tri_count(big_p)), Int32(big_p), scores.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var made = dev_sandwich_rows(ctx, scores^, n, big_p, f.has_cluster, f.cluster, f.n_clusters, naive, self.sorter,
                                     self.scratch)
        _ = b^
        _ = len(theta)
        return made^

    def _median_shifts(mut self, theta: List[Float64]) raises -> List[Float64]:
        """theta's linear predictor at the covariates' medians of each stratum's rows: two sorts a covariate (by the
        value, then stably by the stratum), one thread a stratum, one download of the p x strata medians."""
        var ctx = self.ctx
        var n = self.r.fit.n
        var p = self.r.fit.p
        var strata = self.r.strata()
        var places = cb_stratum_places(self.start, strata)
        var bounds = surv_up_i(ctx, Int(places.unsafe_ptr()), strata + 1)
        var keys = surv_new_w(ctx, n)
        var there = surv_new_w(ctx, p * strata)
        for j in range(p):  # driver-loop: over the covariates
            ctx.enqueue_function[k_cb_column](
                self.z.unsafe_ptr(), Int32(p), Int32(j), keys.unsafe_ptr(), Int32(n),
                grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            self.sorter.by_words(ctx, _any(keys), False)
            if strata > 1:
                self.sorter.then_codes(ctx, self.codes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), strata)
            ctx.enqueue_function[k_cb_median](
                bounds.unsafe_ptr(), keys.unsafe_ptr(), self.sorter.order(), _any(there).unsafe_offset(j * strata),
                Int32(strata), grid_dim=(_grid(strata), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
        var medians = List[Float64](length=p * strata, fill=0.0)
        surv_down_w(ctx, there, p * strata, Int(medians.unsafe_ptr()))
        _ = len(places)
        _ = bounds^
        _ = keys^
        _ = there^
        return cb_shifts(medians, theta, p, strata)

    def finish(mut self, theta: List[Float64]) raises:
        var ctx = self.ctx
        var f = self.r.fit.copy()
        var n = f.n
        var k = self.r.k
        var strata = self.r.strata()
        # the timeline: the caller's times, or the durations' unique values
        var count = self.r.timeline_count
        var times: DeviceBuffer[DType.uint64]
        if count > 0:
            times = surv_up_w(ctx, self.r.timeline, count)
        else:
            self.sorter.by_words(ctx, _any(self.t), False)
            var bounds = _new_i(ctx, n + 1)
            var dummy = _new_i(ctx, 1)
            count = _unique_segments(ctx, self.sorter.vals.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), _any(self.t),
                                     n, self.sorter.bsum, bounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                     dummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
            times = surv_new_w(ctx, count)
            ctx.enqueue_function[k_take_times](
                self.sorter.vals.unsafe_ptr(), bounds.unsafe_ptr(), self.t.unsafe_ptr(), times.unsafe_ptr(),
                Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            ctx.synchronize()
            _ = bounds^
            _ = dummy^
        surv_down_w(ctx, times, count, f.out_times)
        fp(f.out_scalars)[unsafe_offset=COX_OUT_TIMES] = Float64(count)
        var cells = count * strata
        var hazard = surv_new_w(ctx, cells)
        var cumulative = surv_new_w(ctx, cells)
        var survival = surv_new_w(ctx, cells)
        var b = surv_up_w(ctx, Int(theta.unsafe_ptr()), len(theta))
        var at_medians = self._median_shifts(theta)
        var shifts = surv_up_w(ctx, Int(at_medians.unsafe_ptr()), strata)
        ctx.enqueue_function[k_cb_table](
            Int32(self.r.model), times.unsafe_ptr(), Int32(strata), self.knots.unsafe_ptr(), Int32(k), b.unsafe_ptr(),
            Int32(f.p), shifts.unsafe_ptr(), hazard.unsafe_ptr(), cumulative.unsafe_ptr(), survival.unsafe_ptr(),
            Int32(cells), grid_dim=(_grid(cells), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        surv_down_w(ctx, hazard, cells, f.out_hazard)
        surv_down_w(ctx, cumulative, cells, f.out_cumulative)
        surv_down_w(ctx, survival, cells, f.out_survival)
        _ = len(at_medians)
        # the concordance of the partial hazards: the pairs within each stratum
        var eta = surv_new_w(ctx, n)
        ctx.enqueue_function[k_cb_eta](
            self.z.unsafe_ptr(), b.unsafe_ptr(), Int32(f.p), eta.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var pairs = List[Float64](length=PC_WORDS, fill=0.0)
        if strata > 1:
            var places = cb_stratum_places(self.start, strata)
            var bounds = surv_up_i(ctx, Int(places.unsafe_ptr()), strata + 1)
            _dev_pairs_seg(ctx, _any(self.t), _any(self.e), _any(eta),
                           self.codes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                           bounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), strata, n, 0.0,
                           Int(pairs.unsafe_ptr()))
            _ = bounds^
            _ = len(places)
        else:
            _dev_pairs(ctx, _any(self.t), _any(self.e), _any(eta), _any(eta), False, n, 0.0, Int(pairs.unsafe_ptr()))
        fp(f.out_scalars)[unsafe_offset=COX_OUT_CINDEX] = pairs[0] / pairs[1] if pairs[1] > 0.0 else 0.0
        _ = len(theta)
        _ = b^
        _ = eta^
        _ = times^
        _ = hazard^
        _ = cumulative^
        _ = survival^
        _ = shifts^


def cox_baseline_fit_device(var r: CoxBaselineRequest) raises:
    """RUN_COX_BASELINE_FIT on the device."""
    var ctx = process_ctx[SURV_DEVCTX_SLOT]()
    var column = DeviceBaseline(ctx, r.copy())
    var sums = Int(column.start.unsafe_ptr())
    cox_baseline_fit(column, r, sums)
    _ = column^


def cox_baseline_curve_device(r: CoxCurveRequest) raises:
    """RUN_COX_BASELINE_CURVE on the device."""
    var ctx = process_ctx[SURV_DEVCTX_SLOT]()
    var knots = cb_model_knots(r.model, r.k, r.knots)
    var kb = surv_up_w(ctx, Int(knots.unsafe_ptr()), len(knots))
    var times = surv_up_w(ctx, r.times, r.nt)
    var params = surv_up_w(ctx, r.params, cb_parameters(r.p, r.strata, r.k))
    var x = surv_up_w(ctx, r.x, r.m * r.p)
    var codes = surv_up_i(ctx, r.codes, r.m if r.strata > 1 else 1)
    var cells = r.nt * r.strata
    var levels = surv_new_w(ctx, cells)
    var dst = surv_new_w(ctx, r.m * r.nt)
    ctx.enqueue_function[k_cb_level](
        Int32(r.model), times.unsafe_ptr(), Int32(r.strata), kb.unsafe_ptr(), Int32(r.k), params.unsafe_ptr(),
        Int32(r.p), levels.unsafe_ptr(), Int32(cells), grid_dim=(_grid(cells), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    ctx.enqueue_function[k_cb_curve](
        x.unsafe_ptr(), params.unsafe_ptr(), Int32(r.p), codes.unsafe_ptr(), Int32(r.strata), levels.unsafe_ptr(),
        Int32(r.nt), Int32(r.m), Int32(1) if r.want_survival else Int32(0), dst.unsafe_ptr(),
        grid_dim=(_grid(r.m), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    surv_down_w(ctx, dst, r.m * r.nt, r.dst)
    _ = len(knots)
    _ = kb^
    _ = times^
    _ = params^
    _ = x^
    _ = codes^
    _ = levels^
    _ = dst^


def cox_baseline_run_device(address: Int, count: Int) raises -> Bool:
    """RUN of a request of survival/cox_baseline.mojo on the device; False for another module's."""
    var reader = WordReader(address, count)
    if reader.op() == RUN_COX_BASELINE_FIT:
        cox_baseline_fit_device(CoxBaselineRequest.read(reader))
        return True
    if reader.op() == RUN_COX_BASELINE_CURVE:
        cox_baseline_curve_device(CoxCurveRequest.read(reader))
        return True
    return False
