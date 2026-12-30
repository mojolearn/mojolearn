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
from survival.scan import chunk_count
from survival.w64 import WP64, IP32
from survival.metrics import PC_WORDS
from survival.cox import CoxStep, cox_step_from_sums, tri_count
from survival.w64 import words_of
from survival.run import (
    WordReader, fp, check_moments, check_slot_means, COX_OUT_EVENTS, COX_OUT_TIMES, COX_OUT_CINDEX,
)
from survival.survival_device import (
    Scratch, Sorter, SURV_TPB, SURV_DEVCTX_SLOT, surv_up_w, surv_up_i, surv_new_w, surv_down_w, surv_up_list,
    surv_down_list, _dp, dev_colsum, dev_sandwich_rows,
    k_cox_moment, k_cox_square, k_take_times, _new_i, _unique_segments, _dev_pairs, _dev_pairs_seg,
)
from survival.cox_baseline import (
    BaselineColumn, CoxBaselineRequest, CoxCurveRequest, cox_baseline_fit, cb_model_knots, cb_check_knots,
    cb_time_width, cb_time_body, cb_row_body, cb_start_body, cb_event_key_body, cb_knot_body, cb_table_body,
    cb_log_cumulative_body, cb_curve_body, cb_standardize_body, cb_eta_body, cb_score_body, cb_column_body,
    cb_median_body, cb_knot_rows, cb_stratum_places, cb_shifts, cb_parameters, COX_BASELINE_PIECEWISE, COX_BASELINE_SPLINE,
    RUN_COX_BASELINE_FIT, RUN_COX_BASELINE_CURVE,
)


from core.launch_words import launch_tid as _tid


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


def k_cb_time[model: Int](t: WP64, entry: WP64, has_entry: Int32, knots: WP64, k: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        cb_time_body[model](i, t, entry, has_entry != 0, knots, Int(k), dst)


def k_cb_rows[model: Int](z: WP64, p: Int32, time: WP64, k: Int32, codes: IP32, has_strata: Int32, e: WP64, w: WP64,
              b: WP64, big_p: Int32, width: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        cb_row_body[model](i, z, Int(p), time, Int(k), codes, has_strata != 0, e, w, b, Int(big_p), Int(width), dst)


def k_cb_score(rows: WP64, width: Int32, big_p: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        cb_score_body(i, rows, Int(width), Int(big_p), dst)


def k_cb_eta(z: WP64, b: WP64, p: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        cb_eta_body(i, z, b, Int(p), dst)


def k_cb_table[model: Int](times: WP64, strata: Int32, knots: WP64, k: Int32, b: WP64, p: Int32, shifts: WP64,
               hazard: WP64, cumulative: WP64, survival: WP64, cells: Int32):
    var c = _tid()
    if c < Int(cells):
        cb_table_body[model](c, times, Int(strata), knots, Int(k), b, Int(p), shifts, hazard, cumulative, survival)


def k_cb_level[model: Int](times: WP64, strata: Int32, knots: WP64, k: Int32, params: WP64, p: Int32, dst: WP64,
               cells: Int32):
    var c = _tid()
    if c < Int(cells):
        var s = Int(strata)
        dst[unsafe_offset=c] = cb_log_cumulative_body[model](times[unsafe_offset=c // s], knots, Int(k), params,
                                                             Int(p), c % s)


def k_cb_curve(x: WP64, params: WP64, p: Int32, codes: IP32, strata: Int32, levels: WP64, nt: Int32, m: Int32,
               want_survival: Int32, dst: WP64):
    var i = _tid()
    if i < Int(m):
        cb_curve_body(i, x, params, Int(p), codes, Int(strata), levels, Int(nt), Int(m), want_survival != 0, dst)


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
    var params: DeviceBuffer[DType.uint64]  # the parameters of the evaluation under way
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
        self.params = surv_new_w(ctx, big_p)
        self.scratch = Scratch(ctx, chunk_count(n) * max(width, columns), chunk_count(n))
        self.sorter = Sorter(ctx, n)
        self.start = List[Float64](length=columns, fill=0.0)
        self.r = r^

    def start_sum(self, q: Int) -> Float64:
        return self.start[q]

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
        dev_colsum(ctx, _dp(x), n, p, _dp(mean), self.scratch)
        ctx.enqueue_function[k_cox_moment](
            _dp(mean), Int32(p), Int32(n), Int32(0), grid_dim=(_grid(p), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        ctx.enqueue_function[k_cox_square](
            _dp(x), _dp(mean), _dp(self.z), Int32(n), Int32(p),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        dev_colsum(ctx, _dp(self.z), n, p, _dp(std), self.scratch)
        ctx.enqueue_function[k_cox_moment](
            _dp(std), Int32(p), Int32(n), Int32(1), grid_dim=(_grid(p), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        surv_down_w(ctx, mean, p, f.out_mean)
        surv_down_w(ctx, std, p, f.out_std)
        if f.x < 0:
            check_slot_means(fp(f.out_mean), p)
        check_moments(fp(f.out_std), p)
        ctx.enqueue_function[k_cb_standardize](
            _dp(x), _dp(mean), _dp(std), _dp(self.z), Int32(p), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        # the start's sums and the weights' total
        var has_entry = Int32(1) if f.has_entry else Int32(0)
        var has_strata = Int32(1) if f.has_strata else Int32(0)
        var columns = 3 * strata + 1
        ctx.enqueue_function[k_cb_start](
            _dp(self.t), _dp(self.entry), has_entry, _dp(self.e), _dp(self.w), _dp(self.codes), has_strata,
            Int32(strata), _dp(self.rows), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        dev_colsum(ctx, _dp(self.rows), n, columns, _dp(self.sums), self.scratch)
        surv_down_list(ctx, self.sums, self.start)  # 3 strata + 1 words
        dev_colsum(ctx, _dp(self.w), n, 1, _dp(self.sums), self.scratch)
        surv_down_w(ctx, self.sums, 1, f.out_scalars + 8 * COX_OUT_EVENTS)
        # the knots: the caller's, or the percentiles of the event times (one sort, one thread a knot)
        var knots = List[Float64](length=2 * k, fill=0.0)
        if self.r.knots_given:
            knots = cb_model_knots(self.r.model, k, self.r.knots)
            self.knots = surv_up_list(ctx, knots)
        elif self.r.model == COX_BASELINE_SPLINE:
            var events = Int(self.start[3 * strata])
            if events < 1:
                raise Error("ValueError: CoxPHFitter: a spline or piecewise baseline needs an observed event in every "
                            + "stratum")
            var placed = cb_knot_rows(events, n)
            var keys = surv_new_w(ctx, n)
            ctx.enqueue_function[k_cb_event_key](
                _dp(self.t), _dp(self.e), Int32(1) if placed != events else Int32(0), _dp(keys), Int32(n),
                grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            self.sorter.by_words(ctx, _dp(keys), False)
            ctx.enqueue_function[k_cb_knot](
                Int32(k), Int32(placed), _dp(keys), self.sorter.order(), _dp(self.knots),
                grid_dim=(_grid(k), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            surv_down_list(ctx, self.knots, knots)
            _ = keys^
            for j in range(k):  # small-loop(the knots)
                fp(self.r.knots)[unsafe_offset=j] = knots[k + j]
        cb_check_knots(self.r.model, k, knots)
        if self.r.model == COX_BASELINE_PIECEWISE:
            self._times[COX_BASELINE_PIECEWISE]()
        else:
            self._times[COX_BASELINE_SPLINE]()
        ctx.synchronize()  # x, mean and std are read by the queued standardization
        _ = x^
        _ = mean^
        _ = std^

    def _times[model: Int](mut self) raises:
        """The rows' time part, queued."""
        var n = self.r.fit.n
        self.ctx.enqueue_function[k_cb_time[model]](
            _dp(self.t), _dp(self.entry), Int32(1) if self.r.fit.has_entry else Int32(0), _dp(self.knots), Int32(self.r.k),
            _dp(self.time), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )

    def _rows(mut self, theta: List[Float64], p: Int) raises:
        """Every row's words at the parameters `theta`, queued: the parameters into the fit's one buffer, then the model's
        kernel, chosen once a launch. `theta` is read until the caller's next wait."""
        var big_p = len(theta)
        var held = self.params.create_sub_buffer[DType.uint64](0, big_p)
        self.ctx.enqueue_copy(dst_buf=held,
                              src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(theta.unsafe_ptr())))
        _ = held^
        if self.r.model == COX_BASELINE_PIECEWISE:
            self._rows_of[COX_BASELINE_PIECEWISE](p, big_p)
        else:
            self._rows_of[COX_BASELINE_SPLINE](p, big_p)

    def _rows_of[model: Int](mut self, p: Int, big_p: Int) raises:
        var n = self.r.fit.n
        self.ctx.enqueue_function[k_cb_rows[model]](
            _dp(self.z), Int32(p), _dp(self.time), Int32(self.r.k), _dp(self.codes),
            Int32(1) if self.r.fit.has_strata else Int32(0), _dp(self.e), _dp(self.w), _dp(self.params), Int32(big_p),
            Int32(1 + big_p + tri_count(big_p)), _dp(self.rows), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )

    def evaluate(mut self, theta: List[Float64], covariates: Bool) raises -> CoxStep:
        var ctx = self.ctx
        var big_p = len(theta)
        var width = 1 + big_p + tri_count(big_p)
        self._rows(theta, self.r.fit.p if covariates else 0)
        dev_colsum(ctx, _dp(self.rows), self.r.fit.n, width, _dp(self.sums), self.scratch)
        var home = List[Float64](length=width, fill=0.0)
        surv_down_list(ctx, self.sums, home)  # the evaluation's one wait: the parameters' copy ends here too
        _ = len(theta)
        var step = cox_step_from_sums(words_of(home), big_p)
        _ = len(home)
        return step^

    def sandwich(mut self, theta: List[Float64], naive: List[Float64]) raises -> List[Float64]:
        var ctx = self.ctx
        var f = self.r.fit.copy()
        var n = f.n
        var big_p = len(theta)
        self._rows(theta, f.p)
        var scores = surv_new_w(ctx, n * big_p)
        ctx.enqueue_function[k_cb_score](
            _dp(self.rows), Int32(1 + big_p + tri_count(big_p)), Int32(big_p), _dp(scores), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var made = dev_sandwich_rows(ctx, scores^, n, big_p, f.has_cluster, f.cluster, f.n_clusters, naive, self.sorter,
                                     self.scratch)
        _ = len(theta)  # read by the queued copy until the wait above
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
                _dp(self.z), Int32(p), Int32(j), _dp(keys), Int32(n),
                grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            self.sorter.by_words(ctx, _dp(keys), False)
            if strata > 1:
                self.sorter.then_codes(ctx, _dp(self.codes), strata)
            ctx.enqueue_function[k_cb_median](
                _dp(bounds), _dp(keys), self.sorter.order(), _dp(there).unsafe_offset(j * strata),
                Int32(strata), grid_dim=(_grid(strata), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
        var medians = List[Float64](length=p * strata, fill=0.0)
        surv_down_list(ctx, there, medians)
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
            self.sorter.by_words(ctx, _dp(self.t), False)
            var bounds = _new_i(ctx, n + 1)
            var dummy = _new_i(ctx, 1)
            count = _unique_segments(ctx, _dp(self.sorter.vals), _dp(self.t), n, self.sorter.bsum, _dp(bounds), _dp(dummy))
            times = surv_new_w(ctx, count)
            ctx.enqueue_function[k_take_times](
                _dp(self.sorter.vals), _dp(bounds), _dp(self.t), _dp(times), Int32(count),
                grid_dim=(_grid(count), 1, 1), block_dim=(SURV_TPB, 1, 1),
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
        var b = surv_up_list(ctx, theta)
        var shifts = surv_up_list(ctx, self._median_shifts(theta))
        if self.r.model == COX_BASELINE_PIECEWISE:
            ctx.enqueue_function[k_cb_table[COX_BASELINE_PIECEWISE]](
                _dp(times), Int32(strata), _dp(self.knots), Int32(k), _dp(b), Int32(f.p), _dp(shifts), _dp(hazard),
                _dp(cumulative), _dp(survival), Int32(cells), grid_dim=(_grid(cells), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[k_cb_table[COX_BASELINE_SPLINE]](
                _dp(times), Int32(strata), _dp(self.knots), Int32(k), _dp(b), Int32(f.p), _dp(shifts), _dp(hazard),
                _dp(cumulative), _dp(survival), Int32(cells), grid_dim=(_grid(cells), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
        surv_down_w(ctx, hazard, cells, f.out_hazard)
        surv_down_w(ctx, cumulative, cells, f.out_cumulative)
        surv_down_w(ctx, survival, cells, f.out_survival)
        # the concordance of the partial hazards: the pairs within each stratum
        var eta = surv_new_w(ctx, n)
        ctx.enqueue_function[k_cb_eta](
            _dp(self.z), _dp(b), Int32(f.p), _dp(eta), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var pairs = List[Float64](length=PC_WORDS, fill=0.0)
        if strata > 1:
            var places = cb_stratum_places(self.start, strata)
            var bounds = surv_up_i(ctx, Int(places.unsafe_ptr()), strata + 1)
            _dev_pairs_seg(ctx, _dp(self.t), _dp(self.e), _dp(eta), _dp(self.codes), _dp(bounds), strata, n, 0.0,
                           Int(pairs.unsafe_ptr()))
            _ = bounds^
            _ = len(places)
        else:
            _dev_pairs(ctx, _dp(self.t), _dp(self.e), _dp(eta), _dp(eta), False, n, 0.0, Int(pairs.unsafe_ptr()))
        fp(f.out_scalars)[unsafe_offset=COX_OUT_CINDEX] = pairs[0] / pairs[1] if pairs[1] > 0.0 else 0.0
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
    cox_baseline_fit(column, r)
    _ = column^


def cox_baseline_curve_device(r: CoxCurveRequest) raises:
    """RUN_COX_BASELINE_CURVE on the device."""
    var ctx = process_ctx[SURV_DEVCTX_SLOT]()
    var knots = cb_model_knots(r.model, r.k, r.knots)
    var kb = surv_up_list(ctx, knots)
    var times = surv_up_w(ctx, r.times, r.nt)
    var params = surv_up_w(ctx, r.params, cb_parameters(r.p, r.strata, r.k))
    var x = surv_up_w(ctx, r.x, r.m * r.p)
    var codes = surv_up_i(ctx, r.codes, r.m if r.strata > 1 else 1)
    var cells = r.nt * r.strata
    var levels = surv_new_w(ctx, cells)
    var dst = surv_new_w(ctx, r.m * r.nt)
    if r.model == COX_BASELINE_PIECEWISE:
        ctx.enqueue_function[k_cb_level[COX_BASELINE_PIECEWISE]](
            _dp(times), Int32(r.strata), _dp(kb), Int32(r.k), _dp(params), Int32(r.p), _dp(levels), Int32(cells),
            grid_dim=(_grid(cells), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[k_cb_level[COX_BASELINE_SPLINE]](
            _dp(times), Int32(r.strata), _dp(kb), Int32(r.k), _dp(params), Int32(r.p), _dp(levels), Int32(cells),
            grid_dim=(_grid(cells), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
    ctx.enqueue_function[k_cb_curve](
        _dp(x), _dp(params), Int32(r.p), _dp(codes), Int32(r.strata), _dp(levels), Int32(r.nt), Int32(r.m),
        Int32(1) if r.want_survival else Int32(0), _dp(dst),
        grid_dim=(_grid(r.m), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    surv_down_w(ctx, dst, r.m * r.nt, r.dst)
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
