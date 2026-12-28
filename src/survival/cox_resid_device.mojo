# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CoxPHFitter.compute_residuals on the GPU column (task T17): survival/run.mojo `cox_resid_host` step for step, the
same bodies (survival/cox.mojo) in the same order, so both columns write the same words.

  the rows        survival/survival_device.mojo `DeviceCoxSteps` with the fitted norm_mean_ / norm_std_ (the fit's
                  order, gathered standardized rows, tie groups, entry bounds), once per call
  lifelines' L    `_dev_lifelines_order` (the robust fit's own sort passes), once per call
  martingale /    `k_res_mart`, one sorted row per thread (`cox_martingale_body`, its deviance and entry variants
  deviance        chosen at compile time, one launch)
  score           `DeviceCoxRisk` at beta = params * std, then `_dev_score_rows` (the robust fit's residual launches)
  delta_beta      the score rows, then `k_res_times`, one row per thread (`cox_row_times_body` over lifelines' scaled
                  variance, p x p made on the host once)
  Schoenfeld      one evaluation of the fit's device step at beta, survival/cox_tv_diag_device.mojo's `k_sch_group`,
  kinds           `k_sch_flags`, `k_sch_resid` (the scaled ones with no shift and the fit's n_events_: lifelines'),
                  then `k_res_scatter` (each event's row into the caller-order table) and `k_res_lflag` (the event
                  positions of L, compacted by the shared integer segments)
  the table       `k_res_take`, one output row per thread (`cox_resid_take_body`), down once with its row indices

THE HOST, per call: one upload of the admitted words (n-sized) and the fitted model's (p-sized and baseline-sized),
the p-sized beta and scaled variance, the segment counts that size the next buffers (one word each), the outputs down
once. No host loop over rows, events or times. Module state: survival/survival_device.mojo's DeviceContext slot.

`survival_run_device` is the GPU image's RUN: it takes RUN_COX_RESID here and hands every other request to
survival/survival_device.mojo `run_device` (that module cannot import this one: this one imports it).
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from survival.common import mul
from survival.scan import chunk_count
from survival.w64 import WP64, IP32, BP8, wint
from survival.cox import (
    cox_martingale_body, cox_row_times_body, cox_sch_scatter_body, cox_lflag_body, cox_resid_take_body,
    cox_scaled_variance,
    COX_RESID_MARTINGALE, COX_RESID_DEVIANCE, COX_RESID_SCORE, COX_RESID_SCHOENFELD, COX_RESID_DELTA_BETA,
)
from survival.run import CoxFitRequest, CoxResidRequest, WordReader, RUN_COX_RESID, fp
from survival.survival_device import (
    Scratch, Sorter, DeviceCoxSteps, DeviceCoxRisk, SURV_TPB, SURV_DEVCTX_SLOT, surv_up_w, surv_up_i, surv_new_w,
    surv_down_w, _segments_of_i8, _dev_lifelines_order, _dev_score_rows, ScoreRowsScratch, run_device,
)
from survival.cox_tv_diag_device import k_sch_group, k_sch_flags, k_sch_resid
from survival.cox_baseline_device import cox_baseline_run_device


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(total: Int) -> Int:
    return (max(total, 1) + SURV_TPB - 1) // SURV_TPB


def k_res_mart[DEVIANCE: Bool, ENTRY: Bool](order: IP32, xs: WP64, beta: WP64, p: Int32, ts: WP64, es: WP64,
                                            st: IP32, ens: WP64, base_t: WP64, nb: Int32, cum: WP64, k: Int32,
                                            dst: WP64, n: Int32):
    var r = _tid()
    if r < Int(n):
        cox_martingale_body[DEVIANCE, ENTRY](r, order, xs, beta, Int(p), ts, es, st, ens, base_t, Int(nb), cum, Int(k),
                                             dst)


def k_res_times(rr: WP64, v: WP64, dst: WP64, p: Int32, n: Int32):
    var i = _tid()
    if i < Int(n):
        cox_row_times_body(i, rr, v, dst, Int(p))


def k_res_scatter(n: Int32, p: Int32, picked: IP32, order: IP32, src: WP64, dst: WP64, e_count: Int32):
    var q = _tid()
    if q < Int(e_count):
        cox_sch_scatter_body(q, Int(n), Int(p), picked, order, src, dst)


def k_res_lflag(lpos: IP32, es: WP64, lflag8: BP8, n: Int32):
    var q = _tid()
    if q < Int(n):
        cox_lflag_body(q, lpos, es, lflag8)


def k_res_take(picked: IP32, has_pick: Int32, lpos: IP32, order: IP32, full: WP64, cols: Int32, dst: WP64, idx: WP64,
               rows: Int32):
    var o = _tid()
    if o < Int(rows):
        cox_resid_take_body(o, picked, has_pick != 0, lpos, order, full, Int(cols), dst, idx)


def cox_resid_device(r: CoxResidRequest) raises:
    """RUN of CoxPHFitter.compute_residuals on the device (module note; survival/run.mojo `cox_resid_host`)."""
    var ctx = process_ctx[SURV_DEVCTX_SLOT]()
    var n = r.n
    var p = r.p
    var kind = r.kind
    var cols = r.cols()
    var x = surv_up_w(ctx, r.x, n * p)
    var t = surv_up_w(ctx, r.t, n)
    var e = surv_up_w(ctx, r.e, n)
    var w = surv_up_w(ctx, r.w, n)
    var codes = surv_up_i(ctx, r.codes, n if r.has_strata else 1)
    var ent = surv_up_w(ctx, r.entry, n if r.has_entry else 1)
    var mean_d = surv_up_w(ctx, r.mean, p)
    var std_d = surv_up_w(ctx, r.std, p)
    var fr = CoxFitRequest()
    fr.n = n
    fr.p = p
    fr.k = r.k
    fr.has_strata = r.has_strata
    fr.ties = r.ties
    fr.has_entry = r.has_entry
    var sorter = Sorter(ctx, n)
    var steps = DeviceCoxSteps(ctx, fr, mean_d, std_d, x, t, e, w, codes, ent, sorter)
    var pw = fp(r.params)
    var sw = fp(r.std)
    var beta = List[Float64](length=max(p, 1), fill=0.0)
    for j in range(p):  # small-loop(p: the standardized coefficients)
        beta[j] = mul(pw[unsafe_offset=j], sw[unsafe_offset=j])
    var full = surv_new_w(ctx, n * cols)
    ctx.enqueue_memset(full, UInt64(0))
    var lord = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
    _dev_lifelines_order(ctx, steps, sorter, lord)
    var lp = lord.unsafe_ptr().unsafe_bitcast[Int32]().unsafe_origin_cast[MutAnyOrigin]()
    var picked = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var pdummy = ctx.enqueue_create_buffer[DType.int32](1)
    var has_pick = False
    var rows = n
    if kind == COX_RESID_MARTINGALE or kind == COX_RESID_DEVIANCE:
        var bdev = surv_up_w(ctx, Int(beta.unsafe_ptr()), p)
        var bt = surv_up_w(ctx, r.base_t, r.nb)
        var cum = surv_up_w(ctx, r.cumulative, r.nb * r.k)
        var dv = kind == COX_RESID_DEVIANCE
        if dv and r.has_entry:
            ctx.enqueue_function[k_res_mart[True, True]](
                steps.optr(), steps.xs.unsafe_ptr(), bdev.unsafe_ptr(), Int32(p), steps.ts.unsafe_ptr(),
                steps.es.unsafe_ptr(), steps.st.unsafe_ptr(), steps.ens.unsafe_ptr(), bt.unsafe_ptr(), Int32(r.nb),
                cum.unsafe_ptr(), Int32(r.k), full.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
                block_dim=(SURV_TPB, 1, 1),
            )
        elif dv:
            ctx.enqueue_function[k_res_mart[True, False]](
                steps.optr(), steps.xs.unsafe_ptr(), bdev.unsafe_ptr(), Int32(p), steps.ts.unsafe_ptr(),
                steps.es.unsafe_ptr(), steps.st.unsafe_ptr(), steps.ens.unsafe_ptr(), bt.unsafe_ptr(), Int32(r.nb),
                cum.unsafe_ptr(), Int32(r.k), full.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
                block_dim=(SURV_TPB, 1, 1),
            )
        elif r.has_entry:
            ctx.enqueue_function[k_res_mart[False, True]](
                steps.optr(), steps.xs.unsafe_ptr(), bdev.unsafe_ptr(), Int32(p), steps.ts.unsafe_ptr(),
                steps.es.unsafe_ptr(), steps.st.unsafe_ptr(), steps.ens.unsafe_ptr(), bt.unsafe_ptr(), Int32(r.nb),
                cum.unsafe_ptr(), Int32(r.k), full.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
                block_dim=(SURV_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[k_res_mart[False, False]](
                steps.optr(), steps.xs.unsafe_ptr(), bdev.unsafe_ptr(), Int32(p), steps.ts.unsafe_ptr(),
                steps.es.unsafe_ptr(), steps.st.unsafe_ptr(), steps.ens.unsafe_ptr(), bt.unsafe_ptr(), Int32(r.nb),
                cum.unsafe_ptr(), Int32(r.k), full.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
                block_dim=(SURV_TPB, 1, 1),
            )
        ctx.synchronize()
        _ = bdev^
        _ = bt^
        _ = cum^
    elif kind == COX_RESID_SCORE or kind == COX_RESID_DELTA_BETA:
        var risk = DeviceCoxRisk(ctx, steps, beta, r.has_entry)
        var g_count = steps.g_count
        var gscratch = Scratch(ctx, chunk_count(max(g_count, n)) * (1 + p), chunk_count(max(g_count, n)))
        var sc = ScoreRowsScratch(ctx, r.has_entry, n, p, g_count)
        if kind == COX_RESID_SCORE:
            _dev_score_rows(ctx, r.has_entry, steps, risk, lord, full, gscratch, sc)
            ctx.synchronize()  # the residual launches read `sc`, `gscratch` and `risk`, freed below
        else:
            var rr = surv_new_w(ctx, n * p)
            _dev_score_rows(ctx, r.has_entry, steps, risk, lord, rr, gscratch, sc)
            var sv = cox_scaled_variance(fp(r.variance), sw, p)
            var svd = surv_up_w(ctx, Int(sv.unsafe_ptr()), p * p)
            ctx.enqueue_function[k_res_times](
                rr.unsafe_ptr(), svd.unsafe_ptr(), full.unsafe_ptr(), Int32(p), Int32(n),
                grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            ctx.synchronize()
            _ = len(sv)
            _ = svd^
            _ = rr^
        _ = gscratch^
        _ = sc^
        _ = risk^
    else:
        _ = steps.evaluate(beta, r.ties)
        var g_count = steps.g_count
        var abar = surv_new_w(ctx, g_count * p)
        ctx.enqueue_function[k_sch_group](
            steps.groups.unsafe_ptr(), steps.gcount.unsafe_ptr(), steps.rows.unsafe_ptr(), steps.erows.unsafe_ptr(),
            steps.bq.unsafe_ptr(), Int32(1) if steps.has_entry else Int32(0), Int32(p), Int32(r.ties),
            abar.unsafe_ptr(), Int32(g_count), grid_dim=(_grid(g_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var eflags = ctx.enqueue_create_buffer[DType.int8](max(n, 1))
        ctx.enqueue_function[k_sch_flags](
            steps.es.unsafe_ptr(), Int32(n), eflags.unsafe_ptr(), grid_dim=(_grid(n), 1, 1),
            block_dim=(SURV_TPB, 1, 1),
        )
        var epicked = ctx.enqueue_create_buffer[DType.int32](n + 1)
        var e_count = _segments_of_i8(ctx, eflags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, sorter.bsum,
                                      epicked.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                      pdummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
        var var_d = surv_up_w(ctx, r.variance, p * p)
        # lifelines' scaled_schoenfeld adds no coefficients: a zero shift (x + 0 is x)
        var zeros = surv_new_w(ctx, p)
        ctx.enqueue_memset(zeros, UInt64(0))
        var orow = surv_new_w(ctx, e_count)
        var otime = surv_new_w(ctx, e_count)
        var ores = surv_new_w(ctx, e_count * p)
        var oscaled = surv_new_w(ctx, e_count * p)
        var scale = r.scale_events if r.scale_events >= 0 else e_count
        if e_count > 0:
            ctx.enqueue_function[k_sch_resid](
                Int32(n), Int32(p), epicked.unsafe_ptr(), steps.optr(), steps.group_of.unsafe_ptr(),
                steps.xs.unsafe_ptr(), steps.ts.unsafe_ptr(), abar.unsafe_ptr(), std_d.unsafe_ptr(),
                var_d.unsafe_ptr(), zeros.unsafe_ptr(), wint(scale), orow.unsafe_ptr(), otime.unsafe_ptr(),
                ores.unsafe_ptr(), oscaled.unsafe_ptr(), Int32(e_count),
                grid_dim=(_grid(e_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            var src = ores.unsafe_ptr() if kind == COX_RESID_SCHOENFELD else oscaled.unsafe_ptr()
            ctx.enqueue_function[k_res_scatter](
                Int32(n), Int32(p), epicked.unsafe_ptr(), steps.optr(), src, full.unsafe_ptr(), Int32(e_count),
                grid_dim=(_grid(e_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
        var lflags = ctx.enqueue_create_buffer[DType.int8](max(n, 1))
        ctx.enqueue_function[k_res_lflag](
            lp, steps.es.unsafe_ptr(), lflags.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1),
            block_dim=(SURV_TPB, 1, 1),
        )
        rows = _segments_of_i8(ctx, lflags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, sorter.bsum,
                               picked.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                               pdummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
        has_pick = True
        ctx.synchronize()
        _ = abar^
        _ = eflags^
        _ = epicked^
        _ = var_d^
        _ = zeros^
        _ = orow^
        _ = otime^
        _ = ores^
        _ = oscaled^
        _ = lflags^
    var dst = surv_new_w(ctx, rows * cols)
    var idx = surv_new_w(ctx, rows)
    if rows > 0:
        ctx.enqueue_function[k_res_take](
            picked.unsafe_ptr(), Int32(1) if has_pick else Int32(0), lp, steps.optr(), full.unsafe_ptr(), Int32(cols),
            dst.unsafe_ptr(), idx.unsafe_ptr(), Int32(rows), grid_dim=(_grid(rows), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
    surv_down_w(ctx, dst, rows * cols, r.out)
    surv_down_w(ctx, idx, rows, r.out_index)
    fp(r.out_rows)[unsafe_offset=0] = Float64(rows)
    ctx.synchronize()
    _ = len(beta)
    _ = dst^
    _ = idx^
    _ = full^
    _ = lord^
    _ = picked^
    _ = pdummy^
    _ = steps^
    _ = sorter^
    _ = x^
    _ = t^
    _ = e^
    _ = w^
    _ = codes^
    _ = ent^
    _ = mean_d^
    _ = std_d^


def survival_run_device(address: Int, count: Int) raises:
    """The survival GPU image's RUN (survival/native_entry.mojo): RUN_COX_RESID here, every other request
    survival/survival_device.mojo `run_device`."""
    var reader = WordReader(address, count)
    if reader.op() == RUN_COX_RESID:
        cox_resid_device(CoxResidRequest.read(reader))
        return
    if cox_baseline_run_device(address, count):  # lane w988: the spline and piecewise baselines
        return
    run_device(address, count)
