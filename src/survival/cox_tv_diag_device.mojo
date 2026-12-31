# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Schoenfeld residuals and the proportional-hazards test on the GPU column (lane gpu-gaps, 2026-12-08; the GPU
library refused both before, naming the CPU library). survival/cox_tv_diag.mojo `cox_schoenfeld_host` and
`cox_ph_test_host` on the device, the same bodies in the same order, so the two columns write the same words:

  the step        survival/survival_device.mojo `DeviceCoxSteps` at beta = params * std (the shared device step of the
                  Cox fit: the order, the gathered standardized rows, the tie groups, the scanned risk and event
                  words), one evaluation
  strata          the labels sorted on the device (the shared `Sorter`), the unique labels' segments, each row's code
                  scattered back (survival/cox_tv.mojo `encode_codes`: codes in ascending label order)
  k_sch_group     one tie group per thread: a_g (`schoenfeld_group_body`)
  k_sch_flags     one sorted position per thread: the event flags in time-ascending order (`schoenfeld_flag_body`),
                  then the flagged positions by the shared integer segments
  k_sch_resid     one event per thread: its row, time, residual and scaled residual (`schoenfeld_resid_body`)
  the test        the transform one event (or one distinct time) per thread (`ph_log_body`, `ph_rank_word`,
                  the sorted times' segments, `km_at_risk_body`, `km_factor_body`; the Kaplan-Meier running product the shared
                  segmented product scan), the terms one event per thread (`ph_terms_body`), the sums the shared fixed
                  column sums (`dev_colsum`)

THE HOST, per call: one upload of the admitted words (X, start, stop, event, weights, labels: n-sized; params, the
variance, mean, std: p-sized), the segment counts that size the next buffers (one word each), the outputs down once
(residuals) or the p statistics down once and their chi-square tails (`ph_finish`'s last step, one a covariate). An
array lent on the device is read there. No host loop over rows, events or times.
Module state: survival/survival_device.mojo's DeviceContext slot, nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.science_ctx_slots import SURVIVAL_FN_CTX_SLOT
from core.tails64 import chi2_sf
from core.transfer import transfer_download_list
from survival.common import F64P
from survival.scan import chunk_count
from survival.run import CoxFitRequest
from survival.w64 import WP64, IP32, BP8, W_ONE, W_ZERO, wdiv, wint, wmul, wsub
from survival.cox import cox_m, cox_width
from survival.survival_device import (
    Scratch, Sorter, DeviceCoxSteps, dev_colsum, dev_seg_scan, k_fill_w, k_first_flag, k_uniq_flags, U32P,
    SURV_TPB, _in_w, surv_new_w, surv_down_w, _segments, _segments_of_i8, strata_codes_on,
)
from survival.cox_tv_diag import (
    schoenfeld_group_body, schoenfeld_flag_body, schoenfeld_resid_body, ph_log_body, ph_rank_word,
    km_at_risk_body, km_factor_body, ph_terms_body, COX_PH_IDENTITY, COX_PH_LOG, COX_PH_RANK, COX_PH_KM,
)


from core.launch_words import launch_tid as _tid


def _grid(total: Int) -> Int:
    return (max(total, 1) + SURV_TPB - 1) // SURV_TPB


# ================================================================ kernels


def k_sch_group(groups: IP32, gcount: IP32, rows: WP64, erows: WP64, bq: IP32, has_entry: Int32, p: Int32,
                ties: Int32, abar: WP64, g_count: Int32):
    var g = _tid()
    if g >= Int(g_count):
        return
    var pp = Int(p)
    schoenfeld_group_body(g, groups, gcount, rows, erows, bq, has_entry != 0, cox_width(pp), cox_m(pp), pp,
                          Int(ties), abar)


def k_sch_flags(es: WP64, n: Int32, flags: BP8):
    var r = _tid()
    if r < Int(n):
        schoenfeld_flag_body(r, Int(n), es, flags)


def k_sch_resid(n: Int32, p: Int32, picked: IP32, order: IP32, group_of: IP32, xs: WP64, ts: WP64, abar: WP64,
                std: WP64, variance: WP64, params: WP64, n_events: UInt64, rows_dst: WP64, times_dst: WP64,
                resid_dst: WP64, scaled_dst: WP64, e_count: Int32):
    var q = _tid()
    if q < Int(e_count):
        schoenfeld_resid_body(q, Int(n), Int(p), picked, order, group_of, xs, ts, abar, std, variance, params,
                              n_events, rows_dst, times_dst, resid_dst, scaled_dst)


def k_ph_log(times: WP64, g: WP64, bad: IP32, e_count: Int32):
    var q = _tid()
    if q < Int(e_count):
        ph_log_body(q, times, g, bad)


def k_ph_rank(ids: U32P, starts: IP32, g: WP64, segs: Int32):
    """One distinct time per thread: its tied sorted positions take their average rank."""
    var s = _tid()
    if s >= Int(segs):
        return
    var lo = Int(starts[unsafe_offset=s])
    var hi = Int(starts[unsafe_offset=s + 1])
    var avg = ph_rank_word(lo, hi)
    for q in range(lo, hi):  # the tied positions
        g[unsafe_offset=Int(ids[unsafe_offset=q])] = avg


# lane leftovers-a: k_ph_run_flags removed (the distinct times are the SORTED event times' segments now, as the host's
# `_km_transform`: lifelines' one Kaplan-Meier fit over every duration, strata ignored)


def k_km_risk(times: WP64, ids: U32P, starts: IP32, uniq: WP64, start: WP64, stop: WP64, event: WP64, weight: WP64,
              n: Int32, d: WP64, y: WP64, f: WP64, nu: Int32):
    """One distinct event time per thread (sorted segment u): its time, at-risk and event weights and Kaplan-Meier
    factor."""
    var u = _tid()
    if u >= Int(nu):
        return
    uniq[unsafe_offset=u] = times[unsafe_offset=Int(ids[unsafe_offset=Int(starts[unsafe_offset=u])])]
    km_at_risk_body(u, uniq, start, True, stop, event, weight, Int(n), d, y)
    km_factor_body(u, d, y, f)


def k_km_out(ids: U32P, starts: IP32, surv: WP64, g: WP64, nu: Int32):
    """One distinct time per thread: 1 - S into every event row of that time (its sorted positions)."""
    var u = _tid()
    if u >= Int(nu):
        return
    var v = wsub(W_ONE, surv[unsafe_offset=u])
    for q in range(Int(starts[unsafe_offset=u]), Int(starts[unsafe_offset=u + 1])):  # the time's sorted positions
        g[unsafe_offset=Int(ids[unsafe_offset=q])] = v


def k_ph_terms(g: WP64, gsum: WP64, e_count: Int32, scaled: WP64, p: Int32, terms: WP64):
    var q = _tid()
    if q < Int(e_count):
        ph_terms_body(q, g, gsum[unsafe_offset=0], Int(e_count), scaled, Int(p), terms)


def k_ph_beta(params: WP64, std: WP64, beta: WP64, p: Int32):
    var j = _tid()
    if j < Int(p):
        beta[unsafe_offset=j] = wmul(params[unsafe_offset=j], std[unsafe_offset=j])


def k_ph_stat(sums: WP64, se: WP64, e_count: UInt64, stats: WP64, p: Int32):
    """One covariate per thread: its statistic from the test's sums (survival/cox_tv_diag.mojo `ph_finish`)."""
    var j = _tid()
    if j < Int(p):
        var num = sums[unsafe_offset=1 + j]
        var error = se[unsafe_offset=j]
        stats[unsafe_offset=j] = wdiv(wmul(num, num), wmul(wmul(e_count, wmul(error, error)), sums[unsafe_offset=0]))


# ================================================================ the call


def cox_tv_diag_device(x: Int, start: Int, stop: Int, event: Int, weights: Int, labels: Int, params: Int,
                       variance: Int, mean: Int, std: Int, n: Int, p: Int, ties: Int, test: Bool, transform: Int,
                       se: Int, rows_dst: Int, times_dst: Int, resid_dst: Int, scaled_dst: Int, stat_dst: Int,
                       pval_dst: Int) raises -> Int:
    """The Schoenfeld residuals (`test` False: the event rows' rows, times, residuals and scaled residuals into the
    host buffers at the *_dst addresses) or the proportional-hazards test (`test` True: each covariate's statistic
    and p-value at stat_dst / pval_dst) of a fitted Cox model on (start, stop] rows, on the device (module note).
    The addresses are the request's float64 buffers (weights and labels 0: none). Returns the event count."""
    var kept = List[DeviceBuffer[DType.uint64]]()
    var e_count = cox_tv_diag_run(x, start, stop, event, weights, labels, params, variance, mean, std, n, p, ties,
                                  test, transform, se, stat_dst, pval_dst, 0, kept)
    if len(kept) > 0:
        var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
        surv_down_w(ctx, kept[TV_SCH_ROWS], e_count, rows_dst)
        surv_down_w(ctx, kept[TV_SCH_TIMES], e_count, times_dst)
        surv_down_w(ctx, kept[TV_SCH_RESID], e_count * p, resid_dst)
        surv_down_w(ctx, kept[TV_SCH_SCALED], e_count * p, scaled_dst)
    return e_count


#: the words `cox_tv_diag_run` keeps on the device: the event rows' rows, times, residuals and scaled residuals
comptime TV_SCH_ROWS = 0
comptime TV_SCH_TIMES = 1
comptime TV_SCH_RESID = 2
comptime TV_SCH_SCALED = 3
#: its `there` bits: the request's address slot (survival/cox_tv_entry.mojo) of an input that lies in device memory
comptime TV_DIAG_X = 1 << 0
comptime TV_DIAG_START = 1 << 1
comptime TV_DIAG_STOP = 1 << 2
comptime TV_DIAG_EVENT = 1 << 3
comptime TV_DIAG_WEIGHTS = 1 << 4
comptime TV_DIAG_LABELS = 1 << 5
comptime TV_DIAG_PARAMS = 1 << 6
comptime TV_DIAG_VARIANCE = 1 << 7
comptime TV_DIAG_MEAN = 1 << 8
comptime TV_DIAG_STD = 1 << 9
comptime TV_DIAG_SE = 1 << 10


def cox_tv_diag_run(x: Int, start: Int, stop: Int, event: Int, weights: Int, labels: Int, params: Int, variance: Int,
                    mean: Int, std: Int, n: Int, p: Int, ties: Int, test: Bool, transform: Int, se: Int, stat_dst: Int,
                    pval_dst: Int, there: Int, mut kept: List[DeviceBuffer[DType.uint64]]) raises -> Int:
    """`cox_tv_diag_device` whose residuals stay on the device: with `test` False and at least one row, `kept` takes the
    four buffers TV_SCH_* (the event count's rows of each; the run has waited). An input whose TV_DIAG_* bit is in
    `there` is read where it lies. The event count."""
    if n < 1:
        if test:
            raise Error("ValueError: proportional_hazard_test: at least two events are needed (0 observed)")
        return 0
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    var m = max(n, 1)
    var xd = _in_w(ctx, x, n * p, there & TV_DIAG_X)
    var td = _in_w(ctx, stop, n, there & TV_DIAG_STOP)
    var ed = _in_w(ctx, event, n, there & TV_DIAG_EVENT)
    var nd = _in_w(ctx, start, n, there & TV_DIAG_START)
    var wd: DeviceBuffer[DType.uint64]
    if weights != 0:
        wd = _in_w(ctx, weights, n, there & TV_DIAG_WEIGHTS)
    else:
        wd = surv_new_w(ctx, n)
        ctx.enqueue_function[k_fill_w](
            wd.unsafe_ptr(), Int32(n), W_ONE, grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
    var mean_d = _in_w(ctx, mean, p, there & TV_DIAG_MEAN)
    var std_d = _in_w(ctx, std, p, there & TV_DIAG_STD)
    var params_d = _in_w(ctx, params, p, there & TV_DIAG_PARAMS)
    var var_d = _in_w(ctx, variance, p * p, there & TV_DIAG_VARIANCE)
    var sorter = Sorter(ctx, n)
    # the strata: codes 0 .. k-1 in ascending label order, on the device
    var codes = ctx.enqueue_create_buffer[DType.int32](m)
    var k = 1
    if labels != 0 and n > 0:
        var ld = _in_w(ctx, labels, n, there & TV_DIAG_LABELS)
        k = strata_codes_on(ctx, ld, n, sorter, codes)
        _ = ld^
    else:
        ctx.enqueue_memset(codes, Int32(0))
    var has_strata = k > 1
    var r = CoxFitRequest()
    r.n = n
    r.p = p
    r.k = max(k, 1)
    r.has_strata = has_strata
    r.ties = ties
    r.has_entry = True
    var e_count = 0
    if n > 0:
        var steps = DeviceCoxSteps(ctx, r, mean_d, std_d, xd, td, ed, wd, codes, nd, sorter)
        if p > 0:  # the standardized coefficients, params * std
            ctx.enqueue_function[k_ph_beta](
                params_d.unsafe_ptr(), std_d.unsafe_ptr(), steps.beta.unsafe_ptr(), Int32(p), grid_dim=(_grid(p), 1, 1),
                block_dim=(SURV_TPB, 1, 1),
            )
        steps.walk(ties)
        var g_count = steps.g_count
        var abar = surv_new_w(ctx, g_count * p)
        ctx.enqueue_function[k_sch_group](
            steps.groups.unsafe_ptr(), steps.gcount.unsafe_ptr(), steps.rows.unsafe_ptr(), steps.erows.unsafe_ptr(),
            steps.bq.unsafe_ptr(), Int32(1) if steps.has_entry else Int32(0), Int32(p), Int32(ties), abar.unsafe_ptr(),
            Int32(g_count), grid_dim=(_grid(g_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var eflags = ctx.enqueue_create_buffer[DType.int8](m)
        ctx.enqueue_function[k_sch_flags](
            steps.es.unsafe_ptr(), Int32(n), eflags.unsafe_ptr(), grid_dim=(_grid(n), 1, 1),
            block_dim=(SURV_TPB, 1, 1),
        )
        var picked = ctx.enqueue_create_buffer[DType.int32](n + 1)
        var pdummy = ctx.enqueue_create_buffer[DType.int32](1)
        e_count = _segments_of_i8(ctx, eflags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, sorter.bsum,
                                  picked.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                  pdummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
        if test and e_count < 2:
            raise Error("ValueError: proportional_hazard_test: at least two events are needed (" + String(e_count)
                + " observed)")
        var orow = surv_new_w(ctx, e_count)
        var otime = surv_new_w(ctx, e_count)
        var ores = surv_new_w(ctx, e_count * p)
        var oscaled = surv_new_w(ctx, e_count * p)
        var ordp = steps.optr()
        if e_count > 0:
            ctx.enqueue_function[k_sch_resid](
                Int32(n), Int32(p), picked.unsafe_ptr(), ordp, steps.group_of.unsafe_ptr(),
                steps.xs.unsafe_ptr(), steps.ts.unsafe_ptr(), abar.unsafe_ptr(), std_d.unsafe_ptr(),
                var_d.unsafe_ptr(), params_d.unsafe_ptr(), wint(e_count), orow.unsafe_ptr(), otime.unsafe_ptr(),
                ores.unsafe_ptr(), oscaled.unsafe_ptr(), Int32(e_count),
                grid_dim=(_grid(e_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
        if test:
            _ph_test_on(ctx, otime, oscaled, e_count, p, transform, nd, td, ed, wd, n, se,
                        there & TV_DIAG_SE, stat_dst, pval_dst)
        ctx.synchronize()
        _ = abar^
        _ = eflags^
        _ = picked^
        _ = pdummy^
        if not test:
            kept.append(orow^)
            kept.append(otime^)
            kept.append(ores^)
            kept.append(oscaled^)
        else:
            _ = orow^
            _ = otime^
            _ = ores^
            _ = oscaled^
        _ = steps^
    elif test:
        raise Error("ValueError: proportional_hazard_test: at least two events are needed (0 observed)")
    _ = xd^
    _ = td^
    _ = ed^
    _ = nd^
    _ = wd^
    _ = mean_d^
    _ = std_d^
    _ = params_d^
    _ = var_d^
    _ = codes^
    _ = sorter^
    return e_count


def _ph_test_on(ctx: DeviceContext, mut otime: DeviceBuffer[DType.uint64], mut oscaled: DeviceBuffer[DType.uint64],
                e_count: Int, p: Int, transform: Int, mut nd: DeviceBuffer[DType.uint64],
                mut td: DeviceBuffer[DType.uint64], mut ed: DeviceBuffer[DType.uint64],
                mut wd: DeviceBuffer[DType.uint64], n: Int, se: Int, se_there: Int, stat_dst: Int, pval_dst: Int) raises:
    """The test over the residuals on the device (`cox_ph_test_host`, step for step): the transform g, the sum of g,
    the terms, their p + 1 column sums, the p statistics down once, their tail probabilities."""
    var g = surv_new_w(ctx, e_count)
    var scratch = Scratch(ctx, chunk_count(e_count) * (p + 1), chunk_count(e_count))
    if transform == COX_PH_IDENTITY:
        ctx.enqueue_copy(dst_buf=g, src_buf=otime)
    elif transform == COX_PH_LOG:
        var bad = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(bad, Int32(0))
        ctx.enqueue_function[k_ph_log](
            otime.unsafe_ptr(), g.unsafe_ptr(), bad.unsafe_ptr(), Int32(e_count),
            grid_dim=(_grid(e_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var got = transfer_download_list[DType.int32](ctx, bad, 1)
        _ = bad^
        if got[0] != 0:
            raise Error("ValueError: proportional_hazard_test: time_transform='log' needs positive event times")
    elif transform == COX_PH_RANK:
        # the stable sort by (time, position) and the unique times' segments (survival/common.mojo `sort_ids`,
        # `segments`), one distinct time per thread
        var esorter = Sorter(ctx, e_count)
        esorter.by_words(ctx, otime.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
        var ubounds = ctx.enqueue_create_buffer[DType.int32](e_count + 1)
        var udummy = ctx.enqueue_create_buffer[DType.int32](1)
        var segs = _segments_of_unique(ctx, esorter, otime, e_count, ubounds, udummy)
        ctx.enqueue_function[k_ph_rank](
            esorter.vals.unsafe_ptr(), ubounds.unsafe_ptr(), g.unsafe_ptr(), Int32(segs),
            grid_dim=(_grid(segs), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        ctx.synchronize()
        _ = ubounds^
        _ = udummy^
        _ = esorter^
    elif transform == COX_PH_KM:
        # the event times sorted (stable, the RANK arm's sort) and their distinct values' segments, one distinct time
        # per thread over the rows, the running product by the shared segmented product scan in ascending time, each
        # event's 1 - S (lane leftovers-a: was the runs of equal times in the residuals' order, strata first)
        var esorter = Sorter(ctx, e_count)
        esorter.by_words(ctx, otime.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
        var starts = ctx.enqueue_create_buffer[DType.int32](e_count + 1)
        var udummy = ctx.enqueue_create_buffer[DType.int32](1)
        var nu = _segments_of_unique(ctx, esorter, otime, e_count, starts, udummy)
        var uniq = surv_new_w(ctx, nu)
        var dd = surv_new_w(ctx, nu)
        var yy = surv_new_w(ctx, nu)
        var ff = surv_new_w(ctx, nu)
        ctx.enqueue_function[k_km_risk](
            otime.unsafe_ptr(), esorter.vals.unsafe_ptr(), starts.unsafe_ptr(), uniq.unsafe_ptr(), nd.unsafe_ptr(),
            td.unsafe_ptr(), ed.unsafe_ptr(), wd.unsafe_ptr(), Int32(n), dd.unsafe_ptr(), yy.unsafe_ptr(),
            ff.unsafe_ptr(), Int32(nu),
            grid_dim=(_grid(nu), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var first = ctx.enqueue_create_buffer[DType.int8](max(nu, 1))
        ctx.enqueue_function[k_first_flag](
            first.unsafe_ptr(), Int32(nu), grid_dim=(_grid(nu), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        dev_seg_scan(ctx, ff.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), nu, 1, 0, 1,
                     first.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch, True)
        ctx.enqueue_function[k_km_out](
            esorter.vals.unsafe_ptr(), starts.unsafe_ptr(), ff.unsafe_ptr(), g.unsafe_ptr(), Int32(nu),
            grid_dim=(_grid(nu), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        ctx.synchronize()
        _ = starts^
        _ = udummy^
        _ = uniq^
        _ = dd^
        _ = yy^
        _ = ff^
        _ = first^
        _ = esorter^
    else:
        raise Error("ValueError: time_transform must be 'rank', 'km', 'identity' or 'log'")
    var gsum = surv_new_w(ctx, 1)
    dev_colsum(ctx, g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), e_count, 1,
               gsum.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch)
    var terms = surv_new_w(ctx, e_count * (p + 1))
    ctx.enqueue_function[k_ph_terms](
        g.unsafe_ptr(), gsum.unsafe_ptr(), Int32(e_count), oscaled.unsafe_ptr(), Int32(p), terms.unsafe_ptr(),
        grid_dim=(_grid(e_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var sums = surv_new_w(ctx, p + 1)
    dev_colsum(ctx, terms.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), e_count, p + 1,
               sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch)
    if p > 0:  # the statistics from the sums and the standard errors, where they lie; then the p tail probabilities
        var se_d = _in_w(ctx, se, p, se_there)
        var stats = surv_new_w(ctx, p)
        ctx.enqueue_function[k_ph_stat](
            sums.unsafe_ptr(), se_d.unsafe_ptr(), wint(e_count), stats.unsafe_ptr(), Int32(p), grid_dim=(_grid(p), 1, 1),
            block_dim=(SURV_TPB, 1, 1),
        )
        surv_down_w(ctx, stats, p, stat_dst)  # (waits)
        _ = se_d^
        _ = stats^
    var so = F64P(unsafe_from_address=stat_dst)
    var po = F64P(unsafe_from_address=pval_dst)
    for j in range(p):  # small-loop(p: the p-value of each covariate)
        po[unsafe_offset=j] = chi2_sf(so[unsafe_offset=j], 1)
    _ = g^
    _ = gsum^
    _ = terms^
    _ = sums^
    _ = scratch^


def _segments_of_unique(ctx: DeviceContext, mut sorter: Sorter, mut times: DeviceBuffer[DType.uint64], n: Int,
                        mut bounds: DeviceBuffer[DType.int32], mut dummy: DeviceBuffer[DType.int32]) raises -> Int:
    """The first sorted position of every unique time (then n) and their count (survival/common.mojo `segments`)."""
    var flags = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var excl = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    ctx.enqueue_function[k_uniq_flags](
        sorter.vals.unsafe_ptr(), times.unsafe_ptr(), Int32(n), flags.unsafe_ptr(), excl.unsafe_ptr(),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var count = _segments(ctx, flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), excl, n, sorter.bsum,
                          bounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                          dummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
    _ = flags^
    _ = excl^
    return count
