# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""add_covariate_to_timeline on the GPU column (lane gpu-gaps, 2026-12-08; the GPU library ran the host code of
survival/cox_tv_long.mojo before). survival/cox_tv_long.mojo `covariate_timeline` on the device, the same bodies over
binary64 words, so the two columns write the same table:

  k_tl_clean      one change row per thread: kept when it holds no NaN, its time plus the delay
                  (`timeline_clean_body`); the kept rows' positions by the shared integer segments
  the subjects    the base ids and the kept change ids sorted on the device (the shared `Sorter`), the unique ids'
                  segments, each row's subject code scattered back (survival/cox_tv.mojo `encode_codes`)
  the orders      the base rows by (subject, start, row) and the kept changes by (subject, delayed time, row): the
                  shared radix sorts (the host's stable sort then `stable_by_code`), one subject range per sorted
                  position (`timeline_range_body`)
  k_tl_count      one subject per thread: its interval count (`timeline_subject_rows`); the integer exclusive scan of
                  the counts (core/fast_radix_sort.mojo `frs_exclusive_scan`) gives each subject's first row
  k_tl_fill       one subject per thread: its intervals (`timeline_subject_fill`, a q-word covariates buffer each)

THE HOST, per call: one upload of the long table and the change table, the counts that size the next buffers (one
word each: the kept changes, the subjects, the intervals), the capacity check, the table down once. No host loop over
rows or subjects. Module state: survival/survival_device.mojo's DeviceContext slot, nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.science_ctx_slots import SURVIVAL_FN_CTX_SLOT
from core.transfer import transfer_download_list
from core.stable_radix_sort import stable_radix_bsum_len
from core.fast_radix_sort import frs_exclusive_scan
from survival.w64 import WP64, IP32, BP8, f2w
from survival.survival_device import (
    Sorter, k_uniq_flags, U32P, SURV_TPB, _dp, _in_w, surv_new_w, surv_down_w, _segments,
    _segments_of_i8,
)
from survival.cox_tv_long import (
    IXP, TL_ADDS, TL_APART, TL_REPLACES, timeline_admit, timeline_clean_body, timeline_range_body, timeline_subject_rows,
    timeline_subject_fill,
)
from survival.cox_tv_diag_device import k_sch_codes


from core.launch_words import launch_tid as _tid


def _grid(total: Int) -> Int:
    return (max(total, 1) + SURV_TPB - 1) // SURV_TPB


def _ix(mut buf: DeviceBuffer[DType.int64]) -> IXP:
    """An int64 device buffer as the bodies' Int words."""
    return buf.unsafe_ptr().unsafe_bitcast[Int]().unsafe_origin_cast[MutAnyOrigin]()


# ================================================================ kernels


def k_tl_clean(q: Int32, cv_id: WP64, cv_time: WP64, cv_values: WP64, delay: UInt64, keep: BP8, shifted: WP64,
               m: Int32):
    var r = _tid()
    if r < Int(m):
        timeline_clean_body(r, Int(q), cv_id, cv_time, cv_values, delay, keep, shifted)


def k_tl_keys(base: WP64, c: Int32, id_col: Int32, cv_id: WP64, kept: IP32, n: Int32, keys: WP64, total: Int32):
    """Key i: the base row's id (i < n), else the (i - n)-th kept change's id."""
    var i = _tid()
    if i >= Int(total):
        return
    if i < Int(n):
        keys[unsafe_offset=i] = base[unsafe_offset=i * Int(c) + Int(id_col)]
    else:
        keys[unsafe_offset=i] = cv_id[unsafe_offset=Int(kept[unsafe_offset=i - Int(n)])]


def k_tl_starts(base: WP64, c: Int32, start_col: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        dst[unsafe_offset=i] = base[unsafe_offset=i * Int(c) + Int(start_col)]


def k_tl_changes(shifted: WP64, kept: IP32, codes: IP32, n: Int32, ctimes: WP64, ccodes: IP32, kept_ix: IXP,
                 mk: Int32):
    """Kept change r's delayed time, subject code and row (the bodies' Int words)."""
    var r = _tid()
    if r < Int(mk):
        var row = Int(kept[unsafe_offset=r])
        ctimes[unsafe_offset=r] = shifted[unsafe_offset=row]
        ccodes[unsafe_offset=r] = codes[unsafe_offset=Int(n) + r]
        kept_ix[unsafe_offset=r] = row


def k_tl_widen(src: U32P, dst: IXP, n: Int32):
    var i = _tid()
    if i < Int(n):
        dst[unsafe_offset=i] = Int(src[unsafe_offset=i])


def k_tl_ranges(order: IXP, codes: IP32, ranges: IXP, n: Int32):
    var i = _tid()
    if i < Int(n):
        timeline_range_body(i, Int(n), order, codes, ranges)


def k_tl_count(bop: IXP, cop: IXP, brp: IXP, crp: IXP, ctp: WP64, kep: IXP, base: WP64, c: Int32, start_col: Int32,
               stop_col: Int32, cv_values: WP64, q: Int32, cumulative: Int32, counts: IP32, excl: IP32, k: Int32):
    var s = _tid()
    if s >= Int(k):
        return
    var rows = timeline_subject_rows(s, bop, cop, brp, crp, ctp, kep, base, Int(c), Int(start_col), Int(stop_col),
                                     cv_values, Int(q), cumulative != 0)
    counts[unsafe_offset=s] = Int32(rows)
    excl[unsafe_offset=s] = Int32(rows)


def k_tl_total(counts: IP32, excl: IP32, k: Int32, total: IP32):
    if _tid() == 0:
        total[unsafe_offset=0] = excl[unsafe_offset=Int(k) - 1] + counts[unsafe_offset=Int(k) - 1]


def k_tl_fill[SHARES: Int](offsets: IP32, bop: IXP, cop: IXP, brp: IXP, crp: IXP, ctp: WP64, kep: IXP, base: WP64, c: Int32,
                          start_col: Int32, stop_col: Int32, event_col: Int32, cv_values: WP64, q: Int32, cumulative: Int32,
                          obp: WP64, ocp: WP64, oep: WP64, current: WP64, names: WP64, k: Int32):
    var s = _tid()
    if s >= Int(k):
        return
    var qq = Int(q)
    timeline_subject_fill[SHARES](s, Int(offsets[unsafe_offset=s]), bop, cop, brp, crp, ctp, kep, base, Int(c), Int(start_col),
                                Int(stop_col), Int(event_col), cv_values, qq, cumulative != 0, obp, ocp, oep,
                                current.unsafe_offset(s * qq), names)


# ================================================================ the call


def covariate_timeline_device(base: Int, n: Int, c: Int, id_col: Int, start_col: Int, stop_col: Int, event_col: Int,
                              cv_id: Int, cv_time: Int, cv_values: Int, m: Int, q: Int, cumulative_sum: Bool,
                              delay: Float64, capacity: Int, base_dst: Int, cov_dst: Int, enum_dst: Int) raises -> Int:
    """survival/cox_tv_long.mojo `covariate_timeline` on the device (module note), the table written into the
    caller's buffers (capacity rows: base_dst capacity x c, cov_dst capacity x q, enum_dst capacity or 0). The
    addresses are the request's float64 buffers. Returns the interval count."""
    var kept = List[DeviceBuffer[DType.uint64]]()
    var rows = covariate_timeline_run(base, n, c, id_col, start_col, stop_col, event_col, cv_id, cv_time, cv_values, m,
                                      q, cumulative_sum, delay, capacity, 0, kept)
    if len(kept) > 0:
        var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
        surv_down_w(ctx, kept[TL_BASE], rows * c, base_dst)
        surv_down_w(ctx, kept[TL_COVARIATES], rows * q, cov_dst)
        if enum_dst != 0:
            surv_down_w(ctx, kept[TL_ENUM], rows, enum_dst)
    return rows


#: the words `covariate_timeline_run` keeps on the device: the base block, the covariates block, the interval numbers
comptime TL_BASE = 0
comptime TL_COVARIATES = 1
comptime TL_ENUM = 2
#: its `there` bits: the request's address slot (survival/cox_tv_entry.mojo) of an input that lies in device memory
comptime TL_THERE_BASE = 1 << 0
comptime TL_THERE_ID = 1 << 1
comptime TL_THERE_TIME = 1 << 2
comptime TL_THERE_VALUES = 1 << 3


def covariate_timeline_run(base: Int, n: Int, c: Int, id_col: Int, start_col: Int, stop_col: Int, event_col: Int,
                           cv_id: Int, cv_time: Int, cv_values: Int, m: Int, q: Int, cumulative_sum: Bool,
                           delay: Float64, capacity: Int, there: Int,
                           mut kept_words: List[DeviceBuffer[DType.uint64]], names: Int = 0, replaces: Bool = False,
                           ) raises -> Int:
    """`covariate_timeline_device` whose table stays on the device: with at least one row `kept_words` takes the three
    buffers TL_* (the run has waited). An input whose TL_THERE_* bit is in `there` is read where it lies. `capacity`
    -1: no bound (the caller sizes its answer from the count). `names`: the host address of
    survival/cox_tv_long.mojo `timeline_names`' c words (THE SUM, or with `replaces` THE REPLACEMENT); 0: nothing is shared.
    The interval count."""
    timeline_admit(c, id_col, start_col, stop_col, event_col, delay)
    if n < 1:
        return 0
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    var bsum = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_bsum_len(n + m + 1), 1))
    var based = _in_w(ctx, base, n * c, there & TL_THERE_BASE)
    # no change rows: one-word buffers of our own (the caller's empty arrays may have no address)
    var idd = _in_w(ctx, cv_id, m, there & TL_THERE_ID) if m > 0 else surv_new_w(ctx, 1)
    var timed = _in_w(ctx, cv_time, m, there & TL_THERE_TIME) if m > 0 else surv_new_w(ctx, 1)
    var valsd = _in_w(ctx, cv_values, m * q, there & TL_THERE_VALUES) if m * q > 0 else surv_new_w(ctx, 1)
    # the kept changes and their delayed times
    var keep = ctx.enqueue_create_buffer[DType.int8](max(m, 1))
    var shifted = surv_new_w(ctx, m)
    var kept = ctx.enqueue_create_buffer[DType.int32](m + 1)
    var dummy = ctx.enqueue_create_buffer[DType.int32](1)
    var mk = 0
    if m > 0:
        ctx.enqueue_function[k_tl_clean](
            Int32(q), idd.unsafe_ptr(), timed.unsafe_ptr(), valsd.unsafe_ptr(), f2w(delay), keep.unsafe_ptr(),
            shifted.unsafe_ptr(), Int32(m), grid_dim=(_grid(m), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        mk = _segments_of_i8(ctx, keep.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), m, bsum,
                             kept.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                             dummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
    # the subjects: the base ids and the kept change ids coded together (ascending id order)
    var nk = n + mk
    var keys = surv_new_w(ctx, nk)
    ctx.enqueue_function[k_tl_keys](
        based.unsafe_ptr(), Int32(c), Int32(id_col), idd.unsafe_ptr(), kept.unsafe_ptr(), Int32(n), keys.unsafe_ptr(),
        Int32(nk), grid_dim=(_grid(nk), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var ksorter = Sorter(ctx, nk)
    ksorter.by_words(ctx, keys.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
    var kflags = ctx.enqueue_create_buffer[DType.int32](nk)
    var kexcl = ctx.enqueue_create_buffer[DType.int32](nk)
    ctx.enqueue_function[k_uniq_flags](
        ksorter.vals.unsafe_ptr(), keys.unsafe_ptr(), Int32(nk), kflags.unsafe_ptr(), kexcl.unsafe_ptr(),
        grid_dim=(_grid(nk), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var kbounds = ctx.enqueue_create_buffer[DType.int32](nk + 1)
    var kowner = ctx.enqueue_create_buffer[DType.int32](nk)
    var k = _segments(ctx, kflags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), kexcl, nk, ksorter.bsum,
                      kbounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                      kowner.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), True)
    var codes = ctx.enqueue_create_buffer[DType.int32](nk)
    ctx.enqueue_function[k_sch_codes](
        ksorter.order(), kowner.unsafe_ptr(), codes.unsafe_ptr(), Int32(nk),
        grid_dim=(_grid(nk), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    # the base rows by (subject, start, row)
    var starts = surv_new_w(ctx, n)
    ctx.enqueue_function[k_tl_starts](
        based.unsafe_ptr(), Int32(c), Int32(start_col), starts.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var bsorter = Sorter(ctx, n)
    bsorter.by_words(ctx, starts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
    bsorter.then_codes(ctx, codes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), k)
    var border = ctx.enqueue_create_buffer[DType.int64](n)
    ctx.enqueue_function[k_tl_widen](
        bsorter.vals.unsafe_ptr(), _ix(border), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    # the kept changes by (subject, delayed time, row)
    var ctimes = surv_new_w(ctx, mk)
    var ccodes = ctx.enqueue_create_buffer[DType.int32](max(mk, 1))
    var kept_ix = ctx.enqueue_create_buffer[DType.int64](max(mk, 1))
    var corder = ctx.enqueue_create_buffer[DType.int64](max(mk, 1))
    var bran = ctx.enqueue_create_buffer[DType.int64](max(2 * k, 2))
    var cran = ctx.enqueue_create_buffer[DType.int64](max(2 * k, 2))
    ctx.enqueue_memset(bran, Int64(-1))
    ctx.enqueue_memset(cran, Int64(-1))
    ctx.enqueue_function[k_tl_ranges](
        _ix(border), codes.unsafe_ptr(), _ix(bran), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    if mk > 0:
        ctx.enqueue_function[k_tl_changes](
            shifted.unsafe_ptr(), kept.unsafe_ptr(), codes.unsafe_ptr(), Int32(n), ctimes.unsafe_ptr(),
            ccodes.unsafe_ptr(), _ix(kept_ix), Int32(mk), grid_dim=(_grid(mk), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var csorter = Sorter(ctx, mk)
        csorter.by_words(ctx, ctimes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
        csorter.then_codes(ctx, ccodes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), k)
        ctx.enqueue_function[k_tl_widen](
            csorter.vals.unsafe_ptr(), _ix(corder), Int32(mk), grid_dim=(_grid(mk), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        ctx.enqueue_function[k_tl_ranges](
            _ix(corder), ccodes.unsafe_ptr(), _ix(cran), Int32(mk), grid_dim=(_grid(mk), 1, 1),
            block_dim=(SURV_TPB, 1, 1),
        )
        ctx.synchronize()
        _ = csorter^
    # pass 1: each subject's interval count, its first row by the integer exclusive scan, the total
    var cum = Int32(1) if cumulative_sum else Int32(0)
    var counts = ctx.enqueue_create_buffer[DType.int32](max(k, 1))
    var offsets = ctx.enqueue_create_buffer[DType.int32](max(k, 1))
    ctx.enqueue_function[k_tl_count](
        _ix(border), _ix(corder), _ix(bran), _ix(cran), ctimes.unsafe_ptr(), _ix(kept_ix), based.unsafe_ptr(),
        Int32(c), Int32(start_col), Int32(stop_col), valsd.unsafe_ptr(), Int32(q), cum, counts.unsafe_ptr(),
        offsets.unsafe_ptr(), Int32(k), grid_dim=(_grid(k), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    frs_exclusive_scan(ctx, offsets, k, bsum)
    var total_d = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_function[k_tl_total](
        counts.unsafe_ptr(), offsets.unsafe_ptr(), Int32(k), total_d.unsafe_ptr(), grid_dim=(1, 1, 1),
        block_dim=(SURV_TPB, 1, 1),
    )
    var got = transfer_download_list[DType.int32](ctx, total_d, 1)
    var rows = Int(got[0])
    if capacity >= 0 and rows > capacity:
        raise Error("RuntimeError: add_covariate_to_timeline: " + String(rows) + " intervals, the output holds "
            + String(capacity))
    # pass 2: the intervals
    var obase = surv_new_w(ctx, rows * c)
    var ocov = surv_new_w(ctx, rows * q)
    var oenum = surv_new_w(ctx, rows)
    var current = surv_new_w(ctx, k * q)
    var named = _in_w(ctx, names, c, 0) if names != 0 else surv_new_w(ctx, 1)
    if names != 0 and replaces:
        ctx.enqueue_function[k_tl_fill[TL_REPLACES]](
            _dp(offsets), _ix(border), _ix(corder), _ix(bran), _ix(cran), _dp(ctimes), _ix(kept_ix), _dp(based), Int32(c),
            Int32(start_col), Int32(stop_col), Int32(event_col), _dp(valsd), Int32(q), cum, _dp(obase), _dp(ocov), _dp(oenum),
            _dp(current), _dp(named), Int32(k), grid_dim=(_grid(k), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
    elif names != 0:
        ctx.enqueue_function[k_tl_fill[TL_ADDS]](
            _dp(offsets), _ix(border), _ix(corder), _ix(bran), _ix(cran), _dp(ctimes), _ix(kept_ix), _dp(based), Int32(c),
            Int32(start_col), Int32(stop_col), Int32(event_col), _dp(valsd), Int32(q), cum, _dp(obase), _dp(ocov), _dp(oenum),
            _dp(current), _dp(named), Int32(k), grid_dim=(_grid(k), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[k_tl_fill[TL_APART]](
            _dp(offsets), _ix(border), _ix(corder), _ix(bran), _ix(cran), _dp(ctimes), _ix(kept_ix), _dp(based), Int32(c),
            Int32(start_col), Int32(stop_col), Int32(event_col), _dp(valsd), Int32(q), cum, _dp(obase), _dp(ocov), _dp(oenum),
            _dp(current), _dp(named), Int32(k), grid_dim=(_grid(k), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
    ctx.synchronize()
    _ = named^
    _ = bsum^
    _ = based^
    _ = idd^
    _ = timed^
    _ = valsd^
    _ = keep^
    _ = shifted^
    _ = kept^
    _ = dummy^
    _ = keys^
    _ = ksorter^
    _ = kflags^
    _ = kexcl^
    _ = kbounds^
    _ = kowner^
    _ = codes^
    _ = starts^
    _ = bsorter^
    _ = border^
    _ = ctimes^
    _ = ccodes^
    _ = kept_ix^
    _ = corder^
    _ = bran^
    _ = cran^
    _ = counts^
    _ = offsets^
    _ = total_d^
    kept_words.append(obase^)
    kept_words.append(ocov^)
    kept_words.append(oenum^)
    _ = current^
    return rows
