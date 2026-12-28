# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The time-varying survival functions' requests on the GPU column, whole (lane w911, 2026-12-25): what the entry did
over rows on the host before a run (the interval check, the strata codes, a path's subjects) is done here on the
device, for a call that was lent an array there: a lent one is read where it lies, a host one beside it uploaded once.
(Calls of host arrays alone keep the host passes: survival/cox_tv_entry_device.mojo `_path_host`, `_concordance_host`.)

  tv_concordance_run    concordance_index_time_varying: k_tv_intervals (survival/cox_tv_entry.mojo
                        `tv_concordance_table`'s check), the strata by the shared sort (`strata_codes_on`), the counts
                        (`cox_tv_concordance_on`)
  tv_path_run           survival_along_path: k_tv_path_flags (survival/cox_tv_diag.mojo `tv_path_bounds`' flags and
                        check), the shared integer segments, k_tv_path_codes (survival/cox_tv_entry.mojo
                        `survival_tv_path_codes`), the walk (`tv_path_on`)
  tv_long_start / _stop to_long_format: a zero fill and a copy
  tv_land               words a run kept on the device to where the entry's answer lives

THE HOST, per call: the refusal words home (one int32 each), the segment count. No loop over rows. A refusal flag is
only ever set to 1, so the threads' order does not matter. No module state.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import dceil_int, dfrom_int
from core.device_lent import LentAnswers, device_answer_end, device_view, device_words_copy
from core.fn_entry_kit import FnResult
from core.member_dtypes import MEMBER_F64
from core.nan_canon import nan_f64
from core.neural_context import process_ctx
from core.science_ctx_slots import SURVIVAL_FN_CTX_SLOT
from core.stable_radix_sort import stable_radix_bsum_len
from core.transfer import transfer_download_list
from survival.cox_tv_device import cox_tv_concordance_on, tv_path_on
from survival.cox_tv_diag_device import strata_codes_on
from survival.survival_device import SURV_TPB, Sorter, _in_w, _segments_of_i8, surv_down_w
from survival.w64 import BP8, IP32, WP64, weq, wlt

#: `tv_concordance_run`'s `there` bits: the request's address slot of an input that lies in device memory
comptime TV_CI_START = 1 << 0
comptime TV_CI_STOP = 1 << 1
comptime TV_CI_EVENT = 1 << 2
comptime TV_CI_SCORES = 1 << 3
comptime TV_CI_LABELS = 1 << 4
#: `tv_path_run`'s own bits (survival/cox_tv_device.mojo TV_PATH_* are the others)
comptime TV_PATH_ID = 1 << 0
comptime TV_PATH_START = 1 << 1
comptime TV_PATH_CODES = 1 << 4


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _grid(total: Int) -> Int:
    return (max(total, 1) + SURV_TPB - 1) // SURV_TPB


@always_inline
def _is_nan(w: UInt64) -> Bool:
    return (w & UInt64(0x7FFFFFFFFFFFFFFF)) > UInt64(0x7FF0000000000000)


def k_tv_intervals(start: WP64, stop: WP64, n: Int32, bad: IP32):
    """One row per thread: 1 in `bad` for an interval that ends before it starts, or holds a NaN."""
    var i = _tid()
    if i >= Int(n):
        return
    if wlt(stop[unsafe_offset=i], start[unsafe_offset=i]) or _is_nan(start[unsafe_offset=i]) or _is_nan(stop[unsafe_offset=i]):
        bad[unsafe_offset=0] = Int32(1)


def k_tv_path_flags(ids: WP64, start: WP64, n: Int32, flags: BP8, bad: IP32):
    """One row per thread: whether it starts a subject; 1 in `bad` for a start below the one before it."""
    var i = _tid()
    if i >= Int(n):
        return
    if i == 0 or not weq(ids[unsafe_offset=i], ids[unsafe_offset=i - 1]):
        flags[unsafe_offset=i] = Int8(1)
        return
    flags[unsafe_offset=i] = Int8(0)
    if wlt(start[unsafe_offset=i], start[unsafe_offset=i - 1]):
        bad[unsafe_offset=0] = Int32(1)


def k_tv_path_codes(src: WP64, k: Int32, n: Int32, codes: IP32, bad: IP32):
    """One row per thread: its stratum code, an integer in 0 .. k-1; 1 in `bad` for any other value."""
    var i = _tid()
    if i >= Int(n):
        return
    var w = src[unsafe_offset=i]
    var size = w & UInt64(0x7FFFFFFFFFFFFFFF)
    codes[unsafe_offset=i] = Int32(0)
    if size == 0:
        return
    # a negative value, one of 2^31 or more, an infinity or a NaN
    if size != w or size >= UInt64(0x41E0000000000000):
        bad[unsafe_offset=0] = Int32(1)
        return
    var c = dceil_int(w)
    if c >= Int(k) or dfrom_int(c) != w:
        bad[unsafe_offset=0] = Int32(1)
        return
    codes[unsafe_offset=i] = Int32(c)


def _no_flag(ctx: DeviceContext) raises -> DeviceBuffer[DType.int32]:
    """A refusal flag, 0."""
    var bad = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(bad, Int32(0))
    return bad^


def tv_concordance_run(start: Int, stop: Int, event: Int, scores: Int, labels: Int, n: Int,
                       there: Int) raises -> Float64:
    """concordance_index_time_varying of n rows (float64 words at the addresses, labels 0: no strata); an input whose
    TV_CI_* bit is in `there` is read where it lies on the device."""
    if n < 1:
        return nan_f64()  # no comparable pair
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    var sd = _in_w(ctx, start, n, there & TV_CI_START)
    var td = _in_w(ctx, stop, n, there & TV_CI_STOP)
    var ed = _in_w(ctx, event, n, there & TV_CI_EVENT)
    var xd = _in_w(ctx, scores, n, there & TV_CI_SCORES)
    var bad = _no_flag(ctx)
    ctx.enqueue_function[k_tv_intervals](
        sd.unsafe_ptr(), td.unsafe_ptr(), Int32(n), bad.unsafe_ptr(), grid_dim=(_grid(n), 1, 1),
        block_dim=(SURV_TPB, 1, 1),
    )
    var found = transfer_download_list[DType.int32](ctx, bad, 1)
    if found[0] != 0:
        raise Error("ValueError: There exist values in the `stop_col` column that are less than the `start_col`"
            + " column (stop < start), or a NaN; each interval must end after it starts.")
    var codes = ctx.enqueue_create_buffer[DType.int32](n if labels != 0 else 1)
    var k = 1
    if labels != 0:
        var ld = _in_w(ctx, labels, n, there & TV_CI_LABELS)
        var sorter = Sorter(ctx, n)
        k = strata_codes_on(ctx, ld, n, sorter, codes)
        _ = ld^
        _ = sorter^
    # the scores are the linear predictor of one covariate, mean 0 and coefficient 1
    var zero = List[Float64](length=1, fill=0.0)
    var one = List[Float64](length=1, fill=1.0)
    var c = cox_tv_concordance_on(ctx, xd, sd, td, ed, codes, k > 1, n, 1, zero, one)
    _ = sd^
    _ = td^
    _ = ed^
    _ = xd^
    _ = bad^
    _ = codes^
    return c


def tv_path_run(ids: Int, start: Int, stop: Int, x: Int, labels: Int, mean: Int, params: Int, base_t: Int, base_h: Int,
                times: Int, r: Int, p: Int, nb: Int, k: Int, nt: Int, there: Int, mut fields: FnResult,
                mut answers: LentAnswers) raises:
    """survival_along_path of r rows into fields 0 (cumulative hazard) and 1 (survival) of the entry's RESULT, each
    subjects x nt; an input whose TV_PATH_* bit is in `there` is read where it lies on the device."""
    if r < 1:
        _ = answers.alloc(fields, 0, [0, nt])
        _ = answers.alloc(fields, 1, [0, nt])
        return
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    var idd = _in_w(ctx, ids, r, there & TV_PATH_ID)
    var sd = _in_w(ctx, start, r, there & TV_PATH_START)
    var flags = ctx.enqueue_create_buffer[DType.int8](r)
    var bad = _no_flag(ctx)
    ctx.enqueue_function[k_tv_path_flags](
        idd.unsafe_ptr(), sd.unsafe_ptr(), Int32(r), flags.unsafe_ptr(), bad.unsafe_ptr(), grid_dim=(_grid(r), 1, 1),
        block_dim=(SURV_TPB, 1, 1),
    )
    var found = transfer_download_list[DType.int32](ctx, bad, 1)
    if found[0] != 0:
        raise Error("ValueError: the path's rows of each subject must be contiguous with ascending start times")
    var codes = ctx.enqueue_create_buffer[DType.int32](r if labels != 0 else 1)
    if labels != 0:
        var ld = _in_w(ctx, labels, r, there & TV_PATH_CODES)
        var wrong = _no_flag(ctx)
        ctx.enqueue_function[k_tv_path_codes](
            ld.unsafe_ptr(), Int32(k), Int32(r), codes.unsafe_ptr(), wrong.unsafe_ptr(), grid_dim=(_grid(r), 1, 1),
            block_dim=(SURV_TPB, 1, 1),
        )
        var refused = transfer_download_list[DType.int32](ctx, wrong, 1)
        if refused[0] != 0:
            raise Error("ValueError: survival_along_path: strata holds the fitted baseline's column of each row,"
                + " an integer in 0 .. " + String(k - 1))
        _ = ld^
        _ = wrong^
    var bsum = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_bsum_len(r + 1), 1))
    var bounds = ctx.enqueue_create_buffer[DType.int32](r + 1)
    var dummy = ctx.enqueue_create_buffer[DType.int32](1)
    var subjects = _segments_of_i8(ctx, flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), r, bsum,
                                   bounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                   dummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
    var cum_dst = answers.alloc(fields, 0, [subjects, nt])
    var surv_dst = answers.alloc(fields, 1, [subjects, nt])
    tv_path_on(ctx, bounds, subjects, sd, stop, x, codes, labels != 0, r, mean, params, p, base_t, base_h, nb, k, times,
               nt, cum_dst, surv_dst, there, answers.there and nt > 0)
    _ = idd^
    _ = sd^
    _ = flags^
    _ = bad^
    _ = codes^
    _ = bsum^
    _ = bounds^
    _ = dummy^


def tv_long_start(n: Int, dst: Int) raises:
    """to_long_format's start column, n >= 1 zeros, at device `dst`. Waits."""
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    var zeros = device_view[DType.uint64](ctx, dst, n)
    ctx.enqueue_memset(zeros, UInt64(0))
    ctx.synchronize()
    _ = zeros^


def tv_long_stop(duration: Int, n: Int, dst: Int, there: Bool) raises:
    """to_long_format's stop column: the n >= 1 durations lent on the device, at device `dst` (`there`) or in the
    caller's host buffer. Waits."""
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    if there:
        device_words_copy(ctx, dst, duration, n, MEMBER_F64)
        return
    var given = device_view[DType.uint64](ctx, duration, n)
    surv_down_w(ctx, given, n, dst)
    _ = given^


def tv_land(mut words: DeviceBuffer[DType.uint64], count: Int, address: Int, there: Bool) raises:
    """`count` words a run kept on the device to `address`: into the answer's device memory, published (`there`), or
    home to a host buffer. Waits."""
    if count < 1:
        return
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    if not there:
        surv_down_w(ctx, words, count, address)
        return
    var to = device_view[DType.uint64](ctx, address, count)
    var part = words.create_sub_buffer[DType.uint64](0, count)
    ctx.enqueue_copy(dst_buf=to, src_buf=part)
    device_answer_end(ctx, address, count, MEMBER_F64)
    _ = to^
    _ = part^
