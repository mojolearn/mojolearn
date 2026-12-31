# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The Cox model and the survival metrics on the device (lane survival-3, 2026-11-29). The arithmetic is the bodies
of survival/cox.mojo, survival/metrics.mojo and survival/scan.mojo over binary64 words (survival/w64.mojo); the host
column is survival/run.mojo, step for step, so the two columns write the same words.

ONE UPLOAD, ONE DOWNLOAD PER RESULT. The admitted inputs go up once per call; every n-sized step runs on the device:
  orders          LSD radix sorts of the binary64 keys (core/stable_radix_sort.mojo: the low then the high 32 bits of
                  the order-preserving key, then the stratum or the event flag), integer work only, so the order is
                  the host's unique (key, row index) order
  segments        flags, the integer exclusive scan (core/fast_radix_sort.mojo `frs_exclusive_scan`), the starts
  scans and sums  one (chunk, column) per thread, then one column per thread (survival/scan.mojo's tree order)
  Cox             one row per thread for the terms, risk, residuals, gathers; one tie group per thread for the
                  group terms, risk sums and baseline cells
  metrics         one element per thread per merge-sort tree level; one subject (or subject and time) per thread for
                  the rank counts, weights and Brier terms; one unique time per thread for the curve factors
THE HOST, per call: the driver loops (Newton iterations, tree levels, the evaluation times of a time-dependent risk);
the p x p algebra of an iteration (it downloads the m = 1 + p + p(p+1)/2 step sums and uploads the p coefficients:
the documented final step of an iteration, survival/cox.mojo); the p-sized moments' check; the segment counts that
size the next buffers (one word each); the scalar finish of a metric. No host loop over rows, groups or times.

Module state: the process contexts of `SURV_DEVCTX_SLOT` and SURVIVAL_FN_CTX_SLOT (one per tier), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import bitcast
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr, transfer_download_list
from core.stable_radix_sort import (
    stable_radix_sort_pairs_u32, stable_radix_counts_len, stable_radix_bsum_len, key_bits_for,
)
from core.core_devctx_slot import CORE_DEVCTX_SLOT
from core.science_ctx_slots import SURVIVAL_FN_CTX_SLOT
from core.session_queue import on_session_queue
from core.device_lent import device_view
from core.fold_x_device import fold_x_fill
from core.fast_radix_sort import frs_exclusive_scan
from survival.common import F64P
from survival.w64 import WP64, IP32, BP8, W_ZERO, W_ONE, wkey, weq, wgt, wneg, wp, bp, wint
from survival.scan import (
    SURV_CHUNK, SCAN_TREE_MAX, ScanTree, chunk_count, scan_local_body, scan_apply_body, colsum_local_body,
)
from survival.cox import (
    CoxStep, CoxSteps, CoxNewton, CoxOptions, cox_newton, cox_step_from_sums, cox_m, cox_width, tri_count,
    cox_square_body, cox_mean_body, cox_std_body, cox_gather_body, cox_flags_body, cox_inverse_body,
    cox_entry_place_body, cox_entry_bound_body, cox_terms_body, cox_entry_copy_body, cox_group_body,
    cox_group_count_body, cox_tie_any_body, cox_tie_term_body, cox_group_split_body, COX_EFRON,
    cox_risk_terms_body, cox_risk_take_body, cox_resid_fill_body, cox_entry_c_body, cox_resid_body,
    cox_cluster_gather_body, cox_cluster_take_body, cox_outer_body, cox_cells_body, cox_exp_neg_body,
    cox_eta_back_body, cox_predict_body, cox_predict_at_body, cox_lrow_fill_body, cox_lrow_hazard_body,
    cox_lrow_resid_body,
)
from survival.metrics import (
    PC_WORDS, tree_levels, tree_leaf_body, tree_place_body, sorted_take_body, pair_row_body, auc_cell_body,
    auc_finish_body, step_factor_body, ipcw_body, g_at_body, brier_row_body, mean_body, trapezoid_term_body,
    auc_mean_term_body, pair_row_seg_body,
)
from survival.common import scan_chunks, canon_nan
from survival.logrank import LR_PETO, LR_FLEMING_HARRINGTON
from survival.logrank_bodies import (
    lr_prep_body, lr_count_body, lr_risk_part_body, lr_risk_offsets_body, lr_risk_body, lr_totals_body,
    lr_peto_part_body, lr_peto_offsets_body, lr_peto_scan_body, lr_fh_plain_body, lr_fh_count_part_body,
    lr_fh_removed_body, lr_fh_log_terms_body, lr_fh_offsets_body, lr_fh_scan_body, lr_factors_body, lr_z_part_body,
    lr_z_total_body, lr_v_part_body, lr_v_total_body,
)
from survival.device_words import surv_down_w, surv_new_i as _new_i, surv_new_w, surv_up_i, surv_up_w
from survival.km_device import km_fit_device, km_at_device
from survival.run import (
    KmFitRequest, KmAtRequest, RUN_KM_FIT, RUN_KM_AT,
    LogrankRequest, RUN_LOGRANK, LR_THERE_DUR, LR_THERE_EV, LR_THERE_WT, LR_THERE_DUR_B, LR_THERE_EV_B, LR_THERE_WT_B,
    LR_THERE_CODES, CodesRequest, RUN_CODES,
    ScanRequest, RUN_SCAN, SCAN_WORDS, SCAN_NOT_FINITE, SCAN_NOT_BINARY, SCAN_NOT_POSITIVE, SCAN_CENSORED_AT,
    SCAN_NOT_RISING, SCAN_RISING, SCAN_NOT_WHOLE, SCAN_WHOLE, MR_THERE_T, MR_THERE_E, MR_THERE_RISK, MR_THERE_TRAIN_T, MR_THERE_TRAIN_E, MR_THERE_TIMES,
    CoxFitRequest, CoxPredictRequest, MetricRequest, WordReader, RUN_COX_FIT, RUN_COX_PREDICT, RUN_PAIRS, RUN_AUC,
    RUN_BRIER, COX_OUT_LL_NULL, COX_OUT_CINDEX, COX_OUT_EVENTS, COX_OUT_TIMES, check_moments, check_slot_means, naive_variance,
    unpack_triangle, publish_fit, fp, RUN_COX_FIT_MANY, COX_OUT_FAILED, COX_OUT_TV_CINDEX,
)
from survival.cox_tv_device import cox_tv_concordance_on
from survival.cox_tv_formula import (
    TvTableP, tv_factor_cell_body, tv_check_body, tv_formula_refuse, TV_FACTOR_WORDS, TV_FACTOR_COLUMN,
    TV_FACTOR_POWER, TV_FACTOR_LEVEL, TV_FACTOR_LOG, TV_FACTOR_EXP, TV_FACTOR_SQRT,
)

#: Threads per block of every launch.
comptime SURV_TPB = 256

#: The estimators' runs' process context: the core's (core/core_devctx_slot.mojo; lane w911 deleted the family's own slot,
#: "MojolearnXSurvivalContext*V1"). They read no array lent on the device. The functions' runs, which do, are on
#: core/science_ctx_slots.mojo SURVIVAL_FN_CTX_SLOT, the session's queue (core/session_queue.mojo; lane w928)
comptime SURV_DEVCTX_SLOT = CORE_DEVCTX_SLOT

comptime U32P = MutPointer[UInt32, MutAnyOrigin]


from core.launch_words import launch_tid as _tid


def _grid(total: Int) -> Int:
    return (total + SURV_TPB - 1) // SURV_TPB


# ================================================================ kernels: scans and sums (survival/scan.mojo)


def k_scan_local(a: WP64, n: Int32, width: Int32, c0: Int32, cols: Int32, starts: BP8, tails: WP64, has: BP8,
                 mul: Int32):
    var u = _tid()
    var nc = Int(cols)
    if u >= chunk_count(Int(n)) * nc:
        return
    var c = u // nc
    var j = u - c * nc
    if mul != 0:
        scan_local_body[True](a, Int(n), Int(width), Int(c0), nc, starts, tails, has, c, j, j + 1)
    else:
        scan_local_body[False](a, Int(n), Int(width), Int(c0), nc, starts, tails, has, c, j, j + 1)


# lane devices-gaps-b (2026-11-29): `k_scan_carry` (one thread per column folding every chunk's tail in turn) is
# gone: the tails are scanned as the level above (`dev_seg_scan`), a tree of chunk scans.


def k_scan_apply(a: WP64, n: Int32, width: Int32, c0: Int32, cols: Int32, starts: BP8, carry: WP64, mul: Int32):
    var u = _tid()
    var nc = Int(cols)
    if u >= chunk_count(Int(n)) * nc:
        return
    var c = u // nc
    var j = u - c * nc
    if mul != 0:
        scan_apply_body[True](a, Int(n), Int(width), Int(c0), nc, starts, carry, c, j, j + 1)
    else:
        scan_apply_body[False](a, Int(n), Int(width), Int(c0), nc, starts, carry, c, j, j + 1)


def k_colsum_local(a: WP64, n: Int32, width: Int32, part: WP64):
    var u = _tid()
    var w = Int(width)
    if u >= chunk_count(Int(n)) * w:
        return
    var c = u // w
    var j = u - c * w
    colsum_local_body(a, Int(n), w, part, c, j, j + 1)


# `k_colsum_total` (one thread per column over every chunk partial) is gone too: the partials are summed as the
# level above (`dev_colsum`), the same tree (lane devices-gaps-b).


struct Scratch(Movable):
    """The scans' and sums' work words, sized once for the largest use of a call (never per iteration): every level
    of a scan's tree (survival/scan.mojo `ScanTree`) for any use of at most `max_chunks_cols` chunk-column words and
    `max_chunks` chunks. Levels above the data add at most half the first level again (a level above one chunk has at
    least two chunks below it), so twice the first level holds the tree."""
    var tails: DeviceBuffer[DType.uint64]
    var has: DeviceBuffer[DType.int8]
    var part: DeviceBuffer[DType.uint64]
    var tail_cap: Int
    var flag_cap: Int

    def __init__(out self, ctx: DeviceContext, max_chunks_cols: Int, max_chunks: Int) raises:
        self.tail_cap = max(2 * max_chunks_cols, 1)
        self.flag_cap = max(2 * max_chunks + SCAN_TREE_MAX, 1)
        self.tails = ctx.enqueue_create_buffer[DType.uint64](self.tail_cap)
        self.has = ctx.enqueue_create_buffer[DType.int8](self.flag_cap)
        self.part = ctx.enqueue_create_buffer[DType.uint64](self.tail_cap)


def dev_seg_scan(ctx: DeviceContext, a: WP64, n: Int, width: Int, c0: Int, c1: Int, starts: BP8,
                 mut s: Scratch, mul: Bool) raises:
    """survival/scan.mojo `seg_scan_words` on the device: phase 1 up the tree (level 0 the data, level k the tails of
    level k - 1, restarting at its chunks' start flags), phase 3 down it (each level's carry the scanned level
    above), one (chunk, column) per thread at every level. No read-back, no host step."""
    var cols = c1 - c0
    if n < 1 or cols < 1:
        return
    var tree = ScanTree(n, cols)
    if tree.words() > s.tail_cap or tree.flags() > s.flag_cap:
        raise Error("survival scan: the scratch does not hold this scan's tree (internal)")
    var m = Int32(1) if mul else Int32(0)
    var tb = Int(s.tails.unsafe_ptr())
    var hb = Int(s.has.unsafe_ptr())
    # No clear of `s.has` here: every level's local pass writes each of its chunks' flags (0 or 1) before the level
    # above reads them (survival/scan.mojo `scan_local_body`), so the memset launch per scan is gone (perf-audit-12).
    for k in range(tree.depth):  # driver-loop: over the tree's levels, bottom up (at most four below 2^31 rows)
        var rows = tree.rows[k]
        var t = wp(tb + 8 * tree.t_off[k])
        var h = bp(hb + tree.h_off[k])
        if k == 0:
            ctx.enqueue_function[k_scan_local](
                a, Int32(n), Int32(width), Int32(c0), Int32(cols), starts, t, h, m,
                grid_dim=(_grid(chunk_count(n) * cols), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[k_scan_local](
                wp(tb + 8 * tree.t_off[k - 1]), Int32(rows), Int32(cols), Int32(0), Int32(cols),
                bp(hb + tree.h_off[k - 1]), t, h, m,
                grid_dim=(_grid(chunk_count(rows) * cols), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
    var k = tree.depth - 1
    while k >= 1:  # driver-loop: over the tree's levels, top down
        var carry = wp(tb + 8 * tree.t_off[k - 1])
        if k == 1:
            ctx.enqueue_function[k_scan_apply](
                a, Int32(n), Int32(width), Int32(c0), Int32(cols), starts, carry, m,
                grid_dim=(_grid(chunk_count(n) * cols), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
        else:
            var rows = tree.rows[k - 1]
            ctx.enqueue_function[k_scan_apply](
                wp(tb + 8 * tree.t_off[k - 2]), Int32(rows), Int32(cols), Int32(0), Int32(cols),
                bp(hb + tree.h_off[k - 2]), carry, m,
                grid_dim=(_grid(chunk_count(rows) * cols), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
        k -= 1


def dev_colsum(ctx: DeviceContext, a: WP64, n: Int, width: Int, dst: WP64, mut s: Scratch) raises:
    """survival/scan.mojo `fixed_column_sums` on the device: chunk partials, then the partials' own chunk partials,
    level above level; the top level (one chunk) writes `dst`."""
    if width < 1:
        return
    var chunks = chunk_count(n)
    if chunks < 1:
        ctx.enqueue_function[k_fill_w](
            dst, Int32(width), W_ZERO, grid_dim=(_grid(width), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        return
    var tree = ScanTree(n, width)
    if tree.t_off[tree.depth - 1] > s.tail_cap:
        raise Error("survival sum: the scratch does not hold this sum's tree (internal)")
    var pb = Int(s.part.unsafe_ptr())
    var src = a
    for k in range(tree.depth):  # driver-loop: over the tree's levels, bottom up
        var rows = tree.rows[k]
        var pp = dst if k == tree.depth - 1 else wp(pb + 8 * tree.t_off[k])
        ctx.enqueue_function[k_colsum_local](
            src, Int32(rows), Int32(width), pp,
            grid_dim=(_grid(chunk_count(rows) * width), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        src = pp


# ================================================================ kernels: orders and segments


def k_fill_w(dst: WP64, count: Int32, value: UInt64):
    var i = _tid()
    if i < Int(count):
        dst[unsafe_offset=i] = value


def k_keys(src: WP64, n: Int32, descending: Int32, lo: U32P, hi: U32P, vals: U32P):
    """The order-preserving key of word i (complemented for a descending order), as its low and high halves, and
    the identity value."""
    var i = _tid()
    if i >= Int(n):
        return
    var key = wkey(src[unsafe_offset=i])
    if descending != 0:
        key = ~key
    lo[unsafe_offset=i] = UInt32(key & UInt64(0xFFFFFFFF))
    hi[unsafe_offset=i] = UInt32(key >> 32)
    vals[unsafe_offset=i] = UInt32(i)


def k_flag_key(e: WP64, n: Int32, dst: U32P, vals: U32P):
    """The subjects' first key: 0 for an observed event, 1 for a censoring (events first at a tied time)."""
    var i = _tid()
    if i >= Int(n):
        return
    dst[unsafe_offset=i] = UInt32(0) if not weq(e[unsafe_offset=i], W_ZERO) else UInt32(1)
    vals[unsafe_offset=i] = UInt32(i)


def k_gather_u32(dst: U32P, src: U32P, idx: U32P, n: Int32):
    """dst[q] = src[idx[q]]: the next key of an LSD sort, in the current order."""
    var q = _tid()
    if q < Int(n):
        dst[unsafe_offset=q] = src[unsafe_offset=Int(idx[unsafe_offset=q])]


def k_codes_u32(dst: U32P, codes: IP32, idx: U32P, n: Int32):
    var q = _tid()
    if q < Int(n):
        dst[unsafe_offset=q] = UInt32(codes[unsafe_offset=Int(idx[unsafe_offset=q])])


def k_flags_i32(src: BP8, dst: IP32, copy: IP32, n: Int32):
    """An Int8 start flag as Int32 words, twice (the flags kept, and the words the exclusive scan overwrites)."""
    var r = _tid()
    if r < Int(n):
        var v = Int32(1) if src[unsafe_offset=r] != 0 else Int32(0)
        dst[unsafe_offset=r] = v
        copy[unsafe_offset=r] = v


def k_uniq_flags(ids: U32P, t: WP64, n: Int32, flags: IP32, copy: IP32):
    """Whether sorted position q starts a new value (the unique times)."""
    var q = _tid()
    if q >= Int(n):
        return
    var v = Int32(1) if (q == 0 or not weq(t[unsafe_offset=Int(ids[unsafe_offset=q])], t[unsafe_offset=Int(ids[unsafe_offset=q - 1])])) else Int32(0)
    flags[unsafe_offset=q] = v
    copy[unsafe_offset=q] = v


def k_starts(excl: IP32, flags: IP32, n: Int32, bounds: IP32, owner: IP32, has_owner: Int32, count: IP32):
    """The start of every segment (then n), each row's segment when asked, and the segment count (integers: the
    host's `flag_starts` and owners exactly)."""
    var r = _tid()
    var nn = Int(n)
    if r >= nn:
        return
    var seg = Int(excl[unsafe_offset=r]) + Int(flags[unsafe_offset=r]) - 1
    if has_owner != 0:
        owner[unsafe_offset=r] = Int32(seg)
    if flags[unsafe_offset=r] != 0:
        bounds[unsafe_offset=seg] = Int32(r)
    if r == nn - 1:
        bounds[unsafe_offset=seg + 1] = Int32(nn)
        count[unsafe_offset=0] = Int32(seg + 1)


struct Sorter(Movable):
    """The LSD radix sort's buffers for one call (n pairs)."""
    var n: Int
    var keys: DeviceBuffer[DType.uint32]
    var vals: DeviceBuffer[DType.uint32]
    var lo: DeviceBuffer[DType.uint32]
    var hi: DeviceBuffer[DType.uint32]
    var tk: DeviceBuffer[DType.uint32]
    var tv: DeviceBuffer[DType.uint32]
    var counts: DeviceBuffer[DType.int32]
    var bsum: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext, n: Int) raises:
        self.n = n
        var m = max(n, 1)
        self.keys = ctx.enqueue_create_buffer[DType.uint32](m)
        self.vals = ctx.enqueue_create_buffer[DType.uint32](m)
        self.lo = ctx.enqueue_create_buffer[DType.uint32](m)
        self.hi = ctx.enqueue_create_buffer[DType.uint32](m)
        self.tk = ctx.enqueue_create_buffer[DType.uint32](m)
        self.tv = ctx.enqueue_create_buffer[DType.uint32](m)
        self.counts = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_counts_len(n), 1))
        self.bsum = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_bsum_len(n), 1))

    def _pass(mut self, ctx: DeviceContext, key_bits: Int) raises:
        stable_radix_sort_pairs_u32(ctx, self.n, key_bits, self.keys, self.vals, self.tk, self.tv, self.counts,
                                    self.bsum)

    def _gather_pass(mut self, ctx: DeviceContext, src_is_hi: Bool) raises:
        """Sort by the low or high half of the words' keys, in the current order."""
        var src = self.hi.unsafe_ptr() if src_is_hi else self.lo.unsafe_ptr()
        ctx.enqueue_function[k_gather_u32](
            self.keys.unsafe_ptr(), src, self.vals.unsafe_ptr(), Int32(self.n),
            grid_dim=(_grid(self.n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        self._pass(ctx, 32)

    def by_words(mut self, ctx: DeviceContext, src: WP64, descending: Bool) raises:
        """The order of n words by (value, index), ascending or descending in value."""
        ctx.enqueue_function[k_keys](
            src, Int32(self.n), Int32(1) if descending else Int32(0), self.lo.unsafe_ptr(), self.hi.unsafe_ptr(),
            self.vals.unsafe_ptr(), grid_dim=(_grid(self.n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        self._gather_pass(ctx, False)
        self._gather_pass(ctx, True)

    def then_codes(mut self, ctx: DeviceContext, codes: IP32, k: Int) raises:
        """Stably by the codes (most significant), in the current order."""
        ctx.enqueue_function[k_codes_u32](
            self.keys.unsafe_ptr(), codes, self.vals.unsafe_ptr(), Int32(self.n),
            grid_dim=(_grid(self.n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        self._pass(ctx, max(key_bits_for(k - 1), 1))

    def by_time_events_first(mut self, ctx: DeviceContext, t: WP64, e: WP64) raises:
        """The subjects by (time, events before censorings, index): the flag first, then the time's halves."""
        ctx.enqueue_function[k_keys](
            t, Int32(self.n), Int32(0), self.lo.unsafe_ptr(), self.hi.unsafe_ptr(), self.vals.unsafe_ptr(),
            grid_dim=(_grid(self.n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        ctx.enqueue_function[k_flag_key](
            e, Int32(self.n), self.keys.unsafe_ptr(), self.vals.unsafe_ptr(),
            grid_dim=(_grid(self.n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        self._pass(ctx, 1)
        self._gather_pass(ctx, False)
        self._gather_pass(ctx, True)

    def order(mut self) -> IP32:
        """The sorted row indices as Int32 words (every index is below 2^31)."""
        return self.vals.unsafe_ptr().unsafe_bitcast[Int32]().unsafe_origin_cast[MutAnyOrigin]()


def _segments(ctx: DeviceContext, flags: IP32, mut excl: DeviceBuffer[DType.int32], n: Int,
              mut bsum: DeviceBuffer[DType.int32], bounds: IP32, owner: IP32, want_owner: Bool) raises -> Int:
    """The starts of a flagged sequence into `bounds` (n + 1 words: the starts, then n), each row's segment into
    `owner` when asked; returns the segment count (one word read: the size of the next buffers)."""
    frs_exclusive_scan(ctx, excl, n, bsum)
    var cnt = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_function[k_starts](
        excl.unsafe_ptr(), flags, Int32(n), bounds, owner, Int32(1) if want_owner else Int32(0), cnt.unsafe_ptr(),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var got = transfer_download_list[DType.int32](ctx, cnt, 1)
    _ = cnt^
    return Int(got[0])


def _segments_of_i8(ctx: DeviceContext, flags: BP8, n: Int, mut bsum: DeviceBuffer[DType.int32], bounds: IP32,
                    owner: IP32, want_owner: Bool) raises -> Int:
    var f32 = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var ex = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    ctx.enqueue_function[k_flags_i32](
        flags, f32.unsafe_ptr(), ex.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var count = _segments(ctx, f32.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), ex, n, bsum, bounds, owner,
                          want_owner)
    _ = f32^
    _ = ex^
    return count


def _unique_segments(ctx: DeviceContext, ids: U32P, t: WP64, n: Int, mut bsum: DeviceBuffer[DType.int32],
                     bounds: IP32, dummy: IP32) raises -> Int:
    """The first sorted position of every unique value (survival/common.mojo `segments`), then n; their count."""
    var f32 = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var ex = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    ctx.enqueue_function[k_uniq_flags](
        ids, t, Int32(n), f32.unsafe_ptr(), ex.unsafe_ptr(), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var count = _segments(ctx, f32.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), ex, n, bsum, bounds, dummy, False)
    _ = f32^
    _ = ex^
    return count


# ================================================================ transfers


def _in_w(ctx: DeviceContext, addr: Int, n: Int, there: Int) raises -> DeviceBuffer[DType.uint64]:
    """An input of a request that a function may be lent on the device (`there` nonzero: lane w911; survival/run.mojo's
    MR_THERE_* and LR_THERE_*): its words where they lie (core/device_lent.mojo's view; the caller's owner outlives the
    run), else the one upload."""
    if there != 0 and n > 0:
        return device_view[DType.uint64](ctx, addr, n)
    return surv_up_w(ctx, addr, n)


@always_inline
def _dp[dt: DType](buf: DeviceBuffer[dt]) -> MutPointer[Scalar[dt], MutAnyOrigin]:
    """A device buffer as a kernel's argument: the one place a launch written since lane w988 takes a pointer. The caller
    holds the buffer past its own wait (tools/pointer_lifetime_lint.py follows the name)."""
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def surv_up_list(ctx: DeviceContext, values: List[Float64]) raises -> DeviceBuffer[DType.uint64]:
    """A host list's words in a new device buffer; waits."""
    var there = surv_up_w(ctx, Int(values.unsafe_ptr()), len(values))
    _ = len(values)
    return there^


def surv_down_list(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], mut values: List[Float64]) raises:
    """The first len(values) words of `buf` into the list; waits."""
    surv_down_w(ctx, buf, len(values), Int(values.unsafe_ptr()))
    _ = len(values)


def _new_b(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.int8]:
    return ctx.enqueue_create_buffer[DType.int8](max(n, 1))


# ================================================================ kernels: the Cox model (survival/cox.mojo)


def k_cox_square(x: WP64, mean: WP64, dev: WP64, n: Int32, p: Int32):
    var i = _tid()
    if i < Int(n):
        cox_square_body(i, x, mean, dev, Int(p))


def k_cox_moment(sums: WP64, p: Int32, n: Int32, is_std: Int32):
    var j = _tid()
    if j >= Int(p):
        return
    if is_std != 0:
        cox_std_body(j, sums, Int(n))
    else:
        cox_mean_body(j, sums, Int(n))


def k_cox_gather(order: IP32, x: WP64, t: WP64, e: WP64, w: WP64, codes: IP32, has_strata: Int32, ent: WP64,
                 has_entry: Int32, mean: WP64, std: WP64, p: Int32, xs: WP64, ts: WP64, es: WP64, ws: WP64,
                 st: IP32, ens: WP64, n: Int32):
    var r = _tid()
    if r < Int(n):
        cox_gather_body(r, order, x, t, e, w, codes, has_strata != 0, ent, has_entry != 0, mean, std, Int(p), xs, ts,
                        es, ws, st, ens)


def k_cox_flags(ts: WP64, st: IP32, gstart: BP8, sstart: BP8, n: Int32):
    var r = _tid()
    if r < Int(n):
        cox_flags_body(r, ts, st, gstart, sstart)


def k_cox_inverse(order: IP32, inv: IP32, n: Int32):
    var r = _tid()
    if r < Int(n):
        cox_inverse_body(r, order, inv)


def k_cox_entry_place(eorder: IP32, inv: IP32, ent: WP64, epos: IP32, een: WP64, n: Int32):
    var q = _tid()
    if q < Int(n):
        cox_entry_place_body(q, eorder, inv, ent, epos, een)


def k_cox_entry_bound(groups: IP32, ts: WP64, st: IP32, een: WP64, sb: IP32, bq: IP32, g_count: Int32):
    var g = _tid()
    if g < Int(g_count):
        cox_entry_bound_body(g, groups, ts, st, een, sb, bq)


def k_cox_terms(xs: WP64, beta: WP64, ws: WP64, es: WP64, eta: WP64, a: WP64, p: Int32, n: Int32):
    var r = _tid()
    if r < Int(n):
        var pp = Int(p)
        cox_terms_body(r, xs, beta, ws, es, eta, a, pp, cox_m(pp), cox_width(pp))


def k_cox_entry_copy(epos: IP32, a: WP64, width: Int32, ea: WP64, ecols: Int32, n: Int32):
    var q = _tid()
    if q < Int(n):
        cox_entry_copy_body(q, epos, a, Int(width), ea, Int(ecols))


def k_cox_group_count(groups: IP32, es: WP64, gcount: IP32, g_count: Int32):
    var g = _tid()
    if g < Int(g_count):
        cox_group_count_body(g, groups, es, gcount)


def k_cox_group(groups: IP32, gcount: IP32, a: WP64, ea: WP64, bq: IP32, qp: WP64, p: Int32, ties: Int32,
                g_count: Int32, entry: Int32):
    var g = _tid()
    if g >= Int(g_count):
        return
    var pp = Int(p)
    if entry != 0:
        cox_group_body[True](g, groups, gcount, a, ea, bq, qp, cox_width(pp), cox_m(pp), pp, Int(ties))
    else:
        cox_group_body[False](g, groups, gcount, a, ea, bq, qp, cox_width(pp), cox_m(pp), pp, Int(ties))


def k_cox_tie_any(gcount: IP32, flag: IP32, g_count: Int32):
    """Lane ref-gaps-1: the fit's large-tie flag (survival/cox.mojo `cox_tie_any_body`), once per fit."""
    var g = _tid()
    if g < Int(g_count):
        cox_tie_any_body(g, gcount, flag)


def k_cox_tie_term(gop: IP32, groups: IP32, gcount: IP32, a: WP64, ea: WP64, bq: IP32, tp: WP64, p: Int32,
                   n: Int32, entry: Int32):
    """Lane ref-gaps-1: one row per thread, the large tie groups' Efron terms (`cox_tie_term_body`)."""
    var r = _tid()
    if r >= Int(n):
        return
    var pp = Int(p)
    if entry != 0:
        cox_tie_term_body[True](r, gop, groups, gcount, a, ea, bq, tp, cox_width(pp), cox_m(pp), pp)
    else:
        cox_tie_term_body[False](r, gop, groups, gcount, a, ea, bq, tp, cox_width(pp), cox_m(pp), pp)


def k_cox_group_split(groups: IP32, gcount: IP32, a: WP64, ea: WP64, bq: IP32, qp: WP64, tsum: WP64, p: Int32,
                      ties: Int32, g_count: Int32, entry: Int32):
    """Lane ref-gaps-1: `k_cox_group` of a fit with a large tie group (`cox_group_split_body`)."""
    var g = _tid()
    if g >= Int(g_count):
        return
    var pp = Int(p)
    if entry != 0:
        cox_group_split_body[True](g, groups, gcount, a, ea, bq, qp, tsum, cox_width(pp), cox_m(pp), pp, Int(ties))
    else:
        cox_group_split_body[False](g, groups, gcount, a, ea, bq, qp, tsum, cox_width(pp), cox_m(pp), pp, Int(ties))


def k_cox_risk_terms(xs: WP64, beta: WP64, ws: WP64, es: WP64, eta: WP64, a: WP64, p: Int32, n: Int32):
    var r = _tid()
    if r < Int(n):
        cox_risk_terms_body(r, xs, beta, ws, es, eta, a, Int(p))


def k_cox_risk_take(groups: IP32, a: WP64, ea: WP64, bq: IP32, st: IP32, ts: WP64, p: Int32, ost: IP32,
                    otime: WP64, odw: WP64, or0: WP64, or1: WP64, g_count: Int32, entry: Int32):
    var g = _tid()
    if g >= Int(g_count):
        return
    if entry != 0:
        cox_risk_take_body[True](g, groups, a, ea, bq, st, ts, Int(p), ost, otime, odw, or0, or1)
    else:
        cox_risk_take_body[False](g, groups, a, ea, bq, st, ts, Int(p), ost, otime, odw, or0, or1)


def k_cox_resid_fill(g_count: Int32, p: Int32, rp: WP64, fp_: BP8, osp: IP32, odp: WP64, o0: WP64, o1: WP64):
    var gg = _tid()
    if gg < Int(g_count):
        cox_resid_fill_body(gg, Int(g_count), Int(p), rp, fp_, osp, odp, o0, o1)


def k_cox_entry_c(st: IP32, sb: IP32, gop: IP32, gtime: WP64, ens: WP64, g_count: Int32, ce: IP32, n: Int32):
    var r = _tid()
    if r < Int(n):
        cox_entry_c_body(r, st, sb, gop, gtime, ens, Int(g_count), ce)


def k_cox_resid(order: IP32, gop: IP32, xs: WP64, es: WP64, ws: WP64, eta: WP64, rp: WP64, o0: WP64, o1: WP64,
                ce: IP32, resp: WP64, g_count: Int32, p: Int32, n: Int32):
    """The tie-grouped residuals of a fit WITH entry times (lane SFIX2: a fit without them takes the row form,
    k_cox_lrow_*)."""
    var r = _tid()
    if r < Int(n):
        cox_resid_body[True](r, order, gop, xs, es, ws, eta, rp, o0, o1, ce, resp, Int(g_count), Int(p))


# lane SFIX2: lifelines' row form of the score residuals (survival/cox.mojo THE ROW FORM OF THE SCORE RESIDUALS)


def k_cox_inverse_u32(order: IP32, vals: U32P, n: Int32):
    """vals[order[r]] = r: the sorted positions in the caller's row order (the sorter's start order)."""
    var r = _tid()
    if r < Int(n):
        vals[unsafe_offset=Int(order[unsafe_offset=r])] = UInt32(r)


def k_cox_event_key_u32(dst: U32P, es: WP64, idx: U32P, n: Int32):
    """The event flag of the q-th position of the current order (0 censoring, 1 event: censorings first)."""
    var q = _tid()
    if q < Int(n):
        dst[unsafe_offset=q] = UInt32(0) if weq(es[unsafe_offset=Int(idx[unsafe_offset=q])], W_ZERO) else UInt32(1)


def k_word_halves(src: WP64, n: Int32, lo: U32P, hi: U32P):
    """The order-preserving key of word i as its two halves (`k_keys` without resetting the sorter's values)."""
    var i = _tid()
    if i < Int(n):
        var key = wkey(src[unsafe_offset=i])
        lo[unsafe_offset=i] = UInt32(key & UInt64(0xFFFFFFFF))
        hi[unsafe_offset=i] = UInt32(key >> 32)


def k_cox_lrow_fill(n: Int32, p: Int32, lpos: IP32, st: IP32, xs: WP64, ws: WP64, eta: WP64, a: WP64, fl: BP8):
    var u = _tid()
    if u < Int(n):
        cox_lrow_fill_body(u, Int(n), Int(p), lpos, st, xs, ws, eta, a, fl)


def k_cox_lrow_hazard(n: Int32, p: Int32, lpos: IP32, st: IP32, es: WP64, ws: WP64, a: WP64, b: WP64, fl: BP8):
    var q = _tid()
    if q < Int(n):
        cox_lrow_hazard_body(q, Int(n), Int(p), lpos, st, es, ws, a, b, fl)


def k_cox_lrow_resid(n: Int32, p: Int32, lpos: IP32, order: IP32, xs: WP64, es: WP64, ws: WP64, eta: WP64, a: WP64,
                     b: WP64, resp: WP64):
    var q = _tid()
    if q < Int(n):
        cox_lrow_resid_body(q, Int(n), Int(p), lpos, order, xs, es, ws, eta, a, b, resp)


def k_cox_cluster_gather(corder: IP32, cluster: IP32, res: WP64, p: Int32, cres: WP64, cflags: BP8, n: Int32):
    var q = _tid()
    if q < Int(n):
        cox_cluster_gather_body(q, corder, cluster, res, Int(p), cres, cflags)


def k_cox_cluster_take(cb: IP32, cres: WP64, p: Int32, dst: WP64, c_count: Int32):
    var c = _tid()
    if c < Int(c_count):
        cox_cluster_take_body(c, cb, cres, Int(p), dst)


def k_cox_outer(rr: WP64, v: WP64, dv: WP64, dst: WP64, p: Int32, rows: Int32):
    var i = _tid()
    if i < Int(rows):
        cox_outer_body(i, rr, v, dv, dst, Int(p))


def k_take_times(ids: U32P, ustart: IP32, t: WP64, dst: WP64, u_count: Int32):
    var s = _tid()
    if s < Int(u_count):
        dst[unsafe_offset=s] = t[unsafe_offset=Int(ids[unsafe_offset=Int(ustart[unsafe_offset=s])])]


def k_first_flag(flags: BP8, count: Int32):
    var i = _tid()
    if i < Int(count):
        flags[unsafe_offset=i] = Int8(1) if i == 0 else Int8(0)


def k_cox_cells(gs: IP32, gt: WP64, gd: WP64, g0: WP64, times: WP64, u_count: Int32, k: Int32, hazard: WP64,
                g_count: Int32):
    var g = _tid()
    if g < Int(g_count):
        cox_cells_body(g, gs, gt, gd, g0, times, Int(u_count), Int(k), hazard)


def k_cox_exp_neg(cum: WP64, surv: WP64, count: Int32):
    var c = _tid()
    if c < Int(count):
        cox_exp_neg_body(c, cum, surv)


def k_cox_eta_back(order: IP32, eta: WP64, dst: WP64, n: Int32):
    var r = _tid()
    if r < Int(n):
        cox_eta_back_body(r, order, eta, dst)


def k_cox_predict_at(times: WP64, nt: Int32, base_t: WP64, nb: Int32, at_idx: IP32):
    var c = _tid()
    if c < Int(nt):
        cox_predict_at_body(c, times, base_t, Int(nb), at_idx)


def k_cox_predict(kind: Int32, q: UInt64, x: WP64, params: WP64, mean: WP64, times: WP64, nt: Int32, at_idx: IP32,
                  base_t: WP64, nb: Int32, strata: IP32, k: Int32, cum: WP64, dst: WP64, m: Int32, p: Int32):
    var i = _tid()
    if i < Int(m):
        cox_predict_body(i, Int(kind), q, x, params, mean, times, Int(nt), at_idx, base_t, Int(nb), strata, Int(k),
                         cum, dst, Int(m), Int(p))


# ================================================================ kernels: the metrics (survival/metrics.mojo)


def k_negate(src: WP64, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        dst[unsafe_offset=i] = wneg(src[unsafe_offset=i])


def k_sorted_take(order: IP32, t: WP64, e: WP64, ts: WP64, es: WP64, pos: IP32, n: Int32):
    var q = _tid()
    if q < Int(n):
        sorted_take_body(q, order, t, e, ts, es, pos)


def k_tree_leaf(order: IP32, risk: WP64, stride: Int32, col: Int32, tree: WP64, n: Int32):
    var q = _tid()
    if q < Int(n):
        tree_leaf_body(q, order, risk, Int(stride), Int(col), tree)


def k_tree_place(tree: WP64, level: Int32, n: Int32):
    """Level `level` + 1 from level `level` of the one tree buffer (one pointer: the two levels are its rows)."""
    var q = _tid()
    var nn = Int(n)
    if q < nn:
        var lv = Int(level)
        tree_place_body(q, lv, nn, tree.unsafe_offset(lv * nn), tree.unsafe_offset((lv + 1) * nn))


def k_pair_row(e: WP64, risk: WP64, weight: WP64, has_weight: Int32, pos: IP32, ts: WP64, es: WP64, tree: WP64,
               n: Int32, levels: Int32, tol: UInt64, part: WP64):
    var i = _tid()
    if i < Int(n):
        pair_row_body(i, e, risk, weight, has_weight != 0, pos, ts, es, tree, Int(n), Int(levels), tol, part)


def k_pair_row_seg(e: WP64, risk: WP64, owner: IP32, bounds: IP32, pos: IP32, ts: WP64, es: WP64, tree: WP64,
                   n: Int32, levels: Int32, tol: UInt64, part: WP64):
    """Lane design-choices (decision 8): `k_pair_row` with each subject's pairs inside its segment (a stratum)."""
    var i = _tid()
    if i < Int(n):
        pair_row_seg_body(i, e, risk, owner, bounds, pos, ts, es, tree, Int(n), Int(levels), tol, part)


def k_auc_cells(e: WP64, t: WP64, risk: WP64, risk_cols: Int32, w: WP64, times: WP64, nt: Int32, ts: WP64,
                tree: WP64, n: Int32, levels: Int32, tol: UInt64, part: WP64, only_k: Int32):
    """One (subject, time) cell per thread (only_k < 0), or one subject at time only_k."""
    var u = _tid()
    var nn = Int(n)
    var ntt = Int(nt)
    var i: Int
    var k: Int
    if only_k < 0:
        if u >= nn * ntt:
            return
        i = u // ntt
        k = u - i * ntt
    else:
        if u >= nn:
            return
        i = u
        k = Int(only_k)
    auc_cell_body(i, k, e, t, risk, Int(risk_cols), w, times, ntt, ts, tree, nn, Int(levels), tol, part)


def k_auc_finish(sums: WP64, dst: WP64, nt: Int32):
    var k = _tid()
    if k < Int(nt):
        auc_finish_body(k, sums, dst)


def k_step_factor(ustart: IP32, order: IP32, t: WP64, e: WP64, n: Int32, censored: Int32, factor: WP64,
                  utimes: WP64, u_count: Int32):
    var s = _tid()
    if s < Int(u_count):
        step_factor_body(s, ustart, order, t, e, Int(n), censored != 0, factor, utimes)


def k_ipcw(gt: WP64, gv: WP64, gn: Int32, t: WP64, e: WP64, squared: Int32, tau: UInt64, has_tau: Int32, dst: WP64,
           zero: IP32, n: Int32):
    var i = _tid()
    if i < Int(n):
        ipcw_body(i, gt, gv, Int(gn), t, e, squared != 0, tau, has_tau != 0, dst, zero)


def k_g_at(gt: WP64, gv: WP64, gn: Int32, times: WP64, dst: WP64, nt: Int32):
    var k = _tid()
    if k < Int(nt):
        g_at_body(k, gt, gv, Int(gn), times, dst)


def k_brier_row(t: WP64, e: WP64, est: WP64, times: WP64, nt: Int32, gtk: WP64, gt: WP64, gv: WP64, gn: Int32,
                terms: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        brier_row_body(i, t, e, est, times, Int(nt), gtk, gt, gv, Int(gn), terms)


def k_mean(sums: WP64, count: Int32, n: Int32):
    var k = _tid()
    if k < Int(count):
        mean_body(k, sums, Int(n))


def k_trap_term(y: WP64, x: WP64, dst: WP64, count: Int32):
    var k = _tid()
    if k < Int(count):
        trapezoid_term_body(k, y, x, dst)


def k_auc_mean_term(auc: WP64, surv: WP64, dst: WP64, count: Int32):
    var k = _tid()
    if k < Int(count):
        auc_mean_term_body(k, auc, surv, dst)


# ================================================================ the device Cox steps


struct DeviceCoxSteps(CoxSteps, Movable):
    """The device column's step (survival/cox.mojo `HostCoxSteps`, launch for loop): the prepared rows stay on the
    device for the whole fit; an iteration uploads beta (p words) and downloads the m step sums."""
    var ctx: DeviceContext
    var n: Int
    var p: Int
    var k: Int
    var g_count: Int
    var has_entry: Bool
    var order: DeviceBuffer[DType.uint32]
    var xs: DeviceBuffer[DType.uint64]
    var ts: DeviceBuffer[DType.uint64]
    var es: DeviceBuffer[DType.uint64]
    var ws: DeviceBuffer[DType.uint64]
    var ens: DeviceBuffer[DType.uint64]
    var st: DeviceBuffer[DType.int32]
    var gstart: DeviceBuffer[DType.int8]
    var sstart: DeviceBuffer[DType.int8]
    var groups: DeviceBuffer[DType.int32]
    var gcount: DeviceBuffer[DType.int32]
    var group_of: DeviceBuffer[DType.int32]
    var sb: DeviceBuffer[DType.int32]
    var epos: DeviceBuffer[DType.int32]
    var bq: DeviceBuffer[DType.int32]
    var rows: DeviceBuffer[DType.uint64]
    var erows: DeviceBuffer[DType.uint64]
    var per_group: DeviceBuffer[DType.uint64]
    var eta: DeviceBuffer[DType.uint64]
    var beta: DeviceBuffer[DType.uint64]
    var sums: DeviceBuffer[DType.uint64]
    var scratch: Scratch
    var host_sums: List[Float64]
    # lane ref-gaps-1: the fit holds a tie group of more than COX_TIE_SPLIT events (read once per fit), and that
    # group's Efron terms one per row (n x m, zero except its term rows; one word without such a group)
    var split: Bool
    var terms: DeviceBuffer[DType.uint64]

    def __init__(out self, ctx: DeviceContext, r: CoxFitRequest, mut mean: DeviceBuffer[DType.uint64],
                 mut std: DeviceBuffer[DType.uint64], mut x: DeviceBuffer[DType.uint64],
                 mut t: DeviceBuffer[DType.uint64], mut e: DeviceBuffer[DType.uint64],
                 mut w: DeviceBuffer[DType.uint64], mut codes: DeviceBuffer[DType.int32],
                 mut ent: DeviceBuffer[DType.uint64], mut sorter: Sorter) raises:
        """Once per fit: the order, the gathered standardized rows, the tie groups, the stratum bounds and (with left
        truncation) the E-order and the groups' entry bounds; the work matrices. Built in locals, then kept."""
        var n = r.n
        var p = r.p
        var k = r.k
        sorter.by_words(ctx, t.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), True)
        if r.has_strata and k > 1:
            sorter.then_codes(ctx, codes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), k)
        var order = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
        ctx.enqueue_copy(dst_buf=order, src_buf=sorter.vals)
        var op = order.unsafe_ptr().unsafe_bitcast[Int32]()
        var xs = surv_new_w(ctx, n * p)
        var ts = surv_new_w(ctx, n)
        var es = surv_new_w(ctx, n)
        var ws = surv_new_w(ctx, n)
        var ens = surv_new_w(ctx, n if r.has_entry else 1)
        var st = _new_i(ctx, n)
        var gstart = _new_b(ctx, n)
        var sstart = _new_b(ctx, n)
        ctx.enqueue_function[k_cox_gather](
            op, x.unsafe_ptr(), t.unsafe_ptr(), e.unsafe_ptr(), w.unsafe_ptr(), codes.unsafe_ptr(),
            Int32(1) if r.has_strata else Int32(0), ent.unsafe_ptr(), Int32(1) if r.has_entry else Int32(0),
            mean.unsafe_ptr(), std.unsafe_ptr(), Int32(p), xs.unsafe_ptr(), ts.unsafe_ptr(), es.unsafe_ptr(),
            ws.unsafe_ptr(), st.unsafe_ptr(), ens.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        ctx.enqueue_function[k_cox_flags](
            ts.unsafe_ptr(), st.unsafe_ptr(), gstart.unsafe_ptr(), sstart.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var groups = _new_i(ctx, n + 1)
        var group_of = _new_i(ctx, n)
        var sb = _new_i(ctx, n + 1)
        var dummy = _new_i(ctx, 1)
        var g_count = _segments_of_i8(ctx, gstart.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, sorter.bsum,
                                      groups.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                      group_of.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), True)
        var gcount = _new_i(ctx, g_count)
        ctx.enqueue_function[k_cox_group_count](
            groups.unsafe_ptr(), es.unsafe_ptr(), gcount.unsafe_ptr(), Int32(g_count),
            grid_dim=(_grid(g_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        if r.has_entry:  # the stratum bounds: read only by the left-truncation steps
            _ = _segments_of_i8(ctx, sstart.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, sorter.bsum,
                                sb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                dummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
        var epos = _new_i(ctx, n if r.has_entry else 1)
        var bq = _new_i(ctx, g_count if r.has_entry else 1)
        if r.has_entry:
            var inv = _new_i(ctx, n)
            ctx.enqueue_function[k_cox_inverse](
                op, inv.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            sorter.by_words(ctx, ent.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), True)
            if r.has_strata and k > 1:
                sorter.then_codes(ctx, codes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), k)
            var een = surv_new_w(ctx, n)
            ctx.enqueue_function[k_cox_entry_place](
                sorter.order(), inv.unsafe_ptr(), ent.unsafe_ptr(), epos.unsafe_ptr(), een.unsafe_ptr(), Int32(n),
                grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            ctx.enqueue_function[k_cox_entry_bound](
                groups.unsafe_ptr(), ts.unsafe_ptr(), st.unsafe_ptr(), een.unsafe_ptr(), sb.unsafe_ptr(),
                bq.unsafe_ptr(), Int32(g_count), grid_dim=(_grid(g_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            ctx.synchronize()
            _ = inv^
            _ = een^
        var m = cox_m(p)
        var width = cox_width(p)
        self.rows = surv_new_w(ctx, n * width)
        self.erows = surv_new_w(ctx, n * m if r.has_entry else 1)
        self.per_group = surv_new_w(ctx, g_count * m)
        self.eta = surv_new_w(ctx, n)
        self.beta = surv_new_w(ctx, p)
        self.sums = surv_new_w(ctx, m)
        self.scratch = Scratch(ctx, max(chunk_count(n) * width, chunk_count(g_count) * m), chunk_count(n))
        self.host_sums = List[Float64](length=m, fill=0.0)
        # lane ref-gaps-1: the large-tie flag, one launch and one word read once per fit
        var flag = _new_i(ctx, 1)
        ctx.enqueue_memset(flag, Int32(0))
        ctx.enqueue_function[k_cox_tie_any](
            gcount.unsafe_ptr(), flag.unsafe_ptr(), Int32(g_count),
            grid_dim=(_grid(g_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var flag_host = List[Int32](length=1, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(flag_host.unsafe_ptr())),
                         src_buf=flag)
        ctx.synchronize()
        self.split = flag_host[0] != 0
        self.terms = surv_new_w(ctx, n * m if self.split else 1)
        if self.split:
            ctx.enqueue_memset(self.terms, UInt64(0))
        _ = flag^
        ctx.synchronize()
        _ = dummy^
        self.ctx = ctx.copy()
        self.n = n
        self.p = p
        self.k = k
        self.g_count = g_count
        self.has_entry = r.has_entry
        self.order = order^
        self.xs = xs^
        self.ts = ts^
        self.es = es^
        self.ws = ws^
        self.ens = ens^
        self.st = st^
        self.gstart = gstart^
        self.sstart = sstart^
        self.groups = groups^
        self.gcount = gcount^
        self.group_of = group_of^
        self.sb = sb^
        self.epos = epos^
        self.bq = bq^

    def optr(mut self) -> IP32:
        """The sorted row indices as Int32 words."""
        return self.order.unsafe_ptr().unsafe_bitcast[Int32]().unsafe_origin_cast[MutAnyOrigin]()

    def evaluate(mut self, beta: List[Float64], ties: Int) raises -> CoxStep:
        """survival/cox.mojo `HostCoxSteps.evaluate` on the device: the same bodies in the same order."""
        var ctx = self.ctx.copy()
        var p = self.p
        var bview = self.beta.create_sub_buffer[DType.uint64](0, max(p, 1))
        if p > 0:
            ctx.enqueue_copy(dst_buf=bview,
                             src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(beta.unsafe_ptr())))
        self.walk(ties)
        surv_down_w(ctx, self.sums, cox_m(p), Int(self.host_sums.unsafe_ptr()))
        _ = len(beta)  # read by the queued copy above, drained by the download's wait
        _ = bview^
        return cox_step_from_sums(wp(Int(self.host_sums.unsafe_ptr())), p)

    def walk(mut self, ties: Int) raises:
        """The launches of `evaluate` at the coefficients in `beta`, enqueued: the rows' running sums, the tie groups' words
        and their sums."""
        var ctx = self.ctx.copy()
        var n = self.n
        var p = self.p
        var m = cox_m(p)
        var width = cox_width(p)
        ctx.enqueue_function[k_cox_terms](
            self.xs.unsafe_ptr(), self.beta.unsafe_ptr(), self.ws.unsafe_ptr(), self.es.unsafe_ptr(),
            self.eta.unsafe_ptr(), self.rows.unsafe_ptr(), Int32(p), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        if self.has_entry:
            ctx.enqueue_function[k_cox_entry_copy](
                self.epos.unsafe_ptr(), self.rows.unsafe_ptr(), Int32(width), self.erows.unsafe_ptr(), Int32(m),
                Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            dev_seg_scan(ctx, self.erows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, m, 0, m,
                         self.sstart.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.scratch, False)
        dev_seg_scan(ctx, self.rows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, width, 0, m,
                     self.sstart.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.scratch, False)
        dev_seg_scan(ctx, self.rows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, width, m, width,
                     self.gstart.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.scratch, False)
        if self.split and ties == COX_EFRON:
            # lane ref-gaps-1: a large tie group's Efron terms one per thread, scanned over the groups in the fixed
            # order, then every group (chosen once per fit, tested once per step)
            ctx.enqueue_function[k_cox_tie_term](
                self.group_of.unsafe_ptr(), self.groups.unsafe_ptr(), self.gcount.unsafe_ptr(),
                self.rows.unsafe_ptr(), self.erows.unsafe_ptr(), self.bq.unsafe_ptr(), self.terms.unsafe_ptr(),
                Int32(p), Int32(n), Int32(1) if self.has_entry else Int32(0),
                grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            dev_seg_scan(ctx, self.terms.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, m, 0, m,
                         self.gstart.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.scratch, False)
            ctx.enqueue_function[k_cox_group_split](
                self.groups.unsafe_ptr(), self.gcount.unsafe_ptr(), self.rows.unsafe_ptr(), self.erows.unsafe_ptr(),
                self.bq.unsafe_ptr(), self.per_group.unsafe_ptr(), self.terms.unsafe_ptr(), Int32(p), Int32(ties),
                Int32(self.g_count), Int32(1) if self.has_entry else Int32(0),
                grid_dim=(_grid(self.g_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
        else:
            ctx.enqueue_function[k_cox_group](
                self.groups.unsafe_ptr(), self.gcount.unsafe_ptr(), self.rows.unsafe_ptr(), self.erows.unsafe_ptr(),
                self.bq.unsafe_ptr(), self.per_group.unsafe_ptr(), Int32(p), Int32(ties), Int32(self.g_count),
                Int32(1) if self.has_entry else Int32(0),
                grid_dim=(_grid(self.g_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
        dev_colsum(ctx, self.per_group.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.g_count, m,
                   self.sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), self.scratch)


# ================================================================ the device Cox fit


def _dev_pairs(ctx: DeviceContext, t: WP64, e: WP64, risk: WP64, weight: WP64, has_weight: Bool, n: Int,
               tol: Float64, dst: Int) raises:
    """survival/metrics.mojo `pair_counts` on the device: the six count words into the host buffer at `dst`."""
    var sorter = Sorter(ctx, n)
    sorter.by_time_events_first(ctx, t, e)
    var levels = tree_levels(n)
    var ts = surv_new_w(ctx, n)
    var es = surv_new_w(ctx, n)
    var pos = _new_i(ctx, n)
    var tree = surv_new_w(ctx, n * (levels + 1))
    ctx.enqueue_function[k_sorted_take](
        sorter.order(), t, e, ts.unsafe_ptr(), es.unsafe_ptr(), pos.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    _dev_tree(ctx, sorter.order(), risk, 1, 0, tree.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, levels)
    var part = surv_new_w(ctx, n * PC_WORDS)
    # no weight: a word of its own (the risk buffer is never passed twice to one launch)
    var unweighted = surv_new_w(ctx, 1)
    var wptr: WP64 = weight if has_weight else unweighted.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    ctx.enqueue_function[k_pair_row](
        e, risk, wptr, Int32(1) if has_weight else Int32(0), pos.unsafe_ptr(), ts.unsafe_ptr(), es.unsafe_ptr(),
        tree.unsafe_ptr(), Int32(n), Int32(levels), bitcast[DType.uint64](tol), part.unsafe_ptr(),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var scratch = Scratch(ctx, chunk_count(n) * PC_WORDS, chunk_count(n))
    var sums = surv_new_w(ctx, PC_WORDS)
    dev_colsum(ctx, part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, PC_WORDS,
               sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch)
    surv_down_w(ctx, sums, PC_WORDS, dst)
    _ = ts^
    _ = es^
    _ = pos^
    _ = tree^
    _ = part^
    _ = sums^
    _ = scratch^
    _ = sorter^
    _ = unweighted^


def _dev_pairs_seg(ctx: DeviceContext, t: WP64, e: WP64, risk: WP64, owner: IP32, bounds: IP32, segs: Int, n: Int,
                   tol: Float64, dst: Int) raises:
    """Lane design-choices (decision 8; audit-fixes2 design choice 1): `_dev_pairs` summed over the segments of the
    rows (the strata: row q's segment `owner[q]`, segment g the rows [bounds[g], bounds[g + 1])) in ONE grouped pass:
    one sort by (segment, time, events first, index), one merge-sort tree over all n rows, one launch whose partner
    ranges stop at the segment's end, one column sum, one download. Was one `_dev_pairs` per stratum (its own sorter,
    tree, buffers and download wait each). Every word is an integer or a half (unweighted counts), so the sum over the
    rows equals the strata's sums in stratum order exactly."""
    var sorter = Sorter(ctx, n)
    sorter.by_time_events_first(ctx, t, e)
    sorter.then_codes(ctx, owner, segs)
    var levels = tree_levels(n)
    var ts = surv_new_w(ctx, n)
    var es = surv_new_w(ctx, n)
    var pos = _new_i(ctx, n)
    var tree = surv_new_w(ctx, n * (levels + 1))
    ctx.enqueue_function[k_sorted_take](
        sorter.order(), t, e, ts.unsafe_ptr(), es.unsafe_ptr(), pos.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    _dev_tree(ctx, sorter.order(), risk, 1, 0, tree.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, levels)
    var part = surv_new_w(ctx, n * PC_WORDS)
    ctx.enqueue_function[k_pair_row_seg](
        e, risk, owner, bounds, pos.unsafe_ptr(), ts.unsafe_ptr(), es.unsafe_ptr(), tree.unsafe_ptr(), Int32(n),
        Int32(levels), bitcast[DType.uint64](tol), part.unsafe_ptr(),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var scratch = Scratch(ctx, chunk_count(n) * PC_WORDS, chunk_count(n))
    var sums = surv_new_w(ctx, PC_WORDS)
    dev_colsum(ctx, part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, PC_WORDS,
               sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch)
    surv_down_w(ctx, sums, PC_WORDS, dst)
    _ = ts^
    _ = es^
    _ = pos^
    _ = tree^
    _ = part^
    _ = sums^
    _ = scratch^
    _ = sorter^


def _dev_tree(ctx: DeviceContext, order: IP32, risk: WP64, stride: Int, col: Int, tree: WP64, n: Int,
              levels: Int) raises:
    """The merge-sort tree of a risk column: the leaves, then one launch per level."""
    ctx.enqueue_function[k_tree_leaf](
        order, risk, Int32(stride), Int32(col), tree, Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    for level in range(levels):  # driver-loop: over the tree's levels (log2 n)
        ctx.enqueue_function[k_tree_place](
            tree, Int32(level), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )


def k_tv_factor[KIND: Int](table: TvTableP, c: Int32, col: Int32, power: Int32, value: UInt64, x: WP64, p: Int32,
                           j: Int32, n: Int32):
    var i = _tid()
    if i < Int(n):
        tv_factor_cell_body[KIND](i, table, Int(c), Int(col), Int(power), value, x, Int(p), Int(j))


def k_tv_check(x: WP64, p: Int32, dst: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        tv_check_body(i, x, Int(p), dst)


def _formula_factor[KIND: Int](ctx: DeviceContext, mut table: DeviceBuffer[DType.float32], c: Int, col: Int, power: Int,
                               value: UInt64, mut x: DeviceBuffer[DType.uint64], p: Int, j: Int, n: Int) raises:
    ctx.enqueue_function[k_tv_factor[KIND]](
        _dp(table), Int32(c), Int32(col), Int32(power), value, _dp(x), Int32(p), Int32(j), Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )


def _formula_columns_on(ctx: DeviceContext, table: Int, n: Int, c: Int, factors: Int, count: Int, p: Int,
                        fitted: Bool) raises -> DeviceBuffer[DType.uint64]:
    """A formula's covariates on the device (survival/cox_tv_formula.mojo `tv_formula_columns`, the host column): the
    float32 table up once (below 0 `table` is the word of a slot: one device copy), one launch a factor (its kind is the
    kernel's compile-time parameter), then one count of the rows that differ from the first and of those not finite, down
    once for the two refusals."""
    var there = ctx.enqueue_create_buffer[DType.float32](max(n * c, 1)) if table < 0 else (
        transfer_upload_ptr[DType.float32](
            ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=table), n * c, max(n * c, 1)))
    if table < 0:
        fold_x_fill(ctx, there, table, n * c)
    var x = surv_new_w(ctx, n * p)
    ctx.enqueue_function[k_fill_w](
        _dp(x), Int32(n * p), W_ONE, grid_dim=(_grid(n * p), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var row = fp(factors)
    for f in range(count):  # driver-loop: over the formula's factors
        var j = Int(row[unsafe_offset=TV_FACTOR_WORDS * f])
        var kind = Int(row[unsafe_offset=TV_FACTOR_WORDS * f + 1])
        var col = Int(row[unsafe_offset=TV_FACTOR_WORDS * f + 2])
        var given = row[unsafe_offset=TV_FACTOR_WORDS * f + 3]
        var power = Int(given) if kind == TV_FACTOR_POWER else 0
        var value = bitcast[DType.uint64](given)
        if kind == TV_FACTOR_COLUMN:
            _formula_factor[TV_FACTOR_COLUMN](ctx, there, c, col, power, value, x, p, j, n)
        elif kind == TV_FACTOR_LEVEL:
            _formula_factor[TV_FACTOR_LEVEL](ctx, there, c, col, power, value, x, p, j, n)
        elif kind == TV_FACTOR_POWER:
            _formula_factor[TV_FACTOR_POWER](ctx, there, c, col, power, value, x, p, j, n)
        elif kind == TV_FACTOR_LOG:
            _formula_factor[TV_FACTOR_LOG](ctx, there, c, col, power, value, x, p, j, n)
        elif kind == TV_FACTOR_EXP:
            _formula_factor[TV_FACTOR_EXP](ctx, there, c, col, power, value, x, p, j, n)
        else:
            _formula_factor[TV_FACTOR_SQRT](ctx, there, c, col, power, value, x, p, j, n)
    var marks = surv_new_w(ctx, 2 * n * p)
    ctx.enqueue_function[k_tv_check](
        _dp(x), Int32(p), _dp(marks), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var sums = surv_new_w(ctx, 2 * p)
    var scratch = Scratch(ctx, chunk_count(n) * 2 * p, chunk_count(n))
    dev_colsum(ctx, _dp(marks), n, 2 * p, _dp(sums), scratch)
    var home = List[Float64](length=2 * p, fill=0.0)
    surv_down_list(ctx, sums, home)
    _ = there^
    _ = marks^
    _ = sums^
    _ = scratch^
    var not_finite = -1
    var constant = -1
    for j in range(p - 1, -1, -1):  # small-loop(p: the lowest covariate)
        if home[p + j] != 0.0:
            not_finite = j
        if home[j] == 0.0 and fitted and n > 1:
            constant = j
    tv_formula_refuse(not_finite, constant)
    return x^


def cox_fit_device(r: CoxFitRequest) raises:
    """RUN of a Cox fit on the device (survival/run.mojo `cox_fit_host`, step for step): its inputs uploaded once (a
    formula's covariates made there), then `_cox_fit_on`."""
    var ctx = process_ctx[SURV_DEVCTX_SLOT]()
    var n = r.n
    var x: DeviceBuffer[DType.uint64]
    if r.factor_count > 0:
        x = _formula_columns_on(ctx, r.table, n, r.table_cols, r.factors, r.factor_count, r.p, True)
    else:
        x = surv_up_w(ctx, r.x, n * r.p)
    var t = surv_up_w(ctx, r.t, n)
    var e = surv_up_w(ctx, r.e, n)
    var w = surv_up_w(ctx, r.w, n)
    var codes = surv_up_i(ctx, r.codes, n if r.has_strata else 1)
    var ent = surv_up_w(ctx, r.entry, n if r.has_entry else 1)
    _cox_fit_on(ctx, r, x, t, e, w, codes, ent)
    _ = x^
    _ = t^
    _ = e^
    _ = w^
    _ = codes^
    _ = ent^


def cox_fit_device_many(fits: List[CoxFitRequest]) raises:
    """Lane design-choices (decision 2; care-survival design choice 1): the fits of one table that differ only in
    their events (CauseSpecificCoxFitter's causes; survival/run.mojo RUN_COX_FIT_MANY). x, t, w, the codes and the
    entry times are uploaded ONCE and every fit runs on those device buffers; only a fit's n event words go up per
    fit. Was one whole upload of the table per cause. A refused fit is marked COX_OUT_FAILED and its refusal raised
    (the fits after it do not run, as before)."""
    if len(fits) == 0:
        return
    var ctx = process_ctx[SURV_DEVCTX_SLOT]()
    ref r0 = fits[0]
    var n = r0.n
    var x = surv_up_w(ctx, r0.x, n * r0.p)
    var t = surv_up_w(ctx, r0.t, n)
    var w = surv_up_w(ctx, r0.w, n)
    var codes = surv_up_i(ctx, r0.codes, n if r0.has_strata else 1)
    var ent = surv_up_w(ctx, r0.entry, n if r0.has_entry else 1)
    for i in range(len(fits)):  # driver-loop: over the fits (the causes: a handful), each parallel inside
        var e = surv_up_w(ctx, fits[i].e, n)
        try:
            _cox_fit_on(ctx, fits[i], x, t, e, w, codes, ent)
        except error:
            fp(fits[i].out_scalars)[unsafe_offset=COX_OUT_FAILED] = 1.0
            raise error^
        _ = e^
    _ = x^
    _ = t^
    _ = w^
    _ = codes^
    _ = ent^


struct DeviceCoxRisk(Movable):
    """The fitted model's risk sums per tie group on the device (survival/cox.mojo `cox_risk`, launch for loop): eta
    per sorted row and, per tie group, its stratum, time, weighted events Dw, R0 and R1 (p). Split out of the fit
    unchanged (task T17) so CoxPHFitter.compute_residuals reads the same words through the same launches."""
    var rows: DeviceBuffer[DType.uint64]
    var erows: DeviceBuffer[DType.uint64]
    var eta: DeviceBuffer[DType.uint64]
    var bdev: DeviceBuffer[DType.uint64]
    var rst: DeviceBuffer[DType.int32]
    var rtime: DeviceBuffer[DType.uint64]
    var rdw: DeviceBuffer[DType.uint64]
    var r0: DeviceBuffer[DType.uint64]
    var r1: DeviceBuffer[DType.uint64]

    def __init__(out self, ctx: DeviceContext, mut steps: DeviceCoxSteps, beta: List[Float64], has_entry: Bool) raises:
        var n = steps.n
        var p = steps.p
        var g_count = steps.g_count
        var rwidth = 2 + p
        var rows = surv_new_w(ctx, n * rwidth)
        var erows = surv_new_w(ctx, n * (1 + p) if has_entry else 1)
        var eta = surv_new_w(ctx, n)
        var bdev = surv_up_w(ctx, Int(beta.unsafe_ptr()), p)
        ctx.enqueue_function[k_cox_risk_terms](
            steps.xs.unsafe_ptr(), bdev.unsafe_ptr(), steps.ws.unsafe_ptr(), steps.es.unsafe_ptr(), eta.unsafe_ptr(),
            rows.unsafe_ptr(), Int32(p), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var sstart: BP8 = steps.sstart.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if has_entry:
            ctx.enqueue_function[k_cox_entry_copy](
                steps.epos.unsafe_ptr(), rows.unsafe_ptr(), Int32(rwidth), erows.unsafe_ptr(), Int32(1 + p), Int32(n),
                grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            dev_seg_scan(ctx, erows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, 1 + p, 0, 1 + p, sstart,
                         steps.scratch, False)
        dev_seg_scan(ctx, rows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, rwidth, 0, 1 + p, sstart,
                     steps.scratch, False)
        dev_seg_scan(ctx, rows.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, rwidth, 1 + p, rwidth,
                     steps.gstart.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), steps.scratch, False)
        var rst = _new_i(ctx, g_count)
        var rtime = surv_new_w(ctx, g_count)
        var rdw = surv_new_w(ctx, g_count)
        var r0 = surv_new_w(ctx, g_count)
        var r1 = surv_new_w(ctx, g_count * p)
        var ent_flag = Int32(1) if has_entry else Int32(0)
        ctx.enqueue_function[k_cox_risk_take](
            steps.groups.unsafe_ptr(), rows.unsafe_ptr(), erows.unsafe_ptr(), steps.bq.unsafe_ptr(),
            steps.st.unsafe_ptr(), steps.ts.unsafe_ptr(), Int32(p), rst.unsafe_ptr(), rtime.unsafe_ptr(),
            rdw.unsafe_ptr(), r0.unsafe_ptr(), r1.unsafe_ptr(), Int32(g_count), ent_flag,
            grid_dim=(_grid(g_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        # beta's words are read by the queued upload above (surv_up_w waits; named past it all the same)
        _ = len(beta)
        self.rows = rows^
        self.erows = erows^
        self.eta = eta^
        self.bdev = bdev^
        self.rst = rst^
        self.rtime = rtime^
        self.rdw = rdw^
        self.r0 = r0^
        self.r1 = r1^


def _cox_fit_on(ctx: DeviceContext, r: CoxFitRequest, mut x: DeviceBuffer[DType.uint64],
                mut t: DeviceBuffer[DType.uint64], mut e: DeviceBuffer[DType.uint64],
                mut w: DeviceBuffer[DType.uint64], mut codes: DeviceBuffer[DType.int32],
                mut ent: DeviceBuffer[DType.uint64]) raises:
    """One Cox fit on inputs already on the device (read only: a RUN_COX_FIT_MANY request's fits share them)."""
    var n = r.n
    var p = r.p
    var k = r.k
    # the moments: the column sums, the squared deviations, their sums
    var scratch = Scratch(ctx, chunk_count(n) * p, chunk_count(n))
    var mean = surv_new_w(ctx, p)
    var std = surv_new_w(ctx, p)
    dev_colsum(ctx, x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, p,
               mean.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch)
    ctx.enqueue_function[k_cox_moment](
        mean.unsafe_ptr(), Int32(p), Int32(n), Int32(0), grid_dim=(_grid(p), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var dev = surv_new_w(ctx, n * p)
    ctx.enqueue_function[k_cox_square](
        x.unsafe_ptr(), mean.unsafe_ptr(), dev.unsafe_ptr(), Int32(n), Int32(p),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    dev_colsum(ctx, dev.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, p,
               std.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch)
    ctx.enqueue_function[k_cox_moment](
        std.unsafe_ptr(), Int32(p), Int32(n), Int32(1), grid_dim=(_grid(p), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    surv_down_w(ctx, mean, p, r.out_mean)
    surv_down_w(ctx, std, p, r.out_std)
    _ = dev^
    _ = scratch^
    if r.x < 0:
        check_slot_means(fp(r.out_mean), p)
    check_moments(fp(r.out_std), p)
    var sorter = Sorter(ctx, n)
    var steps = DeviceCoxSteps(ctx, r, mean, std, x, t, e, w, codes, ent, sorter)
    var beta0 = List[Float64](length=p, fill=0.0)
    var pen = List[Float64](length=p, fill=0.0)
    var b0 = fp(r.beta0)
    var pp = fp(r.pen)
    for j in range(p):  # small-loop(p: coefficients)
        beta0[j] = b0[unsafe_offset=j]
        pen[j] = pp[unsafe_offset=j]
    var newton = cox_newton(steps, p, n, beta0^, pen, r.options())
    var vn = naive_variance(newton.step.hess, p)
    # the fitted model's risk sums per tie group
    var g_count = steps.g_count
    var risk = DeviceCoxRisk(ctx, steps, newton.beta, r.has_entry)
    var scaled = vn.copy()
    if r.robust or r.has_cluster:
        scaled = _dev_sandwich(ctx, r, steps, risk, vn, sorter)
    publish_fit(r, newton, scaled, fp(r.out_std))
    # the baseline on the unique durations
    sorter.by_words(ctx, t.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
    var ubounds = _new_i(ctx, n + 1)
    var udummy = _new_i(ctx, 1)
    var u_count = _unique_segments(ctx, sorter.vals.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                   t.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, sorter.bsum,
                                   ubounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                   udummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    var times = surv_new_w(ctx, u_count)
    ctx.enqueue_function[k_take_times](
        sorter.vals.unsafe_ptr(), ubounds.unsafe_ptr(), t.unsafe_ptr(), times.unsafe_ptr(), Int32(u_count),
        grid_dim=(_grid(u_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var cells_n = u_count * k
    var hazard = surv_new_w(ctx, cells_n)
    var cum = surv_new_w(ctx, cells_n)
    var surv = surv_new_w(ctx, cells_n)
    ctx.enqueue_memset(hazard, UInt64(0))
    ctx.enqueue_function[k_cox_cells](
        risk.rst.unsafe_ptr(), risk.rtime.unsafe_ptr(), risk.rdw.unsafe_ptr(), risk.r0.unsafe_ptr(),
        times.unsafe_ptr(), Int32(u_count), Int32(k), hazard.unsafe_ptr(), Int32(g_count),
        grid_dim=(_grid(g_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    ctx.enqueue_copy(dst_buf=cum, src_buf=hazard)
    var first = _new_b(ctx, u_count)
    ctx.enqueue_function[k_first_flag](
        first.unsafe_ptr(), Int32(u_count), grid_dim=(_grid(u_count), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var bscratch = Scratch(ctx, chunk_count(u_count) * k, chunk_count(u_count))
    dev_seg_scan(ctx, cum.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), u_count, k, 0, k,
                 first.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), bscratch, False)
    ctx.enqueue_function[k_cox_exp_neg](
        cum.unsafe_ptr(), surv.unsafe_ptr(), Int32(cells_n), grid_dim=(_grid(cells_n), 1, 1),
        block_dim=(SURV_TPB, 1, 1),
    )
    surv_down_w(ctx, times, u_count, r.out_times)
    surv_down_w(ctx, hazard, cells_n, r.out_hazard)
    surv_down_w(ctx, cum, cells_n, r.out_cumulative)
    surv_down_w(ctx, surv, cells_n, r.out_survival)
    var out = fp(r.out_scalars)
    out[unsafe_offset=COX_OUT_TIMES] = Float64(u_count)
    # the events and the concordance of the partial hazards
    var one = surv_new_w(ctx, 1)
    dev_colsum(ctx, e.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, 1,
               one.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), steps.scratch)
    surv_down_w(ctx, one, 1, r.out_scalars + 8 * COX_OUT_EVENTS)
    var eta_c = surv_new_w(ctx, n)
    ctx.enqueue_function[k_cox_eta_back](
        steps.optr(), risk.eta.unsafe_ptr(), eta_c.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var counts = List[Float64](length=PC_WORDS, fill=0.0)
    var eta_cp: WP64 = eta_c.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if r.has_strata and k > 1:
        # lane SFIX2: pairs within each stratum only (survival/run.mojo `cox_fit_host`, the same ranges of the sorted
        # rows: steps.ts, steps.es and the sorted eta, the strata from steps.sstart). Lane design-choices (decision 8):
        # ONE grouped pass over every stratum (`_dev_pairs_seg`: a segmented pair count, one launch, one download);
        # was a host loop over the strata after a download of their bounds, one `_dev_pairs` and one wait each
        var sbounds = _new_i(ctx, n + 1)
        var sowner = _new_i(ctx, n)
        var segs = _segments_of_i8(ctx, steps.sstart.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, sorter.bsum,
                                   sbounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                   sowner.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), True)
        _dev_pairs_seg(ctx, steps.ts.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                       steps.es.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                       risk.eta.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                       sowner.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                       sbounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), segs, n, 0.0,
                       Int(counts.unsafe_ptr()))
        _ = sbounds^
        _ = sowner^
    else:
        _dev_pairs(ctx, t.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                   e.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), eta_cp, eta_cp, False, n, 0.0,
                   Int(counts.unsafe_ptr()))
    out[unsafe_offset=COX_OUT_CINDEX] = counts[0] / counts[1] if counts[1] > 0.0 else 0.0
    out[unsafe_offset=COX_OUT_LL_NULL] = steps.evaluate(List[Float64](length=p, fill=0.0), r.ties).loglik
    if r.tv_concordance:
        # lane design-choices (decision 2; care-survival design choice 2): CoxTimeVaryingFitter's start-stop
        # concordance of the fitted model (params_ = beta / std, centred by the mean: biomed `_tv_fit`'s words) on
        # the table this fit uploaded (x, start = the entry times, stop = t, the events, the strata): no second upload
        var mo = fp(r.out_mean)
        var bo = fp(r.out_beta)
        var so = fp(r.out_std)
        var tv_mean = List[Float64](length=max(p, 1), fill=0.0)
        var tv_params = List[Float64](length=max(p, 1), fill=0.0)
        for j in range(p):  # small-loop(p: params_ = beta / std, as biomed `_tv_fit` computes it)
            tv_mean[j] = mo[unsafe_offset=j]
            tv_params[j] = bo[unsafe_offset=j] / so[unsafe_offset=j]
        out[unsafe_offset=COX_OUT_TV_CINDEX] = cox_tv_concordance_on(ctx, x, ent, t, e, codes, r.has_strata, n, p, tv_mean,
                                                       tv_params)
    _ = mean^
    _ = std^
    _ = risk^
    _ = times^
    _ = hazard^
    _ = cum^
    _ = surv^
    _ = first^
    _ = bscratch^
    _ = one^
    _ = eta_c^
    _ = ubounds^
    _ = udummy^
    _ = sorter^  # its `vals` are read by the queued k_take_times launch (AGENTS.md part 6: name it past the reads)


def _dev_lifelines_order(ctx: DeviceContext, mut steps: DeviceCoxSteps, mut sorter: Sorter,
                         mut lord: DeviceBuffer[DType.uint32]) raises:
    """Lifelines' order L of the sorted positions (survival/cox.mojo `cox_lifelines_order`) into `lord` (n words):
    from the caller's row order, stably by the event flag, then the duration, then the stratum (split out of
    `_dev_sandwich` unchanged, task T17)."""
    var n = steps.n
    ctx.enqueue_function[k_cox_inverse_u32](
        steps.optr(), sorter.vals.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    ctx.enqueue_function[k_cox_event_key_u32](
        sorter.keys.unsafe_ptr(), steps.es.unsafe_ptr(), sorter.vals.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    sorter._pass(ctx, 1)
    ctx.enqueue_function[k_word_halves](
        steps.ts.unsafe_ptr(), Int32(n), sorter.lo.unsafe_ptr(), sorter.hi.unsafe_ptr(),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    sorter._gather_pass(ctx, False)
    sorter._gather_pass(ctx, True)
    if steps.k > 1:
        sorter.then_codes(ctx, steps.st.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), steps.k)
    ctx.enqueue_copy(dst_buf=lord, src_buf=sorter.vals)


struct ScoreRowsScratch(Movable):
    """The buffers of `_dev_score_rows`' two branches (only the asked branch's are sized; the other's hold one word).
    Audit w530-t17a: owned by the CALLER and freed after its own download, so the queued launches that read them need
    no wait of their own (the robust fit's sandwich had gained a `ctx.synchronize()` when the residual launches were
    split out of it; the existing download's wait covers them, as it did before the split)."""
    var rp: DeviceBuffer[DType.uint64]
    var fl: DeviceBuffer[DType.int8]
    var ce: DeviceBuffer[DType.int32]
    var la: DeviceBuffer[DType.uint64]
    var lb: DeviceBuffer[DType.uint64]
    var fa: DeviceBuffer[DType.int8]
    var fb: DeviceBuffer[DType.int8]

    def __init__(out self, ctx: DeviceContext, has_entry: Bool, n: Int, p: Int, g_count: Int) raises:
        var width = 1 + p
        self.rp = surv_new_w(ctx, g_count * width if has_entry else 1)
        self.fl = _new_b(ctx, g_count if has_entry else 1)
        self.ce = _new_i(ctx, n if has_entry else 1)
        self.la = surv_new_w(ctx, 1 if has_entry else n * width)
        self.lb = surv_new_w(ctx, 1 if has_entry else n * width)
        self.fa = _new_b(ctx, 1 if has_entry else n)
        self.fb = _new_b(ctx, 1 if has_entry else n)


def _dev_score_rows(ctx: DeviceContext, has_entry: Bool, mut steps: DeviceCoxSteps, mut risk: DeviceCoxRisk,
                    mut lord: DeviceBuffer[DType.uint32], mut rr: DeviceBuffer[DType.uint64],
                    mut gscratch: Scratch, mut sc: ScoreRowsScratch) raises:
    """survival/cox.mojo `cox_score_residuals` on the device into `rr` (n x p, caller row order; standardized units,
    weighted): lane SFIX2's row form over lifelines' order `lord` (`_dev_lifelines_order`, made by the caller) without
    entry times; with them, the tie-grouped form. Split out of `_dev_sandwich` unchanged (task T17: the residuals of
    CoxPHFitter.compute_residuals 'score' and 'delta_beta' are these words). Only the branch's own buffers are sized
    (`sc`, the caller's: it keeps them past its download, so nothing here waits)."""
    var n = steps.n
    var p = steps.p
    var g_count = steps.g_count
    var width = 1 + p
    if has_entry:
        ctx.enqueue_function[k_cox_resid_fill](
            Int32(g_count), Int32(p), sc.rp.unsafe_ptr(), sc.fl.unsafe_ptr(), risk.rst.unsafe_ptr(),
            risk.rdw.unsafe_ptr(), risk.r0.unsafe_ptr(), risk.r1.unsafe_ptr(), grid_dim=(_grid(g_count), 1, 1),
            block_dim=(SURV_TPB, 1, 1),
        )
        dev_seg_scan(ctx, sc.rp.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), g_count, width, 0, width,
                     sc.fl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), gscratch, False)
        ctx.enqueue_function[k_cox_entry_c](
            steps.st.unsafe_ptr(), steps.sb.unsafe_ptr(), steps.group_of.unsafe_ptr(), risk.rtime.unsafe_ptr(),
            steps.ens.unsafe_ptr(), Int32(g_count), sc.ce.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        ctx.enqueue_function[k_cox_resid](
            steps.optr(), steps.group_of.unsafe_ptr(), steps.xs.unsafe_ptr(), steps.es.unsafe_ptr(),
            steps.ws.unsafe_ptr(), risk.eta.unsafe_ptr(), sc.rp.unsafe_ptr(), risk.r0.unsafe_ptr(),
            risk.r1.unsafe_ptr(), sc.ce.unsafe_ptr(), rr.unsafe_ptr(), Int32(g_count), Int32(p), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
    else:
        var lp = lord.unsafe_ptr().unsafe_bitcast[Int32]().unsafe_origin_cast[MutAnyOrigin]()
        ctx.enqueue_function[k_cox_lrow_fill](
            Int32(n), Int32(p), lp, steps.st.unsafe_ptr(), steps.xs.unsafe_ptr(), steps.ws.unsafe_ptr(),
            risk.eta.unsafe_ptr(), sc.la.unsafe_ptr(), sc.fa.unsafe_ptr(), grid_dim=(_grid(n), 1, 1),
            block_dim=(SURV_TPB, 1, 1),
        )
        dev_seg_scan(ctx, sc.la.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, width, 0, width,
                     sc.fa.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), gscratch, False)
        ctx.enqueue_function[k_cox_lrow_hazard](
            Int32(n), Int32(p), lp, steps.st.unsafe_ptr(), steps.es.unsafe_ptr(), steps.ws.unsafe_ptr(),
            sc.la.unsafe_ptr(), sc.lb.unsafe_ptr(), sc.fb.unsafe_ptr(), grid_dim=(_grid(n), 1, 1),
            block_dim=(SURV_TPB, 1, 1),
        )
        dev_seg_scan(ctx, sc.lb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, width, 0, width,
                     sc.fb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), gscratch, False)
        ctx.enqueue_function[k_cox_lrow_resid](
            Int32(n), Int32(p), lp, steps.optr(), steps.xs.unsafe_ptr(), steps.es.unsafe_ptr(), steps.ws.unsafe_ptr(),
            risk.eta.unsafe_ptr(), sc.la.unsafe_ptr(), sc.lb.unsafe_ptr(), rr.unsafe_ptr(),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )


def _dev_sandwich(ctx: DeviceContext, r: CoxFitRequest, mut steps: DeviceCoxSteps, mut risk: DeviceCoxRisk,
                  vn: List[Float64], mut sorter: Sorter) raises -> List[Float64]:
    """survival/run.mojo `_host_sandwich` with survival/cox.mojo `cox_score_residuals`, on the device."""
    var n = r.n
    var p = r.p
    var g_count = steps.g_count
    var width = 1 + p
    var gscratch = Scratch(ctx, chunk_count(max(g_count, n)) * max(width, p), chunk_count(max(g_count, n)))
    # the residual rows live in `rr` from the start (the cluster branch below replaces it with the cluster sums)
    var rr = surv_new_w(ctx, n * p)
    var lord = ctx.enqueue_create_buffer[DType.uint32](1 if r.has_entry else max(n, 1))
    if not r.has_entry:
        _dev_lifelines_order(ctx, steps, sorter, lord)
    # the residual launches' buffers, kept to the download below (whose wait covers them: no wait of their own)
    var sc = ScoreRowsScratch(ctx, r.has_entry, n, p, g_count)
    _dev_score_rows(ctx, r.has_entry, steps, risk, lord, rr, gscratch, sc)
    var made = dev_sandwich_rows(ctx, rr^, n, p, r.has_cluster, r.cluster, r.n_clusters, vn, sorter, gscratch)
    _ = gscratch^
    _ = sc^
    _ = lord^
    return made^


def dev_sandwich_rows(ctx: DeviceContext, var rr: DeviceBuffer[DType.uint64], n: Int, p: Int, has_cluster: Bool,
                      cluster: Int, n_clusters: Int, vn: List[Float64], mut sorter: Sorter,
                      mut gscratch: Scratch) raises -> List[Float64]:
    """survival/run.mojo `_host_sandwich` on the device: the weighted scores `rr` (n x p, caller row order), summed per
    cluster where one is given, times the naive variance `vn`, and the sum of their outer products. `gscratch` holds a
    segmented scan of n rows of p words. Its download waits for every launch queued before it."""
    var rows = n
    if has_cluster:
        rows = n_clusters
        var cl = surv_up_i(ctx, cluster, n)
        # the rows by (cluster, row index): the identity values sorted by the codes alone
        ctx.enqueue_function[k_identity_u32](
            sorter.vals.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        sorter.then_codes(ctx, _dp(cl), n_clusters)
        var cres = surv_new_w(ctx, n * p)
        var cflags = _new_b(ctx, n)
        ctx.enqueue_function[k_cox_cluster_gather](
            sorter.order(), cl.unsafe_ptr(), rr.unsafe_ptr(), Int32(p), cres.unsafe_ptr(), cflags.unsafe_ptr(),
            Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        dev_seg_scan(ctx, cres.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, p, 0, p,
                     cflags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), gscratch, False)
        var cb = _new_i(ctx, n + 1)
        var cdummy = _new_i(ctx, 1)
        _ = _segments_of_i8(ctx, cflags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, sorter.bsum,
                            cb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                            cdummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
        var summed = surv_new_w(ctx, rows * p)
        ctx.enqueue_function[k_cox_cluster_take](
            cb.unsafe_ptr(), cres.unsafe_ptr(), Int32(p), summed.unsafe_ptr(), Int32(rows),
            grid_dim=(_grid(rows), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        ctx.synchronize()
        rr = summed^
        _ = cl^
        _ = cres^
        _ = cflags^
        _ = cb^
        _ = cdummy^
    var tc = tri_count(p)
    var v = surv_up_w(ctx, Int(vn.unsafe_ptr()), p * p)
    var dv = surv_new_w(ctx, rows * p)
    var outer = surv_new_w(ctx, rows * tc)
    ctx.enqueue_function[k_cox_outer](
        rr.unsafe_ptr(), v.unsafe_ptr(), dv.unsafe_ptr(), outer.unsafe_ptr(), Int32(p), Int32(rows),
        grid_dim=(_grid(rows), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var oscratch = Scratch(ctx, chunk_count(rows) * tc, chunk_count(rows))
    var sums = surv_new_w(ctx, tc)
    dev_colsum(ctx, outer.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), rows, tc,
               sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), oscratch)
    var host = List[Float64](length=tc, fill=0.0)
    surv_down_w(ctx, sums, tc, Int(host.unsafe_ptr()))
    _ = rr^
    _ = v^
    _ = dv^
    _ = outer^
    _ = oscratch^
    _ = sums^
    return unpack_triangle(host, p)


def k_identity_u32(vals: U32P, n: Int32):
    var i = _tid()
    if i < Int(n):
        vals[unsafe_offset=i] = UInt32(i)


def cox_predict_device(r: CoxPredictRequest) raises:
    """RUN of a prediction on the device: one row per thread (`cox_predict_body`), one upload, one download."""
    var ctx = process_ctx[SURV_DEVCTX_SLOT]()
    var m = r.m
    var p = r.p
    var x: DeviceBuffer[DType.uint64]
    if r.factor_count > 0 and m > 0:
        x = _formula_columns_on(ctx, r.table, m, r.table_cols, r.factors, r.factor_count, p, False)
    else:
        x = surv_up_w(ctx, r.x, m * p)
    var params = surv_up_w(ctx, r.params, p)
    var mean = surv_up_w(ctx, r.mean, p)
    var times = surv_up_w(ctx, r.times, r.nt)
    var base_t = surv_up_w(ctx, r.base_t, r.nb)
    var strata = surv_up_i(ctx, r.strata, m)
    var cum = surv_up_w(ctx, r.cumulative, r.nb * r.k)
    var out = surv_new_w(ctx, m * r.width)
    # Each evaluation time's baseline row once per call (one thread per time), read by every row's thread.
    var at_idx = _new_i(ctx, max(r.nt, 1))
    if r.nt > 0:
        ctx.enqueue_function[k_cox_predict_at](
            times.unsafe_ptr(), Int32(r.nt), base_t.unsafe_ptr(), Int32(r.nb), at_idx.unsafe_ptr(),
            grid_dim=(_grid(r.nt), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
    ctx.enqueue_function[k_cox_predict](
        Int32(r.kind), bitcast[DType.uint64](r.q), x.unsafe_ptr(), params.unsafe_ptr(), mean.unsafe_ptr(),
        times.unsafe_ptr(), Int32(r.nt), at_idx.unsafe_ptr(), base_t.unsafe_ptr(), Int32(r.nb), strata.unsafe_ptr(),
        Int32(r.k),
        cum.unsafe_ptr(), out.unsafe_ptr(), Int32(m), Int32(p), grid_dim=(_grid(m), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    surv_down_w(ctx, out, m * r.width, r.out)
    _ = x^
    _ = params^
    _ = mean^
    _ = times^
    _ = at_idx^
    _ = base_t^
    _ = strata^
    _ = cum^


# ================================================================ the device metrics


struct DeviceCurve(Movable):
    """A Kaplan-Meier step curve on the device (survival/metrics.mojo `step_curve`)."""
    var count: Int
    var times: DeviceBuffer[DType.uint64]
    var values: DeviceBuffer[DType.uint64]

    def __init__(out self, ctx: DeviceContext, t: WP64, e: WP64, n: Int, censored: Bool) raises:
        var sorter = Sorter(ctx, n)
        sorter.by_words(ctx, t, False)
        var bounds = _new_i(ctx, n + 1)
        var dummy = _new_i(ctx, 1)
        var count = _unique_segments(ctx, sorter.vals.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), t, n,
                                     sorter.bsum, bounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                     dummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        var times = surv_new_w(ctx, count)
        var values = surv_new_w(ctx, count)
        ctx.enqueue_function[k_step_factor](
            bounds.unsafe_ptr(), sorter.order(), t, e, Int32(n), Int32(1) if censored else Int32(0),
            values.unsafe_ptr(), times.unsafe_ptr(), Int32(count),
            grid_dim=(_grid(count), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var first = _new_b(ctx, count)
        ctx.enqueue_function[k_first_flag](
            first.unsafe_ptr(), Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var scratch = Scratch(ctx, chunk_count(count), chunk_count(count))
        dev_seg_scan(ctx, values.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), count, 1, 0, 1,
                     first.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch, True)
        ctx.synchronize()
        _ = first^
        _ = scratch^
        _ = bounds^
        _ = dummy^
        _ = sorter^
        self.count = count
        self.times = times^
        self.values = values^


def metric_device(r: MetricRequest) raises:
    """RUN of a survival metric on the device (survival/run.mojo `metric_host`, step for step)."""
    comptime assert on_session_queue(SURVIVAL_FN_CTX_SLOT), "core/session_queue.mojo lists the slots of core/science_ctx_slots.mojo"
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    var n = r.n
    var t = _in_w(ctx, r.t, n, r.there & MR_THERE_T)
    var e = _in_w(ctx, r.e, n, r.there & MR_THERE_E)
    var tol = bitcast[DType.uint64](r.tol)
    if r.op == RUN_PAIRS:
        var risk = _in_w(ctx, r.risk, n, r.there & MR_THERE_RISK)
        var rneg = surv_new_w(ctx, n if r.negate else 1)
        var rp: WP64 = risk.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if r.negate:
            ctx.enqueue_function[k_negate](
                risk.unsafe_ptr(), rneg.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
            rp = rneg.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var weights = surv_new_w(ctx, n if r.weighted else 1)
        var wp_: WP64 = weights.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var tp_: WP64 = t.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var ep_: WP64 = e.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        if r.weighted:
            var tt = _in_w(ctx, r.train_t, r.ntr, r.there & MR_THERE_TRAIN_T)
            var te = _in_w(ctx, r.train_e, r.ntr, r.there & MR_THERE_TRAIN_E)
            var g = DeviceCurve(ctx, tt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                te.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), r.ntr, True)
            _dev_ipcw(ctx, g, tp_, ep_, n, True, r.tau, r.has_tau, wp_)
            _ = tt^
            _ = te^
            _ = g^
        _dev_pairs(ctx, tp_, ep_, rp, wp_ if r.weighted else rp, r.weighted, n, r.tol, r.out)
        _ = risk^
        _ = rneg^
        _ = weights^
        _ = t^
        _ = e^
        return
    var tt = _in_w(ctx, r.train_t, r.ntr, r.there & MR_THERE_TRAIN_T)
    var te = _in_w(ctx, r.train_e, r.ntr, r.there & MR_THERE_TRAIN_E)
    var g = DeviceCurve(ctx, tt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                        te.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), r.ntr, True)
    var nt = r.nt
    var times = _in_w(ctx, r.times, nt, r.there & MR_THERE_TIMES)
    if r.op == RUN_AUC:
        var cols = r.cols
        var risk = _in_w(ctx, r.risk, n * cols, r.there & MR_THERE_RISK)
        var weights = surv_new_w(ctx, n)
        _dev_ipcw(ctx, g, t.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                  e.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, False, 0.0, False,
                  weights.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        var sorter = Sorter(ctx, n)
        sorter.by_time_events_first(ctx, t.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                    e.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
        var levels = tree_levels(n)
        var ts = surv_new_w(ctx, n)
        var es = surv_new_w(ctx, n)
        var pos = _new_i(ctx, n)
        var tree = surv_new_w(ctx, n * (levels + 1))
        ctx.enqueue_function[k_sorted_take](
            sorter.order(), t.unsafe_ptr(), e.unsafe_ptr(), ts.unsafe_ptr(), es.unsafe_ptr(), pos.unsafe_ptr(),
            Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var part = surv_new_w(ctx, n * 2 * nt)
        if cols == 1:
            _dev_tree(ctx, sorter.order(), risk.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 1, 0,
                      tree.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, levels)
            ctx.enqueue_function[k_auc_cells](
                e.unsafe_ptr(), t.unsafe_ptr(), risk.unsafe_ptr(), Int32(cols), weights.unsafe_ptr(),
                times.unsafe_ptr(), Int32(nt), ts.unsafe_ptr(), tree.unsafe_ptr(), Int32(n), Int32(levels), tol,
                part.unsafe_ptr(), Int32(-1), grid_dim=(_grid(n * nt), 1, 1), block_dim=(SURV_TPB, 1, 1),
            )
        else:
            for kk in range(nt):  # driver-loop: over the evaluation times (each time its own risk column's tree)
                _dev_tree(ctx, sorter.order(), risk.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), cols, kk,
                          tree.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, levels)
                ctx.enqueue_function[k_auc_cells](
                    e.unsafe_ptr(), t.unsafe_ptr(), risk.unsafe_ptr(), Int32(cols), weights.unsafe_ptr(),
                    times.unsafe_ptr(), Int32(nt), ts.unsafe_ptr(), tree.unsafe_ptr(), Int32(n), Int32(levels), tol,
                    part.unsafe_ptr(), Int32(kk), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
                )
        var scratch = Scratch(ctx, chunk_count(n) * 2 * nt, chunk_count(n))
        var sums = surv_new_w(ctx, 2 * nt)
        dev_colsum(ctx, part.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, 2 * nt,
                   sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch)
        var auc = surv_new_w(ctx, nt)
        ctx.enqueue_function[k_auc_finish](
            sums.unsafe_ptr(), auc.unsafe_ptr(), Int32(nt), grid_dim=(_grid(nt), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        surv_down_w(ctx, auc, nt, r.out)
        # the mean AUC: the test data's Kaplan-Meier curve at the times, the terms, their fixed-order sum
        var km = DeviceCurve(ctx, t.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                             e.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, False)
        var surv = surv_new_w(ctx, nt)
        ctx.enqueue_function[k_g_at](
            km.times.unsafe_ptr(), km.values.unsafe_ptr(), Int32(km.count), times.unsafe_ptr(), surv.unsafe_ptr(),
            Int32(nt), grid_dim=(_grid(nt), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var mo = fp(r.out_scalar)
        if nt == 1:
            if r.out < 0:  # (an auc that stays on the device)
                surv_down_w(ctx, auc, 1, r.out_scalar)
            else:
                mo[unsafe_offset=0] = fp(r.out)[unsafe_offset=0]
        else:
            var terms = surv_new_w(ctx, nt)
            ctx.enqueue_function[k_auc_mean_term](
                auc.unsafe_ptr(), surv.unsafe_ptr(), terms.unsafe_ptr(), Int32(nt), grid_dim=(_grid(nt), 1, 1),
                block_dim=(SURV_TPB, 1, 1),
            )
            var mscratch = Scratch(ctx, chunk_count(nt), chunk_count(nt))
            var integral = surv_new_w(ctx, 1)
            dev_colsum(ctx, terms.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), nt, 1,
                       integral.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), mscratch)
            var host = List[Float64](length=2, fill=0.0)
            surv_down_w(ctx, integral, 1, Int(host.unsafe_ptr()))
            var last = surv.create_sub_buffer[DType.uint64](nt - 1, 1)
            surv_down_w(ctx, last, 1, Int(host.unsafe_ptr()) + 8)
            mo[unsafe_offset=0] = canon_nan(host[0] / (1.0 - host[1]))  # one NaN word (survival/metrics.mojo `mean_auc`)
            _ = terms^
            _ = mscratch^
            _ = integral^
            _ = last^
        _ = risk^
        _ = weights^
        _ = sorter^
        _ = ts^
        _ = es^
        _ = pos^
        _ = tree^
        _ = part^
        _ = scratch^
        _ = sums^
        _ = auc^
        _ = km^
        _ = surv^
    else:
        var est = _in_w(ctx, r.risk, n * nt, r.there & MR_THERE_RISK)
        var gtk = surv_new_w(ctx, nt)
        ctx.enqueue_function[k_g_at](
            g.times.unsafe_ptr(), g.values.unsafe_ptr(), Int32(g.count), times.unsafe_ptr(), gtk.unsafe_ptr(),
            Int32(nt), grid_dim=(_grid(nt), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var terms = surv_new_w(ctx, n * nt)
        ctx.enqueue_function[k_brier_row](
            t.unsafe_ptr(), e.unsafe_ptr(), est.unsafe_ptr(), times.unsafe_ptr(), Int32(nt), gtk.unsafe_ptr(),
            g.times.unsafe_ptr(), g.values.unsafe_ptr(), Int32(g.count), terms.unsafe_ptr(), Int32(n),
            grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        var scratch = Scratch(ctx, chunk_count(n) * nt, chunk_count(n))
        var scores = surv_new_w(ctx, nt)
        dev_colsum(ctx, terms.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, nt,
                   scores.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), scratch)
        ctx.enqueue_function[k_mean](
            scores.unsafe_ptr(), Int32(nt), Int32(n), grid_dim=(_grid(nt), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
        surv_down_w(ctx, scores, nt, r.out)
        if nt >= 2:
            var tterms = surv_new_w(ctx, nt)
            ctx.enqueue_function[k_trap_term](
                scores.unsafe_ptr(), times.unsafe_ptr(), tterms.unsafe_ptr(), Int32(nt), grid_dim=(_grid(nt), 1, 1),
                block_dim=(SURV_TPB, 1, 1),
            )
            var tscratch = Scratch(ctx, chunk_count(nt), chunk_count(nt))
            var area = surv_new_w(ctx, 1)
            dev_colsum(ctx, tterms.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), nt, 1,
                       area.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), tscratch)
            var host = List[Float64](length=1, fill=0.0)
            surv_down_w(ctx, area, 1, Int(host.unsafe_ptr()))
            var ends = List[Float64](length=2, fill=0.0)  # the first and the last time
            if (r.there & MR_THERE_TIMES) != 0:
                var last = times.create_sub_buffer[DType.uint64](nt - 1, 1)
                surv_down_w(ctx, times, 1, Int(ends.unsafe_ptr()))
                surv_down_w(ctx, last, 1, Int(ends.unsafe_ptr()) + 8)
                _ = last^
            else:
                ends[0] = fp(r.times)[unsafe_offset=0]
                ends[1] = fp(r.times)[unsafe_offset=nt - 1]
            var io = fp(r.out_scalar)
            io[unsafe_offset=0] = host[0] / (ends[1] - ends[0])
            _ = tterms^
            _ = tscratch^
            _ = area^
        _ = est^
        _ = gtk^
        _ = terms^
        _ = scratch^
        _ = scores^
    _ = times^
    _ = tt^
    _ = te^
    _ = g^
    _ = t^
    _ = e^


def _dev_ipcw(ctx: DeviceContext, mut g: DeviceCurve, t: WP64, e: WP64, n: Int, squared: Bool, tau: Float64,
              has_tau: Bool, dst: WP64) raises:
    """survival/metrics.mojo `ipcw_weights` on the device; raises where G is zero (one flag word read)."""
    var zero = _new_i(ctx, 1)
    ctx.enqueue_memset(zero, Int32(0))
    ctx.enqueue_function[k_ipcw](
        g.times.unsafe_ptr(), g.values.unsafe_ptr(), Int32(g.count), t, e, Int32(1) if squared else Int32(0),
        bitcast[DType.uint64](tau), Int32(1) if has_tau else Int32(0), dst, zero.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var flag = transfer_download_list[DType.int32](ctx, zero, 1)
    if flag[0] == 2:  # survival/metrics.mojo `ipcw_body`: past the last training time (scikit-survival raises)
        raise Error("ValueError: time must be smaller than largest observed time point of the training data")
    if flag[0] != 0:
        raise Error("ValueError: censoring survival function is zero at one or more time points")
    _ = zero^


# ================================================================ the log-rank test (survival/logrank_bodies.mojo)
#
# Lane cov-audit-all (2026-12-01, the GPU-gap round): logrank_test and multivariate_logrank_test on the device. Every
# step is the body survival/logrank.mojo `logrank_zv_host` runs on the host cores, one unit per thread here; the sort
# and the unique-time starts are the Cox route's (`Sorter.by_words`, `_unique_segments`: the host's (value, index)
# order and its `segments`). Z and V (k + (k - 1)^2 words) come down; the k-sized solve and the chi-square tail are
# the door's final host step in both columns (`logrank_finish`).


def k_lr_fill_i(dst: IP32, count: Int32, value: Int32):
    var i = _tid()
    if i < Int(count):
        dst[unsafe_offset=i] = value


def k_lr_prep(dur: WP64, ev: WP64, has_t0: Int32, t0: UInt64, tp: WP64, ep: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        lr_prep_body(i, dur, ev, has_t0 != 0, t0, tp, ep)


def k_lr_count(k: Int32, ids: IP32, starts: IP32, ep: WP64, wt: WP64, codes: IP32, dp: WP64, rp: WP64,
               s_count: Int32):
    var s = _tid()
    if s < Int(s_count):
        lr_count_body(s, Int(k), ids, starts, ep, wt, codes, dp, rp)


def k_lr_risk_part(nc: Int32, k: Int32, s_count: Int32, rp: WP64, rtp: WP64):
    var u = _tid()
    if u < Int(k) * Int(nc):
        lr_risk_part_body(u, Int(nc), Int(k), Int(s_count), rp, rtp)


def k_lr_risk_offsets(nc: Int32, k: Int32, rtp: WP64, rop: WP64, gtp: WP64):
    var g = _tid()
    if g < Int(k):
        lr_risk_offsets_body(g, Int(nc), rtp, rop, gtp)


def k_lr_risk(nc: Int32, k: Int32, s_count: Int32, rp: WP64, ap: WP64, rop: WP64, gtp: WP64):
    var u = _tid()
    if u < Int(k) * Int(nc):
        lr_risk_body(u, Int(nc), Int(k), Int(s_count), rp, ap, rop, gtp)


def k_lr_totals(k: Int32, weighting: Int32, dp: WP64, ap: WP64, np_: WP64, dd: WP64, wq: WP64, s_count: Int32):
    var s = _tid()
    if s < Int(s_count):
        lr_totals_body(s, Int(k), Int(weighting), dp, ap, np_, dd, wq)


def k_lr_peto_part(s_count: Int32, nc: Int32, np_: WP64, dd: WP64, ptp: WP64):
    var c = _tid()
    if c < Int(nc):
        lr_peto_part_body(c, Int(s_count), np_, dd, ptp)


def k_lr_peto_offsets(nc: Int32, ptp: WP64, pop: WP64):
    if _tid() == 0:
        lr_peto_offsets_body(Int(nc), ptp, pop)


def k_lr_peto_scan(s_count: Int32, nc: Int32, np_: WP64, dd: WP64, wq: WP64, pop: WP64):
    var c = _tid()
    if c < Int(nc):
        lr_peto_scan_body(c, Int(s_count), np_, dd, wq, pop)


def k_lr_fh_plain(ids: IP32, starts: IP32, ev: WP64, ep: WP64, cnp: WP64, cep: WP64, s_count: Int32):
    var s = _tid()
    if s < Int(s_count):
        lr_fh_plain_body(s, ids, starts, ev, ep, cnp, cep)


def k_lr_fh_count(s_count: Int32, nc: Int32, cnp: WP64, ctp: WP64):
    var c = _tid()
    if c < Int(nc):
        lr_fh_count_part_body(c, Int(s_count), cnp, ctp)


def k_lr_fh_removed(nc: Int32, ctp: WP64, lop: WP64):
    if _tid() == 0:
        lr_fh_removed_body(Int(nc), ctp, lop)


def k_lr_fh_logs(s_count: Int32, nc: Int32, n_all: UInt64, cnp: WP64, cep: WP64, lop: WP64, lsp: WP64, ltp: WP64,
                 cdp: IP32):
    var c = _tid()
    if c < Int(nc):
        lr_fh_log_terms_body(c, Int(s_count), n_all, cnp, cep, lop, lsp, ltp, cdp)


def k_lr_fh_offsets(nc: Int32, s_count: Int32, ltp: WP64, lop: WP64, cdp: IP32, dead: IP32):
    if _tid() == 0:
        lr_fh_offsets_body(Int(nc), Int(s_count), ltp, lop, cdp, dead)


def k_lr_fh_scan(s_count: Int32, nc: Int32, dead: IP32, cep: WP64, lsp: WP64, lop: WP64, wq: WP64, p: UInt64,
                 q: UInt64):
    var c = _tid()
    if c < Int(nc):
        lr_fh_scan_body(c, Int(s_count), Int(dead[unsafe_offset=0]), cep, lsp, lop, wq, p, q)


def k_lr_factors(np_: WP64, dd: WP64, wq: WP64, fq: WP64, s_count: Int32):
    var s = _tid()
    if s < Int(s_count):
        lr_factors_body(s, np_, dd, wq, fq)


def k_lr_z_part(nc: Int32, k: Int32, s_count: Int32, dp: WP64, ap: WP64, np_: WP64, dd: WP64, wq: WP64, zpp: WP64):
    var u = _tid()
    if u < Int(k) * Int(nc):
        lr_z_part_body(u, Int(nc), Int(k), Int(s_count), dp, ap, np_, dd, wq, zpp)


def k_lr_z_total(nc: Int32, k: Int32, zpp: WP64, zp: WP64):
    var g = _tid()
    if g < Int(k):
        lr_z_total_body(g, Int(nc), zpp, zp)


def k_lr_v_part(nc: Int32, km1: Int32, k: Int32, s_count: Int32, ap: WP64, np_: WP64, fq: WP64, vpp: WP64):
    var u = _tid()
    if u < Int(km1) * Int(km1) * Int(nc):
        lr_v_part_body(u, Int(nc), Int(km1), Int(k), Int(s_count), ap, np_, fq, vpp)


def k_lr_v_total(nc: Int32, ne: Int32, vpp: WP64, vp: WP64):
    var e = _tid()
    if e < Int(ne):
        lr_v_total_body(e, Int(nc), vpp, vp)


def _lr_filled(ctx: DeviceContext, count: Int, value: UInt64) raises -> DeviceBuffer[DType.uint64]:
    """A new device buffer of `count` words, every word `value`."""
    var buf = surv_new_w(ctx, count)
    if count > 0:
        ctx.enqueue_function[k_fill_w](
            buf.unsafe_ptr(), Int32(count), value, grid_dim=(_grid(count), 1, 1), block_dim=(SURV_TPB, 1, 1),
        )
    return buf^


def _joined_w(ctx: DeviceContext, a: Int, b: Int, na: Int, nb: Int, a_there: Int,
              b_there: Int) raises -> DeviceBuffer[DType.uint64]:
    """The two groups' words end to end on the device, a group whose address is 0 ones (survival/door_run.mojo
    `surv_join`): one buffer, a copy per given group from the host or from where it lies on the device, one wait (the
    caller's words are read before the return)."""
    var joined = _lr_filled(ctx, na + nb, W_ONE) if a == 0 or b == 0 else surv_new_w(ctx, na + nb)
    var first = joined.create_sub_buffer[DType.uint64](0, na)
    var second = joined.create_sub_buffer[DType.uint64](na, nb)
    if a != 0:
        _part_w(ctx, first, a, na, a_there)
    if b != 0:
        _part_w(ctx, second, b, nb, b_there)
    ctx.synchronize()
    _ = first^
    _ = second^
    return joined^


def _part_w(ctx: DeviceContext, mut part: DeviceBuffer[DType.uint64], addr: Int, count: Int, there: Int) raises:
    """`count` words at `addr` into `part`, enqueued (the caller waits)."""
    if there != 0:
        var source = device_view[DType.uint64](ctx, addr, count)
        ctx.enqueue_copy(dst_buf=part, src_buf=source)
        _ = source^
    else:
        ctx.enqueue_copy(dst_buf=part, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr))


def k_two_group_codes(dst: IP32, n: Int32, na: Int32):
    var i = _tid()
    if i < Int(n):
        dst[unsafe_offset=i] = Int32(0) if i < Int(na) else Int32(1)


def _two_group_codes(ctx: DeviceContext, n: Int, na: Int) raises -> DeviceBuffer[DType.int32]:
    """logrank_test's group codes, A 0 and B 1 (survival/door_run.mojo `surv_group_codes`), written on the device."""
    var codes = _new_i(ctx, n)
    ctx.enqueue_function[k_two_group_codes](
        codes.unsafe_ptr(), Int32(n), Int32(na), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    return codes^


# ================================================================ what the refusals read of lent words (lane w911)

#: rows a thread of `k_scan_chunk` reads: long enough that the fold over the chunks is short
comptime _SCAN_CHUNK = 1024


@always_inline
def _whole(w: UInt64) -> Bool:
    """Whether the finite float64 of bits `w` is a whole number: no fraction bit below its exponent."""
    var size = w & UInt64(0x7FFFFFFFFFFFFFFF)
    if size == 0:
        return True
    var e = Int(size >> 52) - 1023
    if e < 0:
        return False
    if e >= 52:
        return True
    return (size & ((UInt64(1) << UInt64(52 - e)) - UInt64(1))) == 0


def k_scan_chunk(x: WP64, events: WP64, has_events: Int32, at: UInt64, n: Int64, parts: WP64):
    """One thread per chunk of _SCAN_CHUNK rows: its SCAN_* flags and the sort keys of its smallest and largest value
    (`wkey`; a NaN is never compared: SCAN_NOT_FINITE says so)."""
    var c = _tid()
    var lo = c * _SCAN_CHUNK
    if lo >= Int(n):
        return
    var flags = 0
    var least = ~UInt64(0)
    var most = UInt64(0)
    for i in range(lo, min(lo + _SCAN_CHUNK, Int(n))):
        var w = x[unsafe_offset=i]
        if (w & UInt64(0x7FFFFFFFFFFFFFFF)) >= UInt64(0x7FF0000000000000):
            flags |= SCAN_NOT_FINITE
        if not weq(w, W_ZERO) and not weq(w, W_ONE):
            flags |= SCAN_NOT_BINARY
        var key = wkey(w)
        if key <= wkey(W_ZERO):
            flags |= SCAN_NOT_POSITIVE
        if has_events == 1 and weq(w, at) and weq(events[unsafe_offset=i], W_ZERO):
            flags |= SCAN_CENSORED_AT
        if has_events == 2 and i > 0 and not wgt(w, x[unsafe_offset=i - 1]):
            flags |= SCAN_NOT_RISING
        if has_events == 3 and not _whole(w):
            flags |= SCAN_NOT_WHOLE
        least = min(least, key)
        most = max(most, key)
    parts[unsafe_offset=3 * c] = UInt64(flags)
    parts[unsafe_offset=3 * c + 1] = least
    parts[unsafe_offset=3 * c + 2] = most


@always_inline
def _unkey(key: UInt64) -> UInt64:
    """The word of a `wkey` key (either zero's is +0)."""
    if (key & UInt64(0x8000000000000000)) != 0:
        return key & UInt64(0x7FFFFFFFFFFFFFFF)
    return ~key


def k_scan_fold(parts: WP64, chunks: Int32, dst: WP64):
    """One thread: the chunks' flags together, the smallest and the largest value."""
    if _tid() != 0:
        return
    var flags = UInt64(0)
    var least = ~UInt64(0)
    var most = UInt64(0)
    for c in range(Int(chunks)):
        flags |= parts[unsafe_offset=3 * c]
        least = min(least, parts[unsafe_offset=3 * c + 1])
        most = max(most, parts[unsafe_offset=3 * c + 2])
    dst[unsafe_offset=0] = flags
    dst[unsafe_offset=1] = _unkey(least)
    dst[unsafe_offset=2] = _unkey(most)


def scan_device(r: ScanRequest) raises:
    """RUN_SCAN: two launches over the lent words where they lie, SCAN_WORDS words home."""
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    var n = r.n
    var chunks = (n + _SCAN_CHUNK - 1) // _SCAN_CHUNK
    # (below 0, the word of a member's slot, its rows as float64 words: a percentile read's probabilities)
    var x = surv_up_w(ctx, r.x, n) if r.x < 0 else device_view[DType.uint64](ctx, r.x, n)
    var beside = r.events > 0
    var asked = 1 if beside else (2 if r.events == SCAN_RISING else (3 if r.events == SCAN_WHOLE else 0))
    var events = device_view[DType.uint64](ctx, r.events, n) if beside else x.copy()
    var parts = surv_new_w(ctx, 3 * chunks)
    ctx.enqueue_function[k_scan_chunk](
        x.unsafe_ptr(), events.unsafe_ptr(), Int32(asked), bitcast[DType.uint64](r.at),
        Int64(n), parts.unsafe_ptr(), grid_dim=(_grid(chunks), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var answer = surv_new_w(ctx, SCAN_WORDS)
    ctx.enqueue_function[k_scan_fold](
        parts.unsafe_ptr(), Int32(chunks), answer.unsafe_ptr(), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
    )
    surv_down_w(ctx, answer, SCAN_WORDS, r.out)
    _ = x^
    _ = events^
    _ = parts^
    _ = answer^


def k_sch_codes(order: IP32, owner: IP32, codes: IP32, n: Int32):
    """Sorted position q's label segment as its row's code (codes in ascending label order)."""
    var q = _tid()
    if q < Int(n):
        codes[unsafe_offset=Int(order[unsafe_offset=q])] = owner[unsafe_offset=q]


def strata_codes_on(ctx: DeviceContext, mut ld: DeviceBuffer[DType.uint64], n: Int, mut sorter: Sorter,
                    mut codes: DeviceBuffer[DType.int32]) raises -> Int:
    """The n >= 1 stratum or group labels' codes 0 .. k-1 in ascending label order, on the device (survival/cox_tv.mojo
    `encode_codes`); answers k."""
    sorter.by_words(ctx, ld.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
    var flags = ctx.enqueue_create_buffer[DType.int32](n)
    var excl = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[k_uniq_flags](
        sorter.vals.unsafe_ptr(), ld.unsafe_ptr(), Int32(n), flags.unsafe_ptr(), excl.unsafe_ptr(),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var lbounds = ctx.enqueue_create_buffer[DType.int32](n + 1)
    var owner = ctx.enqueue_create_buffer[DType.int32](n)
    var k = _segments(ctx, flags.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), excl, n, sorter.bsum,
                      lbounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                      owner.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), True)
    ctx.enqueue_function[k_sch_codes](
        sorter.order(), owner.unsafe_ptr(), codes.unsafe_ptr(), Int32(n),
        grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = flags^
    _ = excl^
    _ = lbounds^
    _ = owner^
    return k


def codes_device(r: CodesRequest) raises:
    """RUN_CODES: the codes of lent labels, left on the device; how many labels there are, home."""
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    var labels = device_view[DType.uint64](ctx, r.labels, r.n)
    var codes = device_view[DType.int32](ctx, r.codes, r.n)
    var sorter = Sorter(ctx, r.n)
    fp(r.out)[unsafe_offset=0] = Float64(strata_codes_on(ctx, labels, r.n, sorter, codes))  # (waits)
    _ = labels^
    _ = codes^
    _ = sorter^


def logrank_zv_device(r: LogrankRequest) raises:
    """RUN of a log-rank request on the device: one upload of the inputs, the steps of `logrank_zv_host` one unit per
    thread, one download of Z and V. Host work: the segment count (one word, it sizes the next buffers)."""
    var ctx = process_ctx[SURVIVAL_FN_CTX_SLOT]()
    var n = r.n
    var k = r.k
    # one array per input, or the two groups' joined here (lane w911; `LogrankRequest.nb`: A's words, then B's)
    var nb = r.nb
    var dur = (_joined_w(ctx, r.dur, r.dur_b, n - nb, nb, r.there & LR_THERE_DUR, r.there & LR_THERE_DUR_B)
               if nb > 0 else _in_w(ctx, r.dur, n, r.there & LR_THERE_DUR))
    var ev = (_joined_w(ctx, r.ev, r.ev_b, n - nb, nb, r.there & LR_THERE_EV, r.there & LR_THERE_EV_B)
              if nb > 0 else _in_w(ctx, r.ev, n, r.there & LR_THERE_EV))
    var wt = (_joined_w(ctx, r.wt, r.wt_b, n - nb, nb, r.there & LR_THERE_WT, r.there & LR_THERE_WT_B)
              if nb > 0 else _in_w(ctx, r.wt, n, r.there & LR_THERE_WT))
    var codes: DeviceBuffer[DType.int32]
    if nb > 0:
        codes = _two_group_codes(ctx, n, n - nb)
    elif (r.there & LR_THERE_CODES) != 0:
        codes = device_view[DType.int32](ctx, r.codes, n)
    else:
        codes = surv_up_i(ctx, r.codes, n)
    var tb = surv_new_w(ctx, n)
    var eb = surv_new_w(ctx, n)
    ctx.enqueue_function[k_lr_prep](
        dur.unsafe_ptr(), ev.unsafe_ptr(), Int32(1) if r.t0 >= 0.0 else Int32(0), bitcast[DType.uint64](r.t0),
        tb.unsafe_ptr(), eb.unsafe_ptr(), Int32(n), grid_dim=(_grid(n), 1, 1), block_dim=(SURV_TPB, 1, 1),
    )
    var sorter = Sorter(ctx, n)
    sorter.by_words(ctx, tb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), False)
    var bounds = _new_i(ctx, n + 1)
    var dummy = _new_i(ctx, 1)
    var s_count = _unique_segments(ctx, sorter.vals.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                   tb.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, sorter.bsum,
                                   bounds.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                                   dummy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    var ids = sorter.order()
    var nc = scan_chunks(s_count)
    var km1 = k - 1
    var ne = km1 * km1
    var sk = s_count * k
    var d = _lr_filled(ctx, sk, W_ZERO)
    var rr = _lr_filled(ctx, sk, W_ZERO)
    var at = surv_new_w(ctx, sk)
    var rtot = surv_new_w(ctx, k * nc)
    var roff = surv_new_w(ctx, k * nc)
    var gtot = surv_new_w(ctx, k)
    var big_n = surv_new_w(ctx, s_count)
    var big_d = surv_new_w(ctx, s_count)
    var weight = _lr_filled(ctx, s_count, W_ONE)
    var factor = _lr_filled(ctx, s_count, W_ZERO)
    var sg = (_grid(s_count), 1, 1)
    var tpb = (SURV_TPB, 1, 1)
    ctx.enqueue_function[k_lr_count](
        Int32(k), ids, bounds.unsafe_ptr(), eb.unsafe_ptr(), wt.unsafe_ptr(), codes.unsafe_ptr(), d.unsafe_ptr(),
        rr.unsafe_ptr(), Int32(s_count), grid_dim=sg, block_dim=tpb,
    )
    ctx.enqueue_function[k_lr_risk_part](
        Int32(nc), Int32(k), Int32(s_count), rr.unsafe_ptr(), rtot.unsafe_ptr(), grid_dim=(_grid(k * nc), 1, 1),
        block_dim=tpb,
    )
    ctx.enqueue_function[k_lr_risk_offsets](
        Int32(nc), Int32(k), rtot.unsafe_ptr(), roff.unsafe_ptr(), gtot.unsafe_ptr(), grid_dim=(_grid(k), 1, 1),
        block_dim=tpb,
    )
    ctx.enqueue_function[k_lr_risk](
        Int32(nc), Int32(k), Int32(s_count), rr.unsafe_ptr(), at.unsafe_ptr(), roff.unsafe_ptr(), gtot.unsafe_ptr(),
        grid_dim=(_grid(k * nc), 1, 1), block_dim=tpb,
    )
    ctx.enqueue_function[k_lr_totals](
        Int32(k), Int32(r.weighting), d.unsafe_ptr(), at.unsafe_ptr(), big_n.unsafe_ptr(), big_d.unsafe_ptr(),
        weight.unsafe_ptr(), Int32(s_count), grid_dim=sg, block_dim=tpb,
    )
    var ptot = _lr_filled(ctx, nc, W_ONE)
    var poff = _lr_filled(ctx, nc, W_ONE)
    var cn = _lr_filled(ctx, s_count, W_ZERO)
    var ce = _lr_filled(ctx, s_count, W_ZERO)
    var ctot = _lr_filled(ctx, nc, W_ZERO)
    var ltot = _lr_filled(ctx, nc, W_ZERO)
    var loff = _lr_filled(ctx, nc, W_ZERO)
    var lterm = _lr_filled(ctx, s_count, W_ZERO)
    var cdead = _new_i(ctx, nc)
    var dead = _new_i(ctx, 1)
    var cg = (_grid(nc), 1, 1)
    var one = (1, 1, 1)
    if r.weighting == LR_PETO:
        ctx.enqueue_function[k_lr_peto_part](
            Int32(s_count), Int32(nc), big_n.unsafe_ptr(), big_d.unsafe_ptr(), ptot.unsafe_ptr(), grid_dim=cg,
            block_dim=tpb,
        )
        ctx.enqueue_function[k_lr_peto_offsets](
            Int32(nc), ptot.unsafe_ptr(), poff.unsafe_ptr(), grid_dim=one, block_dim=one,
        )
        ctx.enqueue_function[k_lr_peto_scan](
            Int32(s_count), Int32(nc), big_n.unsafe_ptr(), big_d.unsafe_ptr(), weight.unsafe_ptr(),
            poff.unsafe_ptr(), grid_dim=cg, block_dim=tpb,
        )
    elif r.weighting == LR_FLEMING_HARRINGTON:
        ctx.enqueue_function[k_lr_fill_i](
            cdead.unsafe_ptr(), Int32(nc), Int32(s_count), grid_dim=cg, block_dim=tpb,
        )
        ctx.enqueue_function[k_lr_fh_plain](
            ids, bounds.unsafe_ptr(), ev.unsafe_ptr(), eb.unsafe_ptr(), cn.unsafe_ptr(), ce.unsafe_ptr(),
            Int32(s_count), grid_dim=sg, block_dim=tpb,
        )
        ctx.enqueue_function[k_lr_fh_count](
            Int32(s_count), Int32(nc), cn.unsafe_ptr(), ctot.unsafe_ptr(), grid_dim=cg, block_dim=tpb,
        )
        ctx.enqueue_function[k_lr_fh_removed](
            Int32(nc), ctot.unsafe_ptr(), loff.unsafe_ptr(), grid_dim=one, block_dim=one,
        )
        ctx.enqueue_function[k_lr_fh_logs](
            Int32(s_count), Int32(nc), wint(n), cn.unsafe_ptr(), ce.unsafe_ptr(), loff.unsafe_ptr(),
            lterm.unsafe_ptr(), ltot.unsafe_ptr(), cdead.unsafe_ptr(), grid_dim=cg, block_dim=tpb,
        )
        ctx.enqueue_function[k_lr_fh_offsets](
            Int32(nc), Int32(s_count), ltot.unsafe_ptr(), loff.unsafe_ptr(), cdead.unsafe_ptr(), dead.unsafe_ptr(),
            grid_dim=one, block_dim=one,
        )
        ctx.enqueue_function[k_lr_fh_scan](
            Int32(s_count), Int32(nc), dead.unsafe_ptr(), ce.unsafe_ptr(), lterm.unsafe_ptr(), loff.unsafe_ptr(),
            weight.unsafe_ptr(), bitcast[DType.uint64](r.p), bitcast[DType.uint64](r.q), grid_dim=cg, block_dim=tpb,
        )
    ctx.enqueue_function[k_lr_factors](
        big_n.unsafe_ptr(), big_d.unsafe_ptr(), weight.unsafe_ptr(), factor.unsafe_ptr(), Int32(s_count), grid_dim=sg,
        block_dim=tpb,
    )
    var zpart = surv_new_w(ctx, k * nc)
    var vpart = surv_new_w(ctx, ne * nc)
    var z = surv_new_w(ctx, k)
    var v = surv_new_w(ctx, ne)
    ctx.enqueue_function[k_lr_z_part](
        Int32(nc), Int32(k), Int32(s_count), d.unsafe_ptr(), at.unsafe_ptr(), big_n.unsafe_ptr(), big_d.unsafe_ptr(),
        weight.unsafe_ptr(), zpart.unsafe_ptr(), grid_dim=(_grid(k * nc), 1, 1), block_dim=tpb,
    )
    ctx.enqueue_function[k_lr_z_total](
        Int32(nc), Int32(k), zpart.unsafe_ptr(), z.unsafe_ptr(), grid_dim=(_grid(k), 1, 1), block_dim=tpb,
    )
    if ne > 0:
        ctx.enqueue_function[k_lr_v_part](
            Int32(nc), Int32(km1), Int32(k), Int32(s_count), at.unsafe_ptr(), big_n.unsafe_ptr(), factor.unsafe_ptr(),
            vpart.unsafe_ptr(), grid_dim=(_grid(ne * nc), 1, 1), block_dim=tpb,
        )
        ctx.enqueue_function[k_lr_v_total](
            Int32(nc), Int32(ne), vpart.unsafe_ptr(), v.unsafe_ptr(), grid_dim=(_grid(ne), 1, 1), block_dim=tpb,
        )
    surv_down_w(ctx, z, k, r.out_z)
    surv_down_w(ctx, v, ne, r.out_v)
    # every buffer a launch read lives to the downloads above
    _ = dur^
    _ = ev^
    _ = wt^
    _ = codes^
    _ = tb^
    _ = eb^
    _ = sorter^
    _ = bounds^
    _ = dummy^
    _ = d^
    _ = rr^
    _ = at^
    _ = rtot^
    _ = roff^
    _ = gtot^
    _ = big_n^
    _ = big_d^
    _ = weight^
    _ = factor^
    _ = ptot^
    _ = poff^
    _ = cn^
    _ = ce^
    _ = ctot^
    _ = ltot^
    _ = loff^
    _ = lterm^
    _ = cdead^
    _ = dead^
    _ = zpart^
    _ = vpart^
    _ = z^
    _ = v^


def run_device(address: Int, count: Int) raises:
    """RUN of a request on the device column (operation 0 of the GPU image's typed table, survival/native_entry.mojo)."""
    var reader = WordReader(address, count)
    var op = reader.op()
    if op == RUN_COX_FIT:
        cox_fit_device(CoxFitRequest.read(reader))
    elif op == RUN_COX_FIT_MANY:
        cox_fit_device_many(CoxFitRequest.read_many(reader))
    elif op == RUN_COX_PREDICT:
        cox_predict_device(CoxPredictRequest.read(reader))
    elif op == RUN_PAIRS or op == RUN_AUC or op == RUN_BRIER:
        metric_device(MetricRequest.read(op, reader))
    elif op == RUN_LOGRANK:
        logrank_zv_device(LogrankRequest.read(reader))
    elif op == RUN_SCAN:
        scan_device(ScanRequest.read(reader))
    elif op == RUN_CODES:
        codes_device(CodesRequest.read(reader))
    elif op == RUN_KM_FIT:
        # lane gpu-owed (2026-12-02): Kaplan-Meier on the device (survival/km_device.mojo)
        km_fit_device(process_ctx[SURV_DEVCTX_SLOT](), KmFitRequest.read(reader))
    elif op == RUN_KM_AT:
        km_at_device(process_ctx[SURV_DEVCTX_SLOT](), KmAtRequest.read(reader))
    else:
        raise Error("RuntimeError: unknown survival request " + String(op))
