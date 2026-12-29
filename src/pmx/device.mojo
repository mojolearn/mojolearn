# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the pharmacometric simulation diagnostics (`mojolearn.pharmacometrics`): the visual
predictive check and the NPDE / NPD with their summary tests, as kernels over independent units
(a replicate and subject, a replicate and observation, a bin, a subject), all in one stream; the host reads back only
the outputs, the status flags and the two sizes it must allocate by (the scratch of `npde`). The math of every unit
is pmx/words.mojo's, which pmx/host.mojo runs on the CPU column: the same bits on every vendor and the host.

THE SEGMENTED QUANTILE (`pmx_segq_device`) is the one order statistic every result reads: values with a segment id
(an id >= n_seg excludes the value) are sorted ascending by value (stable LSD radix, core/stable_radix_sort.mojo,
integer keys only), then stably by segment, so each segment's values are contiguous and ascending, ties in input
order; a segment's bounds are two binary searches, its censored count (-inf values) a third, and each type 7
quantile reads two sorted values. No atomics and no float accumulation: the order is a pure function of the input.

Called from pmx/native_device.mojo with the GIL released. Typed Mojo only: no Python.
"""
from std.math import ceildiv
from std.memory import bitcast, stack_allocation
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.atomic import Atomic

from core.neural_context import process_ctx
from core.device_zero import enqueue_fill_n
from core.device_fold import (
    fold_blocks, device_sum_i32, device_exclusive_scan_total, scan_total_blocks, _sum_f32_kernel,
)
from core.device_scan import SCAN_TPB
from core.stable_radix_sort import (
    stable_radix_sort_pairs_u32, stable_radix_counts_len, stable_radix_bsum_len, key_bits_for,
)
from checks.numerics import identical_ndtri, _nd_nan, _nd_inf, _nd_div, _nd_mul, _nd_sub, _nd_add, ftz, identical_sqrt
from pmx.words import (
    PMX_OK, PMX_DECORR_CHOLESKY, PMX_JACOBI_SWEEPS, pmx_rep_mean, pmx_cov_store, pmx_chol_pivot, pmx_chol_below,
    pmx_jacobi_init, pmx_jacobi_converged, pmx_jacobi_cs, pmx_rotate_cols, pmx_rotate_rows, pmx_isqrt_entry,
    pmx_matvec_row, pmx_forward_solve,
    PF, PI, PU, PMX_ERR_NONFINITE, PMX_ERR_NOT_PD, PMX_ERR_PRED_LB,
    PMX_ERR_SUBJECT_SIZE, PMX_ERR_STRATUM, PMX_MAX_SUBJECT_OBS, PMX_SUM_X, PMX_SUM_D2, PMX_SUM_D3, PMX_SUM_D4,
    PMX_SUM_MTM, PMX_SUM_AY, PMX_SUM_SLOTS, PMX_TEST_SLOTS,
    pmx_is_finite, pmx_order_key, pmx_type7_position, pmx_type7_value,
    pmx_censor, pmx_pred_correct, pmx_bin_of, pmx_bin_mid, pmx_lower_bound_u32, pmx_pd_value, pmx_subject_scratch,
    pmx_npde_subject, pmx_moment_terms, pmx_sw_term, pmx_tests_finish,
    PMX_CENS_OMIT, PMX_CENS_CDF, PMX_CENS_IPRED, PMX_CENS_PPRED, PMX_CENS_LIMIT, PMX_DRAW_PDE, PMX_DRAW_PD, pmx_draw,
    pmx_smooth_value, pmx_below_list, pmx_censored_value, pmx_simulated_value,
)
# PMX_FLAGS: one status word per PMX_ERR_* code; a kernel only ever stores 1 into a word, so the race is benign
# and exact.
from pmx.request import PmxVpcArgs, PMX_FLAGS, pmx_count_probs

#: This family's ONE process-lifetime DeviceContext slot (a context per call exhausts Metal command queues).
#: It is the session's (core/session_queue.mojo): a session's tensor is read where it lies.
from core.science_ctx_slots import PMX_CTX_SLOT
from core.session_queue import on_session_queue
from core.device_lent import handed_land, handed_words
comptime PMX_TPB = 256

comptime _HF = MutPointer[Float32, MutUntrackedOrigin]


from core.launch_words import launch_tid as _tid


def _grid(n: Int) -> Int:
    return max(1, ceildiv(n, PMX_TPB))


def _hf(addr: Int) -> _HF:
    return _HF(unsafe_from_address=addr)


def pmx_ctx() raises -> DeviceContext:
    comptime assert on_session_queue(PMX_CTX_SLOT), "core/session_queue.mojo lists the slots of core/science_ctx_slots.mojo"
    return process_ctx[PMX_CTX_SLOT]()


def _upload_f32(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    """An input of n words: uploaded, or a lent array's own (core/device_lent.mojo; lane w923), as `_upload_i32`."""
    return handed_words[DType.float32](ctx, addr, n)


def _upload_i32(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int32]:
    return handed_words[DType.int32](ctx, addr, n)


def _upload_list(ctx: DeviceContext, values: List[Float32]) raises -> DeviceBuffer[DType.float32]:
    var buf = ctx.enqueue_create_buffer[DType.float32](max(1, len(values)))
    if len(values) > 0:
        var head = buf.create_sub_buffer[DType.float32](0, len(values))
        ctx.enqueue_copy(dst_buf=head, src_ptr=values.unsafe_ptr())
        _ = head^
    ctx.synchronize()  # `values` is the caller's List: the copy completes before it can be freed
    return buf^


def _download_f32(ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], addr: Int, n: Int) raises:
    """An answer of n words: downloaded, or copied into its own device words (a hand-off word), as `_download_i32`."""
    if n > 0:
        var head = buf.create_sub_buffer[DType.float32](0, n)
        handed_land[DType.float32, True](ctx, head, addr, n)
        _ = head^


def _download_i32(ctx: DeviceContext, mut buf: DeviceBuffer[DType.int32], addr: Int, n: Int) raises:
    if n > 0:
        var head = buf.create_sub_buffer[DType.int32](0, n)
        handed_land[DType.int32, True](ctx, head, addr, n)
        _ = head^


def _new_flags(ctx: DeviceContext) raises -> DeviceBuffer[DType.int32]:
    var flags = ctx.enqueue_create_buffer[DType.int32](PMX_FLAGS)
    enqueue_fill_n[DType.int32](ctx, flags, PMX_FLAGS, Int32(0))
    return flags^


def _read_flags(ctx: DeviceContext, mut flags: DeviceBuffer[DType.int32]) raises -> Int:
    """Synchronizes; the lowest PMX_ERR_* code whose word is set, else 0."""
    var host = ctx.enqueue_create_host_buffer[DType.int32](PMX_FLAGS)
    ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=flags)
    ctx.synchronize()
    var code = 0
    for i in range(1, PMX_FLAGS):  # small-loop(over the fixed status words)
        if code == 0 and host.unsafe_ptr().unsafe_load(i) != Int32(0):
            code = i
    _ = host^
    return code


# ----------------------------------------------------------------------------------------------- kernels ----


def pmx_check_finite_kernel(v: PF, n_in: Int32, flags: PI):
    var i = _tid()
    if i < Int(n_in) and not pmx_is_finite(v.unsafe_load(i)):
        flags.unsafe_store(PMX_ERR_NONFINITE, Int32(1))


def pmx_check_pred_kernel(pred: PF, n_in: Int32, lower: Float32, flags: PI):
    var i = _tid()
    if i < Int(n_in) and not (pred.unsafe_load(i) > lower):
        flags.unsafe_store(PMX_ERR_PRED_LB, Int32(1))


def pmx_strata_fold_kernel(codes: PI, n_in: Int32, part: PI, width_in: Int32):
    """Thread t of the grid: part[2 t] = the largest and part[2 t + 1] the smallest of codes[t w .. (t + 1) w)
    (w = width; exact integer folds, order free). Run twice: over the codes, then over the partials' pairs."""
    var t = _tid()
    var n = Int(n_in)
    var w = Int(width_in)
    var first = t * w
    if first >= n:
        return
    var hi = Int32(-1)
    var lo = Int32(0)
    for i in range(first, min(n, first + w)):  # small-loop(over one thread's share of the codes)
        var c = codes.unsafe_load(i)
        if c > hi:
            hi = c
        if c < lo:
            lo = c
    part.unsafe_store(2 * t, hi)
    part.unsafe_store(2 * t + 1, lo)


def pmx_pair_fold_kernel(part: PI, pairs_in: Int32, width_in: Int32, dst: PI):
    """One level of the partial pairs' fold (lane audit-devices, 2026-11-29; was one thread folding every pair):
    thread t folds pairs [t w, t w + w) into dst[2 t] = the max of their maxima, dst[2 t + 1] = the min of their
    minima. An exact integer fold, so the levels' split gives the one thread's answer."""
    var t = _tid()
    var pairs = Int(pairs_in)
    var w = Int(width_in)
    var first = t * w
    if first >= pairs:
        return
    var hi = Int32(-1)
    var lo = Int32(0)
    for i in range(first, min(pairs, first + w)):  # small-loop(over one thread's share of the pairs, at most w)
        if part.unsafe_load(2 * i) > hi:
            hi = part.unsafe_load(2 * i)
        if part.unsafe_load(2 * i + 1) < lo:
            lo = part.unsafe_load(2 * i + 1)
    dst.unsafe_store(2 * t, hi)
    dst.unsafe_store(2 * t + 1, lo)


# ---- the segmented quantile ----


def pmx_value_key_kernel(vals: PF, n_in: Int32, keys: PU, idx: PU):
    var i = _tid()
    if i < Int(n_in):
        keys.unsafe_store(i, pmx_order_key(vals.unsafe_load(i)))
        idx.unsafe_store(i, UInt32(i))


def pmx_segment_key_kernel(segs: PU, idx: PU, n_in: Int32, keys: PU):
    var i = _tid()
    if i < Int(n_in):
        keys.unsafe_store(i, segs.unsafe_load(Int(idx.unsafe_load(i))))


def pmx_bounds_kernel(keys: PU, n_in: Int32, n_seg_in: Int32, vals: PF, idx: PU,
                      start: PI, cnt: PI, cens: PI):
    """Segment s: its first sorted position, its length and its count of -inf values (they sort first)."""
    var s = _tid()
    if s >= Int(n_seg_in):
        return
    var n = Int(n_in)
    var lo = pmx_lower_bound_u32(keys, 0, n, UInt32(s))
    var hi = pmx_lower_bound_u32(keys, lo, n, UInt32(s + 1))
    start.unsafe_store(s, Int32(lo))
    cnt.unsafe_store(s, Int32(hi - lo))
    var ninf = -_nd_inf()
    var a = lo
    var b = hi
    while a < b:  # small-loop(binary search for the first value above -inf)
        var mid = (a + b) // 2
        if vals.unsafe_load(Int(idx.unsafe_load(mid))) == ninf:
            a = mid + 1
        else:
            b = mid
    cens.unsafe_store(s, Int32(a - lo))


def pmx_quantile_kernel(vals: PF, idx: PU, start: PI, cnt: PI, probs: PF, n_p_in: Int32, n_seg_in: Int32, q: PF):
    """q[s n_p + p] = the type 7 quantile probs[p] of segment s (NaN for an empty segment)."""
    var t = _tid()
    var n_p = Int(n_p_in)
    if t >= Int(n_seg_in) * n_p:
        return
    var s = t // n_p
    var c = Int(cnt.unsafe_load(s))
    if c == 0:
        q.unsafe_store(t, _nd_nan())
        return
    var base = Int(start.unsafe_load(s))
    var pos = pmx_type7_position(c, probs.unsafe_load(t % n_p))
    var j = pos[0]
    var lo = vals.unsafe_load(Int(idx.unsafe_load(base + j)))
    var hi = vals.unsafe_load(Int(idx.unsafe_load(base + min(j + 1, c - 1))))
    q.unsafe_store(t, pmx_type7_value(lo, hi, pos[1]))


struct PmxSegq(Movable):
    """The sorted order and the bounds of one segmented quantile, kept on the device for later reads."""
    var order: DeviceBuffer[DType.uint32]
    var start: DeviceBuffer[DType.int32]
    var cnt: DeviceBuffer[DType.int32]
    var cens: DeviceBuffer[DType.int32]

    def __init__(out self, var order: DeviceBuffer[DType.uint32], var start: DeviceBuffer[DType.int32],
                 var cnt: DeviceBuffer[DType.int32], var cens: DeviceBuffer[DType.int32]):
        self.order = order^
        self.start = start^
        self.cnt = cnt^
        self.cens = cens^


def pmx_segq_device(ctx: DeviceContext, mut vals: DeviceBuffer[DType.float32], mut segs: DeviceBuffer[DType.uint32],
                    n: Int, n_seg: Int, mut probs: DeviceBuffer[DType.float32], n_p: Int,
                    mut q: DeviceBuffer[DType.float32]) raises -> PmxSegq:
    """The type 7 quantiles probs[0:n_p] of every segment (module note) into q[0 : n_seg n_p]. Enqueued only."""
    var keys = ctx.enqueue_create_buffer[DType.uint32](max(1, n))
    var idx = ctx.enqueue_create_buffer[DType.uint32](max(1, n))
    var tkeys = ctx.enqueue_create_buffer[DType.uint32](max(1, n))
    var tidx = ctx.enqueue_create_buffer[DType.uint32](max(1, n))
    var counts = ctx.enqueue_create_buffer[DType.int32](stable_radix_counts_len(max(1, n)))
    var bsum = ctx.enqueue_create_buffer[DType.int32](stable_radix_bsum_len(max(1, n)))
    ctx.enqueue_function[pmx_value_key_kernel](
        vals.unsafe_ptr(), Int32(n), keys.unsafe_ptr(), idx.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB,
    )
    stable_radix_sort_pairs_u32(ctx, n, 32, keys, idx, tkeys, tidx, counts, bsum)
    ctx.enqueue_function[pmx_segment_key_kernel](
        segs.unsafe_ptr(), idx.unsafe_ptr(), Int32(n), keys.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB,
    )
    # the excluded id is n_seg itself (every caller's sentinel), so the keys are below 2^key_bits_for(n_seg)
    stable_radix_sort_pairs_u32(ctx, n, key_bits_for(n_seg), keys, idx, tkeys, tidx, counts, bsum)
    var start = ctx.enqueue_create_buffer[DType.int32](max(1, n_seg))
    var cnt = ctx.enqueue_create_buffer[DType.int32](max(1, n_seg))
    var cens = ctx.enqueue_create_buffer[DType.int32](max(1, n_seg))
    ctx.enqueue_function[pmx_bounds_kernel](
        keys.unsafe_ptr(), Int32(n), Int32(n_seg), vals.unsafe_ptr(), idx.unsafe_ptr(),
        start.unsafe_ptr(), cnt.unsafe_ptr(), cens.unsafe_ptr(), grid_dim=_grid(n_seg), block_dim=PMX_TPB,
    )
    if n_p > 0:
        ctx.enqueue_function[pmx_quantile_kernel](
            vals.unsafe_ptr(), idx.unsafe_ptr(), start.unsafe_ptr(), cnt.unsafe_ptr(), probs.unsafe_ptr(),
            Int32(n_p), Int32(n_seg), q.unsafe_ptr(), grid_dim=_grid(n_seg * n_p), block_dim=PMX_TPB,
        )
    ctx.synchronize()  # the sort's temporaries are freed when this returns
    _ = keys^
    _ = tkeys^
    _ = tidx^
    _ = counts^
    _ = bsum^
    return PmxSegq(idx^, start^, cnt^, cens^)


# ---- the visual predictive check ----


def pmx_bin_kernel(x: PF, edges: PF, n_bins_in: Int32, strata: PI, has_strata: Int32, n_in: Int32,
                   g_count_in: Int32, seg: PU):
    """seg[j] = stratum * n_bins + bin of observation j, or the sentinel g_count outside the bins."""
    var j = _tid()
    if j >= Int(n_in):
        return
    var n_bins = Int(n_bins_in)
    var b = pmx_bin_of(x.unsafe_load(j), edges, n_bins)
    var s = Int(strata.unsafe_load(j)) if has_strata != Int32(0) else 0
    seg.unsafe_store(j, UInt32(Int(g_count_in)) if b < 0 else UInt32(s * n_bins + b))


def pmx_vpc_value_kernel(src: PF, n_total_in: Int32, n_in: Int32, pred: PF, pred_bin: PF, seg: PU,
                         g_count_in: Int32, correct: Int32, lower: Float32, lloq: Float32, uloq: Float32, dst: PF):
    """dst[t] = the censored (raw scale), then prediction-corrected value of src[t], column t % n."""
    var t = _tid()
    if t >= Int(n_total_in):
        return
    var j = t % Int(n_in)
    var y = src.unsafe_load(t)
    var c = pmx_censor(y, lloq, uloq)
    if pmx_is_finite(c) and correct != Int32(0):
        var g = Int(seg.unsafe_load(j))
        if g < Int(g_count_in):
            c = pmx_pred_correct(y, pred.unsafe_load(j), pred_bin.unsafe_load(g), lower)
    dst.unsafe_store(t, c)


def pmx_sim_segment_kernel(seg: PU, n_in: Int32, n_rep_in: Int32, g_count_in: Int32, dst: PU):
    """dst[r n + j] = r G + seg[j] (the sentinel R G for an observation outside the bins)."""
    var t = _tid()
    var n = Int(n_in)
    var g_count = Int(g_count_in)
    if t >= n * Int(n_rep_in):
        return
    var g = Int(seg.unsafe_load(t % n))
    dst.unsafe_store(t, UInt32(g_count * Int(n_rep_in)) if g >= g_count else UInt32((t // n) * g_count + g))


def pmx_bin_mid_kernel(x: PF, order: PU, start: PI, cnt: PI, edges: PF, n_bins_in: Int32, g_count_in: Int32,
                       mode: Int32, dst: PF):
    """Bin g: the mean of its x in sorted order (mode 0, vpc's bin_mid='mean'; NaN when empty) or the middle of its
    edges (mode 1)."""
    var g = _tid()
    if g >= Int(g_count_in):
        return
    var b = g % Int(n_bins_in)
    dst.unsafe_store(g, pmx_bin_mid(x, order, Int(start.unsafe_load(g)), Int(cnt.unsafe_load(g)),
                                    edges.unsafe_load(b), edges.unsafe_load(b + 1), Int(mode)))


def pmx_fraction_kernel(cens: PI, cnt: PI, n_seg_in: Int32, dst: PF):
    """dst[s] = cens[s] / cnt[s] (NaN for an empty segment)."""
    var s = _tid()
    if s >= Int(n_seg_in):
        return
    var c = Int(cnt.unsafe_load(s))
    dst.unsafe_store(s, _nd_nan() if c == 0 else _nd_div(Float32(Int(cens.unsafe_load(s))), Float32(c)))


def pmx_replicate_segment_kernel(vals: PF, n_total_in: Int32, period_in: Int32, dst: PU):
    """dst[t] = t % period (the bin-and-level a replicate's value belongs to), or the sentinel period for NaN."""
    var t = _tid()
    if t >= Int(n_total_in):
        return
    var period = Int(period_in)
    var v = vals.unsafe_load(t)
    dst.unsafe_store(t, UInt32(period) if v != v else UInt32(t % period))


# ---- npde ----


def pmx_keep_kernel(y: PF, n_in: Int32, lloq: Float32, keep: PI):
    var j = _tid()
    if j < Int(n_in):
        keep.unsafe_store(j, Int32(0) if y.unsafe_load(j) < lloq else Int32(1))


def pmx_subject_size_kernel(ids: PI, n_in: Int32, length: PI, words: PI, flags: PI):
    """At a subject's first row (the ID changes, NONMEM's rule): its row count and its scratch words; 0 elsewhere."""
    var j = _tid()
    var n = Int(n_in)
    if j >= n:
        return
    var me = ids.unsafe_load(j)
    if j > 0 and ids.unsafe_load(j - 1) == me:
        length.unsafe_store(j, Int32(0))
        words.unsafe_store(j, Int32(0))
        return
    var e = j + 1
    while e < n and ids.unsafe_load(e) == me and e - j <= PMX_MAX_SUBJECT_OBS:  # small-loop(over one subject's rows)
        e += 1
    var n_i = e - j
    if n_i > PMX_MAX_SUBJECT_OBS:
        flags.unsafe_store(PMX_ERR_SUBJECT_SIZE, Int32(1))
        n_i = PMX_MAX_SUBJECT_OBS
    length.unsafe_store(j, Int32(n_i))
    # a large subject (THE BLOCK FORM) adds one replicate row of n_i words per thread of its block
    var extra = PMX_BLOCK_TPB * n_i if n_i >= PMX_BLOCK_MIN_OBS else 0
    words.unsafe_store(j, Int32(pmx_subject_scratch(n_i) + extra))


def pmx_subject_kernel(y: PF, ysim: PF, n_in: Int32, k_in: Int32, length: PI, offset: PI, keep: PI, method: Int32,
                       scratch: PF, idx: PI, pde: PF, flags: PI):
    """One subject per first row: its pde (pmx/words.mojo `pmx_npde_subject`)."""
    var j = _tid()
    if j >= Int(n_in):
        return
    var n_i = Int(length.unsafe_load(j))
    if n_i == 0 or n_i >= PMX_BLOCK_MIN_OBS:
        # a large subject is the block form's (`pmx_subject_block_kernel`)
        return
    var status = pmx_npde_subject(y, ysim, Int(n_in), Int(k_in), j, n_i, keep, Int(method),
                                  scratch.unsafe_offset(Int(offset.unsafe_load(j))), idx.unsafe_offset(j), pde)
    if status != 0:
        flags.unsafe_store(status, Int32(1))


# THE BLOCK FORM OF A LARGE SUBJECT (lane devices-gaps-a, 2026-11-29). Before, one device thread ran each subject's
# whole decorrelation (`pmx_npde_subject`: the K-replicate means and covariance, O(n_i^2 K); the Cholesky factor or
# the Jacobi inverse square root, O(n_i^3) per sweep; K forward solves, O(n_i^2 K)), for subjects up to 1024 rows.
# One thread is right for a small subject (many subjects fill the device and each walk is short); from
# PMX_BLOCK_MIN_OBS rows a subject takes one block of PMX_BLOCK_TPB threads (`pmx_npde_subject_block`): the means,
# the covariance entries, each factor column's rows below the pivot, each Jacobi rotation's rows and columns and the
# eigenvector updates, the result entries, the K replicates' solves and the counts are spread over the threads,
# barriers between dependent steps; every element is the per-subject unit's element body (pmx/words.mojo "the element
# bodies") with the same folds inside, and the steps with a dependency chain (a pivot, the sweep test, a rotation's
# angle, the observed vector's forward solve) run on thread 0, so the block form writes the per-subject unit's words
# and the host column (pmx/host.mojo, the unit per subject) is unchanged. The rule is a size (rows per subject), the
# same on every vendor; it moves no bit.
comptime PMX_BLOCK_MIN_OBS = 32
comptime PMX_BLOCK_TPB = 256


@always_inline
def _strided(tid: Int, count: Int) -> Int:
    """How many of the items tid, tid + T, .. below count this thread takes (the loop bound of a strided split)."""
    if tid >= count:
        return 0
    return (count - tid + PMX_BLOCK_TPB - 1) // PMX_BLOCK_TPB


def pmx_npde_subject_block(
    y: PF, ysim: PF, n_obs: Int, k: Int, start: Int, n_i: Int, keep: PI, method: Int, scratch: PF, idx: PI, pde: PF,
    ystar: PF, tid: Int, shi: Pointer[Int32, MutUntrackedOrigin, address_space=AddressSpace.SHARED],
    shf: Pointer[Float32, MutUntrackedOrigin, address_space=AddressSpace.SHARED],
) -> Int:
    """`pmx_npde_subject` over the threads of one block (THE BLOCK FORM above), the same words. Every thread returns
    the same status; `ystar` holds one replicate row of n_i words per thread (PMX_BLOCK_TPB n_i words)."""
    if tid == 0:
        var mm = 0
        for o in range(start, start + n_i):  # small-loop(over one subject's observations)
            if keep.unsafe_load(o) != Int32(0):
                idx.unsafe_store(mm, Int32(o))
                mm += 1
        shi[unsafe_offset=0] = Int32(mm)
    barrier()
    var m = Int(shi[unsafe_offset=0])
    if m == 0:
        return PMX_OK
    var vm = scratch
    var pm = scratch.unsafe_offset(m * m)
    var mean = scratch.unsafe_offset(2 * m * m)
    var vec = mean.unsafe_offset(m)
    var tmp = vec.unsafe_offset(m)
    for q in range(_strided(tid, m)):  # small-loop(over this thread's kept observations)
        var a = tid + q * PMX_BLOCK_TPB
        mean.unsafe_store(a, pmx_rep_mean(ysim, n_obs, k, Int(idx.unsafe_load(a))))
    barrier()
    for a in range(m):  # small-loop(over the rows of the covariance; the lower row split over the threads)
        for q in range(_strided(tid, a + 1)):  # small-loop(over this thread's entries of the row)
            pmx_cov_store(ysim, n_obs, k, idx, mean, vm, m, a, tid + q * PMX_BLOCK_TPB)
    barrier()
    if method == PMX_DECORR_CHOLESKY:
        for j in range(m):  # small-loop(over the factor's columns: each depends on the last)
            if tid == 0:
                var d = pmx_chol_pivot(vm, m, j)
                if not (d > Float32(0)) or not pmx_is_finite(d):
                    shi[unsafe_offset=1] = Int32(1)
                else:
                    vm.unsafe_store(j * m + j, ftz(identical_sqrt(d)))
                    shi[unsafe_offset=1] = Int32(0)
            barrier()
            if shi[unsafe_offset=1] != Int32(0):
                return PMX_ERR_NOT_PD
            var s = vm.unsafe_load(j * m + j)
            for q in range(_strided(tid, m - j - 1)):  # small-loop(over this thread's rows below the pivot)
                var i = j + 1 + tid + q * PMX_BLOCK_TPB
                vm.unsafe_store(i * m + j, pmx_chol_below(vm, m, i, j, s))
            barrier()
    else:
        for q in range(_strided(tid, m * m)):  # small-loop(over this thread's entries)
            var e = tid + q * PMX_BLOCK_TPB
            pmx_jacobi_init(vm, pm, m, e // m, e - (e // m) * m)
        barrier()
        for _ in range(PMX_JACOBI_SWEEPS):  # small-loop(over a fixed cap of Jacobi sweeps)
            if tid == 0:
                shi[unsafe_offset=1] = Int32(1) if pmx_jacobi_converged(vm, m, m) else Int32(0)
            barrier()
            if shi[unsafe_offset=1] != Int32(0):
                break
            # the rotation's words alternate between two slots by its parity: a thread still reading rotation t's
            # slot after the barrier never sees rotation t + 1's write (there is a barrier between t + 1 and t + 2)
            var rot = 0
            for pp in range(m - 1):  # small-loop(over the rotation pairs, row order: each depends on the last)
                for qq in range(pp + 1, m):  # small-loop(over the rotation pairs, row order)
                    var slot = rot & 1
                    rot += 1
                    if tid == 0:
                        var apq = vm.unsafe_load(pp * m + qq)
                        if apq == Float32(0):
                            shi[unsafe_offset=2 + slot] = Int32(1)
                        else:
                            var cs = pmx_jacobi_cs(vm.unsafe_load(pp * m + pp), vm.unsafe_load(qq * m + qq), apq)
                            shf[unsafe_offset=2 * slot] = cs[0]
                            shf[unsafe_offset=2 * slot + 1] = cs[1]
                            shi[unsafe_offset=2 + slot] = Int32(0)
                    barrier()
                    if shi[unsafe_offset=2 + slot] != Int32(0):
                        continue
                    var c = shf[unsafe_offset=2 * slot]
                    var s = shf[unsafe_offset=2 * slot + 1]
                    for q in range(_strided(tid, m)):  # small-loop(over this thread's columns of the rotation)
                        var kk = tid + q * PMX_BLOCK_TPB
                        pmx_rotate_cols(vm, m, kk, pp, qq, c, s)
                        pmx_rotate_cols(pm, m, kk, pp, qq, c, s)
                    barrier()
                    for q in range(_strided(tid, m)):  # small-loop(over this thread's rows of the rotation)
                        pmx_rotate_rows(vm, m, tid + q * PMX_BLOCK_TPB, pp, qq, c, s)
                    barrier()
        if tid == 0:
            var bad = 0
            for i in range(m):  # small-loop(over the eigenvalues)
                var l = vm.unsafe_load(i * m + i)
                if not (l > Float32(0)) or not pmx_is_finite(l):
                    bad = 1
                    break
                tmp.unsafe_store(i, _nd_div(Float32(1), ftz(identical_sqrt(l))))
            # its own slot: a thread may still be reading the sweep test's word
            shi[unsafe_offset=4] = Int32(bad)
        barrier()
        if shi[unsafe_offset=4] != Int32(0):
            return PMX_ERR_NOT_PD
        # each result entry reads P and lam only, so it is written over A in place (as the unit writes it)
        for q in range(_strided(tid, m * m)):  # small-loop(over this thread's entries)
            var e = tid + q * PMX_BLOCK_TPB
            var i = e // m
            vm.unsafe_store(e, pmx_isqrt_entry(pm, tmp, m, m, i, e - i * m))
        barrier()
    # the observed vector, decorrelated (thread 0: the forward solve is a chain; the product rows are split)
    var yobs = pm
    if method == PMX_DECORR_CHOLESKY:
        if tid == 0:
            for a in range(m):  # small-loop(over the kept observations)
                tmp.unsafe_store(a, _nd_sub(y.unsafe_load(Int(idx.unsafe_load(a))), mean.unsafe_load(a)))
            pmx_forward_solve(vm, m, m, tmp)
            for a in range(m):  # small-loop(over the kept observations)
                yobs.unsafe_store(a, tmp.unsafe_load(a))
    else:
        for q in range(_strided(tid, m)):  # small-loop(over this thread's kept observations)
            var a = tid + q * PMX_BLOCK_TPB
            tmp.unsafe_store(a, _nd_sub(y.unsafe_load(Int(idx.unsafe_load(a))), mean.unsafe_load(a)))
        barrier()
        for q in range(_strided(tid, m)):  # small-loop(over this thread's rows of the product)
            var a = tid + q * PMX_BLOCK_TPB
            yobs.unsafe_store(a, pmx_matvec_row(vm, m, m, tmp, a))
    # the counts #{r : y*_r,a < y*_a}: integers in the free vector block, added atomically (exact in any order)
    var counts = vec.unsafe_bitcast[Int32]()
    for q in range(_strided(tid, m)):  # small-loop(over this thread's kept observations)
        counts.unsafe_store(tid + q * PMX_BLOCK_TPB, Int32(0))
    barrier()
    # the replicates, decorrelated, one per thread at a time into the thread's own row of m words
    var row = ystar.unsafe_offset(tid * m)
    for q in range(_strided(tid, k)):  # small-loop(over this thread's replicates)
        var r = tid + q * PMX_BLOCK_TPB
        if method == PMX_DECORR_CHOLESKY:
            for a in range(m):  # small-loop(over the kept observations)
                row.unsafe_store(a, _nd_sub(ysim.unsafe_load(r * n_obs + Int(idx.unsafe_load(a))), mean.unsafe_load(a)))
            pmx_forward_solve(vm, m, m, row)
        else:
            for a in range(m):  # small-loop(over the rows of the product; the deviations formed as the unit's)
                var acc = Float32(0)
                for kk in range(m):  # small-loop(over the columns)
                    var dev = _nd_sub(ysim.unsafe_load(r * n_obs + Int(idx.unsafe_load(kk))), mean.unsafe_load(kk))
                    acc = _nd_add(acc, _nd_mul(vm.unsafe_load(a * m + kk), dev))
                row.unsafe_store(a, acc)
        for a in range(m):  # small-loop(over the kept observations)
            if row.unsafe_load(a) < yobs.unsafe_load(a):
                _ = Atomic.fetch_add(counts.unsafe_offset(a), Int32(1))
    barrier()
    for q in range(_strided(tid, m)):  # small-loop(over this thread's kept observations)
        var a = tid + q * PMX_BLOCK_TPB
        pde.unsafe_store(Int(idx.unsafe_load(a)), pmx_pd_value(Int(counts.unsafe_load(a)), k))
    return PMX_OK


def pmx_big_flag_kernel(length: PI, n_in: Int32, big: PI):
    """big[j] = 1 at a large subject's first row (at least PMX_BLOCK_MIN_OBS rows), else 0."""
    var j = _tid()
    if j < Int(n_in):
        big.unsafe_store(j, Int32(1) if Int(length.unsafe_load(j)) >= PMX_BLOCK_MIN_OBS else Int32(0))


def pmx_big_list_kernel(length: PI, big: PI, n_in: Int32, rows: PI):
    """rows[big[j]] = j for each large subject's first row (big: the exclusive scan of the flags)."""
    var j = _tid()
    if j < Int(n_in) and Int(length.unsafe_load(j)) >= PMX_BLOCK_MIN_OBS:
        rows.unsafe_store(Int(big.unsafe_load(j)), Int32(j))


def pmx_subject_block_kernel(y: PF, ysim: PF, n_in: Int32, k_in: Int32, length: PI, offset: PI, keep: PI,
                             method: Int32, scratch: PF, idx: PI, pde: PF, flags: PI, big: PI, rows: PI):
    """Block b: the b-th large subject (rows[b], b below the count big[n]) by `pmx_npde_subject_block`."""
    var b = Int(block_idx.x)
    var n = Int(n_in)
    if b >= Int(big.unsafe_load(n)):
        return
    var j = Int(rows.unsafe_load(b))
    var shi = stack_allocation[8, Int32, address_space = AddressSpace.SHARED]()
    var shf = stack_allocation[4, Float32, address_space = AddressSpace.SHARED]()
    var k = Int(k_in)
    var n_i = Int(length.unsafe_load(j))
    var base = scratch.unsafe_offset(Int(offset.unsafe_load(j)))
    # the threads' replicate rows follow the unit's scratch (`pmx_subject_size_kernel` sized them)
    var status = pmx_npde_subject_block(y, ysim, n, k, j, n_i, keep, Int(method), base, idx.unsafe_offset(j), pde,
                                        base.unsafe_offset(pmx_subject_scratch(n_i)), Int(thread_idx.x), shi, shf)
    if status != 0 and Int(thread_idx.x) == 0:
        flags.unsafe_store(status, Int32(1))


def pmx_pd_kernel(y: PF, ysim: PF, n_in: Int32, k_in: Int32, keep: PI, pd: PF):
    """pd[j] = pd(#{r : ysim_r,j < y_j}, K), NaN for an omitted (censored) observation."""
    var j = _tid()
    var n = Int(n_in)
    if j >= n:
        return
    if keep.unsafe_load(j) == Int32(0):
        pd.unsafe_store(j, _nd_nan())
        return
    var yj = y.unsafe_load(j)
    var k = Int(k_in)
    var below = 0
    for r in range(k):  # small-loop(over the replicates of one observation)
        if ysim.unsafe_load(r * n + j) < yj:
            below += 1
    pd.unsafe_store(j, pmx_pd_value(below, k))


# censored values and smoothed ranks (lane w1091; pmx/words.mojo, the section of that name): launched only for a call that asks


def pmx_below_kernel(ysim: PF, n_in: Int32, k_in: Int32, lloq: Float32, rows: PI, count: PI):
    var j = _tid()
    var n = Int(n_in)
    if j < n:
        count.unsafe_store(j, Int32(pmx_below_list(ysim, n, Int(k_in), j, lloq, rows)))


def pmx_filled_kernel[CENS: Int](y: PF, ysim: PF, n_in: Int32, k_in: Int32, lloq: Float32, ipred: PF, rows: PI, count: PI,
                                 seed_lo: UInt32, seed_hi: UInt32, filled: PF):
    """filled[j] = y[j], or under the limit the value of `pmx_censored_value`."""
    var j = _tid()
    var n = Int(n_in)
    if j >= n:
        return
    var v = y.unsafe_load(j)
    if v < lloq:
        v = pmx_censored_value[CENS](ysim, n, Int(k_in), j, lloq, ipred, rows, count, seed_lo, seed_hi)
    filled.unsafe_store(j, v)


def pmx_drawn_kernel(ysim: PF, n_in: Int32, total_in: Int32, lloq: Float32, rows: PI, count: PI, seed_lo: UInt32,
                     seed_hi: UInt32, drawn: PF):
    var t = _tid()
    if t < Int(total_in):
        drawn.unsafe_store(t, pmx_simulated_value(ysim, Int(n_in), t, lloq, rows, count, seed_lo, seed_hi))


def pmx_smooth_kernel(p: PF, y: PF, lloq: Float32, every: Int32, n_in: Int32, k_in: Int32, seed_lo: UInt32, seed_hi: UInt32,
                      stream: UInt32):
    """p[j], a rank over K, to its place in its step: every one, or those of the observations under the limit."""
    var j = _tid()
    if j >= Int(n_in):
        return
    var v = p.unsafe_load(j)
    if v == v and (every != Int32(0) or y.unsafe_load(j) < lloq):
        p.unsafe_store(j, pmx_smooth_value(v, Int(k_in), pmx_draw(seed_lo, seed_hi, stream, j)))


def pmx_normal_score_kernel(p: PF, n_in: Int32, dst: PF):
    var j = _tid()
    if j < Int(n_in):
        dst.unsafe_store(j, identical_ndtri(p.unsafe_load(j)))


def pmx_finite_segment_kernel(v: PF, n_in: Int32, seg: PU):
    var j = _tid()
    if j < Int(n_in):
        seg.unsafe_store(j, UInt32(0) if pmx_is_finite(v.unsafe_load(j)) else UInt32(1))


def pmx_sorted_dev_kernel(v: PF, order: PU, cnt: PI, n_in: Int32, sums: PF, d1: PF, d2: PF, d3: PF, d4: PF, mode: Int32):
    """mode 0: d1[i] = the i-th smallest finite value (0 beyond the finite count). mode 1: with m = sums[X] / nf,
    d1[i] = x_(i) - m and its square, cube and fourth power (0 beyond the finite count)."""
    var i = _tid()
    var n = Int(n_in)
    if i >= n:
        return
    var nf = Int(cnt.unsafe_load(0))
    if i >= nf:
        d1.unsafe_store(i, Float32(0))
        if mode != Int32(0):
            d2.unsafe_store(i, Float32(0))
            d3.unsafe_store(i, Float32(0))
            d4.unsafe_store(i, Float32(0))
        return
    var x = v.unsafe_load(Int(order.unsafe_load(i)))
    if mode == Int32(0):
        d1.unsafe_store(i, x)
        return
    var terms = pmx_moment_terms(x, sums.unsafe_load(PMX_SUM_X), nf)
    d1.unsafe_store(i, terms[0])
    d2.unsafe_store(i, terms[1])
    d3.unsafe_store(i, terms[2])
    d4.unsafe_store(i, terms[3])


def pmx_sw_terms_kernel(d1: PF, cnt: PI, n_in: Int32, sums: PF, mode: Int32, dst: PF):
    """mode 0: dst[i] = m_i^2 (i < nf). mode 1: dst[i] = a_i (x_(i) - mean). 0 beyond nf, and everywhere when
    nf < 3."""
    var i = _tid()
    var n = Int(n_in)
    if i >= n:
        return
    var nf = Int(cnt.unsafe_load(0))
    if i >= nf:
        dst.unsafe_store(i, Float32(0))
        return
    dst.unsafe_store(i, pmx_sw_term(i, nf, Int(mode), sums.unsafe_load(PMX_SUM_MTM), d1.unsafe_load(i)))


def pmx_tests_finish_kernel(cnt: PI, sums: PF, dst: PF):
    """small-launch(one test block from its folded sums)."""
    if _tid() == 0:
        pmx_tests_finish(Int(cnt.unsafe_load(0)), sums, dst)


def _fold_into(ctx: DeviceContext, mut src: DeviceBuffer[DType.float32], n: Int, dst: PF) raises:
    """core/device_fold.mojo's fixed-order float32 sum of src[0:n], the total left at `dst` on the device (the
    order `host_sum_f32_fixed` reproduces on the CPU column)."""
    var blocks = fold_blocks(n)
    var part = ctx.enqueue_create_buffer[DType.float32](blocks)
    ctx.enqueue_function[_sum_f32_kernel](
        part.unsafe_ptr(), src.unsafe_ptr(), Int32(n), grid_dim=(blocks, 1, 1), block_dim=(SCAN_TPB, 1, 1),
    )
    ctx.enqueue_function[_sum_f32_kernel](
        dst, part.unsafe_ptr(), Int32(blocks), grid_dim=(1, 1, 1), block_dim=(SCAN_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = part^


def _tests_device(ctx: DeviceContext, mut v: DeviceBuffer[DType.float32], n: Int, dst_addr: Int) raises:
    """One test block (pmx/words.mojo PMX_TEST_*) over the finite values of v[0:n], downloaded to dst_addr."""
    var seg = ctx.enqueue_create_buffer[DType.uint32](max(1, n))
    ctx.enqueue_function[pmx_finite_segment_kernel](v.unsafe_ptr(), Int32(n), seg.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB)
    var none = ctx.enqueue_create_buffer[DType.float32](1)
    var qnone = ctx.enqueue_create_buffer[DType.float32](1)
    var sq = pmx_segq_device(ctx, v, seg, n, 1, none, 0, qnone)
    var d1 = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    var d2 = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    var d3 = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    var d4 = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    var terms = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    var sums = ctx.enqueue_create_buffer[DType.float32](PMX_SUM_SLOTS)
    enqueue_fill_n[DType.float32](ctx, sums, PMX_SUM_SLOTS, Float32(0))
    var sp: PF = sums.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()  # also handed to _fold_into (dst: PF)
    ctx.enqueue_function[pmx_sorted_dev_kernel](
        v.unsafe_ptr(), sq.order.unsafe_ptr(), sq.cnt.unsafe_ptr(), Int32(n), sp, d1.unsafe_ptr(), d2.unsafe_ptr(),
        d3.unsafe_ptr(), d4.unsafe_ptr(), Int32(0), grid_dim=_grid(n), block_dim=PMX_TPB,
    )
    _fold_into(ctx, d1, n, sp.unsafe_offset(PMX_SUM_X))
    ctx.enqueue_function[pmx_sorted_dev_kernel](
        v.unsafe_ptr(), sq.order.unsafe_ptr(), sq.cnt.unsafe_ptr(), Int32(n), sp, d1.unsafe_ptr(), d2.unsafe_ptr(),
        d3.unsafe_ptr(), d4.unsafe_ptr(), Int32(1), grid_dim=_grid(n), block_dim=PMX_TPB,
    )
    _fold_into(ctx, d2, n, sp.unsafe_offset(PMX_SUM_D2))
    _fold_into(ctx, d3, n, sp.unsafe_offset(PMX_SUM_D3))
    _fold_into(ctx, d4, n, sp.unsafe_offset(PMX_SUM_D4))
    ctx.enqueue_function[pmx_sw_terms_kernel](
        d1.unsafe_ptr(), sq.cnt.unsafe_ptr(), Int32(n), sp, Int32(0), terms.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB,
    )
    _fold_into(ctx, terms, n, sp.unsafe_offset(PMX_SUM_MTM))
    ctx.enqueue_function[pmx_sw_terms_kernel](
        d1.unsafe_ptr(), sq.cnt.unsafe_ptr(), Int32(n), sp, Int32(1), terms.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB,
    )
    _fold_into(ctx, terms, n, sp.unsafe_offset(PMX_SUM_AY))
    var block = ctx.enqueue_create_buffer[DType.float32](PMX_TEST_SLOTS)
    ctx.enqueue_function[pmx_tests_finish_kernel](
        sq.cnt.unsafe_ptr(), sp, block.unsafe_ptr(), grid_dim=1, block_dim=1,
    )
    _download_f32(ctx, block, dst_addr, PMX_TEST_SLOTS)
    ctx.synchronize()
    _ = block^
    _ = sums^
    _ = terms^
    _ = d4^
    _ = d3^
    _ = d2^
    _ = d1^
    _ = sq^
    _ = qnone^
    _ = none^
    _ = seg^


# ---------------------------------------------------------------------------------------------- the runs ----


def pmx_strata_device(codes: Int, n: Int) raises -> Int:
    """max(codes) + 1, or -1 when a code is negative."""
    comptime W = 64
    var ctx = pmx_ctx()
    var buf = _upload_i32(ctx, codes, n)
    var threads = max(1, ceildiv(n, W))
    var part = ctx.enqueue_create_buffer[DType.int32](2 * threads)
    ctx.enqueue_function[pmx_strata_fold_kernel](
        buf.unsafe_ptr(), Int32(n), part.unsafe_ptr(), Int32(W), grid_dim=_grid(threads), block_dim=PMX_TPB,
    )
    # the partial pairs folded W at a time per thread, level by level, to one pair (lane audit-devices)
    var pairs = threads
    var pair = ctx.enqueue_create_buffer[DType.int32](2)
    var level_src = PI(unsafe_from_address=Int(part.unsafe_ptr()))
    var held = List[DeviceBuffer[DType.int32]]()
    while True:  # driver-loop: over the fold's levels (log base W of n / W)
        var outs = max(1, ceildiv(pairs, W))
        var level_dst = ctx.enqueue_create_buffer[DType.int32](2 * outs)
        ctx.enqueue_function[pmx_pair_fold_kernel](
            level_src, Int32(pairs), Int32(W), level_dst.unsafe_ptr(), grid_dim=_grid(outs), block_dim=PMX_TPB,
        )
        level_src = PI(unsafe_from_address=Int(level_dst.unsafe_ptr()))
        pairs = outs
        if outs == 1:
            pair = level_dst^
            break
        held.append(level_dst^)
    var host = ctx.enqueue_create_host_buffer[DType.int32](2)
    ctx.enqueue_copy(dst_ptr=host.unsafe_ptr(), src_buf=pair)
    ctx.synchronize()
    var hi = host.unsafe_ptr().unsafe_load(0)
    var lo = host.unsafe_ptr().unsafe_load(1)
    _ = host^
    _ = pair^
    _ = held^  # the inner levels, read by the launches above
    _ = part^
    _ = buf^
    if lo < Int32(0):
        return -1
    return Int(hi) + 1



def pmx_vpc_device(a: PmxVpcArgs) raises -> Int:
    """The visual predictive check into the caller's output buffers. Returns 0 or a PMX_ERR_* code."""
    var ctx = pmx_ctx()
    var flags = _new_flags(ctx)
    var n = a.n
    var R = a.n_rep
    var B = a.n_bins
    var G = a.n_strata * B
    var P = a.n_pi
    var C = a.n_ci
    var x = _upload_f32(ctx, a.x, n)
    var y = _upload_f32(ctx, a.y, n)
    var sim = _upload_f32(ctx, a.sim, R * n)
    var pred = _upload_f32(ctx, a.pred, n if a.correct else 0)
    var strata = _upload_i32(ctx, a.strata, n if a.n_strata > 1 else 0)
    var pi = _upload_f32(ctx, a.pi, P)
    var ci = _upload_f32(ctx, a.ci, C)
    var fp = flags.unsafe_ptr()
    ctx.enqueue_function[pmx_check_finite_kernel](x.unsafe_ptr(), Int32(n), fp, grid_dim=_grid(n), block_dim=PMX_TPB)
    ctx.enqueue_function[pmx_check_finite_kernel](y.unsafe_ptr(), Int32(n), fp, grid_dim=_grid(n), block_dim=PMX_TPB)
    ctx.enqueue_function[pmx_check_finite_kernel](sim.unsafe_ptr(), Int32(R * n), fp, grid_dim=_grid(R * n), block_dim=PMX_TPB)
    if a.correct:
        ctx.enqueue_function[pmx_check_finite_kernel](pred.unsafe_ptr(), Int32(n), fp, grid_dim=_grid(n), block_dim=PMX_TPB)
        ctx.enqueue_function[pmx_check_pred_kernel](pred.unsafe_ptr(), Int32(n), a.lower, fp, grid_dim=_grid(n), block_dim=PMX_TPB)
    # the bin edges: given, or the equal-count quantiles of x over every observation
    var edges = ctx.enqueue_create_buffer[DType.float32](B + 1)
    if a.explicit_edges:
        ctx.enqueue_copy(dst_buf=edges, src_ptr=_hf(a.edges_in))
    else:
        var one = ctx.enqueue_create_buffer[DType.uint32](max(1, n))
        enqueue_fill_n[DType.uint32](ctx, one, n, UInt32(0))
        var probs = _upload_list(ctx, pmx_count_probs(B))
        var eq = pmx_segq_device(ctx, x, one, n, 1, probs, B + 1, edges)
        _ = eq^
        _ = probs^
        _ = one^
    var seg = ctx.enqueue_create_buffer[DType.uint32](max(1, n))
    ctx.enqueue_function[pmx_bin_kernel](
        x.unsafe_ptr(), edges.unsafe_ptr(), Int32(B), strata.unsafe_ptr(), Int32(1 if a.n_strata > 1 else 0),
        Int32(n), Int32(G), seg.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB,
    )
    # the prediction-corrected scale: the median PRED of every bin
    var pred_bin = ctx.enqueue_create_buffer[DType.float32](max(1, G))
    if a.correct:
        var half: List[Float32] = [Float32(0.5)]
        var hp = _upload_list(ctx, half)
        var pq = pmx_segq_device(ctx, pred, seg, n, G, hp, 1, pred_bin)
        _ = pq^
        _ = hp^
    else:
        enqueue_fill_n[DType.float32](ctx, pred_bin, G, _nd_nan())
    var yv = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    var sv = ctx.enqueue_create_buffer[DType.float32](max(1, R * n))
    var corr = Int32(1 if a.correct else 0)
    ctx.enqueue_function[pmx_vpc_value_kernel](
        y.unsafe_ptr(), Int32(n), Int32(n), pred.unsafe_ptr(), pred_bin.unsafe_ptr(), seg.unsafe_ptr(), Int32(G), corr,
        a.lower, a.lloq, a.uloq, yv.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB,
    )
    ctx.enqueue_function[pmx_vpc_value_kernel](
        sim.unsafe_ptr(), Int32(R * n), Int32(n), pred.unsafe_ptr(), pred_bin.unsafe_ptr(), seg.unsafe_ptr(), Int32(G),
        corr, a.lower, a.lloq, a.uloq, sv.unsafe_ptr(), grid_dim=_grid(R * n), block_dim=PMX_TPB,
    )
    # observed percentiles, counts, bin middles, BLQ fractions
    var obs_q = ctx.enqueue_create_buffer[DType.float32](max(1, G * P))
    var oq = pmx_segq_device(ctx, yv, seg, n, G, pi, P, obs_q)
    var mid = ctx.enqueue_create_buffer[DType.float32](max(1, G))
    ctx.enqueue_function[pmx_bin_mid_kernel](
        x.unsafe_ptr(), oq.order.unsafe_ptr(), oq.start.unsafe_ptr(), oq.cnt.unsafe_ptr(), edges.unsafe_ptr(), Int32(B),
        Int32(G), Int32(a.mid_mode), mid.unsafe_ptr(), grid_dim=_grid(G), block_dim=PMX_TPB,
    )
    var obs_blq = ctx.enqueue_create_buffer[DType.float32](max(1, G))
    ctx.enqueue_function[pmx_fraction_kernel](
        oq.cens.unsafe_ptr(), oq.cnt.unsafe_ptr(), Int32(G), obs_blq.unsafe_ptr(), grid_dim=_grid(G), block_dim=PMX_TPB,
    )
    # simulated percentiles per replicate and their BLQ fractions
    var sseg = ctx.enqueue_create_buffer[DType.uint32](max(1, R * n))
    ctx.enqueue_function[pmx_sim_segment_kernel](
        seg.unsafe_ptr(), Int32(n), Int32(R), Int32(G), sseg.unsafe_ptr(), grid_dim=_grid(R * n), block_dim=PMX_TPB,
    )
    var sim_q = ctx.enqueue_create_buffer[DType.float32](max(1, R * G * P))
    var sq = pmx_segq_device(ctx, sv, sseg, R * n, R * G, pi, P, sim_q)
    var sim_blq = ctx.enqueue_create_buffer[DType.float32](max(1, R * G))
    ctx.enqueue_function[pmx_fraction_kernel](
        sq.cens.unsafe_ptr(), sq.cnt.unsafe_ptr(), Int32(R * G), sim_blq.unsafe_ptr(), grid_dim=_grid(R * G), block_dim=PMX_TPB,
    )
    # the confidence intervals across replicates (NaN replicates left out)
    var cseg = ctx.enqueue_create_buffer[DType.uint32](max(1, R * G * P))
    ctx.enqueue_function[pmx_replicate_segment_kernel](
        sim_q.unsafe_ptr(), Int32(R * G * P), Int32(G * P), cseg.unsafe_ptr(), grid_dim=_grid(R * G * P), block_dim=PMX_TPB,
    )
    var ci_q = ctx.enqueue_create_buffer[DType.float32](max(1, G * P * C))
    var cq = pmx_segq_device(ctx, sim_q, cseg, R * G * P, G * P, ci, C, ci_q)
    var bseg = ctx.enqueue_create_buffer[DType.uint32](max(1, R * G))
    ctx.enqueue_function[pmx_replicate_segment_kernel](
        sim_blq.unsafe_ptr(), Int32(R * G), Int32(G), bseg.unsafe_ptr(), grid_dim=_grid(R * G), block_dim=PMX_TPB,
    )
    var blq_ci = ctx.enqueue_create_buffer[DType.float32](max(1, G * C))
    var bq = pmx_segq_device(ctx, sim_blq, bseg, R * G, G, ci, C, blq_ci)
    _download_f32(ctx, edges, a.edges_out, B + 1)
    _download_i32(ctx, oq.cnt, a.count_out, G)
    _download_f32(ctx, mid, a.mid_out, G)
    _download_f32(ctx, obs_q, a.obs_q_out, G * P)
    _download_f32(ctx, sim_q, a.sim_q_out, R * G * P)
    _download_f32(ctx, ci_q, a.ci_q_out, G * P * C)
    _download_f32(ctx, obs_blq, a.obs_blq_out, G)
    _download_f32(ctx, blq_ci, a.blq_ci_out, G * C)
    _download_f32(ctx, pred_bin, a.pred_bin_out, G)
    var code = _read_flags(ctx, flags)
    _ = bq^
    _ = blq_ci^
    _ = bseg^
    _ = cq^
    _ = ci_q^
    _ = cseg^
    _ = sim_blq^
    _ = sq^
    _ = sim_q^
    _ = sseg^
    _ = obs_blq^
    _ = mid^
    _ = oq^
    _ = obs_q^
    _ = sv^
    _ = yv^
    _ = pred_bin^
    _ = seg^
    _ = edges^
    _ = ci^
    _ = pi^
    _ = strata^
    _ = pred^
    _ = sim^
    _ = y^
    _ = x^
    _ = flags^
    return code


def _npde_fill(ctx: DeviceContext, mut y: DeviceBuffer[DType.float32], mut sim: DeviceBuffer[DType.float32],
               mut drawn: DeviceBuffer[DType.float32], n: Int, k: Int, lloq: Float32, cens: Int, ipred_addr: Int, seed: Int,
               mut flags: DeviceBuffer[DType.int32]) raises -> DeviceBuffer[DType.float32]:
    """The observations, those under the limit with the value `cens` gives them; for PMX_CENS_CDF the replicates with
    theirs too, into `drawn`. Waits for its launches, whose lists end here."""
    var lo = UInt32(seed & 0xFFFFFFFF)
    var hi = UInt32((seed >> 32) & 0xFFFFFFFF)
    var several = cens == PMX_CENS_CDF
    var filled = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    var rows = ctx.enqueue_create_buffer[DType.int32](max(1, k * n) if several else 1)
    var count = ctx.enqueue_create_buffer[DType.int32](max(1, n) if several else 1)
    var ipred = _upload_f32(ctx, ipred_addr, n) if cens == PMX_CENS_IPRED else ctx.enqueue_create_buffer[DType.float32](1)
    if cens == PMX_CENS_IPRED:
        ctx.enqueue_function[pmx_check_finite_kernel](ipred.unsafe_ptr(), Int32(n), flags.unsafe_ptr(), grid_dim=_grid(n),
                                                      block_dim=PMX_TPB)
        ctx.enqueue_function[pmx_filled_kernel[PMX_CENS_IPRED]](
            y.unsafe_ptr(), sim.unsafe_ptr(), Int32(n), Int32(k), lloq, ipred.unsafe_ptr(), rows.unsafe_ptr(), count.unsafe_ptr(),
            lo, hi, filled.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB)
    elif cens == PMX_CENS_PPRED:
        ctx.enqueue_function[pmx_filled_kernel[PMX_CENS_PPRED]](
            y.unsafe_ptr(), sim.unsafe_ptr(), Int32(n), Int32(k), lloq, ipred.unsafe_ptr(), rows.unsafe_ptr(), count.unsafe_ptr(),
            lo, hi, filled.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB)
    elif cens == PMX_CENS_LIMIT:
        ctx.enqueue_function[pmx_filled_kernel[PMX_CENS_LIMIT]](
            y.unsafe_ptr(), sim.unsafe_ptr(), Int32(n), Int32(k), lloq, ipred.unsafe_ptr(), rows.unsafe_ptr(), count.unsafe_ptr(),
            lo, hi, filled.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB)
    else:
        ctx.enqueue_function[pmx_below_kernel](sim.unsafe_ptr(), Int32(n), Int32(k), lloq, rows.unsafe_ptr(),
                                               count.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB)
        ctx.enqueue_function[pmx_filled_kernel[PMX_CENS_CDF]](
            y.unsafe_ptr(), sim.unsafe_ptr(), Int32(n), Int32(k), lloq, ipred.unsafe_ptr(), rows.unsafe_ptr(), count.unsafe_ptr(),
            lo, hi, filled.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB)
        ctx.enqueue_function[pmx_drawn_kernel](sim.unsafe_ptr(), Int32(n), Int32(k * n), lloq, rows.unsafe_ptr(),
                                               count.unsafe_ptr(), lo, hi, drawn.unsafe_ptr(), grid_dim=_grid(k * n),
                                               block_dim=PMX_TPB)
    ctx.synchronize()
    _ = ipred^
    _ = count^
    _ = rows^
    return filled^


def _npde_smooth(ctx: DeviceContext, mut p: DeviceBuffer[DType.float32], mut y: DeviceBuffer[DType.float32], lloq: Float32,
                 every: Bool, n: Int, k: Int, seed: Int, stream: UInt32) raises:
    ctx.enqueue_function[pmx_smooth_kernel](
        p.unsafe_ptr(), y.unsafe_ptr(), lloq, Int32(1 if every else 0), Int32(n), Int32(k), UInt32(seed & 0xFFFFFFFF),
        UInt32((seed >> 32) & 0xFFFFFFFF), stream, grid_dim=_grid(n), block_dim=PMX_TPB)


def pmx_npde_device(y_addr: Int, sim_addr: Int, ids_addr: Int, n: Int, k: Int, method: Int, lloq: Float32,
                    pd_out: Int, pde_out: Int, npd_out: Int, npde_out: Int, tests_out: Int, cens: Int = 0,
                    ipred_addr: Int = 0, ties: Bool = True, seed: Int = 0) raises -> Int:
    """NPDE and NPD of every observation and the two test blocks (npde first, npd second, PMX_TEST_SLOTS words
    each) into the caller's buffers. Returns 0 or a PMX_ERR_* code. `cens` (PMX_CENS_*) is what an observation under
    lloq becomes, `ipred_addr` the individual predictions of PMX_CENS_IPRED; `ties` False smooths the ranks; `seed`
    the draws' (lane w1091)."""
    var ctx = pmx_ctx()
    var flags = _new_flags(ctx)
    var fp = flags.unsafe_ptr()
    var y = _upload_f32(ctx, y_addr, n)
    var sim = _upload_f32(ctx, sim_addr, k * n)
    var ids = _upload_i32(ctx, ids_addr, n)
    ctx.enqueue_function[pmx_check_finite_kernel](y.unsafe_ptr(), Int32(n), fp, grid_dim=_grid(n), block_dim=PMX_TPB)
    ctx.enqueue_function[pmx_check_finite_kernel](sim.unsafe_ptr(), Int32(k * n), fp, grid_dim=_grid(k * n), block_dim=PMX_TPB)
    # the observations under the limit with their values, every one of them kept: the two buffers the decorrelation reads
    var kept_from = lloq
    # (a DeviceBuffer's copy is a counted handle on the same memory, as in arima/resident_state.mojo `_ArimaView`: nothing is
    # allocated or moved, and nothing below writes through either)
    var yv = y.copy()
    var sv = sim.copy()
    if cens != PMX_CENS_OMIT:
        kept_from = -_nd_inf()
        if cens == PMX_CENS_CDF:
            sv = ctx.enqueue_create_buffer[DType.float32](max(1, k * n))
        yv = _npde_fill(ctx, y, sim, sv, n, k, lloq, cens, ipred_addr, seed, flags)
    var keep = ctx.enqueue_create_buffer[DType.int32](max(1, n))
    ctx.enqueue_function[pmx_keep_kernel](yv.unsafe_ptr(), Int32(n), kept_from, keep.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB)
    var length = ctx.enqueue_create_buffer[DType.int32](max(1, n))
    var words = ctx.enqueue_create_buffer[DType.int32](n + 1)
    ctx.enqueue_function[pmx_subject_size_kernel](
        ids.unsafe_ptr(), Int32(n), length.unsafe_ptr(), words.unsafe_ptr(), fp, grid_dim=_grid(n), block_dim=PMX_TPB,
    )
    # the scratch is sized by the data: one exact integer total read back, then the offsets stay on the device
    var total = device_sum_i32(ctx, words, n)
    var early = _read_flags(ctx, flags)
    if early != 0:
        _ = yv^
        _ = sv^
        _ = words^
        _ = length^
        _ = keep^
        _ = ids^
        _ = sim^
        _ = y^
        _ = flags^
        return early
    if total >= Int64(2147483647):
        raise Error("ValueError: npde: the subjects' decorrelation needs more than 2^31 scratch words; split the data")
    var bsum = ctx.enqueue_create_buffer[DType.int32](scan_total_blocks(n))  # both scans' (one after the other)
    device_exclusive_scan_total(ctx, words, n, bsum)
    var scratch = ctx.enqueue_create_buffer[DType.float32](max(1, Int(total)))
    var idx = ctx.enqueue_create_buffer[DType.int32](max(1, n))
    var pde = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    enqueue_fill_n[DType.float32](ctx, pde, n, _nd_nan())
    ctx.enqueue_function[pmx_subject_kernel](
        yv.unsafe_ptr(), sv.unsafe_ptr(), Int32(n), Int32(k), length.unsafe_ptr(), words.unsafe_ptr(), keep.unsafe_ptr(),
        Int32(method), scratch.unsafe_ptr(), idx.unsafe_ptr(), pde.unsafe_ptr(), fp, grid_dim=_grid(n), block_dim=PMX_TPB,
    )
    # the large subjects (THE BLOCK FORM): listed on the device; at most n / PMX_BLOCK_MIN_OBS of them, so the grid
    # is sized without a read back, and a block past the count returns at once
    var big = ctx.enqueue_create_buffer[DType.int32](n + 1)
    ctx.enqueue_function[pmx_big_flag_kernel](length.unsafe_ptr(), Int32(n), big.unsafe_ptr(), grid_dim=_grid(n),
                                              block_dim=PMX_TPB)
    device_exclusive_scan_total(ctx, big, n, bsum)
    var nblocks = max(1, n // PMX_BLOCK_MIN_OBS)
    var rows = ctx.enqueue_create_buffer[DType.int32](nblocks)
    ctx.enqueue_function[pmx_big_list_kernel](length.unsafe_ptr(), big.unsafe_ptr(), Int32(n), rows.unsafe_ptr(),
                                              grid_dim=_grid(n), block_dim=PMX_TPB)
    ctx.enqueue_function[pmx_subject_block_kernel](
        yv.unsafe_ptr(), sv.unsafe_ptr(), Int32(n), Int32(k), length.unsafe_ptr(), words.unsafe_ptr(), keep.unsafe_ptr(),
        Int32(method), scratch.unsafe_ptr(), idx.unsafe_ptr(), pde.unsafe_ptr(), fp, big.unsafe_ptr(),
        rows.unsafe_ptr(), grid_dim=nblocks, block_dim=PMX_BLOCK_TPB,
    )
    var pd = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    # (a discrepancy is a rank among the replicates as they were given)
    ctx.enqueue_function[pmx_pd_kernel](
        yv.unsafe_ptr(), sim.unsafe_ptr(), Int32(n), Int32(k), keep.unsafe_ptr(), pd.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB,
    )
    if not ties:
        _npde_smooth(ctx, pde, y, lloq, True, n, k, seed, PMX_DRAW_PDE)
    if not ties or cens == PMX_CENS_CDF:
        _npde_smooth(ctx, pd, y, lloq, not ties, n, k, seed, PMX_DRAW_PD)
    var npde = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    var npd = ctx.enqueue_create_buffer[DType.float32](max(1, n))
    ctx.enqueue_function[pmx_normal_score_kernel](pde.unsafe_ptr(), Int32(n), npde.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB)
    ctx.enqueue_function[pmx_normal_score_kernel](pd.unsafe_ptr(), Int32(n), npd.unsafe_ptr(), grid_dim=_grid(n), block_dim=PMX_TPB)
    _tests_device(ctx, npde, n, tests_out)
    _tests_device(ctx, npd, n, tests_out + 4 * PMX_TEST_SLOTS)
    _download_f32(ctx, pd, pd_out, n)
    _download_f32(ctx, pde, pde_out, n)
    _download_f32(ctx, npd, npd_out, n)
    _download_f32(ctx, npde, npde_out, n)
    var code = _read_flags(ctx, flags)
    _ = yv^
    _ = sv^
    _ = rows^
    _ = bsum^
    _ = big^
    _ = npd^
    _ = npde^
    _ = pd^
    _ = pde^
    _ = idx^
    _ = scratch^
    _ = words^
    _ = length^
    _ = keep^
    _ = ids^
    _ = sim^
    _ = y^
    _ = flags^
    return code
