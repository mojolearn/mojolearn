# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of a conformal request (lane cov-nf-c-gpu-conformal, 2026-12-01, the GPU-gap round): the GPU
binding `_mojolearn_x_conformal`'s typed table (conformal/native_entry.mojo) runs conformal/request.mojo's ops here. The arithmetic and every
decision is conformal/words.mojo (the host column, conformal/run.mojo, calls the same bodies), over float64 words held
as UInt64 (no float64 type in any kernel: Metal has none), so the two columns write the same words.

THE SHAPE OF EVERY OP: the door's inputs go up once (float64 words as UInt64, uint8 sets), the kernels run in order on
one stream, the outputs come down once into the door's buffers. Sorts are core/device_sort64.mojo
`device_sort_ids64` (the host sort's (key, index) order) plus a gather. Reductions are fixed: one thread per
(level, chunk of CW_SUM_CHUNK rows), then one thread per level folding the chunks ascending (the host's units).
Row-independent work is one thread per row (or per test row, per level). THE HOST, per call: the uploads, the
launches, the downloads, `resample_key` of the seed (the kernels take the key word), and two driver loops (`#
driver-loop` below: the RAPS levels whose k_reg differs, and the CV+ test-row batches that bound the scratch). No
host step between kernels, no host loop over rows.

Adaptive conformal inference is sequential in time by definition: its steps run in ONE thread (`k_aci`, the host's
body); the residuals, their sort and the sorted positions are parallel kernels. A single series on the GPU may be
slow: that is allowed (the batch form is many series, one per thread, the same body).

AN ARRAY LENT ON THE DEVICE (lane w911, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2; request.mojo
`lent`): `_in` reads it where it lies, `_out` / `_land` leave an answer there (core/device_lent.mojo's view and publishing
pass), and CR_CHECK asks the host scans' questions of it on the device. The same kernels in the same order; a host
buffer's upload and download are what they were.

Module state: none. The runs are on the family's process context (core/science_ctx_slots.mojo CONFORMAL_CTX_SLOT), which is
the session's queue (core/session_queue.mojo).
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.array_copy_device import array_down
from core.transfer import transfer_upload_ptr
from core.device_sort64 import device_sort_ids64
from core.resample_index_map import resample_key
from core.d64_words import D64_ZERO, D64_ONE, dfrom_int, dceil_int
from core.science_ctx_slots import CONFORMAL_CTX_SLOT
from core.session_queue import on_session_queue
from core.device_lent import answer_words, device_answer_end, device_view
from core.device_room import device_room
from core.member_dtypes import MEMBER_F64
from conformal.common import CONFORMAL_KIND_FOLDS, CONFORMAL_KIND_CALIBRATION, CONFORMAL_KIND_TEST
from conformal.metrics import (
    METRIC_REG_COVERAGE, METRIC_CLASS_COVERAGE, METRIC_CLASS_WIDTH, metric_chunks, metric_count_unit,
)
from conformal.words import (
    UP, IP32, BP, CP32, CW_LAC, CW_RAPS, CW_LAST_RANDOMIZED, CW_SUM_CHUNK, cw_rank, cw_rank_half, cw_order_stat,
    cw_score, cw_bounds_row, cw_true_rank, cw_kreg_of_star, cw_kreg_int, cw_class_score, cw_sets_row, cw_unit_draw,
    cw_width_chunk, cw_fold_totals, cw_mean, cw_share, cw_fold_key, cw_fold_of_position, cw_plus_row, cw_minmax_row,
    cw_aggregate_row, cw_cqr_low, cw_cqr_high, cw_cqr_sym, cw_cqr_q, cw_cqr_lower, cw_cqr_upper, cw_aci_steps,
    cw_label_code, cw_log_residual, cw_scale_of,
)
from conformal.request import (
    ConfReq, CR_SPLIT, CR_SORTED_IV, CR_CLASS, CR_CLASS_SETS, CR_REG_COVERAGE, CR_REG_WIDTH, CR_CLASS_COVERAGE,
    CR_CLASS_WIDTH, CR_FOLDS, CR_CROSS, CR_CROSS_IV, CR_AGGREGATE, CR_CQR, CR_CQR_IV, CR_ACI, CR_CHECK,
    CR_CODES, CR_LOG, CR_PLACE, CHECK_FINITE, CHECK_NOT_NAN, CHECK_CODES, CHECK_POSITIVE, LENT_IN0, LENT_OUT0, LENT_OUT1,
)

comptime CONF_TPB = 256
comptime _I64P = MutPointer[Int64, MutAnyOrigin]

#: The CV+ scratch bound: test rows per launch hold 2 n words each, at most 2^25 words (256 MiB) in all, fewer where the
#: device has less free (core/device_room.mojo).
comptime CONF_PLUS_SCRATCH_WORDS = 1 << 25

#: The cross methods (conformal/cross.mojo METHOD_*).
comptime _PLUS = 0
comptime _MINMAX = 1


from core.launch_words import launch_tid as _tid


def _grid(total: Int) -> Int:
    return max((total + CONF_TPB - 1) // CONF_TPB, 1)


# ================================================================ kernels (the host loop's body, one thread a unit)


def k_scores(y: UP, yhat: UP, sigma: UP, m: Int32, normalized: Int32, dst: UP):
    """One thread per row: conformal/split.mojo `split_scores`. `sigma` is read only when normalized."""
    var i = _tid()
    if i >= Int(m):
        return
    var s = D64_ONE
    if normalized != 0:
        s = sigma[unsafe_offset=i]
    dst[unsafe_offset=i] = cw_score(y[unsafe_offset=i], yhat[unsafe_offset=i], s, normalized != 0)


def k_gather(src: UP, ids: IP32, n: Int32, dst: UP):
    """One thread per sorted position: dst[p] = src[ids[p]] (conformal/common.mojo `sorted_words_into`)."""
    var p = _tid()
    if p >= Int(n):
        return
    dst[unsafe_offset=p] = src[unsafe_offset=Int(ids[unsafe_offset=p])]


def k_level_q(sorted: UP, m: Int32, levels: UP, nl: Int32, clip: Int32, q: UP):
    """One thread per level: Q_l, the k_l-th smallest (conformal/split.mojo `level_ranks` + `level_quantiles`)."""
    var l = _tid()
    if l >= Int(nl):
        return
    q[unsafe_offset=l] = cw_order_stat(sorted, Int(m), cw_rank(Int(m) + 1, levels[unsafe_offset=l]), clip != 0)


def k_bounds(yhat: UP, sigma: UP, n: Int32, normalized: Int32, q: UP, nl: Int32, dst: UP):
    """One thread per test row: its ends at every level (conformal/split.mojo `split_intervals`)."""
    var i = _tid()
    if i >= Int(n):
        return
    var s = D64_ONE
    if normalized != 0:
        s = sigma[unsafe_offset=i]
    cw_bounds_row(yhat[unsafe_offset=i], s, normalized != 0, q, Int(nl), dst.unsafe_offset((2 * i) * Int(nl)))


def k_true_ranks(proba: UP, y: UP, m: Int32, k_classes: Int32, dst: UP):
    """One thread per row: the true class's rank as a word (conformal/classify.mojo `true_ranks`)."""
    var i = _tid()
    if i >= Int(m):
        return
    var kc = Int(k_classes)
    dst[unsafe_offset=i] = dfrom_int(cw_true_rank(proba.unsafe_offset(i * kc), kc, dceil_int(y[unsafe_offset=i])))


def k_kreg(sorted_ranks: UP, m: Int32, levels: UP, nl: Int32, k_classes: Int32, kreg: UP):
    """One thread per level: RAPS' estimated k_reg (conformal/classify.mojo `class_calibrate`, per level)."""
    var l = _tid()
    if l >= Int(nl):
        return
    var star = cw_order_stat(sorted_ranks, Int(m), cw_rank(Int(m) + 1, levels[unsafe_offset=l]), False)
    kreg[unsafe_offset=l] = dfrom_int(cw_kreg_of_star(star, Int(k_classes)))


def k_kreg_fill(kreg: UP, nl: Int32, value: Int32):
    var l = _tid()
    if l >= Int(nl):
        return
    kreg[unsafe_offset=l] = dfrom_int(Int(value))


def k_class_scores(proba: UP, y: UP, m: Int32, k_classes: Int32, kind: Int32, kreg: UP, level: Int32, lam: UInt64,
                   randomized: Int32, key: UInt64, ids: IP32, dst: UP):
    """One thread per row: the conformity score at level `level`'s k_reg (conformal/classify.mojo `class_scores`);
    `ids` holds K slots per row."""
    var i = _tid()
    if i >= Int(m):
        return
    var kc = Int(k_classes)
    var u = D64_ZERO
    if randomized != 0:
        u = cw_unit_draw(key, i)
    dst[unsafe_offset=i] = cw_class_score(proba.unsafe_offset(i * kc), kc, dceil_int(y[unsafe_offset=i]), Int(kind), cw_kreg_int(kreg[unsafe_offset=Int(level)]), lam,
                            randomized != 0, u, ids.unsafe_offset(i * kc))


def k_class_q(sorted: UP, m: Int32, levels: UP, l0: Int32, l1: Int32, q: UP):
    """One thread per level in [l0, l1): Q_l of this pass's sorted scores (no clip)."""
    var l = Int(l0) + _tid()
    if l >= Int(l1):
        return
    q[unsafe_offset=l] = cw_order_stat(sorted, Int(m), cw_rank(Int(m) + 1, levels[unsafe_offset=l]), False)


def k_class_sets(proba: UP, n: Int32, k_classes: Int32, kind: Int32, last: Int32, lam: UInt64, randomized: Int32,
                 key: UInt64, q: UP, kreg: UP, nl: Int32, ids: IP32, dst: BP):
    """One thread per test row: its sets at every level (conformal/classify.mojo `class_sets_words`)."""
    var i = _tid()
    if i >= Int(n):
        return
    var kc = Int(k_classes)
    var u = D64_ZERO
    if randomized != 0:
        u = cw_unit_draw(key, i)
    cw_sets_row(proba.unsafe_offset(i * kc), ids.unsafe_offset(i * kc), kc, Int(kind), Int(last), q, kreg, lam, u, Int(nl),
                dst.unsafe_offset(i * kc * Int(nl)))


def k_count(what: Int32, y: UP, intervals: UP, sets: BP, k_classes: Int32, n: Int32, nl: Int32, chunks: Int32,
            counts: _I64P):
    """One thread per (level, chunk): conformal/metrics.mojo `metric_count_unit`."""
    var unit = _tid()
    if unit >= Int(nl) * Int(chunks):
        return
    counts[unsafe_offset=unit] = Int64(metric_count_unit(Int(what), y, intervals, sets, Int(k_classes), Int(n), Int(nl), unit,
                                           Int(chunks)))


def k_count_finish(counts: _I64P, chunks: Int32, nl: Int32, n: Int32, dst: UP):
    """One thread per level: the chunk counts added (exact), divided once by n."""
    var l = _tid()
    if l >= Int(nl):
        return
    var total = 0
    for c in range(Int(chunks)):  # small-loop(chunks of one level)
        total += Int(counts[unsafe_offset=l * Int(chunks) + c])
    dst[unsafe_offset=l] = cw_share(total, Int(n))


def k_width_part(intervals: UP, n: Int32, nl: Int32, chunks: Int32, totals: UP):
    """One thread per (level, chunk): the chunk's widths added ascending (the fixed sum's first stage)."""
    var unit = _tid()
    var ch = Int(chunks)
    if unit >= Int(nl) * ch:
        return
    var l = unit // ch
    var c = unit % ch
    totals[unsafe_offset=unit] = cw_width_chunk(intervals, Int(nl), l, c * CW_SUM_CHUNK, min((c + 1) * CW_SUM_CHUNK, Int(n)))


def k_width_finish(totals: UP, chunks: Int32, nl: Int32, n: Int32, dst: UP):
    """One thread per level: the chunk totals ascending, divided once by n."""
    var l = _tid()
    if l >= Int(nl):
        return
    dst[unsafe_offset=l] = cw_mean(cw_fold_totals(totals.unsafe_offset(l * Int(chunks)), Int(chunks)), Int(n))


def k_fold_keys(key: UInt64, n: Int32, dst: UP):
    var i = _tid()
    if i >= Int(n):
        return
    dst[unsafe_offset=i] = cw_fold_key(key, i)


def k_fold_place(ids: IP32, n: Int32, n_splits: Int32, folds: CP32):
    """One thread per shuffled position p: row ids[p] gets the fold of position p (conformal/common.mojo
    `assign_folds`)."""
    var p = _tid()
    if p >= Int(n):
        return
    folds[unsafe_offset=Int(ids[unsafe_offset=p])] = Int32(cw_fold_of_position(p, Int(n), Int(n_splits)))


def k_fold_own(n: Int32, folds: CP32):
    """Leave-one-out: row i is fold i."""
    var i = _tid()
    if i >= Int(n):
        return
    folds[unsafe_offset=i] = Int32(i)


def k_plus(resid: UP, folds: UP, n: Int32, mu: UP, n_test: Int32, j0: Int32, j1: Int32, levels: UP, nl: Int32,
           clip: Int32, scratch: UP, dst: UP):
    """One thread per test row in [j0, j1): its CV+ ends (conformal/cross.mojo `plus_intervals`); 2 n scratch words
    per thread."""
    var t = _tid()
    var j = Int(j0) + t
    if j >= Int(j1):
        return
    var nn = Int(n)
    cw_plus_row(resid, folds, nn, mu, Int(n_test), j, levels, Int(nl), clip != 0, scratch.unsafe_offset((2 * t) * nn),
                scratch.unsafe_offset((2 * t + 1) * nn), dst.unsafe_offset((2 * j) * Int(nl)))


def k_minmax(mu: UP, n_test: Int32, n_folds: Int32, q: UP, nl: Int32, dst: UP):
    var j = _tid()
    if j >= Int(n_test):
        return
    cw_minmax_row(mu, Int(n_test), Int(n_folds), j, q, Int(nl), dst.unsafe_offset((2 * j) * Int(nl)))


def k_aggregate(mu: UP, n_test: Int32, n_folds: Int32, how: Int32, scratch: UP, dst: UP):
    var j = _tid()
    if j >= Int(n_test):
        return
    dst[unsafe_offset=j] = cw_aggregate_row(mu, Int(n_test), Int(n_folds), j, Int(how), scratch.unsafe_offset(j * Int(n_folds)))


def k_cqr_scores(y: UP, lo: UP, hi: UP, m: Int32, low: UP, high: UP, sym: UP, pairs: UP):
    """One thread per row: the two tails' scores, the symmetric score and the (m, 2) pair (conformal/cqr.mojo)."""
    var i = _tid()
    if i >= Int(m):
        return
    var a = cw_cqr_low(y[unsafe_offset=i], lo[unsafe_offset=i])
    var b = cw_cqr_high(y[unsafe_offset=i], hi[unsafe_offset=i])
    low[unsafe_offset=i] = a
    high[unsafe_offset=i] = b
    sym[unsafe_offset=i] = cw_cqr_sym(a, b)
    pairs[unsafe_offset=2 * i] = a
    pairs[unsafe_offset=2 * i + 1] = b


def k_cqr_q(s_low: UP, s_high: UP, s_sym: UP, m: Int32, c: UInt64, symmetric: Int32, clip: Int32, q: UP):
    """One thread: the two corrections (conformal/cqr.mojo `cqr_intervals`, its first lines)."""
    if _tid() != 0:
        return
    cw_cqr_q(s_low, s_high, s_sym, Int(m), c, symmetric != 0, clip != 0, q)


def k_cqr_bounds(lo: UP, hi: UP, n: Int32, q: UP, dst: UP):
    var i = _tid()
    if i >= Int(n):
        return
    dst[unsafe_offset=2 * i] = cw_cqr_lower(lo[unsafe_offset=i], q[unsafe_offset=0])
    dst[unsafe_offset=2 * i + 1] = cw_cqr_upper(hi[unsafe_offset=i], q[unsafe_offset=1])


def k_aci_place(ids: IP32, scores: UP, n: Int32, position: CP32, sorted: UP):
    """One thread per sorted position: step ids[p] sits at p; sorted[p] its score (conformal/aci.mojo `place`)."""
    var p = _tid()
    if p >= Int(n):
        return
    position[unsafe_offset=Int(ids[unsafe_offset=p])] = Int32(p)
    sorted[unsafe_offset=p] = scores[unsafe_offset=Int(ids[unsafe_offset=p])]


def k_zero_i32(dst: CP32, n: Int32):
    var i = _tid()
    if i >= Int(n):
        return
    dst[unsafe_offset=i] = Int32(0)


def k_aci(scores: UP, sorted: UP, position: CP32, yhat: UP, n: Int32, c: UInt64, gamma: UInt64, window: Int32,
          tree: CP32, dst: UP, alpha: UP):
    """ONE thread: the sequential steps (conformal/words.mojo `cw_aci_steps`, the host's body)."""
    if _tid() != 0:
        return
    cw_aci_steps(scores, sorted, position, yhat, Int(n), c, gamma, Int(window), tree, dst, alpha)


def k_label_codes(labels: UP, n: Int32, classes: UP, k_classes: Int32, dst: UP):
    """One thread per row: its label's class index, or -1 (conformal/common.mojo `codes_from_labels`)."""
    var i = _tid()
    if i >= Int(n):
        return
    var code = cw_label_code(classes, Int(k_classes), labels[unsafe_offset=i])
    dst[unsafe_offset=i] = dfrom_int(code)


def k_place(src: UP, places: _I64P, listed: Int32, first: Int64, n: Int32, dst: UP):
    """One thread per word: word i at places[i] of `dst`, or (not `listed`) at first + i."""
    var i = _tid()
    if i >= Int(n):
        return
    var word = src[unsafe_offset=i]
    var at = Int(first) + i
    if listed != 0:
        at = Int(places[unsafe_offset=i])
    dst[unsafe_offset=at] = word


def k_logs(given: UP, n: Int32, back: Int32, dst: UP):
    """One thread per row: the log of its residual, or (`back`) the scale of such a log (conformal/split.mojo `residual_logs`)."""
    var i = _tid()
    if i >= Int(n):
        return
    var w = given[unsafe_offset=i]
    dst[unsafe_offset=i] = cw_scale_of(w) if back != 0 else cw_log_residual(w)


# ================================================================ transfers


def _up(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.uint64]:
    """`n` host float64 words at `addr` (door-owned for the call) in a new device buffer of UInt64 words."""
    return _up_any[DType.uint64](ctx, addr, n)


@always_inline
def _up_any[dt: DType](ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[dt]:
    """`n` host words at `addr` in a new device buffer of max(n, 1) words, none copied when `addr` is 0 (not given)."""
    return transfer_upload_ptr[dt](
        ctx, MutPointer[Scalar[dt], MutUntrackedOrigin](unsafe_from_address=addr), n if addr != 0 else 0, max(n, 1),
    )


def _in(ctx: DeviceContext, q: ConfReq, which: Int, addr: Int, n: Int) raises -> DeviceBuffer[DType.uint64]:
    """The request's input in<which>: its words where they lie when `lent` says so (lane w911; a view the caller's owner
    outlives), else the one upload."""
    if (q.lent & (LENT_IN0 << which)) != 0 and n > 0 and addr != 0:
        return device_view[DType.uint64](ctx, addr, n)
    return _up(ctx, addr, n)


def _in8(ctx: DeviceContext, q: ConfReq, which: Int, addr: Int, n: Int) raises -> DeviceBuffer[DType.uint8]:
    """`_in` of an array of bytes (the sets)."""
    if (q.lent & (LENT_IN0 << which)) != 0 and n > 0 and addr != 0:
        return device_view[DType.uint8](ctx, addr, n)
    return _up_any[DType.uint8](ctx, addr, n)


def _out(ctx: DeviceContext, q: ConfReq, bit: Int, addr: Int, n: Int) raises -> DeviceBuffer[DType.uint64]:
    """What the last launch of an output of `n` words writes: the answer's own device words when `lent` has `bit` (lane
    w911), else a new buffer `_land` downloads."""
    if (q.lent & bit) != 0 and n > 0:
        return device_view[DType.uint64](ctx, addr, n)
    return _new(ctx, n)


def _land(ctx: DeviceContext, q: ConfReq, bit: Int, buf: DeviceBuffer[DType.uint64], n: Int, addr: Int) raises:
    """The end of `_out`'s buffer: the publishing pass over float64 words that stay, else the one download; waits."""
    if (q.lent & bit) != 0 and n > 0:
        device_answer_end(ctx, addr, n, MEMBER_F64)
        return
    _down(ctx, buf, 0, n, addr)


def _new(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.uint64]:
    return ctx.enqueue_create_buffer[DType.uint64](max(n, 1))


def _down[dt: DType, //](ctx: DeviceContext, buf: DeviceBuffer[dt], offset: Int, n: Int, addr: Int) raises:
    """Words [offset, offset + n) of `buf` into the host buffer at `addr` (0: not wanted); waits."""
    if addr != 0:
        array_down(ctx, buf, offset, n, addr)


def _sorted(ctx: DeviceContext, mut keys: DeviceBuffer[DType.uint64], n: Int) raises -> DeviceBuffer[DType.uint64]:
    """`keys` ascending in a new buffer: the host sort's (key, index) order (`device_sort_ids64`), then a gather.
    Waits before the index buffer is released."""
    var out = _new(ctx, n)
    if n <= 0:
        return out^
    var ids = ctx.enqueue_create_buffer[DType.uint32](n)
    device_sort_ids64(ctx, keys, n, ids)
    ctx.enqueue_function[k_gather](keys.unsafe_ptr(), ids.unsafe_ptr(), Int32(n), out.unsafe_ptr(),
                                   grid_dim=_grid(n), block_dim=CONF_TPB)
    ctx.synchronize()
    _ = ids^
    return out^


def _launch_level_q(ctx: DeviceContext, mut sorted: DeviceBuffer[DType.uint64], m: Int,
                    mut levels: DeviceBuffer[DType.uint64], nl: Int, clip: Bool,
                    mut q: DeviceBuffer[DType.uint64]) raises:
    # every buffer parameter is `mut`: a kernel pointer taken from an immutable borrow is refused (AGENTS.md part 6)
    ctx.enqueue_function[k_level_q](sorted.unsafe_ptr(), Int32(m), levels.unsafe_ptr(), Int32(nl),
                                    Int32(1 if clip else 0), q.unsafe_ptr(), grid_dim=_grid(nl), block_dim=CONF_TPB)


def _launch_bounds(ctx: DeviceContext, mut yhat: DeviceBuffer[DType.uint64],
                   mut sigma: DeviceBuffer[DType.uint64], n: Int, normalized: Bool,
                   mut q: DeviceBuffer[DType.uint64], nl: Int,
                   mut dst: DeviceBuffer[DType.uint64]) raises:
    ctx.enqueue_function[k_bounds](yhat.unsafe_ptr(), sigma.unsafe_ptr(), Int32(n), Int32(1 if normalized else 0),
                                   q.unsafe_ptr(), Int32(nl), dst.unsafe_ptr(), grid_dim=_grid(n), block_dim=CONF_TPB)


# ================================================================ the ops


def _dev_split(ctx: DeviceContext, q: ConfReq) raises:
    var m = q.m
    var n = q.n
    var nl = q.nl
    var normalized = q.flag != 0
    var y = _in(ctx, q, 0, q.in0, m)
    var yc = _in(ctx, q, 1, q.in1, m)
    var sc = _in(ctx, q, 2, q.in2 if normalized else 0, m)
    var lv = _up(ctx, q.levels, nl)
    var scores = _new(ctx, m)
    ctx.enqueue_function[k_scores](y.unsafe_ptr(), yc.unsafe_ptr(), sc.unsafe_ptr(), Int32(m),
                                   Int32(1 if normalized else 0), scores.unsafe_ptr(), grid_dim=_grid(m),
                                   block_dim=CONF_TPB)
    var sorted = _sorted(ctx, scores, m)
    if n > 0:
        var qb = _new(ctx, nl)
        _launch_level_q(ctx, sorted, m, lv, nl, q.clip != 0, qb)
        var yh = _in(ctx, q, 3, q.in3, n)
        var sg = _in(ctx, q, 4, q.in4 if normalized else 0, n)
        var out = _out(ctx, q, LENT_OUT0, q.out0, n * 2 * nl)
        _launch_bounds(ctx, yh, sg, n, normalized, qb, nl, out)
        _land(ctx, q, LENT_OUT0, out, n * 2 * nl, q.out0)
        _ = qb^
        _ = yh^
        _ = sg^
        _ = out^
    _down(ctx, scores, 0, m, q.out1)
    _down(ctx, sorted, 0, m, q.out2)
    ctx.synchronize()
    _ = y^
    _ = yc^
    _ = sc^
    _ = lv^
    _ = scores^
    _ = sorted^


def _dev_sorted_iv(ctx: DeviceContext, q: ConfReq) raises:
    var normalized = q.flag != 0
    var sorted = _up(ctx, q.in0, q.m)
    var lv = _up(ctx, q.levels, q.nl)
    var qb = _new(ctx, q.nl)
    _launch_level_q(ctx, sorted, q.m, lv, q.nl, q.clip != 0, qb)
    var yh = _in(ctx, q, 3, q.in3, q.n)
    var sg = _in(ctx, q, 4, q.in4 if normalized else 0, q.n)
    var out = _out(ctx, q, LENT_OUT0, q.out0, q.n * 2 * q.nl)
    _launch_bounds(ctx, yh, sg, q.n, normalized, qb, q.nl, out)
    _land(ctx, q, LENT_OUT0, out, q.n * 2 * q.nl, q.out0)
    _ = sorted^
    _ = lv^
    _ = qb^
    _ = yh^
    _ = sg^
    _ = out^


def _launch_sets(ctx: DeviceContext, q: ConfReq, lam: UInt64, mut qb: DeviceBuffer[DType.uint64],
                 mut kreg: DeviceBuffer[DType.uint64]) raises:
    """The sets of the request's n test rows (in3) into out0, from each level's Q and k_reg words."""
    var n = q.n
    var kc = q.k
    var nl = q.nl
    var randomized = q.kind != CW_LAC and q.last == CW_LAST_RANDOMIZED
    var proba = _in(ctx, q, 3, q.in3, n * kc)
    var ids = ctx.enqueue_create_buffer[DType.uint32](max(n * kc, 1))
    var stays = (q.lent & LENT_OUT0) != 0 and n * kc * nl > 0
    var sets = device_view[DType.uint8](ctx, q.out0, n * kc * nl) if stays else ctx.enqueue_create_buffer[DType.uint8](
        max(n * kc * nl, 1))
    ctx.enqueue_function[k_class_sets](proba.unsafe_ptr(), Int32(n), Int32(kc), Int32(q.kind), Int32(q.last), lam,
                                       Int32(1 if randomized else 0), resample_key(q.seed, CONFORMAL_KIND_TEST),
                                       qb.unsafe_ptr(), kreg.unsafe_ptr(), Int32(nl), ids.unsafe_ptr(),
                                       sets.unsafe_ptr(), grid_dim=_grid(n), block_dim=CONF_TPB)
    if stays:
        ctx.synchronize()  # (bytes: nothing to publish)
    else:
        _down(ctx, sets, 0, n * kc * nl, q.out0)
    _ = proba^
    _ = ids^
    _ = sets^


def _dev_class(ctx: DeviceContext, q: ConfReq) raises:
    var m = q.m
    var kc = q.k
    var nl = q.nl
    var lam = q.w0 if q.kind == CW_RAPS else D64_ZERO
    var randomized = q.kind != CW_LAC and q.last == CW_LAST_RANDOMIZED
    var per_level = q.kind == CW_RAPS and q.kreg < 0
    var cal_key = resample_key(q.seed, CONFORMAL_KIND_CALIBRATION)
    var proba_c = _in(ctx, q, 0, q.in0, m * kc)
    var yb = _in(ctx, q, 1, q.in1, m)
    var lv = _up(ctx, q.levels, nl)
    var kreg = _new(ctx, nl)
    var qb = _new(ctx, nl)
    if per_level:
        var ranks = _new(ctx, m)
        ctx.enqueue_function[k_true_ranks](proba_c.unsafe_ptr(), yb.unsafe_ptr(), Int32(m), Int32(kc),
                                           ranks.unsafe_ptr(), grid_dim=_grid(m), block_dim=CONF_TPB)
        var sr = _sorted(ctx, ranks, m)
        ctx.enqueue_function[k_kreg](sr.unsafe_ptr(), Int32(m), lv.unsafe_ptr(), Int32(nl), Int32(kc),
                                     kreg.unsafe_ptr(), grid_dim=_grid(nl), block_dim=CONF_TPB)
        ctx.synchronize()
        _ = ranks^
        _ = sr^
    else:
        ctx.enqueue_function[k_kreg_fill](kreg.unsafe_ptr(), Int32(nl), Int32(q.kreg if q.kind == CW_RAPS else 0),
                                          grid_dim=_grid(nl), block_dim=CONF_TPB)
    var passes = nl if per_level else 1
    var scores = _new(ctx, passes * m)
    var ids = ctx.enqueue_create_buffer[DType.uint32](max(m * kc, 1))
    for l in range(passes):  # driver-loop: over the levels whose k_reg differs (one pass each; usually one)
        ctx.enqueue_function[k_class_scores](proba_c.unsafe_ptr(), yb.unsafe_ptr(), Int32(m), Int32(kc),
                                             Int32(q.kind), kreg.unsafe_ptr(), Int32(l), lam,
                                             Int32(1 if randomized else 0), cal_key, ids.unsafe_ptr(),
                                             scores.unsafe_ptr().unsafe_offset(l * m), grid_dim=_grid(m), block_dim=CONF_TPB)
        var part = scores.create_sub_buffer[DType.uint64](l * m, max(m, 1))
        var sorted = _sorted(ctx, part, m)
        var l0 = l if per_level else 0
        var l1 = l + 1 if per_level else nl
        ctx.enqueue_function[k_class_q](sorted.unsafe_ptr(), Int32(m), lv.unsafe_ptr(), Int32(l0), Int32(l1),
                                        qb.unsafe_ptr(), grid_dim=_grid(l1 - l0), block_dim=CONF_TPB)
        ctx.synchronize()
        _ = part^
        _ = sorted^
    _down(ctx, qb, 0, nl, q.out1)
    _down(ctx, kreg, 0, nl, q.out2)
    _down(ctx, scores, 0, passes * m, q.out3)
    if q.n > 0:
        _launch_sets(ctx, q, lam, qb, kreg)
    ctx.synchronize()
    _ = proba_c^
    _ = yb^
    _ = lv^
    _ = kreg^
    _ = qb^
    _ = scores^
    _ = ids^


def _dev_class_sets(ctx: DeviceContext, q: ConfReq) raises:
    var lam = q.w0 if q.kind == CW_RAPS else D64_ZERO
    var qb = _up(ctx, q.in0, q.nl)
    var kreg = _up(ctx, q.in1, q.nl)
    _launch_sets(ctx, q, lam, qb, kreg)
    _ = qb^
    _ = kreg^


def _dev_count(ctx: DeviceContext, q: ConfReq, what: Int) raises:
    """The coverage and set-size metrics: one thread per (level, chunk), then one per level."""
    var n = q.n
    var nl = q.nl
    var kc = max(q.k, 1)
    var chunks = metric_chunks(n)
    var y = _in(ctx, q, 0, q.in0 if what != METRIC_CLASS_WIDTH else 0, n)
    var iv = _in(ctx, q, 1, q.in1 if what == METRIC_REG_COVERAGE else 0, n * 2 * nl)
    var sets = _in8(ctx, q, 2, q.in2 if what != METRIC_REG_COVERAGE else 0, n * kc * nl)
    var counts = ctx.enqueue_create_buffer[DType.int64](max(nl * chunks, 1))
    var out = _out(ctx, q, LENT_OUT0, q.out0, nl)
    ctx.enqueue_function[k_count](Int32(what), y.unsafe_ptr(), iv.unsafe_ptr(), sets.unsafe_ptr(), Int32(kc),
                                  Int32(n), Int32(nl), Int32(chunks), counts.unsafe_ptr(),
                                  grid_dim=_grid(nl * chunks), block_dim=CONF_TPB)
    ctx.enqueue_function[k_count_finish](counts.unsafe_ptr(), Int32(chunks), Int32(nl), Int32(n), out.unsafe_ptr(),
                                         grid_dim=_grid(nl), block_dim=CONF_TPB)
    _land(ctx, q, LENT_OUT0, out, nl, q.out0)
    _ = y^
    _ = iv^
    _ = sets^
    _ = counts^
    _ = out^


def _dev_width(ctx: DeviceContext, q: ConfReq) raises:
    var n = q.n
    var nl = q.nl
    var chunks = metric_chunks(n)
    var iv = _in(ctx, q, 1, q.in1, n * 2 * nl)
    var totals = _new(ctx, nl * chunks)
    var out = _out(ctx, q, LENT_OUT0, q.out0, nl)
    ctx.enqueue_function[k_width_part](iv.unsafe_ptr(), Int32(n), Int32(nl), Int32(chunks), totals.unsafe_ptr(),
                                       grid_dim=_grid(nl * chunks), block_dim=CONF_TPB)
    ctx.enqueue_function[k_width_finish](totals.unsafe_ptr(), Int32(chunks), Int32(nl), Int32(n), out.unsafe_ptr(),
                                         grid_dim=_grid(nl), block_dim=CONF_TPB)
    _land(ctx, q, LENT_OUT0, out, nl, q.out0)
    _ = iv^
    _ = totals^
    _ = out^


def _dev_folds(ctx: DeviceContext, q: ConfReq) raises:
    var n = q.n
    var stays = (q.lent & LENT_OUT0) != 0  # (n is 2 or more: the entry's rule)
    var folds = answer_words[DType.int32](ctx, q.out0, n, stays)
    if q.k == n:
        ctx.enqueue_function[k_fold_own](Int32(n), folds.unsafe_ptr(), grid_dim=_grid(n), block_dim=CONF_TPB)
        if stays:
            ctx.synchronize()
        else:
            _down(ctx, folds, 0, n, q.out0)
        _ = folds^
        return
    var keys = _new(ctx, n)
    ctx.enqueue_function[k_fold_keys](resample_key(q.seed, CONFORMAL_KIND_FOLDS), Int32(n), keys.unsafe_ptr(),
                                      grid_dim=_grid(n), block_dim=CONF_TPB)
    var ids = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
    device_sort_ids64(ctx, keys, n, ids)
    ctx.enqueue_function[k_fold_place](ids.unsafe_ptr(), Int32(n), Int32(q.k), folds.unsafe_ptr(), grid_dim=_grid(n),
                                       block_dim=CONF_TPB)
    if stays:
        ctx.synchronize()
    else:
        _down(ctx, folds, 0, n, q.out0)
    _ = keys^
    _ = ids^
    _ = folds^


def _cross_intervals(ctx: DeviceContext, q: ConfReq, mut resid: DeviceBuffer[DType.uint64],
                     mut sorted: DeviceBuffer[DType.uint64]) raises:
    """The method's ends (conformal/cross.mojo `cross_intervals`) of the request's m test rows into out0."""
    var n = q.n
    var n_folds = q.k
    var n_test = q.m
    var nl = q.nl
    var folds = _in(ctx, q, 2, q.in2, n)
    var mu = _in(ctx, q, 3, q.in3, n_folds * n_test)
    var lv = _up(ctx, q.levels, nl)
    var out = _out(ctx, q, LENT_OUT0, q.out0, n_test * 2 * nl)
    if q.kind == _PLUS:
        # (lane w1377: a test row reads no other's scratch, so the batch may follow the device's free memory)
        var room = device_room(ctx, min(n_test * 2 * n, CONF_PLUS_SCRATCH_WORDS), 8)
        var batch = max(1, min(n_test, room // max(2 * n, 1)))
        var scratch = _new(ctx, batch * 2 * n)
        var j0 = 0
        while j0 < n_test:  # driver-loop: over test-row batches (each a launch; bounds the scratch)
            var j1 = min(j0 + batch, n_test)
            ctx.enqueue_function[k_plus](resid.unsafe_ptr(), folds.unsafe_ptr(), Int32(n), mu.unsafe_ptr(),
                                         Int32(n_test), Int32(j0), Int32(j1), lv.unsafe_ptr(), Int32(nl),
                                         Int32(q.clip), scratch.unsafe_ptr(), out.unsafe_ptr(),
                                         grid_dim=_grid(j1 - j0), block_dim=CONF_TPB)
            j0 = j1
        ctx.synchronize()
        _ = scratch^
    else:
        var qb = _new(ctx, nl)
        _launch_level_q(ctx, sorted, n, lv, nl, q.clip != 0, qb)
        if q.kind == _MINMAX:
            ctx.enqueue_function[k_minmax](mu.unsafe_ptr(), Int32(n_test), Int32(n_folds), qb.unsafe_ptr(),
                                           Int32(nl), out.unsafe_ptr(), grid_dim=_grid(n_test), block_dim=CONF_TPB)
            ctx.synchronize()
        else:
            var yh = _in(ctx, q, 4, q.in4, n_test)
            var unused_sigma = _new(ctx, 1)  # never read (the base interval is unscaled); a separate buffer
            _launch_bounds(ctx, yh, unused_sigma, n_test, False, qb, nl, out)
            ctx.synchronize()
            _ = yh^
            _ = unused_sigma^
        _ = qb^
    _land(ctx, q, LENT_OUT0, out, n_test * 2 * nl, q.out0)
    _ = folds^
    _ = mu^
    _ = lv^
    _ = out^


def _dev_cross(ctx: DeviceContext, q: ConfReq) raises:
    """cross_conformal_interval: the out-of-fold residuals, their ascending copy (minmax and base), the ends."""
    var n = q.n
    var y = _in(ctx, q, 0, q.in0, n)
    var oof = _in(ctx, q, 1, q.in1, n)
    var resid = _new(ctx, n)
    ctx.enqueue_function[k_scores](y.unsafe_ptr(), oof.unsafe_ptr(), oof.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int32(n), Int32(0),
                                   resid.unsafe_ptr(), grid_dim=_grid(n), block_dim=CONF_TPB)
    if q.kind == _PLUS:
        var none = _new(ctx, 1)
        _cross_intervals(ctx, q, resid, none)
        _ = none^
    else:
        var sorted = _sorted(ctx, resid, n)
        _cross_intervals(ctx, q, resid, sorted)
        _ = sorted^
    _ = y^
    _ = oof^
    _ = resid^


def _dev_cross_iv(ctx: DeviceContext, q: ConfReq) raises:
    var resid = _up(ctx, q.in0, q.n)
    var sorted = _up(ctx, q.in5, q.n)
    _cross_intervals(ctx, q, resid, sorted)
    _ = resid^
    _ = sorted^


def _dev_aggregate(ctx: DeviceContext, q: ConfReq) raises:
    var n_test = q.m
    var n_folds = q.k
    var mu = _in(ctx, q, 3, q.in3, n_folds * n_test)
    var scratch = _new(ctx, n_test * n_folds)
    var out = _out(ctx, q, LENT_OUT0, q.out0, n_test)
    ctx.enqueue_function[k_aggregate](mu.unsafe_ptr(), Int32(n_test), Int32(n_folds), Int32(q.kind),
                                      scratch.unsafe_ptr(), out.unsafe_ptr(), grid_dim=_grid(n_test),
                                      block_dim=CONF_TPB)
    _land(ctx, q, LENT_OUT0, out, n_test, q.out0)
    _ = mu^
    _ = scratch^
    _ = out^


def _launch_cqr_bounds(ctx: DeviceContext, q: ConfReq, mut s_low: DeviceBuffer[DType.uint64],
                       mut s_high: DeviceBuffer[DType.uint64], mut s_sym: DeviceBuffer[DType.uint64]) raises:
    var n = q.n
    var qb = _new(ctx, 2)
    ctx.enqueue_function[k_cqr_q](s_low.unsafe_ptr(), s_high.unsafe_ptr(), s_sym.unsafe_ptr(), Int32(q.m), q.w0,
                                  Int32(q.flag), Int32(q.clip), qb.unsafe_ptr(), grid_dim=1, block_dim=1)
    var lo = _in(ctx, q, 3, q.in3, n)
    var hi = _in(ctx, q, 4, q.in4, n)
    var out = _out(ctx, q, LENT_OUT0, q.out0, 2 * n)
    ctx.enqueue_function[k_cqr_bounds](lo.unsafe_ptr(), hi.unsafe_ptr(), Int32(n), qb.unsafe_ptr(), out.unsafe_ptr(),
                                       grid_dim=_grid(n), block_dim=CONF_TPB)
    _land(ctx, q, LENT_OUT0, out, 2 * n, q.out0)
    _ = qb^
    _ = lo^
    _ = hi^
    _ = out^


def _dev_cqr(ctx: DeviceContext, q: ConfReq) raises:
    var m = q.m
    var y = _in(ctx, q, 0, q.in0, m)
    var lo_c = _in(ctx, q, 1, q.in1, m)
    var hi_c = _in(ctx, q, 2, q.in2, m)
    var low = _new(ctx, m)
    var high = _new(ctx, m)
    var sym = _new(ctx, m)
    var pairs = _new(ctx, 2 * m)
    ctx.enqueue_function[k_cqr_scores](y.unsafe_ptr(), lo_c.unsafe_ptr(), hi_c.unsafe_ptr(), Int32(m),
                                       low.unsafe_ptr(), high.unsafe_ptr(), sym.unsafe_ptr(), pairs.unsafe_ptr(),
                                       grid_dim=_grid(m), block_dim=CONF_TPB)
    var s_low = _sorted(ctx, low, m)
    var s_high = _sorted(ctx, high, m)
    var s_sym = _sorted(ctx, sym, m)
    if q.n > 0:
        _launch_cqr_bounds(ctx, q, s_low, s_high, s_sym)
    _down(ctx, pairs, 0, 2 * m, q.out1)
    _down(ctx, s_low, 0, m, q.out2)
    _down(ctx, s_high, 0, m, q.out3)
    _down(ctx, s_sym, 0, m, q.out4)
    ctx.synchronize()
    _ = y^
    _ = lo_c^
    _ = hi_c^
    _ = low^
    _ = high^
    _ = sym^
    _ = pairs^
    _ = s_low^
    _ = s_high^
    _ = s_sym^


def _dev_cqr_iv(ctx: DeviceContext, q: ConfReq) raises:
    var s_low = _up(ctx, q.in0, q.m)
    var s_high = _up(ctx, q.in1, q.m)
    var s_sym = _up(ctx, q.in2, q.m)
    _launch_cqr_bounds(ctx, q, s_low, s_high, s_sym)
    _ = s_low^
    _ = s_high^
    _ = s_sym^


def _dev_aci(ctx: DeviceContext, q: ConfReq) raises:
    var n = q.n
    if n < 1:
        return
    var y = _in(ctx, q, 0, q.in0, n)
    var yhat = _in(ctx, q, 1, q.in1, n)
    var scores = _new(ctx, n)
    ctx.enqueue_function[k_scores](y.unsafe_ptr(), yhat.unsafe_ptr(), yhat.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int32(n), Int32(0),
                                   scores.unsafe_ptr(), grid_dim=_grid(n), block_dim=CONF_TPB)
    var ids = ctx.enqueue_create_buffer[DType.uint32](n)
    device_sort_ids64(ctx, scores, n, ids)
    var position = ctx.enqueue_create_buffer[DType.int32](n)
    var sorted = _new(ctx, n)
    ctx.enqueue_function[k_aci_place](ids.unsafe_ptr(), scores.unsafe_ptr(), Int32(n), position.unsafe_ptr(),
                                      sorted.unsafe_ptr(), grid_dim=_grid(n), block_dim=CONF_TPB)
    var tree = ctx.enqueue_create_buffer[DType.int32](n + 1)
    ctx.enqueue_function[k_zero_i32](tree.unsafe_ptr(), Int32(n + 1), grid_dim=_grid(n + 1), block_dim=CONF_TPB)
    var out = _out(ctx, q, LENT_OUT0, q.out0, 2 * n)
    var alpha = _out(ctx, q, LENT_OUT1, q.out1, n)
    ctx.enqueue_function[k_aci](scores.unsafe_ptr(), sorted.unsafe_ptr(), position.unsafe_ptr(), yhat.unsafe_ptr(),
                                Int32(n), q.w0, q.w1, Int32(q.kreg), tree.unsafe_ptr(), out.unsafe_ptr(),
                                alpha.unsafe_ptr(), grid_dim=1, block_dim=1)
    _land(ctx, q, LENT_OUT0, out, 2 * n, q.out0)
    _land(ctx, q, LENT_OUT1, alpha, n, q.out1)
    _ = y^
    _ = yhat^
    _ = scores^
    _ = ids^
    _ = position^
    _ = sorted^
    _ = tree^
    _ = out^
    _ = alpha^


# ================================================================ the checks of a lent array (CR_CHECK, lane w911)

#: rows a thread of `k_first_bad` reads: a run long enough that the fold over the chunks is short
comptime _CHECK_CHUNK = 1024


@always_inline
def _bad_word[WHAT: Int](w: UInt64, k: Int) -> Bool:
    """Whether the float64 word `w` fails CR_CHECK's test WHAT: the host scans' tests on the words' bits (conformal/
    common.mojo `first_bad_code`: `not (c >= 0 and c < K) or c is not whole`; `first_not_positive`: `not (c > 0)`)."""
    var size = w & UInt64(0x7FFFFFFFFFFFFFFF)
    comptime if WHAT == CHECK_FINITE:
        return size >= UInt64(0x7FF0000000000000)
    elif WHAT == CHECK_NOT_NAN:
        return size > UInt64(0x7FF0000000000000)
    elif WHAT == CHECK_POSITIVE:
        return size == 0 or size != w or size > UInt64(0x7FF0000000000000)
    else:
        if size == 0:
            return k < 1  # (either zero is class 0)
        # a negative word, or one of 2^31 or more (a NaN's bits and an infinity's are above it too)
        if size != w or size >= UInt64(0x41E0000000000000):
            return True
        var c = dceil_int(w)
        return c >= k or dfrom_int(c) != w


def k_first_bad[WHAT: Int](x: UP, n: Int64, k: Int32, firsts: _I64P):
    """One thread per chunk of _CHECK_CHUNK rows: the chunk's first refused row, or n."""
    var c = _tid()
    var lo = c * _CHECK_CHUNK
    if lo >= Int(n):
        return
    var first = Int(n)
    for i in range(lo, min(lo + _CHECK_CHUNK, Int(n))):
        if _bad_word[WHAT](x[unsafe_offset=i], Int(k)):
            first = i
            break
    firsts[unsafe_offset=c] = Int64(first)


def k_first_of_chunks(firsts: _I64P, chunks: Int32, n: Int64, x: UP, dst: UP):
    """One thread: the least of the chunks' first rows and that row's word; -1 when every row passes."""
    if _tid() != 0:
        return
    var first = n
    for c in range(Int(chunks)):
        first = min(first, firsts[unsafe_offset=c])
    if first >= n:
        dst[unsafe_offset=0] = UInt64(0xFFFFFFFFFFFFFFFF)
        dst[unsafe_offset=1] = UInt64(0)
        return
    dst[unsafe_offset=0] = UInt64(first)
    dst[unsafe_offset=1] = x[unsafe_offset=Int(first)]


def _launch_first_bad[WHAT: Int](ctx: DeviceContext, mut x: DeviceBuffer[DType.uint64], n: Int, k: Int,
                                 mut firsts: DeviceBuffer[DType.int64], chunks: Int) raises:
    ctx.enqueue_function[k_first_bad[WHAT]](x.unsafe_ptr(), Int64(n), Int32(k), firsts.unsafe_ptr(),
                                            grid_dim=_grid(chunks), block_dim=CONF_TPB)


def _dev_check(ctx: DeviceContext, q: ConfReq) raises:
    """CR_CHECK: two launches, two words home."""
    var n = q.n
    var chunks = (n + _CHECK_CHUNK - 1) // _CHECK_CHUNK
    var x = _in(ctx, q, 0, q.in0, n)
    var firsts = ctx.enqueue_create_buffer[DType.int64](max(chunks, 1))
    if q.kind == CHECK_FINITE:
        _launch_first_bad[CHECK_FINITE](ctx, x, n, q.k, firsts, chunks)
    elif q.kind == CHECK_NOT_NAN:
        _launch_first_bad[CHECK_NOT_NAN](ctx, x, n, q.k, firsts, chunks)
    elif q.kind == CHECK_CODES:
        _launch_first_bad[CHECK_CODES](ctx, x, n, q.k, firsts, chunks)
    else:
        _launch_first_bad[CHECK_POSITIVE](ctx, x, n, q.k, firsts, chunks)
    var out = _new(ctx, 2)
    ctx.enqueue_function[k_first_of_chunks](firsts.unsafe_ptr(), Int32(chunks), Int64(n), x.unsafe_ptr(),
                                            out.unsafe_ptr(), grid_dim=1, block_dim=1)
    _down(ctx, out, 0, 2, q.out0)
    _ = x^
    _ = firsts^
    _ = out^


# ================================================================ the steps of an estimator whose rows lie there


def _dev_codes(ctx: DeviceContext, q: ConfReq) raises:
    """CR_CODES: one launch."""
    var labels = _in(ctx, q, 0, q.in0, q.n)
    var classes = _up(ctx, q.in1, q.k)
    var codes = device_view[DType.uint64](ctx, q.out0, q.n)
    ctx.enqueue_function[k_label_codes](labels.unsafe_ptr(), Int32(q.n), classes.unsafe_ptr(), Int32(q.k),
                                        codes.unsafe_ptr(), grid_dim=_grid(q.n), block_dim=CONF_TPB)
    ctx.synchronize()
    _ = labels^
    _ = classes^
    _ = codes^


def _dev_place(ctx: DeviceContext, q: ConfReq) raises:
    """CR_PLACE: one launch; the places go up where they are listed."""
    var src = _in(ctx, q, 0, q.in0, q.n)
    var places = _up_any[DType.int64](ctx, q.in1, q.n if q.in1 != 0 else 0)
    var dst = device_view[DType.uint64](ctx, q.out0, q.m)
    ctx.enqueue_function[k_place](src.unsafe_ptr(), places.unsafe_ptr(), Int32(1 if q.in1 != 0 else 0), Int64(q.kreg),
                                  Int32(q.n), dst.unsafe_ptr(), grid_dim=_grid(q.n), block_dim=CONF_TPB)
    ctx.synchronize()
    _ = src^
    _ = places^
    _ = dst^


def _dev_logs(ctx: DeviceContext, q: ConfReq) raises:
    """CR_LOG: one launch."""
    var given = _in(ctx, q, 0, q.in0, q.n)
    var out = _out(ctx, q, LENT_OUT0, q.out0, q.n)
    ctx.enqueue_function[k_logs](given.unsafe_ptr(), Int32(q.n), Int32(q.flag), out.unsafe_ptr(), grid_dim=_grid(q.n), block_dim=CONF_TPB)
    _land(ctx, q, LENT_OUT0, out, q.n, q.out0)
    _ = given^
    _ = out^


# ================================================================ the device column


def run_device(address: Int, count: Int) raises:
    """RUN of the request of `count` words at `address` on this image's device (the GPU binding's typed table,
    conformal/native_entry.mojo operation 0)."""
    var q = ConfReq.read(address, count)
    comptime assert on_session_queue(CONFORMAL_CTX_SLOT), "core/session_queue.mojo lists the slots of core/science_ctx_slots.mojo"
    var ctx = process_ctx[CONFORMAL_CTX_SLOT]()
    var op = q.op
    if op == CR_SPLIT:
        _dev_split(ctx, q)
    elif op == CR_SORTED_IV:
        _dev_sorted_iv(ctx, q)
    elif op == CR_CLASS:
        _dev_class(ctx, q)
    elif op == CR_CLASS_SETS:
        _dev_class_sets(ctx, q)
    elif op == CR_REG_COVERAGE:
        _dev_count(ctx, q, METRIC_REG_COVERAGE)
    elif op == CR_REG_WIDTH:
        _dev_width(ctx, q)
    elif op == CR_CLASS_COVERAGE:
        _dev_count(ctx, q, METRIC_CLASS_COVERAGE)
    elif op == CR_CLASS_WIDTH:
        _dev_count(ctx, q, METRIC_CLASS_WIDTH)
    elif op == CR_FOLDS:
        _dev_folds(ctx, q)
    elif op == CR_CROSS:
        _dev_cross(ctx, q)
    elif op == CR_CROSS_IV:
        _dev_cross_iv(ctx, q)
    elif op == CR_AGGREGATE:
        _dev_aggregate(ctx, q)
    elif op == CR_CQR:
        _dev_cqr(ctx, q)
    elif op == CR_CQR_IV:
        _dev_cqr_iv(ctx, q)
    elif op == CR_ACI:
        _dev_aci(ctx, q)
    elif op == CR_CHECK:
        _dev_check(ctx, q)
    elif op == CR_CODES:
        _dev_codes(ctx, q)
    elif op == CR_PLACE:
        _dev_place(ctx, q)
    elif op == CR_LOG:
        _dev_logs(ctx, q)
    else:
        raise Error("RuntimeError: unknown conformal request " + String(op))
