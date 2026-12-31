# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the scorecard operations (lane scorecard-1, 2026-11-29): one kernel per stage of
x_prep/scorecard.mojo, one thread per unit of its body (a feature, an element, a row, a column, a chunk of an entry),
and the table entry `scorecard_ops_device_v1` (x_prep/scorecard_table.mojo).

EACH OPERATION IS ONE CALL ON THE DEVICE. Its inputs are uploaded once, its scratch and outputs are this call's
device buffers, every stage runs in stream order on the x_prep image's one context (x_prep/store_slot.mojo
`x_prep_ctx`), and its outputs are downloaded once before the one synchronize; no word is read back between stages.
The CPU column is x_prep/host/scorecard_host.mojo, the same bodies."""
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.device_lent import device_view, publish_words
from core.fold_x_word import FOLD_X_NONE, fold_x_slot
from core.cast_in import f32_to_f64_bits
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from std.memory import bitcast
from x_prep.store_slot import x_prep_ctx, X_PREP_STORE
from x_prep.common import key, canon
from gbdt.gpu_util.kernel.segmented_sort import launch_segmented_radix_sort
from gbdt.gpu_util.kernel.reorder_one_bit import REORDER_BLOCK
from x_prep.padjust_device import sc_padjust_device, sc_multitest_device
from x_prep.scorecard_table import (
    SC_OP_BIN_FIT, SC_OP_BIN_APPLY, SC_OP_POINTS, SC_OP_PSI, SC_OP_KS, SC_OP_LOGIT, SC_OP_IV_SELECT, SC_OP_PADJUST,
    SC_OP_MULTITEST, SC_OP_MLOGIT, SC_OP_KS_LENT, SC_OP_LABELS_LENT, SC_KS_SAMPLE_WORDS, sc_ops_check_spans,
)
from core.fn_entry_kit import fn_text
from x_prep.lent_labels import lent_label_codes_at
from x_prep.scorecard_mlogit import (
    ScInts, ScReals, sc_mlogit_call, sc_mlogit_part_unit, sc_mlogit_row_unit, sc_mlogit_solve_unit, sc_mlogit_stride,
    sc_mlogit_units, sc_mlogit_factor_unit, sc_mlogit_leverage_unit,
)
from x_prep.scorecard import (
    sc_f32 as _f, sc_i32 as _i, ScF, ScI, ScU, SCQ_WORDS, SCQF_WORDS, SC_METRIC_SCORE, SC_METRIC_INDICES, SC_COV_NONROBUST, SC_KS_OI, SC_KS_OF, SC_LOGIT_ROW,
    SC_LOGIT_SCALARS, sc_rows, sc_oi_stride, sc_of_stride, sc_wi_stride, sc_wf_stride, sc_bin_fit_sorted, sc_apply_unit,
    sc_score_unit, sc_points_scale_unit, sc_points_unit, sc_psi_expected, sc_psi_actual_count, sc_psi_finish,
    sc_psi_oi_stride, sc_psi_of_stride, sc_ks_unit,
    sc_logit_entries, sc_logit_chunks, sc_logit_row_unit, sc_logit_part_unit, sc_logit_fold_unit, sc_logit_solve_unit,
    SC_COV_HC2, sc_logit_factor_unit, sc_logit_leverage_unit,
    sc_ks_exact_live, SC_KS_ASYMP, sc_ks_exact_tiles, sc_ks_exact_init_unit, sc_ks_exact_tile_unit, sc_ks_exact_end_unit,
    sc_iv_rank_unit, sc_iv_count_unit, SCQ_METHOD, SC_MORE, SCX_USERS, SCX_PREBINS, sc_more_words,
)
from x_prep.ks_record import sc_ks_tail_asked
from x_prep.seam_ks_tail import seam_ks_tail_device
from core.prep_stage_words import GAMMA_TAIL_WORD
from x_prep.seam_score_tail import seam_score_tail_device
from core.block_barrier import team_barrier

comptime SC_TPB = 128


from core.launch_words import launch_tid as _tid


@always_inline
def _grid(total: Int) -> Int:
    var g = (total + SC_TPB - 1) // SC_TPB
    return g if g > 0 else 1


def _x_in(ctx: DeviceContext, word: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    """`count` float32 words of a request's records: the resident slot a negative address word names, read where it lies
    (lane w911: an array lent on the device, core/device_lent.mojo `LentSlots`), else the one upload."""
    var slot = fold_x_slot(word)
    if slot != FOLD_X_NONE and count > 0:
        return device_view[DType.float32](ctx, Int(X_PREP_STORE.get_or_create_ptr()[].ptr(slot, count)), count)
    var words = ctx.enqueue_create_buffer[DType.float32](max(count, 1))
    if count > 0:
        ctx.enqueue_copy(dst_buf=words, src_ptr=_f(word))
    return words^


def _codes_in(ctx: DeviceContext, word: Int, count: Int) raises -> DeviceBuffer[DType.int32]:
    """`_x_in` of the int32 codes of a target: the slot of labels coded on the device (x_prep/lent_labels.mojo), else the
    one upload."""
    var slot = fold_x_slot(word)
    if slot != FOLD_X_NONE and count > 0:
        return device_view[DType.int32](ctx, Int(X_PREP_STORE.get_or_create_ptr()[].ptr(slot, count)), count)
    var words = ctx.enqueue_create_buffer[DType.int32](max(count, 1))
    if count > 0:
        ctx.enqueue_copy(dst_buf=words, src_ptr=_i(word))
    return words^


def _answer_in[D: DType](ctx: DeviceContext, word: Int, count: Int) raises -> DeviceBuffer[D]:
    """The buffer an operation writes `count` 4-byte words of an answer to: the resident slot a negative address word
    names (the entry's own device answer), else a buffer of the call's, copied home by the caller."""
    var slot = fold_x_slot(word)
    if slot != FOLD_X_NONE and count > 0:
        return device_view[D](ctx, Int(X_PREP_STORE.get_or_create_ptr()[].ptr(slot, count)), count)
    return ctx.enqueue_create_buffer[D](max(count, 1))


# ---------------------------------------------------------------- kernels (one thread per unit of a body)


# REMOVED (lane devices-gaps-a, 2026-11-29; not an experiment): `sc_bin_fit_kernel` and `sc_psi_kernel`, one thread
# per feature reading and heap-sorting its rows, replaced by "the sort across the threads" below.


def sc_apply_kernel(x: ScF, kinds: ScI, special: ScF, bi: ScI, bf: ScF, cv: ScF, cb: ScI, out_f: ScF, out_i: ScI,
                    total: Int32, d: Int32, metric: Int32, spec_const: Int32, spec_val: Float32, miss_const: Int32,
                    miss_val: Float32, bmax: Int32, cstride: Int32, s: Int32):
    var t = _tid()
    if t < Int(total):
        sc_apply_unit(t, x, Int(d), Int(metric), spec_const != 0, spec_val, miss_const != 0, miss_val, Int(bmax),
                      Int(cstride), Int(s), kinds, special, bi, bf, cv, cb, out_f, out_i)


def sc_score_kernel(x: ScF, kinds: ScI, special: ScF, bi: ScI, bf: ScF, cv: ScF, cb: ScI, points: ScF, out_f: ScF,
                    rows: Int32, d: Int32, bmax: Int32, cstride: Int32, s: Int32, base_pts: Float32):
    var i = _tid()
    if i < Int(rows):
        sc_score_unit(i, x, Int(d), Int(bmax), Int(cstride), Int(s), kinds, special, bi, bf, cv, cb, points,
                      base_pts, out_f)


def sc_points_scale_kernel(d: Int32, bmax: Int32, method: Int32, flags: Int32, intercept: Float32, pdo: Float32,
                           odds: Float32, points0: Float32, smin: Float32, smax: Float32, coef: ScF, bi: ScI, bf: ScF,
                           scale: ScF):
    """One thread: the scaling (a fold over the features, model-sized). flags: bit 1 intercept_based, 2 reverse,
    3 rounding."""
    if _tid() == 0:
        var fl = Int(flags)
        sc_points_scale_unit(Int(d), Int(bmax), Int(method), (fl & 2) != 0, (fl & 4) != 0, (fl & 8) != 0,
                             intercept, pdo, odds, points0, smin, smax, coef, bi, bf, scale)


def sc_points_kernel(d: Int32, bmax: Int32, flags: Int32, intercept: Float32, coef: ScF, bi: ScI, bf: ScF,
                     scale: ScF, points: ScF):
    var j = _tid()
    if j < Int(d):
        var fl = Int(flags)
        # flags >> 4: the scaling method (lane api-gaps-tab: the points depend on it, x_prep/scorecard.mojo)
        sc_points_unit(j, Int(d), Int(bmax), (fl & 2) != 0, (fl & 4) != 0, (fl & 8) != 0, intercept, coef, bi, bf,
                       scale, points, fl >> 4)


def sc_iv_count_kernel(d: Int32, bmax: Int32, bf: ScF, lo: UInt64, hi: UInt64, has_hi: Int32, count: ScI):
    """One thread: the number of kept features (lane gpu-owed; a count over the d totals, model-sized)."""
    if _tid() == 0:
        sc_iv_count_unit(Int(d), Int(bmax), bf, lo, hi, has_hi != 0, count)


def sc_iv_rank_kernel(d: Int32, bmax: Int32, bf: ScF, lo: UInt64, hi: UInt64, has_hi: Int32, order: ScI):
    """One thread per feature: its place in the selection (lane gpu-owed)."""
    var j = _tid()
    if j < Int(d):
        sc_iv_rank_unit(j, Int(d), Int(bmax), bf, lo, hi, has_hi != 0, order)


# ---------------------------------------------------------------- the records and their sort (lane devices-gaps-a)
#
# THE SORT ACROSS THE THREADS (lane devices-gaps-a, 2026-11-29). Before, `sc_bin_fit_kernel` and `sc_psi_kernel` ran
# one thread per feature, and that thread read its n rows and heap-sorted them: PSI (one column, d = 1) and a
# few-feature woe_binning sorted every row on ONE GPU thread. Now each row is one thread (`sc_rec_kernel`: its key
# and its class, a missing or special row under the largest key), the d columns are sorted at once by the
# repository's segmented radix sort (gbdt/gpu_util/kernel/segmented_sort.mojo, stable, every segment in one
# launch per pass), and chunks of SC_TAIL_CHUNK sorted rows pack the body's keys and count their classes
# (`sc_rec_tail_kernel`). The per-feature bodies (x_prep/scorecard.mojo `sc_bin_fit_sorted`, the merge
# programme; `sc_psi_expected`) then start from the sorted keys, PSI's actual rows are counted per chunk
# (`sc_psi_actual_kernel`) and folded per column. The atoms and every table are counts of a sorted multiset, so
# the words are the host column's (x_prep/host/scorecard_host.mojo, the heap sort per feature) exactly.

comptime ScW = MutPointer[UInt32, MutAnyOrigin]
#: sorted rows per tail-count unit, and actual rows per PSI count unit
comptime SC_TAIL_CHUNK = 1024
#: a missing or special row's key: above every value's (`key` of a non-NaN word is below 0xFFFFFFFF)
comptime SC_KEY_LAST = UInt32(0xFFFFFFFF)
#: the record class in a sorted row's value word (bit 0 the event): 0 a value, 1 a special code, 2 missing
comptime SC_CLS_SPECIAL = 1
comptime SC_CLS_MISSING = 2
#: words of one tail-count record: values, events, missing, missing events, special, special events
comptime SC_TAIL_WORDS = 6


def sc_seg_kernel(off: ScW, size: ScW, n: Int32, d: Int32):
    var j = _tid()
    if j < Int(d):
        off[unsafe_offset=j] = UInt32(j * Int(n))
        size[unsafe_offset=j] = UInt32(Int(n))


def sc_rec_kernel(x: ScF, y: ScI, special: ScF, s: Int32, n: Int32, d: Int32, labelled: Int32, keys: ScW,
                  vals: ScW):
    """t = j*n + i: row i of column j as a sort record, keys[t] its `key` (canonical word) or SC_KEY_LAST, vals[t]
    its class << 1 | its event (labelled: y[i]; else 0). A special code is any of the s words in `special`."""
    var t = _tid()
    var nn = Int(n)
    if t >= nn * Int(d):
        return
    var j = t // nn
    var i = t - j * nn
    var yi = Int(y[unsafe_offset=i]) if labelled != 0 else 0
    var v = x[unsafe_offset=i * Int(d) + j]
    if v != v:
        keys[unsafe_offset=t] = SC_KEY_LAST
        vals[unsafe_offset=t] = UInt32((SC_CLS_MISSING << 1) | yi)
        return
    for k in range(Int(s)):  # small-loop(special codes: the caller's list)
        if v == special[unsafe_offset=k]:
            keys[unsafe_offset=t] = SC_KEY_LAST
            vals[unsafe_offset=t] = UInt32((SC_CLS_SPECIAL << 1) | yi)
            return
    keys[unsafe_offset=t] = key(canon(v))
    vals[unsafe_offset=t] = UInt32(yi)


def sc_rec_tail_kernel(keys: ScW, vals: ScW, u: ScU, part: ScI, n: Int32, d: Int32, nch: Int32, shifted: Int32):
    """t = j*nch + k: sorted rows [k*SC_TAIL_CHUNK, ..) of column j. A value's row packs the body's key word at
    u[j*n + pos] (shifted: key << 1 | event, the binning's record; else the key, PSI's); part[t*SC_TAIL_WORDS ..]
    = the chunk's values, events, missing, missing events, special, special events."""
    var t = _tid()
    if t >= Int(d) * Int(nch):
        return
    var nn = Int(n)
    var j = t // Int(nch)
    var k = t - j * Int(nch)
    var lo = k * SC_TAIL_CHUNK
    var hi = min(nn, lo + SC_TAIL_CHUNK)
    var cnt = 0
    var ev = 0
    var mt = 0
    var me = 0
    var st = 0
    var se = 0
    for pos in range(lo, hi):
        var w = Int(vals[unsafe_offset=j * nn + pos])
        var yi = w & 1
        var cls = w >> 1
        ev += yi
        if cls == 0:
            cnt += 1
            var kw = UInt64(keys[unsafe_offset=j * nn + pos])
            if shifted != 0:
                u[unsafe_offset=j * nn + pos] = (kw << UInt64(1)) | UInt64(yi)
            else:
                u[unsafe_offset=j * nn + pos] = kw
        elif cls == SC_CLS_SPECIAL:
            st += 1
            se += yi
        else:
            mt += 1
            me += yi
    var o = t * SC_TAIL_WORDS
    part[unsafe_offset=o] = Int32(cnt)
    part[unsafe_offset=o + 1] = Int32(ev)
    part[unsafe_offset=o + 2] = Int32(mt)
    part[unsafe_offset=o + 3] = Int32(me)
    part[unsafe_offset=o + 4] = Int32(st)
    part[unsafe_offset=o + 5] = Int32(se)


@always_inline
def _tail_sum(part: ScI, j: Int, nch: Int, w: Int) -> Int:
    """Word w of column j's tail-count records summed over its chunks (exact integers)."""
    var s = 0
    for k in range(nch):  # driver-loop: over the column's chunks (n / SC_TAIL_CHUNK records)
        s += Int(part[unsafe_offset=(j * nch + k) * SC_TAIL_WORDS + w])
    return s


def sc_bin_fit_sorted_kernel(kinds: ScI, q: ScI, qf: ScF, u: ScU, wi: ScI, wf: ScF, outi: ScI, outf: ScF, cv: ScF,
                             cb: ScI, part: ScI, nch: Int32, d: Int32):
    var j = _tid()
    if j < Int(d):
        var c = Int(nch)
        sc_bin_fit_sorted(j, kinds, q, qf, u, wi, wf, outi, outf, cv, cb, _tail_sum(part, j, c, 0),
                          _tail_sum(part, j, c, 1), _tail_sum(part, j, c, 2), _tail_sum(part, j, c, 3),
                          _tail_sum(part, j, c, 4), _tail_sum(part, j, c, 5))


def sc_psi_expected_kernel(u: ScU, part: ScI, nch: Int32, ne: Int32, d: Int32, nb: Int32, method: Int32,
                           given: ScF, ngiven: Int32, outi: ScI, outf: ScF):
    var j = _tid()
    if j < Int(d):
        var c = Int(nch)
        _ = sc_psi_expected(j, Int(ne), Int(nb), Int(method), given, Int(ngiven), u, _tail_sum(part, j, c, 0),
                            _tail_sum(part, j, c, 2), outi, outf)


def sc_psi_actual_kernel(act: ScF, na: Int32, d: Int32, nb: Int32, anch: Int32, outi: ScI, outf: ScF, apart: ScI):
    """t = j*anch + k: the actual rows [k*SC_TAIL_CHUNK, ..) of column j counted into their own nb + 1 words of
    apart (zeroed by the caller); nothing for a column whose given edges were refused."""
    var t = _tid()
    if t >= Int(d) * Int(anch):
        return
    var j = t // Int(anch)
    var k = t - j * Int(anch)
    var nbi = Int(nb)
    var oi = outi.unsafe_offset(j * sc_psi_oi_stride(nbi))
    if Int(oi[unsafe_offset=1]) != 0:
        return
    var lo = k * SC_TAIL_CHUNK
    sc_psi_actual_count(j, act, lo, min(Int(na), lo + SC_TAIL_CHUNK), Int(d), nbi,
                        outf.unsafe_offset(j * sc_psi_of_stride(nbi)).unsafe_offset(4), Int(oi[unsafe_offset=0]), apart.unsafe_offset(t * (nbi + 1)))


def sc_psi_finish_kernel(apart: ScI, anch: Int32, ne: Int32, na: Int32, d: Int32, nb: Int32, eps: Float32,
                         outi: ScI, outf: ScF):
    """Column j: its chunks' actual counts folded (exact integers), then `sc_psi_finish`."""
    var j = _tid()
    if j >= Int(d):
        return
    var nbi = Int(nb)
    var oi = outi.unsafe_offset(j * sc_psi_oi_stride(nbi))
    if Int(oi[unsafe_offset=1]) != 0:
        return
    var acnt = oi.unsafe_offset(2).unsafe_offset(nbi + 1)
    var c = Int(anch)
    for r in range(nbi + 1):  # small-loop(bins: at most n_bins + 1)
        var s = 0
        for k in range(c):  # driver-loop: over the column's actual chunks (na / SC_TAIL_CHUNK records)
            s += Int(apart[unsafe_offset=(j * c + k) * (nbi + 1) + r])
        acnt[unsafe_offset=r] = Int32(s)
    sc_psi_finish(j, Int(ne), Int(na), nbi, eps, outi, outf)


struct _SortScratch(Movable):
    """The device scratch of `_sorted_records` (this call's buffers; the caller names it after its synchronize, so
    no queued launch reads a freed buffer)."""
    var dk: DeviceBuffer[DType.uint32]
    var dv: DeviceBuffer[DType.uint32]
    var tk: DeviceBuffer[DType.uint32]
    var tv: DeviceBuffer[DType.uint32]
    var soff: DeviceBuffer[DType.uint32]
    var ssize: DeviceBuffer[DType.uint32]
    var offs: DeviceBuffer[DType.int32]
    var bsum: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext, n: Int, d: Int) raises:
        var total = max(n * d, 1)
        self.dk = ctx.enqueue_create_buffer[DType.uint32](total)
        self.dv = ctx.enqueue_create_buffer[DType.uint32](total)
        self.tk = ctx.enqueue_create_buffer[DType.uint32](total)
        self.tv = ctx.enqueue_create_buffer[DType.uint32](total)
        self.soff = ctx.enqueue_create_buffer[DType.uint32](max(d, 1))
        self.ssize = ctx.enqueue_create_buffer[DType.uint32](max(d, 1))
        self.offs = ctx.enqueue_create_buffer[DType.int32](total)
        var bw = max(1, (n + REORDER_BLOCK - 1) // REORDER_BLOCK)
        self.bsum = ctx.enqueue_create_buffer[DType.int32](max(d, 1) * bw)


def sc_tail_chunks(n: Int) -> Int:
    return max(1, (n + SC_TAIL_CHUNK - 1) // SC_TAIL_CHUNK)


def _sorted_records(ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], mut dy: DeviceBuffer[DType.int32],
                    mut dsp: DeviceBuffer[DType.float32], s: Int, n: Int, d: Int, labelled: Bool, shifted: Bool,
                    mut du: DeviceBuffer[DType.uint64], mut dpart: DeviceBuffer[DType.int32],
                    mut w: _SortScratch) raises:
    """Enqueue the records of the d columns of x (n rows), their segmented sort and the tail counts: u holds each
    column's sorted value keys, dpart its chunks' counts (d * sc_tail_chunks(n) records, zeroed by the caller for
    n = 0). Nothing is read back."""
    var total = n * d
    if total <= 0:
        return
    var dk = w.dk.unsafe_ptr()
    var dv = w.dv.unsafe_ptr()
    var nch = sc_tail_chunks(n)
    ctx.enqueue_function[sc_seg_kernel](w.soff.unsafe_ptr(), w.ssize.unsafe_ptr(), Int32(n), Int32(d),
                                        grid_dim=_grid(d), block_dim=SC_TPB)
    ctx.enqueue_function[sc_rec_kernel](
        dx.unsafe_ptr(), dy.unsafe_ptr(), dsp.unsafe_ptr(), Int32(s), Int32(n), Int32(d), Int32(1 if labelled else 0),
        dk, dv, grid_dim=_grid(total), block_dim=SC_TPB,
    )
    launch_segmented_radix_sort(ctx, total, d, n, 0, 32, w.dk, w.dv, w.tk, w.tv, w.soff, w.ssize, w.offs, w.bsum)
    ctx.enqueue_function[sc_rec_tail_kernel](
        w.dk.unsafe_ptr(), w.dv.unsafe_ptr(), du.unsafe_ptr(), dpart.unsafe_ptr(), Int32(n), Int32(d), Int32(nch),
        Int32(1 if shifted else 0), grid_dim=_grid(d * nch), block_dim=SC_TPB,
    )


def sc_ks_kernel(s1: ScF, s2: ScF, ylab: ScI, n1: Int32, n2: Int32, d: Int32, alternative: Int32, method: Int32,
                 labelled: Int32, omit: Int32, lines: Int32, u: ScU, outi: ScI, outf: ScF):
    var j = _tid()
    if j < Int(d):
        sc_ks_unit(j, s1, s2, ylab, Int(n1), Int(n2), Int(d), Int(alternative), Int(method), labelled != 0,
                   omit != 0, lines != 0, u, outi, outf)


def sc_ks_exact_kernel(alternative: Int32, outi: ScI, outf: ScF, w: ScF, stride: Int32):
    """One block per column (lane gbdt-gaps-1): the exact p-value's tiles, one anti-diagonal after another, the
    tiles of a diagonal across the block's threads, a block barrier that orders device memory between diagonals
    (x_linear/team.mojo `team_barrier`). Every thread of the block reads the same method word and lattice size,
    so every thread meets every barrier."""
    var j = Int(block_idx.x)
    var tid = Int(thread_idx.x)
    var nt = Int(block_dim.x)
    var oi = outi.unsafe_offset(j * SC_KS_OI)
    var live = sc_ks_exact_live(oi)
    if live:
        if tid == 0:
            sc_ks_exact_init_unit(j, Int(alternative), outi, w, Int(stride))
        team_barrier()
        var rows_t = sc_ks_exact_tiles(Int(oi[unsafe_offset=2]))
        var cols_t = sc_ks_exact_tiles(Int(oi[unsafe_offset=3]))
        if rows_t > 0 and cols_t > 0:
            for diag in range(rows_t + cols_t - 1):
                var a_lo = max(0, diag - (cols_t - 1))
                var a_hi = min(diag, rows_t - 1)
                var q = tid
                while q <= a_hi - a_lo:
                    var a_ = a_lo + q
                    sc_ks_exact_tile_unit(j, a_, diag - a_, Int(alternative), outi, w, Int(stride))
                    q += nt
                team_barrier()
    if tid == 0:
        sc_ks_exact_end_unit(j, outi, outf, w, Int(stride))


def sc_logit_row_kernel(x: ScF, y: ScI, beta: ScF, n: Int32, pf: Int32, icpt: Int32, wrow: ScF):
    var i = _tid()
    if i < Int(n):
        sc_logit_row_unit(i, x, y, beta, Int(pf), Int(icpt), wrow)


def sc_logit_part_kernel(x: ScF, y: ScI, first: Int32, units: Int32, pf: Int32, icpt: Int32, n: Int32, robust: Int32, wrow: ScF,
                         part: ScF, ipart: ScI):
    """The partials first .. first + units - 1."""
    var t = _tid()
    if t < Int(units):
        sc_logit_part_unit(Int(first) + t, x, y, Int(pf), Int(icpt), Int(n), robust != 0, wrow, part, ipart)


def sc_logit_fold_kernel(first: Int32, nent: Int32, pf: Int32, icpt: Int32, n: Int32, robust: Int32, part: ScF, ipart: ScI,
                         hmat: ScF, mmat: ScF, sc: ScF):
    """The entries first .. first + nent - 1."""
    var ent = _tid()
    if ent < Int(nent):
        sc_logit_fold_unit(Int(first) + ent, Int(pf), Int(icpt), Int(n), robust != 0, part, ipart, hmat, mmat, sc)


def sc_logit_factor_kernel(pf: Int32, icpt: Int32, lam: Float32, hmat: ScF, work: ScF, status: ScI):
    """One thread: the k x k factor and its inverse (model-sized)."""
    if _tid() == 0:
        sc_logit_factor_unit(Int(pf), Int(icpt), lam, hmat, work, status)


def sc_logit_leverage_kernel(x: ScF, n: Int32, pf: Int32, icpt: Int32, cov_type: Int32, work: ScF, wrow: ScF):
    var i = _tid()
    if i < Int(n):
        sc_logit_leverage_unit(i, x, Int(pf), Int(icpt), Int(cov_type), work, wrow)


def sc_logit_solve_kernel(pf: Int32, icpt: Int32, n: Int32, cov_type: Int32, lam: Float32, alpha: Float32, beta: ScF,
                          hmat: ScF, mmat: ScF, work: ScF, out_vec: ScF, out_cov: ScF, sc: ScF, status: ScI, freedom: ScI):
    """One thread: the k x k solve (model-sized)."""
    if _tid() == 0:
        sc_logit_solve_unit(Int(pf), Int(icpt), Int(n), Int(cov_type), lam, alpha, beta, hmat, mmat, work, out_vec,
                            out_cov, sc, status, freedom)


def sc_mlogit_row_kernel(x: ScF, y: ScI, beta: ScF, weights: ScF, n: Int32, pf: Int32, icpt: Int32, rows_of: Int32,
                         wrow: ScF):
    var i = _tid()
    if i < Int(n):
        sc_mlogit_row_unit(i, x, y, beta, weights, Int(pf), Int(icpt), Int(rows_of), wrow)


def sc_mlogit_part_kernel(x: ScF, first: Int32, units: Int32, pf: Int32, icpt: Int32, n: Int32, rows_of: Int32, robust: Int32,
                          wrow: ScF, part: ScF):
    """The partials first .. first + units - 1."""
    var t = _tid()
    if t < Int(units):
        sc_mlogit_part_unit(Int(first) + t, x, Int(pf), Int(icpt), Int(n), Int(rows_of), robust != 0, wrow, part)


def sc_mlogit_factor_kernel(pf: Int32, icpt: Int32, rows_of: Int32, lam_same: Float32, lam_cross: Float32, lam_first: Float32,
                            hmat: ScF, work: ScF, status: ScI):
    """One thread: the penalized m x m factor and its inverse (model-sized)."""
    if _tid() == 0:
        sc_mlogit_factor_unit(Int(pf), Int(icpt), Int(rows_of), lam_same, lam_cross, lam_first, hmat, work, status)


def sc_mlogit_leverage_kernel(x: ScF, n: Int32, pf: Int32, icpt: Int32, cov_type: Int32, work: ScF, wrow: ScF):
    var i = _tid()
    if i < Int(n):
        sc_mlogit_leverage_unit(i, x, Int(pf), Int(icpt), Int(cov_type), work, wrow)


def sc_mlogit_solve_kernel(pf: Int32, icpt: Int32, n: Int32, rows_of: Int32, cov_type: Int32, lam_same: Float32,
                           lam_cross: Float32, lam_first: Float32, alpha: Float32, llnull: Float32, beta: ScF, hmat: ScF,
                           mmat: ScF, work: ScF, out_vec: ScF, out_cov: ScF, sc: ScF, status: ScI, freedom: ScI):
    """One thread: the m x m solve (model-sized)."""
    if _tid() == 0:
        sc_mlogit_solve_unit(Int(pf), Int(icpt), Int(n), Int(rows_of), Int(cov_type), lam_same, lam_cross, lam_first, alpha, llnull,
                             beta, hmat, mmat, work, out_vec, out_cov, sc, status, freedom)


# ---------------------------------------------------------------- the operations


def sc_bin_fit_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                      f: MutPointer[Float64, MutUntrackedOrigin]) raises:
    var n = p[unsafe_offset=0]
    var d = p[unsafe_offset=1]
    var s = p[unsafe_offset=2]
    var mm = p[unsafe_offset=4]
    var bmax = p[unsafe_offset=9]
    var has_cat = p[unsafe_offset=14]
    var q_words = List[Int32](length=SCQ_WORDS, fill=Int32(0))
    for w in range(SCQ_WORDS):  # small-loop(plan words: fixed count)
        q_words[w] = Int32(p[unsafe_offset=w])
    var qf_words: List[Float32] = [Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1]), Float32(f[unsafe_offset=2]), Float32(f[unsafe_offset=3])]  # the SCQF_WORDS
    var ctx = x_prep_ctx()
    var cvw = d * n if has_cat != 0 else 1
    var dx = _x_in(ctx, a[unsafe_offset=0], n * d)
    var dy = _codes_in(ctx, a[unsafe_offset=1], n)
    # the kinds, and after them the fit's option words when it has some (x_prep/scorecard.mojo SCX_*)
    var kind_words = d
    if p[unsafe_offset=SCQ_METHOD] >= SC_MORE:
        var more = _i(a[unsafe_offset=2]).unsafe_offset(d)
        kind_words += sc_more_words(Int(more[unsafe_offset=SCX_USERS]), Int(more[unsafe_offset=SCX_PREBINS]))
    var dk = ctx.enqueue_create_buffer[DType.int32](max(kind_words, 1))
    ctx.enqueue_copy(dst_buf=dk, src_ptr=_i(a[unsafe_offset=2]))
    var dsp = ctx.enqueue_create_buffer[DType.float32](max(s, 1))
    if s > 0:
        ctx.enqueue_copy(dst_buf=dsp, src_ptr=_f(a[unsafe_offset=3]))
    var dq = ctx.enqueue_create_buffer[DType.int32](SCQ_WORDS)
    ctx.enqueue_copy(dst_buf=dq, src_ptr=_i(Int(q_words.unsafe_ptr())))
    var dqf = ctx.enqueue_create_buffer[DType.float32](SCQF_WORDS)
    ctx.enqueue_copy(dst_buf=dqf, src_ptr=_f(Int(qf_words.unsafe_ptr())))
    var du = ctx.enqueue_create_buffer[DType.uint64](max(d * n, 1))
    var dwi = ctx.enqueue_create_buffer[DType.int32](max(d * sc_wi_stride(n, bmax, mm, has_cat), 1))
    var dwf = ctx.enqueue_create_buffer[DType.float32](max(d * sc_wf_stride(n, bmax, mm), 1))
    var oi_n = d * sc_oi_stride(bmax)
    var of_n = d * sc_of_stride(bmax)
    var doi = ctx.enqueue_create_buffer[DType.int32](max(oi_n, 1))
    var dof = ctx.enqueue_create_buffer[DType.float32](max(of_n, 1))
    var dcv = ctx.enqueue_create_buffer[DType.float32](cvw)
    var dcb = ctx.enqueue_create_buffer[DType.int32](cvw)
    # lane devices-gaps-a: the records and their sort across the threads ("the sort across the threads" above),
    # then one thread per feature from its sorted records (the category words cleared here, every word, as the
    # per-feature clear wrote them)
    var nch = sc_tail_chunks(n)
    var dpart = ctx.enqueue_create_buffer[DType.int32](max(d * nch * SC_TAIL_WORDS, 1))
    ctx.enqueue_memset(dpart, Int32(0))
    if has_cat != 0:
        ctx.enqueue_memset(dcv, Float32(0))
        ctx.enqueue_memset(dcb, Int32(0))
    var w = _SortScratch(ctx, n, d)
    _sorted_records(ctx, dx, dy, dsp, s, n, d, True, True, du, dpart, w)
    ctx.enqueue_function[sc_bin_fit_sorted_kernel](
        dk.unsafe_ptr(), dq.unsafe_ptr(), dqf.unsafe_ptr(), du.unsafe_ptr(), dwi.unsafe_ptr(), dwf.unsafe_ptr(),
        doi.unsafe_ptr(), dof.unsafe_ptr(), dcv.unsafe_ptr(), dcb.unsafe_ptr(), dpart.unsafe_ptr(), Int32(nch),
        Int32(d), grid_dim=_grid(d), block_dim=SC_TPB,
    )
    if oi_n > 0:
        ctx.enqueue_copy(dst_ptr=_i(a[unsafe_offset=4]), src_buf=doi)
        ctx.enqueue_copy(dst_ptr=_f(a[unsafe_offset=5]), src_buf=dof)
    if has_cat != 0 and cvw > 0:
        ctx.enqueue_copy(dst_ptr=_f(a[unsafe_offset=6]), src_buf=dcv)
        ctx.enqueue_copy(dst_ptr=_i(a[unsafe_offset=7]), src_buf=dcb)
    ctx.synchronize()
    _ = q_words^
    _ = qf_words^
    _ = dx^
    _ = dy^
    _ = dk^
    _ = dsp^
    _ = dq^
    _ = dqf^
    _ = du^
    _ = dwi^
    _ = dwf^
    _ = doi^
    _ = dof^
    _ = dcv^
    _ = dcb^
    _ = dpart^
    _ = w^


def sc_bin_apply_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                        f: MutPointer[Float64, MutUntrackedOrigin]) raises:
    var rows = p[unsafe_offset=0]
    var d = p[unsafe_offset=1]
    var s = p[unsafe_offset=2]
    var bmax = p[unsafe_offset=3]
    var cstride = p[unsafe_offset=4]
    var metric = p[unsafe_offset=5]
    var ctx = x_prep_ctx()
    var cvw = max(d * cstride, 1)
    var dx = _x_in(ctx, a[unsafe_offset=0], rows * d)
    var dk = ctx.enqueue_create_buffer[DType.int32](max(d, 1))
    ctx.enqueue_copy(dst_buf=dk, src_ptr=_i(a[unsafe_offset=1]))
    var dsp = ctx.enqueue_create_buffer[DType.float32](max(s, 1))
    if s > 0:
        ctx.enqueue_copy(dst_buf=dsp, src_ptr=_f(a[unsafe_offset=2]))
    var dbi = ctx.enqueue_create_buffer[DType.int32](max(d * sc_oi_stride(bmax), 1))
    ctx.enqueue_copy(dst_buf=dbi, src_ptr=_i(a[unsafe_offset=3]))
    var dbf = ctx.enqueue_create_buffer[DType.float32](max(d * sc_of_stride(bmax), 1))
    ctx.enqueue_copy(dst_buf=dbf, src_ptr=_f(a[unsafe_offset=4]))
    var dcv = ctx.enqueue_create_buffer[DType.float32](cvw)
    var dcb = ctx.enqueue_create_buffer[DType.int32](cvw)
    if cstride > 0:
        ctx.enqueue_copy(dst_buf=dcv, src_ptr=_f(a[unsafe_offset=5]))
        ctx.enqueue_copy(dst_buf=dcb, src_ptr=_i(a[unsafe_offset=6]))
    var score = metric == SC_METRIC_SCORE
    var nout = rows if score else rows * d
    var dpts = ctx.enqueue_create_buffer[DType.float32](max(d * sc_rows(bmax), 1) if score else 1)
    if score:
        ctx.enqueue_copy(dst_buf=dpts, src_ptr=_f(a[unsafe_offset=7]))
    var dof = _answer_in[DType.float32](ctx, a[unsafe_offset=8], nout)
    var doi = _answer_in[DType.int32](ctx, a[unsafe_offset=9], nout if metric == SC_METRIC_INDICES else 1)
    if score:
        ctx.enqueue_function[sc_score_kernel](
            dx.unsafe_ptr(), dk.unsafe_ptr(), dsp.unsafe_ptr(), dbi.unsafe_ptr(), dbf.unsafe_ptr(), dcv.unsafe_ptr(),
            dcb.unsafe_ptr(), dpts.unsafe_ptr(), dof.unsafe_ptr(), Int32(rows), Int32(d), Int32(bmax), Int32(cstride),
            Int32(s), Float32(f[unsafe_offset=2]), grid_dim=_grid(rows), block_dim=SC_TPB,
        )
    else:
        ctx.enqueue_function[sc_apply_kernel](
            dx.unsafe_ptr(), dk.unsafe_ptr(), dsp.unsafe_ptr(), dbi.unsafe_ptr(), dbf.unsafe_ptr(), dcv.unsafe_ptr(),
            dcb.unsafe_ptr(), dof.unsafe_ptr(), doi.unsafe_ptr(), Int32(nout), Int32(d), Int32(metric), Int32(p[unsafe_offset=6]),
            Float32(f[unsafe_offset=0]), Int32(p[unsafe_offset=7]), Float32(f[unsafe_offset=1]), Int32(bmax), Int32(cstride), Int32(s),
            grid_dim=_grid(nout), block_dim=SC_TPB,
        )
    if nout > 0:
        if metric == SC_METRIC_INDICES:
            if a[unsafe_offset=9] > 0:
                ctx.enqueue_copy(dst_ptr=_i(a[unsafe_offset=9]), src_buf=doi)
        elif a[unsafe_offset=8] < 0:
            publish_words(ctx, Int(dof.unsafe_ptr()), nout, MEMBER_F32)  # (the entry's device answer stays there)
        else:
            ctx.enqueue_copy(dst_ptr=_f(a[unsafe_offset=8]), src_buf=dof)
    ctx.synchronize()
    _ = dx^
    _ = dk^
    _ = dsp^
    _ = dbi^
    _ = dbf^
    _ = dcv^
    _ = dcb^
    _ = dpts^
    _ = dof^
    _ = doi^


def sc_points_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                     f: MutPointer[Float64, MutUntrackedOrigin]) raises:
    var d = p[unsafe_offset=0]
    var bmax = p[unsafe_offset=1]
    var flags = (2 if p[unsafe_offset=3] != 0 else 0) | (4 if p[unsafe_offset=4] != 0 else 0) | (8 if p[unsafe_offset=5] != 0 else 0)
    var ctx = x_prep_ctx()
    var dbi = ctx.enqueue_create_buffer[DType.int32](max(d * sc_oi_stride(bmax), 1))
    ctx.enqueue_copy(dst_buf=dbi, src_ptr=_i(a[unsafe_offset=1]))
    var dbf = ctx.enqueue_create_buffer[DType.float32](max(d * sc_of_stride(bmax), 1))
    ctx.enqueue_copy(dst_buf=dbf, src_ptr=_f(a[unsafe_offset=2]))
    var dcoef = ctx.enqueue_create_buffer[DType.float32](max(d, 1))
    ctx.enqueue_copy(dst_buf=dcoef, src_ptr=_f(a[unsafe_offset=3]))
    var npts = d * sc_rows(bmax)
    var dpts = ctx.enqueue_create_buffer[DType.float32](max(npts, 1))
    var dscale = ctx.enqueue_create_buffer[DType.float32](5)
    ctx.enqueue_function[sc_points_scale_kernel](
        Int32(d), Int32(bmax), Int32(p[unsafe_offset=2]), Int32(flags), Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1]), Float32(f[unsafe_offset=2]), Float32(f[unsafe_offset=3]),
        Float32(f[unsafe_offset=4]), Float32(f[unsafe_offset=5]), dcoef.unsafe_ptr(), dbi.unsafe_ptr(), dbf.unsafe_ptr(), dscale.unsafe_ptr(),
        grid_dim=1, block_dim=1,
    )
    ctx.enqueue_function[sc_points_kernel](
        Int32(d), Int32(bmax), Int32(flags | (p[unsafe_offset=2] << 4)), Float32(f[unsafe_offset=0]), dcoef.unsafe_ptr(), dbi.unsafe_ptr(), dbf.unsafe_ptr(),
        dscale.unsafe_ptr(), dpts.unsafe_ptr(), grid_dim=_grid(d), block_dim=SC_TPB,
    )
    if npts > 0:
        ctx.enqueue_copy(dst_ptr=_f(a[unsafe_offset=4]), src_buf=dpts)
    ctx.enqueue_copy(dst_ptr=_f(a[unsafe_offset=5]), src_buf=dscale)
    ctx.synchronize()
    _ = dbi^
    _ = dbf^
    _ = dcoef^
    _ = dpts^
    _ = dscale^


def sc_psi_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                  eps: Float32) raises:
    var ne = p[unsafe_offset=0]
    var na = p[unsafe_offset=1]
    var d = p[unsafe_offset=2]
    var nb = p[unsafe_offset=3]
    var method = p[unsafe_offset=4]
    var ngiven = p[unsafe_offset=5]
    var ctx = x_prep_ctx()
    var de = _x_in(ctx, a[unsafe_offset=0], ne * d)
    var da = _x_in(ctx, a[unsafe_offset=1], na * d)
    var dg = ctx.enqueue_create_buffer[DType.float32](max(ngiven, 1))
    if ngiven > 0:
        ctx.enqueue_copy(dst_buf=dg, src_ptr=_f(a[unsafe_offset=2]))
    var du = ctx.enqueue_create_buffer[DType.uint64](max(d * ne, 1))
    var oi_n = d * sc_psi_oi_stride(nb)
    var of_n = d * sc_psi_of_stride(nb)
    var doi = ctx.enqueue_create_buffer[DType.int32](max(oi_n, 1))
    var dof = ctx.enqueue_create_buffer[DType.float32](max(of_n, 1))
    # lane devices-gaps-a: the expected rows sorted across the threads, the edges and expected counts one thread
    # per column, the actual rows counted per chunk, then each column's fold and PSI ("the sort across the threads")
    var nch = sc_tail_chunks(ne)
    var dpart = ctx.enqueue_create_buffer[DType.int32](max(d * nch * SC_TAIL_WORDS, 1))
    ctx.enqueue_memset(dpart, Int32(0))
    var dnone = ctx.enqueue_create_buffer[DType.int32](1)
    var dnosp = ctx.enqueue_create_buffer[DType.float32](1)
    var w = _SortScratch(ctx, ne, d)
    _sorted_records(ctx, de, dnone, dnosp, 0, ne, d, False, False, du, dpart, w)
    ctx.enqueue_function[sc_psi_expected_kernel](
        du.unsafe_ptr(), dpart.unsafe_ptr(), Int32(nch), Int32(ne), Int32(d), Int32(nb), Int32(method),
        dg.unsafe_ptr(), Int32(ngiven), doi.unsafe_ptr(), dof.unsafe_ptr(), grid_dim=_grid(d), block_dim=SC_TPB,
    )
    var anch = sc_tail_chunks(na)
    var dapart = ctx.enqueue_create_buffer[DType.int32](max(d * anch * (nb + 1), 1))
    ctx.enqueue_memset(dapart, Int32(0))
    ctx.enqueue_function[sc_psi_actual_kernel](
        da.unsafe_ptr(), Int32(na), Int32(d), Int32(nb), Int32(anch), doi.unsafe_ptr(), dof.unsafe_ptr(),
        dapart.unsafe_ptr(), grid_dim=_grid(d * anch), block_dim=SC_TPB,
    )
    ctx.enqueue_function[sc_psi_finish_kernel](
        dapart.unsafe_ptr(), Int32(anch), Int32(ne), Int32(na), Int32(d), Int32(nb), eps, doi.unsafe_ptr(),
        dof.unsafe_ptr(), grid_dim=_grid(d), block_dim=SC_TPB,
    )
    if oi_n > 0:
        ctx.enqueue_copy(dst_ptr=_i(a[unsafe_offset=3]), src_buf=doi)
        ctx.enqueue_copy(dst_ptr=_f(a[unsafe_offset=4]), src_buf=dof)
    ctx.synchronize()
    _ = de^
    _ = da^
    _ = dg^
    _ = du^
    _ = doi^
    _ = dof^
    _ = dpart^
    _ = dnone^
    _ = dnosp^
    _ = dapart^
    _ = w^


def sc_ks_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]) raises:
    var n1 = p[unsafe_offset=0]
    var n2 = p[unsafe_offset=1]
    var d = p[unsafe_offset=2]
    var labelled = p[unsafe_offset=5] != 0
    var ctx = x_prep_ctx()
    var d1 = _x_in(ctx, a[unsafe_offset=0], n1 * d)
    # (audit w1241a: the second sample as the first, the words of a slot read where they lie; with labels there is none, one word)
    var d2 = _x_in(ctx, a[unsafe_offset=1], 0 if labelled else n2 * d)
    var dlab = _codes_in(ctx, a[unsafe_offset=1], n1 if labelled else 0)
    var doi = ctx.enqueue_create_buffer[DType.int32](max(d * SC_KS_OI, 1))
    var dof = ctx.enqueue_create_buffer[DType.float32](max(d * SC_KS_OF, 1))
    var du_held = List[DeviceBuffer[DType.uint64]]()
    var dw_held = List[DeviceBuffer[DType.float32]]()
    _ks_records(ctx, d1, d2, dlab, doi, dof, p, du_held, dw_held)
    if d > 0:
        ctx.enqueue_copy(dst_ptr=_i(a[unsafe_offset=2]), src_buf=doi)
        ctx.enqueue_copy(dst_ptr=_f(a[unsafe_offset=3]), src_buf=dof)
    ctx.synchronize()
    _ = len(du_held)
    _ = len(dw_held)
    _ = d1^
    _ = d2^
    _ = dlab^
    _ = doi^
    _ = dof^


def sc_lay_kernel(src: ScF, desc: ScI, total: Int32, dst: ScF):
    """Value t of a sample in the order SC_OP_KS reads: `desc` is its rank, its extents, then the step of each in `src` (x_prep/
    axis_plan.mojo `_desc`)."""
    var t = _tid()
    if t >= Int(total):
        return
    var rank = Int(desc[unsafe_offset=0])
    var at = 0
    var left = t
    for back in range(rank):  # small-loop(the axes, from the last)
        var k = rank - back
        var extent = Int(desc[unsafe_offset=k])
        at += (left % extent) * Int(desc[unsafe_offset=rank + k])
        left //= extent
    dst[unsafe_offset=t] = src[unsafe_offset=at]


def sc_ks_answers_kernel(oi: ScI, of: ScF, d: Int32, wide: Int32, stat: ScF, pvalue: ScF, place: ScF, sign: ScI):
    """Test t's answers of its two records: float32 and int32, or (`wide`) binary64 and int64."""
    var t = _tid()
    if t >= Int(d):
        return
    var said = oi[unsafe_offset=t * SC_KS_OI]
    for k in range(3):  # small-loop(the three numbers)
        var v = of[unsafe_offset=t * SC_KS_OF + k]
        var dst = stat if k == 0 else (pvalue if k == 1 else place)
        if wide != 0:
            dst.unsafe_bitcast[UInt64]()[unsafe_offset=t] = f32_to_f64_bits(UInt64(bitcast[DType.uint32](v)))
        else:
            dst[unsafe_offset=t] = v
    if wide != 0:
        sign.unsafe_bitcast[Int64]()[unsafe_offset=t] = Int64(said)
    else:
        sign[unsafe_offset=t] = said


def _sample_laid(ctx: DeviceContext, word: Int, own: Int, desc_at: MutPointer[Int, MutUntrackedOrigin], total: Int) raises -> DeviceBuffer[DType.float32]:
    """A sample of `own` values at address word `word` as the `total` values SC_OP_KS reads: itself where its descriptor is empty."""
    var given = _x_in(ctx, word, own)
    var rank = desc_at[unsafe_offset=0]
    if rank == 0 or total == 0:
        return given^
    var words = List[Int32](capacity=1 + 2 * rank)
    for k in range(1 + 2 * rank):  # small-loop(the descriptor)
        words.append(Int32(desc_at[unsafe_offset=k]))
    var desc = ctx.enqueue_create_buffer[DType.int32](len(words))
    ctx.enqueue_copy(dst_buf=desc, src_ptr=words.unsafe_ptr())
    var laid = ctx.enqueue_create_buffer[DType.float32](total)
    ctx.enqueue_function[sc_lay_kernel](
        given.unsafe_ptr(), desc.unsafe_ptr(), Int32(total), laid.unsafe_ptr(), grid_dim=_grid(total), block_dim=SC_TPB,
    )
    ctx.synchronize()  # (the descriptor's words are read, and the buffers may go)
    _ = len(words)
    _ = desc^
    _ = given^
    return laid^


def sc_ks_lent_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]) raises -> Int:
    """SC_OP_KS_LENT (lane w1280): SC_OP_KS of samples one of which at least lies on the device: a sample is laid out there, and the
    answers go to the device words the request names, published. Answers 1, and writes none, where the call refuses a NaN and has one."""
    var d = p[unsafe_offset=2]
    var wide = p[unsafe_offset=8] == 2
    var ctx = x_prep_ctx()
    var d1 = _sample_laid(ctx, a[unsafe_offset=0], p[unsafe_offset=10], p.unsafe_offset(11), p[unsafe_offset=0] * d)
    var d2 = _sample_laid(ctx, a[unsafe_offset=1], p[unsafe_offset=10 + SC_KS_SAMPLE_WORDS], p.unsafe_offset(11 + SC_KS_SAMPLE_WORDS),
                          p[unsafe_offset=1] * d)
    var dlab = ctx.enqueue_create_buffer[DType.int32](1)
    var doi = ctx.enqueue_create_buffer[DType.int32](d * SC_KS_OI)
    var dof = ctx.enqueue_create_buffer[DType.float32](d * SC_KS_OF)
    var du_held = List[DeviceBuffer[DType.uint64]]()
    var dw_held = List[DeviceBuffer[DType.float32]]()
    _ks_records(ctx, d1, d2, dlab, doi, dof, p, du_held, dw_held)
    var refused = 0
    if p[unsafe_offset=9] != 0:
        var said = List[Int32](length=d * SC_KS_OI, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=said.unsafe_ptr(), src_buf=doi)
        ctx.synchronize()
        for j in range(d):  # small-loop(the tests: the word that decides the refusal)
            if Int(said[j * SC_KS_OI + 1]) == -1:
                refused = 1
    if refused == 0:
        ctx.enqueue_function[sc_ks_answers_kernel](
            doi.unsafe_ptr(), dof.unsafe_ptr(), Int32(d), Int32(1 if wide else 0),
            ScF(unsafe_from_address=a[unsafe_offset=2]), ScF(unsafe_from_address=a[unsafe_offset=3]),
            ScF(unsafe_from_address=a[unsafe_offset=4]), ScI(unsafe_from_address=a[unsafe_offset=5]),
            grid_dim=_grid(d), block_dim=SC_TPB,
        )
        for k in range(3):  # small-loop(the three numbers)
            publish_words(ctx, a[unsafe_offset=2 + k], d, MEMBER_F64 if wide else MEMBER_F32)
    ctx.synchronize()
    _ = len(du_held)
    _ = len(dw_held)
    _ = d1^
    _ = d2^
    _ = dlab^
    _ = doi^
    _ = dof^
    return refused


def sc_labels_lent_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]) raises -> Int:
    """SC_OP_LABELS_LENT: the class codes of labels that lie on the device, written there (x_prep/lent_labels.mojo, the one body); the
    first two classes' words home; answers the number of classes."""
    var labels = lent_label_codes_at(a[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=0],
                                     fn_text(a[unsafe_offset=3], p[unsafe_offset=2]), a[unsafe_offset=1])
    var home = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=2])
    for c in range(min(labels.count(), 2)):  # small-loop(two classes)
        home[unsafe_offset=c] = labels.words[c]
    return labels.count()


def _ks_records(ctx: DeviceContext,mut d1: DeviceBuffer[DType.float32], mut d2: DeviceBuffer[DType.float32],
                mut dlab: DeviceBuffer[DType.int32], mut doi: DeviceBuffer[DType.int32], mut dof: DeviceBuffer[DType.float32],
                p: MutPointer[Int, MutUntrackedOrigin], mut du_held: List[DeviceBuffer[DType.uint64]],
                mut dw_held: List[DeviceBuffer[DType.float32]]) raises:
    """The launches of SC_OP_KS over samples on the device, its two records in `doi` and `dof`. Enqueued: the caller waits, and holds the
    launches' own words (`du_held`, `dw_held`) until then."""
    var n1 = p[unsafe_offset=0]
    var n2 = p[unsafe_offset=1]
    var d = p[unsafe_offset=2]
    var labelled = p[unsafe_offset=5] != 0
    var total = n1 + n2
    var du = ctx.enqueue_create_buffer[DType.uint64](max(d * total, 1))
    # the exact p-value's edge row and column per column (x_prep/scorecard.mojo sc_ks_exact_words: n1 + n2 + 2)
    var stride = total + 2
    var dw = ctx.enqueue_create_buffer[DType.float32](max(d * stride, 1))
    ctx.enqueue_function[sc_ks_kernel](
        d1.unsafe_ptr(), d2.unsafe_ptr(), dlab.unsafe_ptr(), Int32(n1), Int32(n2), Int32(d), Int32(p[unsafe_offset=3]),
        Int32(p[unsafe_offset=4]), Int32(1 if labelled else 0), Int32(p[unsafe_offset=6]), Int32(p[unsafe_offset=7]), du.unsafe_ptr(), doi.unsafe_ptr(),
        dof.unsafe_ptr(), grid_dim=_grid(d), block_dim=SC_TPB,
    )
    # the exact p-value (lane gbdt-gaps-1): one block per column, in stream order after the statistic; no launch
    # when the caller asked for the asymptotic form
    if d > 0 and p[unsafe_offset=4] != SC_KS_ASYMP:
        ctx.enqueue_function[sc_ks_exact_kernel](
            Int32(p[unsafe_offset=3]), doi.unsafe_ptr(), dof.unsafe_ptr(), dw.unsafe_ptr(), Int32(stride),
            grid_dim=d, block_dim=SC_TPB,
        )
    # the asymptotic two-sided p-value (x_prep/ks_tail.mojo), for a call that can hold one: one thread a column, in stream order
    if d > 0 and sc_ks_tail_asked(n1, n2, p[unsafe_offset=3], p[unsafe_offset=4]):
        seam_ks_tail_device(ctx, d, dof.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
                            doi.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]())
    du_held.append(du^)
    dw_held.append(dw^)


def sc_logit_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin],
                    f: MutPointer[Float64, MutUntrackedOrigin]) raises:
    var n = p[unsafe_offset=0]
    var pf = p[unsafe_offset=1]
    var icpt = p[unsafe_offset=2]
    var cov_type = p[unsafe_offset=3]
    var robust = cov_type != SC_COV_NONROBUST
    var k = pf + icpt
    var ne = sc_logit_entries(k)
    var nch = sc_logit_chunks(n)
    # HC2 and HC3 weigh the meat by the leverages, which need H's factor: their meat (the entries ne .. 2 ne - 1) is a second
    # pass, and the first sums what a nonrobust fit does
    var levered = cov_type >= SC_COV_HC2
    var once = robust and not levered
    var nent = ne + (ne if once else 0) + 2
    var units = nent * nch
    var ctx = x_prep_ctx()
    var dx = _x_in(ctx, a[unsafe_offset=0], n * pf)
    var dy = _codes_in(ctx, a[unsafe_offset=1], n)
    var db = ctx.enqueue_create_buffer[DType.float32](max(k, 1))
    ctx.enqueue_copy(dst_buf=db, src_ptr=_f(a[unsafe_offset=2]))
    var drow = ctx.enqueue_create_buffer[DType.float32](max(SC_LOGIT_ROW * n, 1))
    var dpart = ctx.enqueue_create_buffer[DType.float32](max(units, 2 * ne * nch if levered else 1))
    var dipart = ctx.enqueue_create_buffer[DType.int32](max(nch, 2))
    var dh = ctx.enqueue_create_buffer[DType.float32](max(k * k, 1))
    var dm = ctx.enqueue_create_buffer[DType.float32](max(k * k, 1))
    var dwork = ctx.enqueue_create_buffer[DType.float32](max(3 * k * k, 1))
    var dvec = ctx.enqueue_create_buffer[DType.float32](max(6 * k, 1))
    var dcov = ctx.enqueue_create_buffer[DType.float32](max(k * k, 1))
    var dsc = ctx.enqueue_create_buffer[DType.float32](SC_LOGIT_SCALARS + 1)
    var dst = ctx.enqueue_create_buffer[DType.int32](1)
    var rflag = Int32(1 if once else 0)
    ctx.enqueue_function[sc_logit_row_kernel](
        dx.unsafe_ptr(), dy.unsafe_ptr(), db.unsafe_ptr(), Int32(n), Int32(pf), Int32(icpt), drow.unsafe_ptr(),
        grid_dim=_grid(n), block_dim=SC_TPB,
    )
    ctx.enqueue_function[sc_logit_part_kernel](
        dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(0), Int32(units), Int32(pf), Int32(icpt), Int32(n), rflag, drow.unsafe_ptr(),
        dpart.unsafe_ptr(), dipart.unsafe_ptr(), grid_dim=_grid(units), block_dim=SC_TPB,
    )
    ctx.enqueue_function[sc_logit_fold_kernel](
        Int32(0), Int32(nent), Int32(pf), Int32(icpt), Int32(n), rflag, dpart.unsafe_ptr(), dipart.unsafe_ptr(),
        dh.unsafe_ptr(), dm.unsafe_ptr(), dsc.unsafe_ptr(), grid_dim=_grid(nent), block_dim=SC_TPB,
    )
    if levered:
        ctx.enqueue_function[sc_logit_factor_kernel](
            Int32(pf), Int32(icpt), Float32(f[unsafe_offset=0]), dh.unsafe_ptr(), dwork.unsafe_ptr(), dst.unsafe_ptr(),
            grid_dim=1, block_dim=1,
        )
        ctx.enqueue_function[sc_logit_leverage_kernel](
            dx.unsafe_ptr(), Int32(n), Int32(pf), Int32(icpt), Int32(cov_type), dwork.unsafe_ptr(), drow.unsafe_ptr(),
            grid_dim=_grid(n), block_dim=SC_TPB,
        )
        ctx.enqueue_function[sc_logit_part_kernel](
            dx.unsafe_ptr(), dy.unsafe_ptr(), Int32(ne * nch), Int32(ne * nch), Int32(pf), Int32(icpt), Int32(n), Int32(1),
            drow.unsafe_ptr(), dpart.unsafe_ptr(), dipart.unsafe_ptr(), grid_dim=_grid(ne * nch), block_dim=SC_TPB,
        )
        ctx.enqueue_function[sc_logit_fold_kernel](
            Int32(ne), Int32(ne), Int32(pf), Int32(icpt), Int32(n), Int32(1), dpart.unsafe_ptr(), dipart.unsafe_ptr(),
            dh.unsafe_ptr(), dm.unsafe_ptr(), dsc.unsafe_ptr(), grid_dim=_grid(ne), block_dim=SC_TPB,
        )
    ctx.enqueue_function[sc_logit_solve_kernel](
        Int32(pf), Int32(icpt), Int32(n), Int32(cov_type), Float32(f[unsafe_offset=0]), Float32(f[unsafe_offset=1]), db.unsafe_ptr(),
        dh.unsafe_ptr(), dm.unsafe_ptr(), dwork.unsafe_ptr(), dvec.unsafe_ptr(), dcov.unsafe_ptr(), dsc.unsafe_ptr(),
        dst.unsafe_ptr(), dipart.unsafe_ptr(), grid_dim=1, block_dim=1,
    )
    # the tails of the solve's statistics (x_prep/score_tail.mojo), in stream order behind it: one thread a statistic; the solve
    # left the degrees of freedom of its two kinds in the chunks' folded counts' words
    var pvec = dvec.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var psc = dsc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pfree = dipart.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    seam_score_tail_device[GAMMA_TAIL_WORD](ctx, k, pvec.unsafe_offset(3 * k), pfree)
    if k > 1:
        seam_score_tail_device[GAMMA_TAIL_WORD](ctx, 1, psc.unsafe_offset(3), pfree.unsafe_offset(1))
    ctx.enqueue_copy(dst_ptr=_f(a[unsafe_offset=3]), src_buf=dvec)
    ctx.enqueue_copy(dst_ptr=_f(a[unsafe_offset=4]), src_buf=dcov)
    ctx.enqueue_copy(dst_ptr=_f(a[unsafe_offset=5]), src_buf=dsc)
    ctx.enqueue_copy(dst_ptr=_i(a[unsafe_offset=6]), src_buf=dst)
    ctx.synchronize()
    _ = dx^
    _ = dy^
    _ = db^
    _ = drow^
    _ = dpart^
    _ = dipart^
    _ = dh^
    _ = dm^
    _ = dwork^
    _ = dvec^
    _ = dcov^
    _ = dsc^
    _ = dst^


@always_inline
def _dp[dt: DType](buf: DeviceBuffer[dt]) -> MutPointer[Scalar[dt], MutAnyOrigin]:
    """A buffer's place for a launch or a stage; the caller names the buffer again after the last one that reads it."""
    return buf.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def sc_mlogit_device(a: ScInts, p: ScInts, f: ScReals) raises:
    """SC_OP_MLOGIT (lane w1047): `sc_logit_device`'s launches with x_prep/scorecard_mlogit.mojo's units; the folds are that
    operation's own kernel."""
    var call = sc_mlogit_call(a, p, f)
    var n = call.n
    var pf = call.pf
    var icpt = call.icpt
    var rows_of = call.rows_of
    var robust = call.cov_type != SC_COV_NONROBUST
    var m = rows_of * (pf + icpt)
    var ne = sc_logit_entries(m)
    var nch = sc_logit_chunks(n)
    var levered = call.cov_type >= SC_COV_HC2  # (as `sc_logit_device`'s: the meat is a second pass)
    var once = robust and not levered
    var nent = sc_mlogit_units(m, n, once)
    var units = nent * nch
    var ctx = x_prep_ctx()
    var dx = _x_in(ctx, call.x, n * pf)
    var dy = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    if n > 0:
        ctx.enqueue_copy(dst_buf=dy, src_ptr=_i(call.y))
    var db = ctx.enqueue_create_buffer[DType.float32](max(m, 1))
    ctx.enqueue_copy(dst_buf=db, src_ptr=_f(call.beta))
    var dw = ctx.enqueue_create_buffer[DType.float32](rows_of + 1)
    ctx.enqueue_copy(dst_buf=dw, src_ptr=_f(call.weights))
    var drow = ctx.enqueue_create_buffer[DType.float32](max(sc_mlogit_stride(rows_of) * n, 1))
    var dpart = ctx.enqueue_create_buffer[DType.float32](max(units, 2 * ne * nch if levered else 1))
    var dfree = ctx.enqueue_create_buffer[DType.int32](2)
    var dh = ctx.enqueue_create_buffer[DType.float32](max(m * m, 1))
    var dm = ctx.enqueue_create_buffer[DType.float32](max(m * m, 1))
    var dwork = ctx.enqueue_create_buffer[DType.float32](max(3 * m * m, 1))
    var dvec = ctx.enqueue_create_buffer[DType.float32](max(6 * m, 1))
    var dcov = ctx.enqueue_create_buffer[DType.float32](max(m * m, 1))
    var dsc = ctx.enqueue_create_buffer[DType.float32](SC_LOGIT_SCALARS + 1)
    var dst = ctx.enqueue_create_buffer[DType.int32](1)
    var rflag = Int32(1 if once else 0)
    ctx.enqueue_function[sc_mlogit_row_kernel](
        _dp(dx), _dp(dy), _dp(db), _dp(dw), Int32(n), Int32(pf), Int32(icpt), Int32(rows_of), _dp(drow), grid_dim=_grid(n),
        block_dim=SC_TPB,
    )
    ctx.enqueue_function[sc_mlogit_part_kernel](
        _dp(dx), Int32(0), Int32(units), Int32(pf), Int32(icpt), Int32(n), Int32(rows_of), rflag, _dp(drow), _dp(dpart),
        grid_dim=_grid(units), block_dim=SC_TPB,
    )
    ctx.enqueue_function[sc_logit_fold_kernel](
        Int32(0), Int32(nent), Int32(m), Int32(0), Int32(n), rflag, _dp(dpart), _dp(dfree), _dp(dh), _dp(dm), _dp(dsc),
        grid_dim=_grid(nent), block_dim=SC_TPB,
    )
    if levered:
        ctx.enqueue_function[sc_mlogit_factor_kernel](
            Int32(pf), Int32(icpt), Int32(rows_of), call.lam_same, call.lam_cross, call.lam_first, _dp(dh), _dp(dwork), _dp(dst),
            grid_dim=1, block_dim=1,
        )
        ctx.enqueue_function[sc_mlogit_leverage_kernel](
            _dp(dx), Int32(n), Int32(pf), Int32(icpt), Int32(call.cov_type), _dp(dwork), _dp(drow), grid_dim=_grid(n),
            block_dim=SC_TPB,
        )
        ctx.enqueue_function[sc_mlogit_part_kernel](
            _dp(dx), Int32(ne * nch), Int32(ne * nch), Int32(pf), Int32(icpt), Int32(n), Int32(rows_of), Int32(1), _dp(drow),
            _dp(dpart), grid_dim=_grid(ne * nch), block_dim=SC_TPB,
        )
        ctx.enqueue_function[sc_logit_fold_kernel](
            Int32(ne), Int32(ne), Int32(m), Int32(0), Int32(n), Int32(1), _dp(dpart), _dp(dfree), _dp(dh), _dp(dm), _dp(dsc),
            grid_dim=_grid(ne), block_dim=SC_TPB,
        )
    ctx.enqueue_function[sc_mlogit_solve_kernel](
        Int32(pf), Int32(icpt), Int32(n), Int32(rows_of), Int32(call.cov_type), call.lam_same, call.lam_cross, call.lam_first,
        call.alpha, call.llnull, _dp(db), _dp(dh), _dp(dm), _dp(dwork), _dp(dvec), _dp(dcov), _dp(dsc), _dp(dst), _dp(dfree), grid_dim=1,
        block_dim=1,
    )
    seam_score_tail_device[GAMMA_TAIL_WORD](ctx, m, _dp(dvec).unsafe_offset(3 * m), _dp(dfree))
    if pf + icpt > 1:
        seam_score_tail_device[GAMMA_TAIL_WORD](ctx, 1, _dp(dsc).unsafe_offset(3), _dp(dfree).unsafe_offset(1))
    ctx.enqueue_copy(dst_ptr=_f(call.vec), src_buf=dvec)
    ctx.enqueue_copy(dst_ptr=_f(call.cov), src_buf=dcov)
    ctx.enqueue_copy(dst_ptr=_f(call.scalars), src_buf=dsc)
    ctx.enqueue_copy(dst_ptr=_i(call.status), src_buf=dst)
    ctx.synchronize()
    _ = dx^
    _ = dy^
    _ = db^
    _ = dw^
    _ = drow^
    _ = dpart^
    _ = dfree^
    _ = dh^
    _ = dm^
    _ = dwork^
    _ = dvec^
    _ = dcov^
    _ = dsc^
    _ = dst^


def sc_iv_select_device(a: MutPointer[Int, MutUntrackedOrigin], p: MutPointer[Int, MutUntrackedOrigin]) raises:
    """SC_OP_IV_SELECT (lane gpu-owed): the totals up once, the count and the rank launches, the order and the count
    down once."""
    var d = p[unsafe_offset=0]
    var bmax = p[unsafe_offset=1]
    var ctx = x_prep_ctx()
    var dbf = ctx.enqueue_create_buffer[DType.float32](max(d * sc_of_stride(bmax), 1))
    if d > 0:
        ctx.enqueue_copy(dst_buf=dbf, src_ptr=_f(a[unsafe_offset=0]))
    var dorder = ctx.enqueue_create_buffer[DType.int32](max(d, 1))
    var dcount = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_function[sc_iv_count_kernel](
        Int32(d), Int32(bmax), dbf.unsafe_ptr(), UInt64(p[unsafe_offset=3]), UInt64(p[unsafe_offset=4]), Int32(p[unsafe_offset=2]), dcount.unsafe_ptr(),
        grid_dim=1, block_dim=1,
    )
    ctx.enqueue_function[sc_iv_rank_kernel](
        Int32(d), Int32(bmax), dbf.unsafe_ptr(), UInt64(p[unsafe_offset=3]), UInt64(p[unsafe_offset=4]), Int32(p[unsafe_offset=2]), dorder.unsafe_ptr(),
        grid_dim=_grid(d), block_dim=SC_TPB,
    )
    if d > 0:
        ctx.enqueue_copy(dst_ptr=_i(a[unsafe_offset=1]), src_buf=dorder)
    ctx.enqueue_copy(dst_ptr=_i(a[unsafe_offset=2]), src_buf=dcount)
    ctx.synchronize()
    _ = dbf^
    _ = dorder^
    _ = dcount^


# ---------------------------------------------------------------- the table entry


from core.device_work_lock import DeviceWorkHold, device_work_entry_root0


def scorecard_ops_device_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """THE DEVICE-WORK LOCK (lane device-lock, core/device_work_lock.mojo): held around the body, for every adapter."""
    var hold = DeviceWorkHold(device_work_entry_root0())
    var status = _scorecard_ops_device_v1_body(operation, aa, na, pp, np, ff, nf, result, context, sink)
    hold.give()
    return status


def _scorecard_ops_device_v1_body(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int,
                            context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        sc_ops_check_spans(operation, aa, na, pp, np, ff, nf, result)
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        if operation == SC_OP_BIN_FIT:
            sc_bin_fit_device(a, p, f)
        elif operation == SC_OP_BIN_APPLY:
            sc_bin_apply_device(a, p, f)
        elif operation == SC_OP_POINTS:
            sc_points_device(a, p, f)
        elif operation == SC_OP_PSI:
            sc_psi_device(a, p, Float32(f[unsafe_offset=0]))
        elif operation == SC_OP_KS:
            sc_ks_device(a, p)
        elif operation == SC_OP_KS_LENT:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = sc_ks_lent_device(a, p)
            return 0
        elif operation == SC_OP_LABELS_LENT:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = sc_labels_lent_device(a, p)
            return 0
        elif operation == SC_OP_IV_SELECT:
            sc_iv_select_device(a, p)
        elif operation == SC_OP_PADJUST:
            sc_padjust_device(a, p)
        elif operation == SC_OP_MULTITEST:
            sc_multitest_device(a, p)
        elif operation == SC_OP_MLOGIT:
            sc_mlogit_device(a, p, f)
        else:
            sc_logit_device(a, p, f)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
