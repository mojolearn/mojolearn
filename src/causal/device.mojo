# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The causal family's device column (lane cov-nf-c-gpu-causal, 2026-12-01, the GPU-gap round): the propensity
scores, trimming (bounds and Crump), the overlap diagnostics, inverse probability weighting, the uplift and Qini
curves and their scores, and nearest-neighbour matching (causal/device_match.mojo), from the bodies the host column
runs (causal/bodies.mojo), so the two columns write the same words.

ONE UPLOAD PER INPUT, ONE DOWNLOAD PER OUTPUT. Every step between them is a launch: the float32 decision of the
propensity model is the linear family's own device decision (glm/qn_infer.mojo `qn_scores_resident`, the kernel
LogisticRegression.predict_proba runs on the GPU: no second copy), the sorts are core/device_sort64.mojo (the host
sort's (key, index) order), the folds and scans causal/device_fold.mojo (THE FIXED FOLD's order), every count that
sizes a later step stays on the device (`lens`). THE HOST, per call: the request's words and the downloads. The
inference of an estimate (its normal interval and p-value from the downloaded estimate and standard error) is the
door's PACK formatting of two finished device words.

Module state: the binding's DeviceContext slot (`_CAUSAL_DEVCTX_SLOT`, one per tier), nothing else.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.neural_context import process_ctx
from core.fold_x_device import fold_x_fill
from core.transfer import transfer_upload_ptr
from core.device_sort64 import device_sort_ids64
from core.device_lent import handed_words, is_lent_word
from core.science_ctx_slots import CAUSAL_CTX_SLOT
from core.session_queue import on_session_queue
# lane untangle3 (O9): the linear family's decision through its seam (once per nuisance model; the single library
# inlines the same call), so a split build launches it in the linear unit
from glm.seam_qn_scores import seam_qn_scores_resident as qn_scores_resident
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_TWO, dsub, dmul, ddiv, dlt, dgt, deq, dneg, dfrom_int, dfrom_f32,
)
from causal.bodies import (
    WP64, WPF, WPI, WPB, WPU, FOLD_CHUNK, fold_chunks, clip_word, proba_word, crump_term, crump_inside, crump_trims,
    crump_alpha_word, trim_keep, arm_weight, smd_word, ipw_terms_row, ipw_stats, ipw_influence_row, ipw_report_row,
    IS_M, IS_M1, IS_TAU, IS_SE, IS_COUNT, IS_MU1, IS_MU0, sqrt_canon, curve_place_row, curve_point, counts_row,
    perfect_uplift_value, perfect_qini_r, trapezoid, auc_score,
)
from causal.device_fold import cf_grid, CF_TPB, dev_sums, dev_prefix, dev_iscan
from causal.request import (
    WordReader, DOP_PREDICT, DOP_TRIM, DOP_OVERLAP, DOP_IPW, DOP_CURVE, DOP_SCORE, DOP_MATCH, DOP_DR, DOP_X_IMPUTE,
    DOP_EFFECT, DOP_BOOT, DOP_EFFECT_MEANS, DOP_DR_GIVEN, DOP_X_IMPUTE_GIVEN, DOP_GIVEN_EFFECT, DOP_GIVEN_BOOT, IPW_GIVEN_ANSWERS,
    DOP_ARM_CODES, DOP_ARMS_DESIGN, DOP_WEIGHTS,
)
from causal.device_there import mask_down, op_arm_codes, op_arms_design, op_weights
from causal.device_match import run_match
from causal.device_dr import op_boot, op_dr, op_x_impute, op_effect, op_effect_means
from causal.device_given import dev_given_treated, op_dr_given, op_given_boot, op_given_effect, op_x_impute_given

#: This binding's process DeviceContext slot (one per tier): the session's context (core/session_queue.mojo).
comptime _CAUSAL_DEVCTX_SLOT = CAUSAL_CTX_SLOT

#: The trimming kinds of a request (causal/propensity.mojo TRIM_*).
comptime DT_NONE = 0
comptime DT_BOUNDS = 1
comptime DT_CRUMP = 2

#: The curve kinds (bindings/causal_uplift_door.mojo CURVE_*).
comptime DC_UPLIFT = 0
comptime DC_QINI = 1
comptime DC_PERFECT_UPLIFT = 2
comptime DC_PERFECT_QINI = 3


from core.launch_words import launch_tid as _tid


# ================================================================ transfers


def up64(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.uint64]:
    """`n` host float64 words at `addr` (a buffer the door owns for the call) in a new device buffer; a hand-off word: the
    words of its slot (causal/fn_entry.mojo `_lend`), read where they lie. No run that is given one writes it."""
    if is_lent_word(addr):
        return handed_words[DType.uint64](ctx, addr, n)
    return transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), n, max(n, 1),
    )


def up32(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.float32]:
    if addr < 0:  # a prediction's X in a hand-off slot (lane w833): one copy, device to device, in stream order
        var held = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        fold_x_fill(ctx, held, addr, n)
        return held^
    return transfer_upload_ptr[DType.float32](
        ctx, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr), n, max(n, 1),
    )


def upi(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.int64]:
    return transfer_upload_ptr[DType.int64](
        ctx, MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr), n, max(n, 1),
    )


from core.array_copy_device import array_down as downi
from causal.device_there import answer_down as down64



def down8(ctx: DeviceContext, buf: DeviceBuffer[DType.uint8], n: Int, addr: Int) raises:
    if n <= 0:
        return
    var view = buf.create_sub_buffer[DType.uint8](0, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


def lens_of(ctx: DeviceContext, n: Int) raises -> DeviceBuffer[DType.int64]:
    """The call's length vector: slot 0 = n, slots 1 .. 7 written by later steps."""
    var host = List[Int64](length=8, fill=Int64(0))
    host[0] = Int64(n)
    var buf = upi(ctx, Int(host.unsafe_ptr()), 8)
    _ = len(host)
    return buf^


# ================================================================ small kernels


def k_zero64(p: WP64, n: Int32):
    var i = _tid()
    if i < Int(n):
        p[unsafe_offset=i] = D64_ZERO


def zero64(ctx: DeviceContext, mut buf: DeviceBuffer[DType.uint64], n: Int) raises:
    ctx.enqueue_function[k_zero64](buf.unsafe_ptr(), Int32(n), grid_dim=cf_grid(n), block_dim=CF_TPB)


def k_proba(scores: WPF, n: Int32, par: WP64, dst: WP64):
    """The clipped propensity of row i from its float32 decision (par: [lo, hi])."""
    var i = _tid()
    if i >= Int(n):
        return
    dst[unsafe_offset=i] = clip_word(proba_word(scores[unsafe_offset=i]), par[unsafe_offset=0], par[unsafe_offset=1])


def k_clip(e: WP64, n: Int32, par: WP64):
    var i = _tid()
    if i >= Int(n):
        return
    e[unsafe_offset=i] = clip_word(e[unsafe_offset=i], par[unsafe_offset=0], par[unsafe_offset=1])


def k_gather64(src: WP64, ids: WPU, n: Int32, dst: WP64):
    var r = _tid()
    if r >= Int(n):
        return
    dst[unsafe_offset=r] = src[unsafe_offset=Int(ids[unsafe_offset=r])]


# ================================================================ the propensity scores


def dev_scores(ctx: DeviceContext, x_addr: Int, coef_addr: Int, n: Int, d: Int, intercept: Bool,
               mut par: DeviceBuffer[DType.uint64], mut dst: DeviceBuffer[DType.uint64]) raises:
    """dst = the clipped propensity of the n rows of x (float32 n x d at x_addr) under the coefficients at
    coef_addr (d words then the intercept): the linear family's device decision, then `k_proba`."""
    var x = up32(ctx, x_addr, n * d)
    var scores = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
    var w = qn_scores_resident(
        ctx, x, MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=coef_addr), scores, n, d, intercept, 1,
    )
    ctx.enqueue_function[k_proba](
        scores.unsafe_ptr(), Int32(n), par.unsafe_ptr(), dst.unsafe_ptr(), grid_dim=cf_grid(n), block_dim=CF_TPB,
    )
    ctx.synchronize()
    _ = x^
    _ = scores^
    _ = w^


def par_of(ctx: DeviceContext, a: UInt64, b: UInt64) raises -> DeviceBuffer[DType.uint64]:
    var host = List[UInt64](length=2, fill=UInt64(0))
    host[0] = a
    host[1] = b
    var buf = up64(ctx, Int(host.unsafe_ptr()), 2)
    _ = len(host)
    return buf^


def op_predict(ctx: DeviceContext, mut r: WordReader) raises:
    """[x, coef, n, d, intercept, lo, hi, out p]."""
    var x_addr = r.int()
    var coef_addr = r.int()
    var n = r.int()
    var d = r.int()
    var intercept = r.int() != 0
    var lo = r.word()
    var hi = r.word()
    var out_p = r.int()
    var par = par_of(ctx, lo, hi)
    var p = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    dev_scores(ctx, x_addr, coef_addr, n, d, intercept, par, p)
    down64(ctx, p, 0, n, out_p)
    _ = par^
    _ = p^


# ================================================================ trimming


def k_crump_terms(e: WP64, n: Int32, g: WP64):
    var i = _tid()
    if i < Int(n):
        g[unsafe_offset=i] = crump_term(e[unsafe_offset=i])


def k_chunk_max(g: WP64, n: Int32, parts: WP64):
    """Per chunk the largest g from +0.0 (a selection: the same word in any grouping)."""
    var c = _tid()
    if c >= fold_chunks(Int(n)):
        return
    var m = D64_ZERO
    for i in range(c * FOLD_CHUNK, min(Int(n), (c + 1) * FOLD_CHUNK)):  # the chunk's terms
        if dgt(g[unsafe_offset=i], m):
            m = g[unsafe_offset=i]
    parts[unsafe_offset=c] = m


def k_crump_decide(parts: WP64, n: Int32, st: WP64):
    """st[0] holds the fold of g; st[1] = max g; st[2] = ONE when the Crump search runs."""
    if _tid() != 0:
        return
    var m = D64_ZERO
    for c in range(fold_chunks(Int(n))):  # small-loop(one maximum per chunk)
        if dgt(parts[unsafe_offset=c], m):
            m = parts[unsafe_offset=c]
    st[unsafe_offset=1] = m
    st[unsafe_offset=2] = D64_ONE if crump_trims(m, st[unsafe_offset=0], Int(n)) else D64_ZERO


def k_crump_search(sorted: WP64, prefix: WP64, n: Int32, best: WPI):
    """Per chunk the largest k = position + 1 whose test holds (0: none)."""
    var c = _tid()
    if c >= fold_chunks(Int(n)):
        return
    var found = 0
    for i in range(c * FOLD_CHUNK, min(Int(n), (c + 1) * FOLD_CHUNK)):  # the chunk's sorted positions
        if crump_inside(sorted[unsafe_offset=i], prefix[unsafe_offset=i], i + 1):
            found = i + 1
    best[unsafe_offset=c] = Int64(found)


def k_crump_alpha(best: WPI, prefix: WP64, n: Int32, st: WP64, bounds: WP64):
    """bounds = [alpha, 1 - alpha] (alpha 0 when the search does not run)."""
    if _tid() != 0:
        return
    if deq(st[unsafe_offset=2], D64_ZERO):
        bounds[unsafe_offset=0] = D64_ZERO
        bounds[unsafe_offset=1] = D64_ONE
        return
    var kstar = 0
    for c in range(fold_chunks(Int(n))):  # small-loop(one candidate per chunk; the largest wins)
        if Int(best[unsafe_offset=c]) > kstar:
            kstar = Int(best[unsafe_offset=c])
    if kstar < 1:
        kstar = 1
    var alpha = crump_alpha_word(prefix[unsafe_offset=kstar - 1], kstar)
    bounds[unsafe_offset=0] = alpha
    bounds[unsafe_offset=1] = dsub(D64_ONE, alpha)


def dev_crump(ctx: DeviceContext, mut e: DeviceBuffer[DType.uint64], n: Int, mut lens: DeviceBuffer[DType.int64],
              mut bounds: DeviceBuffer[DType.uint64]) raises:
    """bounds = THE CRUMP RULE's kept band of the n propensities (causal/propensity.mojo `crump_alpha`)."""
    var chunks = fold_chunks(n)
    var g = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    var st = ctx.enqueue_create_buffer[DType.uint64](4)
    var parts = ctx.enqueue_create_buffer[DType.uint64](chunks)
    var best = ctx.enqueue_create_buffer[DType.int64](chunks)
    var ids = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
    var sorted = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    var prefix = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    ctx.enqueue_function[k_crump_terms](e.unsafe_ptr(), Int32(n), g.unsafe_ptr(), grid_dim=cf_grid(n),
                                        block_dim=CF_TPB)
    dev_sums(ctx, g, n, 1, lens, 0, n, st, 0)
    ctx.enqueue_function[k_chunk_max](g.unsafe_ptr(), Int32(n), parts.unsafe_ptr(), grid_dim=cf_grid(chunks),
                                      block_dim=CF_TPB)
    ctx.enqueue_function[k_crump_decide](parts.unsafe_ptr(), Int32(n), st.unsafe_ptr(), grid_dim=1, block_dim=1)
    # the sort and the search run whatever the decision (the decision stays on the device; k_crump_alpha reads it)
    device_sort_ids64(ctx, g, n, ids)
    ctx.enqueue_function[k_gather64](g.unsafe_ptr(), ids.unsafe_ptr(), Int32(n), sorted.unsafe_ptr(),
                                     grid_dim=cf_grid(n), block_dim=CF_TPB)
    dev_prefix(ctx, sorted, n, 1, lens, 0, n, prefix)
    ctx.enqueue_function[k_crump_search](sorted.unsafe_ptr(), prefix.unsafe_ptr(), Int32(n), best.unsafe_ptr(),
                                         grid_dim=cf_grid(chunks), block_dim=CF_TPB)
    ctx.enqueue_function[k_crump_alpha](best.unsafe_ptr(), prefix.unsafe_ptr(), Int32(n), st.unsafe_ptr(),
                                        bounds.unsafe_ptr(), grid_dim=1, block_dim=1)
    ctx.synchronize()
    _ = g^
    _ = st^
    _ = parts^
    _ = best^
    _ = ids^
    _ = sorted^
    _ = prefix^


def k_trim(e: WP64, n: Int32, bounds: WP64, mask: WPB, kept: WPI):
    var i = _tid()
    if i >= Int(n):
        return
    var keep = trim_keep(e[unsafe_offset=i], bounds[unsafe_offset=0], bounds[unsafe_offset=1])
    mask[unsafe_offset=i] = UInt8(1) if keep else UInt8(0)
    kept[unsafe_offset=i] = Int64(1) if keep else Int64(0)


def dev_trim(ctx: DeviceContext, kind: Int, lower: UInt64, upper: UInt64, mut e: DeviceBuffer[DType.uint64],
             n: Int, mut lens: DeviceBuffer[DType.int64], mut bounds: DeviceBuffer[DType.uint64],
             mut mask: DeviceBuffer[DType.uint8]) raises:
    """THE TRIM TIE RULE under the request's rule: bounds = [lower, upper] used, mask the kept rows,
    lens[1] = the kept count."""
    if kind == DT_CRUMP:
        dev_crump(ctx, e, n, lens, bounds)
    else:
        var host = List[UInt64](length=2, fill=UInt64(0))
        host[0] = lower
        host[1] = upper
        ctx.enqueue_copy(dst_buf=bounds, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](
            unsafe_from_address=Int(host.unsafe_ptr())))
        ctx.synchronize()
        _ = len(host)
    var kept = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    var ex = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    ctx.enqueue_function[k_trim](e.unsafe_ptr(), Int32(n), bounds.unsafe_ptr(), mask.unsafe_ptr(), kept.unsafe_ptr(),
                                 grid_dim=cf_grid(n), block_dim=CF_TPB)
    dev_iscan(ctx, kept, lens, 0, n, ex, 1)
    _ = kept^
    _ = ex^


def op_trim(ctx: DeviceContext, mut r: WordReader) raises:
    """[p, n, kind, lower, upper, out mask (u8 n), out scalars (int64 3: kept, lower word, upper word)]."""
    var p_addr = r.int()
    var n = r.int()
    var kind = r.int()
    var lower = r.word()
    var upper = r.word()
    var out_mask = r.int()
    var out_sc = r.int()
    var lens = lens_of(ctx, n)
    var e = up64(ctx, p_addr, n)
    var bounds = ctx.enqueue_create_buffer[DType.uint64](2)
    var mask = ctx.enqueue_create_buffer[DType.uint8](max(n, 1))
    dev_trim(ctx, kind, lower, upper, e, n, lens, bounds, mask)
    down8(ctx, mask, n, out_mask)
    downi(ctx, lens, 1, 1, out_sc)
    down64(ctx, bounds, 0, 2, out_sc + 8)
    _ = lens^
    _ = e^
    _ = bounds^
    _ = mask^


# ================================================================ overlap


def k_arm_flags(t: WP64, n: Int32, treated: Int32, flags: WPI):
    var i = _tid()
    if i >= Int(n):
        return
    var want = D64_ONE if Int(treated) != 0 else D64_ZERO
    flags[unsafe_offset=i] = Int64(1) if deq(t[unsafe_offset=i], want) else Int64(0)


def k_scatter_rows(flags: WPI, ex: WPI, n: Int32, rows: WPI):
    """The compaction: rows[ex[i]] = i for each flagged row (ascending, as causal/common.mojo `rows_where`)."""
    var i = _tid()
    if i >= Int(n):
        return
    if flags[unsafe_offset=i] != Int64(0):
        rows[unsafe_offset=Int(ex[unsafe_offset=i])] = Int64(i)


def dev_rows(ctx: DeviceContext, mut t: DeviceBuffer[DType.uint64], n: Int, treated: Bool,
             mut lens: DeviceBuffer[DType.int64], slot: Int, mut rows: DeviceBuffer[DType.int64]) raises:
    """rows[0 .. lens[slot]) = the rows of the arm, ascending."""
    var flags = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    var ex = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    ctx.enqueue_function[k_arm_flags](t.unsafe_ptr(), Int32(n), Int32(1 if treated else 0), flags.unsafe_ptr(),
                                      grid_dim=cf_grid(n), block_dim=CF_TPB)
    dev_iscan(ctx, flags, lens, 0, n, ex, slot)
    ctx.enqueue_function[k_scatter_rows](flags.unsafe_ptr(), ex.unsafe_ptr(), Int32(n), rows.unsafe_ptr(),
                                         grid_dim=cf_grid(n), block_dim=CF_TPB)
    ctx.synchronize()
    _ = flags^
    _ = ex^


def k_arm_gather(p: WP64, rows: WPI, lens: WPI, slot: Int32, treated: Int32, cap: Int32, cols: WP64):
    """Arm row r: the propensity v, its ATE weight w and w^2 (three vectors of cap words)."""
    var r = _tid()
    if r >= Int(lens[unsafe_offset=Int(slot)]):
        return
    var e = p[unsafe_offset=Int(rows[unsafe_offset=r])]
    var w = arm_weight(e, Int(treated) != 0)
    cols[unsafe_offset=r] = e
    cols[unsafe_offset=Int(cap) + r] = w
    cols[unsafe_offset=2 * Int(cap) + r] = dmul(w, w)


def k_arm_extremes(cols: WP64, lens: WPI, slot: Int32, cap_chunks: Int32, lo: WP64, hi: WP64):
    """Per chunk of the arm the smallest and largest propensity (from 2 and -1, as the host's tasks)."""
    var c = _tid()
    if c >= Int(cap_chunks):
        return
    var m = Int(lens[unsafe_offset=Int(slot)])
    var mn = UInt64(0x4000000000000000)  # 2.0
    var mx = UInt64(0xBFF0000000000000)  # -1.0
    for i in range(c * FOLD_CHUNK, min(m, (c + 1) * FOLD_CHUNK)):  # the chunk's rows of the arm
        if dlt(cols[unsafe_offset=i], mn):
            mn = cols[unsafe_offset=i]
        if dgt(cols[unsafe_offset=i], mx):
            mx = cols[unsafe_offset=i]
    lo[unsafe_offset=c] = mn
    hi[unsafe_offset=c] = mx


#: The overlap result vector (`res`): [0, 2) minimum, [2, 4) maximum, [4, 6) mean, [6, 8) support, [8, 10) ESS,
#: [10] the outside count (an integer word), then smd (d), then the weighted smd (d). Arm 0 control, 1 treated.
comptime OV_MIN = 0
comptime OV_MAX = 2
comptime OV_MEAN = 4
comptime OV_SUPPORT = 6
comptime OV_ESS = 8
comptime OV_OUTSIDE = 10
comptime OV_SMD = 11


def k_arm_final(sums: WP64, lens: WPI, slot: Int32, arm: Int32, lo: WP64, hi: WP64, res: WP64):
    """The arm's minimum, maximum, mean and ESS (sums: the folds of v, w, w^2)."""
    if _tid() != 0:
        return
    var a = Int(arm)
    var m = Int(lens[unsafe_offset=Int(slot)])
    if m == 0:
        res[unsafe_offset=OV_MIN + a] = D64_NAN
        res[unsafe_offset=OV_MAX + a] = D64_NAN
        res[unsafe_offset=OV_MEAN + a] = D64_NAN
        res[unsafe_offset=OV_ESS + a] = D64_ZERO
        return
    var mn = lo[unsafe_offset=0]
    var mx = hi[unsafe_offset=0]
    for c in range(fold_chunks(m)):  # small-loop(one extreme per chunk; a selection)
        if dlt(lo[unsafe_offset=c], mn):
            mn = lo[unsafe_offset=c]
        if dgt(hi[unsafe_offset=c], mx):
            mx = hi[unsafe_offset=c]
    res[unsafe_offset=OV_MIN + a] = mn
    res[unsafe_offset=OV_MAX + a] = mx
    res[unsafe_offset=OV_MEAN + a] = ddiv(sums[unsafe_offset=0], dfrom_int(m))
    res[unsafe_offset=OV_ESS + a] = ddiv(dmul(sums[unsafe_offset=1], sums[unsafe_offset=1]), sums[unsafe_offset=2])


def k_support(res: WP64):
    if _tid() != 0:
        return
    res[unsafe_offset=OV_SUPPORT] = res[unsafe_offset=OV_MIN] if dgt(res[unsafe_offset=OV_MIN], res[unsafe_offset=OV_MIN + 1]) else res[unsafe_offset=OV_MIN + 1]
    res[unsafe_offset=OV_SUPPORT + 1] = res[unsafe_offset=OV_MAX] if dlt(res[unsafe_offset=OV_MAX], res[unsafe_offset=OV_MAX + 1]) else res[unsafe_offset=OV_MAX + 1]


def k_outside(p: WP64, n: Int32, res: WP64, flags: WPI):
    var i = _tid()
    if i >= Int(n):
        return
    var out = dlt(p[unsafe_offset=i], res[unsafe_offset=OV_SUPPORT]) or dgt(p[unsafe_offset=i], res[unsafe_offset=OV_SUPPORT + 1])
    flags[unsafe_offset=i] = Int64(1) if out else Int64(0)


def k_outside_store(lens: WPI, slot: Int32, res: WP64):
    if _tid() != 0:
        return
    res[unsafe_offset=OV_OUTSIDE] = UInt64(Int(lens[unsafe_offset=Int(slot)]))


def k_col_gather(x: WPF, d: Int32, rows: WPI, lens: WPI, slot: Int32, cap: Int32, armw: WP64, v: WP64,
                 wv: WP64):
    """Thread (j, r): the arm row's covariate j widened (v) and its weighted value (wv), vector j at j * cap."""
    var t = _tid()
    var c = Int(cap)
    var dd = Int(d)
    if t >= dd * c:
        return
    var j = t // c
    var r = t % c
    if r >= Int(lens[unsafe_offset=Int(slot)]):
        return
    var value = dfrom_f32(x[unsafe_offset=Int(rows[unsafe_offset=r]) * dd + j])
    v[unsafe_offset=j * c + r] = value
    wv[unsafe_offset=j * c + r] = dmul(armw[unsafe_offset=c + r], value)


def k_col_dev(v: WP64, d: Int32, lens: WPI, slot: Int32, cap: Int32, vsum: WP64, sq: WP64):
    var t = _tid()
    var c = Int(cap)
    if t >= Int(d) * c:
        return
    var j = t // c
    var r = t % c
    var m = Int(lens[unsafe_offset=Int(slot)])
    if r >= m:
        return
    var e = dsub(v[unsafe_offset=j * c + r], ddiv(vsum[unsafe_offset=j], dfrom_int(m)))
    sq[unsafe_offset=j * c + r] = dmul(e, e)


def k_smd(d: Int32, lens: WPI, s0: Int32, s1: Int32, sums0: WP64, sums1: WP64, v0: WP64, v1: WP64, wv0: WP64,
          wv1: WP64, sq0: WP64, sq1: WP64, res: WP64):
    """Covariate j's standardized differences (treated minus control), unweighted and weighted."""
    var j = _tid()
    var dd = Int(d)
    if j >= dd:
        return
    var m0 = Int(lens[unsafe_offset=Int(s0)])
    var m1 = Int(lens[unsafe_offset=Int(s1)])
    var mean1 = ddiv(v1[unsafe_offset=j], dfrom_int(m1))
    var mean0 = ddiv(v0[unsafe_offset=j], dfrom_int(m0))
    var var1 = D64_NAN
    var var0 = D64_NAN
    if m1 > 1:
        var1 = ddiv(sq1[unsafe_offset=j], dfrom_int(m1 - 1))
    if m0 > 1:
        var0 = ddiv(sq0[unsafe_offset=j], dfrom_int(m0 - 1))
    var wmean1 = ddiv(wv1[unsafe_offset=j], sums1[unsafe_offset=1])
    var wmean0 = ddiv(wv0[unsafe_offset=j], sums0[unsafe_offset=1])
    res[unsafe_offset=OV_SMD + j] = smd_word(mean1, mean0, var1, var0)
    res[unsafe_offset=OV_SMD + dd + j] = smd_word(wmean1, wmean0, var1, var0)


def op_overlap(ctx: DeviceContext, mut r: WordReader) raises:
    """[x (0: none), d, t, p, n, out res (float64 11 + 2 d words)]."""
    var x_addr = r.int()
    var d = r.int()
    var t_addr = r.int()
    var p_addr = r.int()
    var n = r.int()
    var out_res = r.int()
    var lens = lens_of(ctx, n)
    var t = up64(ctx, t_addr, n)
    var p = up64(ctx, p_addr, n)
    var res = ctx.enqueue_create_buffer[DType.uint64](OV_SMD + 2 * d)
    var rows0 = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    var rows1 = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    dev_rows(ctx, t, n, False, lens, 1, rows0)
    dev_rows(ctx, t, n, True, lens, 2, rows1)
    var chunks = fold_chunks(n)
    var cols0 = ctx.enqueue_create_buffer[DType.uint64](3 * n)
    var cols1 = ctx.enqueue_create_buffer[DType.uint64](3 * n)
    var sums0 = ctx.enqueue_create_buffer[DType.uint64](3)
    var sums1 = ctx.enqueue_create_buffer[DType.uint64](3)
    var lo = ctx.enqueue_create_buffer[DType.uint64](chunks)
    var hi = ctx.enqueue_create_buffer[DType.uint64](chunks)
    for arm in range(2):  # driver-loop: over the two arms (control, then treated)
        if arm == 0:
            ctx.enqueue_function[k_arm_gather](p.unsafe_ptr(), rows0.unsafe_ptr(), lens.unsafe_ptr(), Int32(1),
                                               Int32(0), Int32(n), cols0.unsafe_ptr(), grid_dim=cf_grid(n),
                                               block_dim=CF_TPB)
            dev_sums(ctx, cols0, n, 3, lens, 1, n, sums0, 0)
            ctx.enqueue_function[k_arm_extremes](cols0.unsafe_ptr(), lens.unsafe_ptr(), Int32(1), Int32(chunks),
                                                 lo.unsafe_ptr(), hi.unsafe_ptr(), grid_dim=cf_grid(chunks),
                                                 block_dim=CF_TPB)
            ctx.enqueue_function[k_arm_final](sums0.unsafe_ptr(), lens.unsafe_ptr(), Int32(1), Int32(0),
                                              lo.unsafe_ptr(), hi.unsafe_ptr(), res.unsafe_ptr(), grid_dim=1,
                                              block_dim=1)
        else:
            ctx.enqueue_function[k_arm_gather](p.unsafe_ptr(), rows1.unsafe_ptr(), lens.unsafe_ptr(), Int32(2),
                                               Int32(1), Int32(n), cols1.unsafe_ptr(), grid_dim=cf_grid(n),
                                               block_dim=CF_TPB)
            dev_sums(ctx, cols1, n, 3, lens, 2, n, sums1, 0)
            ctx.enqueue_function[k_arm_extremes](cols1.unsafe_ptr(), lens.unsafe_ptr(), Int32(2), Int32(chunks),
                                                 lo.unsafe_ptr(), hi.unsafe_ptr(), grid_dim=cf_grid(chunks),
                                                 block_dim=CF_TPB)
            ctx.enqueue_function[k_arm_final](sums1.unsafe_ptr(), lens.unsafe_ptr(), Int32(2), Int32(1),
                                              lo.unsafe_ptr(), hi.unsafe_ptr(), res.unsafe_ptr(), grid_dim=1,
                                              block_dim=1)
        ctx.synchronize()
    ctx.enqueue_function[k_support](res.unsafe_ptr(), grid_dim=1, block_dim=1)
    var flags = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    var ex = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    ctx.enqueue_function[k_outside](p.unsafe_ptr(), Int32(n), res.unsafe_ptr(), flags.unsafe_ptr(),
                                    grid_dim=cf_grid(n), block_dim=CF_TPB)
    dev_iscan(ctx, flags, lens, 0, n, ex, 3)
    ctx.enqueue_function[k_outside_store](lens.unsafe_ptr(), Int32(3), res.unsafe_ptr(), grid_dim=1, block_dim=1)
    if d > 0:
        var x = up32(ctx, x_addr, n * d)
        var v0 = ctx.enqueue_create_buffer[DType.uint64](n * d)
        var v1 = ctx.enqueue_create_buffer[DType.uint64](n * d)
        var wv0 = ctx.enqueue_create_buffer[DType.uint64](n * d)
        var wv1 = ctx.enqueue_create_buffer[DType.uint64](n * d)
        var sq0 = ctx.enqueue_create_buffer[DType.uint64](n * d)
        var sq1 = ctx.enqueue_create_buffer[DType.uint64](n * d)
        var sv0 = ctx.enqueue_create_buffer[DType.uint64](d)
        var sv1 = ctx.enqueue_create_buffer[DType.uint64](d)
        var swv0 = ctx.enqueue_create_buffer[DType.uint64](d)
        var swv1 = ctx.enqueue_create_buffer[DType.uint64](d)
        var ssq0 = ctx.enqueue_create_buffer[DType.uint64](d)
        var ssq1 = ctx.enqueue_create_buffer[DType.uint64](d)
        ctx.enqueue_function[k_col_gather](x.unsafe_ptr(), Int32(d), rows0.unsafe_ptr(), lens.unsafe_ptr(), Int32(1),
                                           Int32(n), cols0.unsafe_ptr(), v0.unsafe_ptr(), wv0.unsafe_ptr(),
                                           grid_dim=cf_grid(n * d), block_dim=CF_TPB)
        ctx.enqueue_function[k_col_gather](x.unsafe_ptr(), Int32(d), rows1.unsafe_ptr(), lens.unsafe_ptr(), Int32(2),
                                           Int32(n), cols1.unsafe_ptr(), v1.unsafe_ptr(), wv1.unsafe_ptr(),
                                           grid_dim=cf_grid(n * d), block_dim=CF_TPB)
        dev_sums(ctx, v0, n, d, lens, 1, n, sv0, 0)
        dev_sums(ctx, v1, n, d, lens, 2, n, sv1, 0)
        dev_sums(ctx, wv0, n, d, lens, 1, n, swv0, 0)
        dev_sums(ctx, wv1, n, d, lens, 2, n, swv1, 0)
        ctx.enqueue_function[k_col_dev](v0.unsafe_ptr(), Int32(d), lens.unsafe_ptr(), Int32(1), Int32(n),
                                        sv0.unsafe_ptr(), sq0.unsafe_ptr(), grid_dim=cf_grid(n * d),
                                        block_dim=CF_TPB)
        ctx.enqueue_function[k_col_dev](v1.unsafe_ptr(), Int32(d), lens.unsafe_ptr(), Int32(2), Int32(n),
                                        sv1.unsafe_ptr(), sq1.unsafe_ptr(), grid_dim=cf_grid(n * d),
                                        block_dim=CF_TPB)
        dev_sums(ctx, sq0, n, d, lens, 1, n, ssq0, 0)
        dev_sums(ctx, sq1, n, d, lens, 2, n, ssq1, 0)
        ctx.enqueue_function[k_smd](Int32(d), lens.unsafe_ptr(), Int32(1), Int32(2), sums0.unsafe_ptr(),
                                    sums1.unsafe_ptr(), sv0.unsafe_ptr(), sv1.unsafe_ptr(), swv0.unsafe_ptr(),
                                    swv1.unsafe_ptr(), ssq0.unsafe_ptr(), ssq1.unsafe_ptr(), res.unsafe_ptr(),
                                    grid_dim=cf_grid(d), block_dim=CF_TPB)
        ctx.synchronize()
        _ = x^
        _ = v0^
        _ = v1^
        _ = wv0^
        _ = wv1^
        _ = sq0^
        _ = sq1^
        _ = sv0^
        _ = sv1^
        _ = swv0^
        _ = swv1^
        _ = ssq0^
        _ = ssq1^
    down64(ctx, res, 0, OV_SMD + 2 * d, out_res)
    _ = lens^
    _ = t^
    _ = p^
    _ = rows0^
    _ = rows1^
    _ = cols0^
    _ = cols1^
    _ = sums0^
    _ = sums1^
    _ = lo^
    _ = hi^
    _ = flags^
    _ = ex^
    _ = res^


# ================================================================ inverse probability weighting


def k_ipw_terms(y: WP64, t: WP64, e: WP64, keep: WPB, has_keep: Int32, att: Int32, n: Int32, terms: WP64):
    var i = _tid()
    if i >= Int(n):
        return
    ipw_terms_row(i, y, t, e, keep, Int(has_keep) != 0, Int(att) != 0, Int(n), terms)


def k_ipw_stats(st: WP64, att: Int32, ht: Int32):
    if _tid() != 0:
        return
    ipw_stats(st, Int(att) != 0, Int(ht) != 0)


def k_ipw_influence(y: WP64, terms: WP64, n: Int32, st: WP64, att: Int32, ht: Int32, dst: WP64):
    var i = _tid()
    if i >= Int(n):
        return
    ipw_influence_row(i, y, terms, Int(n), st, Int(att) != 0, Int(ht) != 0, dst)


def k_ipw_se(st: WP64, psum: WP64):
    """se = sqrt(sum psi^2) / m."""
    if _tid() != 0:
        return
    st[unsafe_offset=IS_SE] = ddiv(sqrt_canon(psum[unsafe_offset=0]), st[unsafe_offset=IS_M])


def k_ipw_report(terms: WP64, n: Int32, st: WP64, stab: Int32, att: Int32, dst: WP64):
    var i = _tid()
    if i >= Int(n):
        return
    ipw_report_row(i, terms, Int(n), st[unsafe_offset=9], Int(stab) != 0, Int(att) != 0, dst)


def op_ipw(ctx: DeviceContext, mut r: WordReader) raises:
    """[y, t, n, given (1: p at p_addr; IPW_GIVEN_ANSWERS: a classifier's probabilities there; 0: x and coef), p, x, coef, d, intercept, clip lo, clip hi, trim kind,
    lower, upper, att, weighting, out e (n), out weights (n), out mask (u8 n), out stats (float64 IS_COUNT words),
    out trim (int64 3: kept, lower word, upper word)]."""
    var y_addr = r.int()
    var t_addr = r.int()
    var n = r.int()
    var given = r.int()
    var p_addr = r.int()
    var x_addr = r.int()
    var coef_addr = r.int()
    var d = r.int()
    var intercept = r.int() != 0
    var lo = r.word()
    var hi = r.word()
    var kind = r.int()
    var lower = r.word()
    var upper = r.word()
    var att = r.int()
    var weighting = r.int()
    var out_e = r.int()
    var out_w = r.int()
    var out_mask = r.int()
    var out_st = r.int()
    var out_trim = r.int()
    var lens = lens_of(ctx, n)
    var par = par_of(ctx, lo, hi)
    var y = up64(ctx, y_addr, n)
    var t = up64(ctx, t_addr, n)
    var e = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    if given == IPW_GIVEN_ANSWERS:
        dev_given_treated(ctx, p_addr, n, par, e)
    elif given != 0:
        e = up64(ctx, p_addr, n)
        ctx.enqueue_function[k_clip](e.unsafe_ptr(), Int32(n), par.unsafe_ptr(), grid_dim=cf_grid(n),
                                     block_dim=CF_TPB)
    else:
        dev_scores(ctx, x_addr, coef_addr, n, d, intercept, par, e)
    var bounds = ctx.enqueue_create_buffer[DType.uint64](2)
    var mask = ctx.enqueue_create_buffer[DType.uint8](max(n, 1))
    var has_keep = kind != DT_NONE
    if has_keep:
        dev_trim(ctx, kind, lower, upper, e, n, lens, bounds, mask)
    var terms = ctx.enqueue_create_buffer[DType.uint64](6 * n)
    zero64(ctx, terms, 6 * n)
    ctx.enqueue_function[k_ipw_terms](y.unsafe_ptr(), t.unsafe_ptr(), e.unsafe_ptr(), mask.unsafe_ptr(),
                                      Int32(1 if has_keep else 0), Int32(att), Int32(n), terms.unsafe_ptr(),
                                      grid_dim=cf_grid(n), block_dim=CF_TPB)
    var st = ctx.enqueue_create_buffer[DType.uint64](IS_COUNT)
    zero64(ctx, st, IS_COUNT)
    # the six sums in the order the statistics read them: m, m1, s1, s0, y1, y0 (term vectors 4, 5, 0, 1, 2, 3)
    var order = List[Int](length=6, fill=0)
    order[0] = 4
    order[1] = 5
    order[2] = 0
    order[3] = 1
    order[4] = 2
    order[5] = 3
    for q in range(6):  # driver-loop: over the six sums (each one fixed fold of n words)
        var view = terms.create_sub_buffer[DType.uint64](order[q] * n, n)
        dev_sums(ctx, view, n, 1, lens, 0, n, st, q)
        _ = view^
    var ht = 1 if weighting == 0 else 0
    ctx.enqueue_function[k_ipw_stats](st.unsafe_ptr(), Int32(att), Int32(ht), grid_dim=1, block_dim=1)
    var psi = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    zero64(ctx, psi, n)
    ctx.enqueue_function[k_ipw_influence](y.unsafe_ptr(), terms.unsafe_ptr(), Int32(n), st.unsafe_ptr(), Int32(att),
                                          Int32(ht), psi.unsafe_ptr(), grid_dim=cf_grid(n), block_dim=CF_TPB)
    var psum = ctx.enqueue_create_buffer[DType.uint64](1)
    dev_sums(ctx, psi, n, 1, lens, 0, n, psum, 0)
    ctx.enqueue_function[k_ipw_se](st.unsafe_ptr(), psum.unsafe_ptr(), grid_dim=1, block_dim=1)
    var w = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    zero64(ctx, w, n)
    ctx.enqueue_function[k_ipw_report](terms.unsafe_ptr(), Int32(n), st.unsafe_ptr(), Int32(1 if weighting == 2
                                       else 0), Int32(att), w.unsafe_ptr(), grid_dim=cf_grid(n), block_dim=CF_TPB)
    ctx.synchronize()
    down64(ctx, e, 0, n, out_e)
    down64(ctx, w, 0, n, out_w)
    if has_keep:
        if out_mask < 0:
            mask_down(ctx, mask, n, out_mask)
        else:
            down8(ctx, mask, n, out_mask)
        downi(ctx, lens, 1, 1, out_trim)
        down64(ctx, bounds, 0, 2, out_trim + 8)
    down64(ctx, st, 0, IS_COUNT, out_st)
    _ = lens^
    _ = par^
    _ = y^
    _ = t^
    _ = e^
    _ = bounds^
    _ = mask^
    _ = terms^
    _ = st^
    _ = psi^
    _ = psum^
    _ = w^
    _ = len(order)


# ================================================================ uplift curves


def k_negate(u: WP64, n: Int32, keys: WP64):
    var i = _tid()
    if i < Int(n):
        keys[unsafe_offset=i] = dneg(u[unsafe_offset=i])


def k_place(n: Int32, ids: WPU, y: WP64, t: WP64, u: WP64, cols: WP64):
    var r = _tid()
    if r < Int(n):
        curve_place_row(r, Int(n), ids, y, t, u, cols)


def k_last_flags(cols: WP64, n: Int32, flags: WPI):
    var r = _tid()
    if r < Int(n):
        flags[unsafe_offset=r] = Int64(1) if deq(cols[unsafe_offset=3 * Int(n) + r], D64_ONE) else Int64(0)


def k_points(flags: WPI, ex: WPI, pre: WP64, n: Int32, qini: Int32, xs: WP64, ys: WP64):
    """The point of each last-of-run position r at q + 1, q its rank among them; (0, 0) first."""
    var r = _tid()
    var nn = Int(n)
    if r >= nn:
        return
    if r == 0:
        xs[unsafe_offset=0] = D64_ZERO
        ys[unsafe_offset=0] = D64_ZERO
    if flags[unsafe_offset=r] == Int64(0):
        return
    var q = Int(ex[unsafe_offset=r])
    xs[unsafe_offset=q + 1] = dfrom_int(r + 1)
    ys[unsafe_offset=q + 1] = curve_point(r, pre[unsafe_offset=r], pre[unsafe_offset=nn + r], pre[unsafe_offset=2 * nn + r], Int(qini) != 0)


def dev_curve(ctx: DeviceContext, mut y: DeviceBuffer[DType.uint64], mut u: DeviceBuffer[DType.uint64],
              mut t: DeviceBuffer[DType.uint64], n: Int, qini: Bool, mut lens: DeviceBuffer[DType.int64], slot: Int,
              mut xs: DeviceBuffer[DType.uint64], mut ys: DeviceBuffer[DType.uint64]) raises:
    """The uplift or Qini curve (causal/uplift.mojo `curve`): lens[slot] + 1 points in xs, ys (n + 1 words)."""
    var keys = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    var ids = ctx.enqueue_create_buffer[DType.uint32](max(n, 1))
    var cols = ctx.enqueue_create_buffer[DType.uint64](4 * n)
    var pre = ctx.enqueue_create_buffer[DType.uint64](3 * n)
    var flags = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    var ex = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    ctx.enqueue_function[k_negate](u.unsafe_ptr(), Int32(n), keys.unsafe_ptr(), grid_dim=cf_grid(n),
                                   block_dim=CF_TPB)
    device_sort_ids64(ctx, keys, n, ids)
    zero64(ctx, cols, 4 * n)
    ctx.enqueue_function[k_place](Int32(n), ids.unsafe_ptr(), y.unsafe_ptr(), t.unsafe_ptr(), u.unsafe_ptr(),
                                  cols.unsafe_ptr(), grid_dim=cf_grid(n), block_dim=CF_TPB)
    dev_prefix(ctx, cols, n, 3, lens, 0, n, pre)
    ctx.enqueue_function[k_last_flags](cols.unsafe_ptr(), Int32(n), flags.unsafe_ptr(), grid_dim=cf_grid(n),
                                       block_dim=CF_TPB)
    dev_iscan(ctx, flags, lens, 0, n, ex, slot)
    ctx.enqueue_function[k_points](flags.unsafe_ptr(), ex.unsafe_ptr(), pre.unsafe_ptr(), Int32(n),
                                   Int32(1 if qini else 0), xs.unsafe_ptr(), ys.unsafe_ptr(), grid_dim=cf_grid(n),
                                   block_dim=CF_TPB)
    ctx.synchronize()
    _ = keys^
    _ = ids^
    _ = cols^
    _ = pre^
    _ = flags^
    _ = ex^


def k_counts(n: Int32, y: WP64, t: WP64, cols: WP64):
    var i = _tid()
    if i < Int(n):
        counts_row(i, Int(n), y, t, cols)


def k_perfect_u(y: WP64, t: WP64, n: Int32, cs: WP64, pu: WP64):
    """cs: the folds of T, control responders, treated non-responders, treated and control outcomes."""
    var i = _tid()
    if i < Int(n):
        pu[unsafe_offset=i] = perfect_uplift_value(y[unsafe_offset=i], t[unsafe_offset=i], dgt(cs[unsafe_offset=1], cs[unsafe_offset=2]))


def k_perfect_q(cs: WP64, n: Int32, negative: Int32, xs: WP64, ys: WP64, lens: WPI, slot: Int32):
    if _tid() != 0:
        return
    var r = perfect_qini_r(Int(n), cs[unsafe_offset=0], cs[unsafe_offset=3], cs[unsafe_offset=4])
    xs[unsafe_offset=0] = D64_ZERO
    ys[unsafe_offset=0] = D64_ZERO
    if Int(negative) != 0:
        xs[unsafe_offset=1] = cs[unsafe_offset=3]
        ys[unsafe_offset=1] = cs[unsafe_offset=3]
    else:
        xs[unsafe_offset=1] = r
        ys[unsafe_offset=1] = r
    xs[unsafe_offset=2] = dfrom_int(Int(n))
    ys[unsafe_offset=2] = r
    lens[unsafe_offset=Int(slot)] = Int64(2)


def dev_counts(ctx: DeviceContext, mut y: DeviceBuffer[DType.uint64], mut t: DeviceBuffer[DType.uint64], n: Int,
               mut lens: DeviceBuffer[DType.int64], mut cs: DeviceBuffer[DType.uint64]) raises:
    var cols = ctx.enqueue_create_buffer[DType.uint64](5 * n)
    zero64(ctx, cols, 5 * n)
    ctx.enqueue_function[k_counts](Int32(n), y.unsafe_ptr(), t.unsafe_ptr(), cols.unsafe_ptr(), grid_dim=cf_grid(n),
                                   block_dim=CF_TPB)
    dev_sums(ctx, cols, n, 5, lens, 0, n, cs, 0)
    _ = cols^


def dev_any_curve(ctx: DeviceContext, kind: Int, negative: Bool, mut y: DeviceBuffer[DType.uint64],
                  mut u: DeviceBuffer[DType.uint64], mut t: DeviceBuffer[DType.uint64], n: Int,
                  mut lens: DeviceBuffer[DType.int64], slot: Int, mut xs: DeviceBuffer[DType.uint64],
                  mut ys: DeviceBuffer[DType.uint64]) raises:
    """Curve `kind` (DC_*) into xs, ys with lens[slot] + 1 points."""
    if kind == DC_UPLIFT or kind == DC_QINI:
        dev_curve(ctx, y, u, t, n, kind == DC_QINI, lens, slot, xs, ys)
        return
    var cs = ctx.enqueue_create_buffer[DType.uint64](5)
    dev_counts(ctx, y, t, n, lens, cs)
    if kind == DC_PERFECT_QINI:
        ctx.enqueue_function[k_perfect_q](cs.unsafe_ptr(), Int32(n), Int32(1 if negative else 0), xs.unsafe_ptr(),
                                          ys.unsafe_ptr(), lens.unsafe_ptr(), Int32(slot), grid_dim=1, block_dim=1)
        ctx.synchronize()
    else:
        var pu = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
        ctx.enqueue_function[k_perfect_u](y.unsafe_ptr(), t.unsafe_ptr(), Int32(n), cs.unsafe_ptr(), pu.unsafe_ptr(),
                                          grid_dim=cf_grid(n), block_dim=CF_TPB)
        dev_curve(ctx, y, pu, t, n, False, lens, slot, xs, ys)
        _ = pu^
    _ = cs^


def k_trap(xs: WP64, ys: WP64, lens: WPI, slot: Int32, terms: WP64):
    var i = _tid()
    if i < Int(lens[unsafe_offset=Int(slot)]):
        terms[unsafe_offset=i] = trapezoid(xs[unsafe_offset=i], xs[unsafe_offset=i + 1], ys[unsafe_offset=i], ys[unsafe_offset=i + 1])


def dev_auc(ctx: DeviceContext, mut xs: DeviceBuffer[DType.uint64], mut ys: DeviceBuffer[DType.uint64],
            mut lens: DeviceBuffer[DType.int64], slot: Int, cap: Int, mut dst: DeviceBuffer[DType.uint64],
            dst_off: Int) raises:
    """dst[dst_off] = the trapezoid area of the curve with lens[slot] segments (causal/uplift.mojo `auc`)."""
    var terms = ctx.enqueue_create_buffer[DType.uint64](max(cap, 1))
    ctx.enqueue_function[k_trap](xs.unsafe_ptr(), ys.unsafe_ptr(), lens.unsafe_ptr(), Int32(slot), terms.unsafe_ptr(),
                                 grid_dim=cf_grid(cap), block_dim=CF_TPB)
    dev_sums(ctx, terms, cap, 1, lens, slot, cap, dst, dst_off)
    _ = terms^


def k_score(areas: WP64, px: WP64, py: WP64, lens: WPI, slot: Int32):
    if _tid() != 0:
        return
    var k = Int(lens[unsafe_offset=Int(slot)])
    areas[unsafe_offset=2] = auc_score(areas[unsafe_offset=0], areas[unsafe_offset=1], px[unsafe_offset=k], py[unsafe_offset=k])


def op_curve(ctx: DeviceContext, mut r: WordReader) raises:
    """[kind, y, u (0: none), t, n, negative, out x (n + 3), out y (n + 3), out count (int64: the points)]."""
    var kind = r.int()
    var y_addr = r.int()
    var u_addr = r.int()
    var t_addr = r.int()
    var n = r.int()
    var negative = r.int() != 0
    var out_x = r.int()
    var out_y = r.int()
    var out_count = r.int()
    var lens = lens_of(ctx, n)
    var y = up64(ctx, y_addr, n)
    var t = up64(ctx, t_addr, n)
    var u = up64(ctx, u_addr, n if u_addr != 0 else 0)
    var xs = ctx.enqueue_create_buffer[DType.uint64](n + 3)
    var ys = ctx.enqueue_create_buffer[DType.uint64](n + 3)
    dev_any_curve(ctx, kind, negative, y, u, t, n, lens, 1, xs, ys)
    var count = List[Int64](length=1, fill=Int64(0))
    downi(ctx, lens, 1, 1, Int(count.unsafe_ptr()))
    var m = Int(count[0]) + 1
    down64(ctx, xs, 0, m, out_x)
    down64(ctx, ys, 0, m, out_y)
    MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=out_count)[unsafe_offset=0] = Int64(m)
    _ = len(count)
    _ = lens^
    _ = y^
    _ = t^
    _ = u^
    _ = xs^
    _ = ys^


def op_score(ctx: DeviceContext, mut r: WordReader) raises:
    """[qini (0 / 1), y, u, t, n, negative, out score (float64 word)]."""
    var qini = r.int() != 0
    var y_addr = r.int()
    var u_addr = r.int()
    var t_addr = r.int()
    var n = r.int()
    var negative = r.int() != 0
    var out_score = r.int()
    var lens = lens_of(ctx, n)
    var y = up64(ctx, y_addr, n)
    var t = up64(ctx, t_addr, n)
    var u = up64(ctx, u_addr, n)
    var ax = ctx.enqueue_create_buffer[DType.uint64](n + 1)
    var ay = ctx.enqueue_create_buffer[DType.uint64](n + 1)
    var px = ctx.enqueue_create_buffer[DType.uint64](n + 3)
    var py = ctx.enqueue_create_buffer[DType.uint64](n + 3)
    var areas = ctx.enqueue_create_buffer[DType.uint64](3)
    dev_any_curve(ctx, DC_QINI if qini else DC_UPLIFT, negative, y, u, t, n, lens, 1, ax, ay)
    dev_any_curve(ctx, DC_PERFECT_QINI if qini else DC_PERFECT_UPLIFT, negative, y, u, t, n, lens, 2, px, py)
    dev_auc(ctx, ax, ay, lens, 1, n + 1, areas, 0)
    dev_auc(ctx, px, py, lens, 2, n + 1, areas, 1)
    ctx.enqueue_function[k_score](areas.unsafe_ptr(), px.unsafe_ptr(), py.unsafe_ptr(), lens.unsafe_ptr(), Int32(2),
                                  grid_dim=1, block_dim=1)
    ctx.synchronize()
    down64(ctx, areas, 2, 1, out_score)
    _ = lens^
    _ = y^
    _ = t^
    _ = u^
    _ = ax^
    _ = ay^
    _ = px^
    _ = py^
    _ = areas^


# ================================================================ the device column


def run_device(address: Int, count: Int) raises:
    """RUN of a request on the device column (the GPU binding's typed table, causal/native_entry.mojo)."""
    var reader = WordReader(address, count)
    var op = reader.op()
    comptime assert on_session_queue(_CAUSAL_DEVCTX_SLOT), "core/session_queue.mojo lists the slots of core/science_ctx_slots.mojo"
    var ctx = process_ctx[_CAUSAL_DEVCTX_SLOT]()
    if op == DOP_PREDICT:
        op_predict(ctx, reader)
    elif op == DOP_TRIM:
        op_trim(ctx, reader)
    elif op == DOP_OVERLAP:
        op_overlap(ctx, reader)
    elif op == DOP_IPW:
        op_ipw(ctx, reader)
    elif op == DOP_CURVE:
        op_curve(ctx, reader)
    elif op == DOP_SCORE:
        op_score(ctx, reader)
    elif op == DOP_MATCH:
        run_match(ctx, reader)
    elif op == DOP_DR:
        op_dr(ctx, reader)
    elif op == DOP_X_IMPUTE:
        op_x_impute(ctx, reader)
    elif op == DOP_EFFECT:
        op_effect(ctx, reader)
    elif op == DOP_BOOT:
        op_boot(ctx, reader)
    elif op == DOP_EFFECT_MEANS:
        op_effect_means(ctx, reader)
    elif op == DOP_DR_GIVEN:
        op_dr_given(ctx, reader)
    elif op == DOP_X_IMPUTE_GIVEN:
        op_x_impute_given(ctx, reader)
    elif op == DOP_GIVEN_EFFECT:
        op_given_effect(ctx, reader)
    elif op == DOP_GIVEN_BOOT:
        op_given_boot(ctx, reader)
    elif op == DOP_ARM_CODES:
        op_arm_codes(ctx, reader)
    elif op == DOP_ARMS_DESIGN:
        op_arms_design(ctx, reader)
    elif op == DOP_WEIGHTS:
        op_weights(ctx, reader)
    else:
        raise Error("RuntimeError: unknown causal device request " + String(op))
