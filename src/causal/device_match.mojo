# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Nearest-neighbour matching on the device (lane cov-nf-c-gpu-causal, 2026-12-01, the GPU-gap round): the device
column of causal/matching.mojo `nn_match`, step for step, from the bodies of causal/bodies.mojo.

  caliper       the fixed folds of the score and of its squared deviations; one thread forms the caliper word
  pools         the arms' rows (compactions), the controls sorted by (score, row) (core/device_sort64.mojo)
  treated order shuffle: the counter-based stream's keys (core/resample_index_map.mojo `draw_permutation_key`, the
                key derived once per call on the host as the host column derives it) sorted by (key, index)
  replace       one thread per treated row: `nearest_body` over all controls
  no replace    ROUNDS (causal/matching.mojo THE ROUNDS): one thread per treated row proposes (`propose_row`), two
                sorts order the proposals by (control, distance, visit position), one thread per proposal accepts
                (`accept_row`). The driver loop runs rounds in batches of MATCH_ROUND_BATCH launches and reads one
                word (the last round's proposal count) per batch: a round with no proposal ends the matching, and
                the rounds after it are no-ops, so the batch size moves no bit.
  emit          integer scans give each treated row its pair offset and matched rank; one thread per treated row
                writes its pairs and effect (`emit_row`); the ATT and its standard error are fixed folds.

Enqueued and synchronized per step; no module state.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_sort64 import device_sort_ids64
from core.resample_index_map import resample_key, draw_permutation_key
from core.d64_words import D64_ZERO, D64_NAN, D64_INF, dmul, ddiv, dfrom_int
from causal.bodies import (
    WP64, WPI, WPB, WPU, nearest_body, propose_row, control_key, accept_row, emit_row, sq_dev, sqrt_canon,
)
from causal.device_fold import cf_grid, CF_TPB, dev_sums, dev_iscan
from causal.request import WordReader

#: Rounds enqueued between two reads of the proposal count (the count of the batch's last round).
comptime MATCH_ROUND_BATCH = 16
#: The family's kind byte of the match order (causal/folds.mojo CAUSAL_KIND_MATCH_ORDER).
comptime _KIND_MATCH_ORDER: UInt64 = 0xCF02


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def _up64(ctx: DeviceContext, addr: Int, n: Int) raises -> DeviceBuffer[DType.uint64]:
    var buf = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    if n > 0:
        var view = buf.create_sub_buffer[DType.uint64](0, n)  # held in a var before the copy (AGENTS.md part 6)
        ctx.enqueue_copy(dst_buf=view, src_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr))
        ctx.synchronize()
        _ = view^
    return buf^


def _downi(ctx: DeviceContext, buf: DeviceBuffer[DType.int64], offset: Int, n: Int, addr: Int) raises:
    if n <= 0:
        return
    var view = buf.create_sub_buffer[DType.int64](offset, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


def _down64(ctx: DeviceContext, buf: DeviceBuffer[DType.uint64], offset: Int, n: Int, addr: Int) raises:
    if n <= 0:
        return
    var view = buf.create_sub_buffer[DType.uint64](offset, n)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr), src_buf=view)
    ctx.synchronize()
    _ = view^


# ---------------------------------------------------------------- kernels


def km_sq(score: WP64, n: Int32, st: WP64, sq: WP64):
    """sq[i] = (score_i - mean)^2, mean = st[0] / n."""
    var i = _tid()
    if i < Int(n):
        sq[unsafe_offset=i] = sq_dev(score[unsafe_offset=i], ddiv(st[unsafe_offset=0], dfrom_int(Int(n))))


def km_caliper(st: WP64, n: Int32, has: Int32, sd_mult: WP64):
    """st[2] = caliper_sd * sqrt(st[1] / n), or +inf without a caliper."""
    if _tid() != 0:
        return
    if Int(has) == 0:
        st[unsafe_offset=2] = D64_INF
        return
    st[unsafe_offset=2] = dmul(sd_mult[unsafe_offset=0], sqrt_canon(ddiv(st[unsafe_offset=1], dfrom_int(Int(n)))))


def km_flags(t: WP64, n: Int32, want_treated: Int32, flags: WPI):
    var i = _tid()
    if i >= Int(n):
        return
    var tv = t[unsafe_offset=i]
    var is_treated = tv == UInt64(0x3FF0000000000000)  # the treatment is admitted as 0 or 1 words exactly
    var hit = is_treated if Int(want_treated) != 0 else (not is_treated)
    flags[unsafe_offset=i] = Int64(1) if hit else Int64(0)


def km_scatter(flags: WPI, ex: WPI, n: Int32, rows: WPI):
    var i = _tid()
    if i < Int(n) and flags[unsafe_offset=i] != Int64(0):
        rows[unsafe_offset=Int(ex[unsafe_offset=i])] = Int64(i)


def km_gather_scores(score: WP64, ctrl: WPI, lens: WPI, keys: WP64):
    var j = _tid()
    if j < Int(lens[unsafe_offset=1]):
        keys[unsafe_offset=j] = score[unsafe_offset=Int(ctrl[unsafe_offset=j])]


def km_sorted(keys: WP64, ids: WPU, ctrl: WPI, lens: WPI, s: WP64, srow: WPI):
    var j = _tid()
    if j < Int(lens[unsafe_offset=1]):
        s[unsafe_offset=j] = keys[unsafe_offset=Int(ids[unsafe_offset=j])]
        srow[unsafe_offset=j] = ctrl[unsafe_offset=Int(ids[unsafe_offset=j])]


def km_order_keys(key_hi: UInt32, key_lo: UInt32, lens: WPI, keys: WP64):
    """Treated position i's stream key: the top 52 bits of the Philox draw as an exact float64 word."""
    var i = _tid()
    if i >= Int(lens[unsafe_offset=2]):
        return
    var key = (UInt64(key_hi) << 32) | UInt64(key_lo)
    keys[unsafe_offset=i] = dfrom_int(Int(draw_permutation_key(key, 0, i) >> UInt64(12)))


def km_visit(trt: WPI, perm: WPU, shuffle: Int32, lens: WPI, visit: WPI):
    var r = _tid()
    if r >= Int(lens[unsafe_offset=2]):
        return
    visit[unsafe_offset=r] = trt[unsafe_offset=Int(perm[unsafe_offset=r])] if Int(shuffle) != 0 else trt[unsafe_offset=r]


def km_replace(score: WP64, visit: WPI, s: WP64, srow: WPI, lens: WPI, ratio: Int32, st: WP64, taken: WPB,
               counts: WPI, picks: WPI, dists: WP64):
    var r = _tid()
    if r >= Int(lens[unsafe_offset=2]):
        return
    var q = Int(ratio)
    counts[unsafe_offset=r] = Int64(nearest_body(score[unsafe_offset=Int(visit[unsafe_offset=r])], s, srow, Int(lens[unsafe_offset=1]), q, st[unsafe_offset=2], taken, False,
                                   picks.unsafe_offset(r * q), dists.unsafe_offset(r * q)))


def km_init(lens: WPI, counts: WPI, active: WPI, taken: WPB):
    var r = _tid()
    if r < Int(lens[unsafe_offset=2]):
        counts[unsafe_offset=r] = Int64(0)
        active[unsafe_offset=r] = Int64(1)
    if r < Int(lens[unsafe_offset=1]):
        taken[unsafe_offset=r] = UInt8(0)


def km_propose(score: WP64, visit: WPI, s: WP64, srow: WPI, lens: WPI, st: WP64, taken: WPB, active: WPI,
               prop_pos: WPI, prop_dist: WP64, proposed: WPI):
    var r = _tid()
    if r >= Int(lens[unsafe_offset=2]):
        return
    propose_row(r, score[unsafe_offset=Int(visit[unsafe_offset=r])], s, srow, Int(lens[unsafe_offset=1]), st[unsafe_offset=2], taken, active, prop_pos, prop_dist)
    proposed[unsafe_offset=r] = Int64(1) if prop_pos[unsafe_offset=r] >= Int64(0) else Int64(0)


def km_ctrl_keys(prop_pos: WPI, ids1: WPU, lens: WPI, keys: WP64):
    var q = _tid()
    if q < Int(lens[unsafe_offset=2]):
        keys[unsafe_offset=q] = control_key(prop_pos, ids1, q, Int(lens[unsafe_offset=1]))


def km_accept(ids1: WPU, ids2: WPU, prop_pos: WPI, prop_dist: WP64, lens: WPI, ratio: Int32, counts: WPI,
              active: WPI, taken: WPB, picks: WPI, dists: WP64):
    var q2 = _tid()
    if q2 < Int(lens[unsafe_offset=2]):
        accept_row(q2, ids1, ids2, prop_pos, prop_dist, Int(ratio), counts, active, taken, picks, dists)


def km_matched_flags(counts: WPI, lens: WPI, flags: WPI):
    var r = _tid()
    if r < Int(lens[unsafe_offset=2]):
        flags[unsafe_offset=r] = Int64(1) if counts[unsafe_offset=r] > Int64(0) else Int64(0)


def km_emit(lens: WPI, counts: WPI, picks: WPI, ratio: Int32, srow: WPI, visit: WPI, starts: WPI, mstart: WPI,
            y: WP64, has_y: Int32, out_t: WPI, out_c: WPI, yeff: WP64):
    var r = _tid()
    if r < Int(lens[unsafe_offset=2]):
        emit_row(r, counts, picks, Int(ratio), srow, visit, starts, mstart, y, Int(has_y) != 0, out_t, out_c, yeff)


def km_att_sq(yeff: WP64, lens: WPI, st: WP64, sq: WP64):
    """st[3] holds the fold of the effects; sq[i] = (effect_i - ATT)^2 over the lens[5] matched rows."""
    var i = _tid()
    var m = Int(lens[unsafe_offset=5])
    if i < m:
        sq[unsafe_offset=i] = sq_dev(yeff[unsafe_offset=i], ddiv(st[unsafe_offset=3], dfrom_int(m)))


def km_att_final(lens: WPI, st: WP64):
    """st[5] = ATT, st[6] = its standard error (NaN words without a matched row; the error NaN for one)."""
    if _tid() != 0:
        return
    var m = Int(lens[unsafe_offset=5])
    if m == 0:
        st[unsafe_offset=5] = D64_NAN
        st[unsafe_offset=6] = D64_NAN
        return
    st[unsafe_offset=5] = ddiv(st[unsafe_offset=3], dfrom_int(m))
    st[unsafe_offset=6] = D64_NAN
    if m > 1:
        st[unsafe_offset=6] = sqrt_canon(ddiv(ddiv(st[unsafe_offset=4], dfrom_int(m - 1)), dfrom_int(m)))


# ---------------------------------------------------------------- the device column


def run_match(ctx: DeviceContext, mut r: WordReader) raises:
    """[score, t, n, n1, has caliper, caliper_sd word, replace, ratio, shuffle, seed, y (0: none), out treated
    (int64 n1 ratio), out control (int64 n1 ratio), out scalars (int64 6: pairs, matched, caliper word, ATT word,
    standard error word, pad)].

    lens slots: 0 n, 1 controls, 2 treated, 3 pairs, 4 last round's proposals, 5 matched rows."""
    var score_addr = r.int()
    var t_addr = r.int()
    var n = r.int()
    var n1 = r.int()
    var has_caliper = r.int() != 0
    var cal_sd = r.word()
    var replace = r.int() != 0
    var ratio = r.int()
    var shuffle = r.int() != 0
    var seed = UInt64(r.int())
    var y_addr = r.int()
    var out_t = r.int()
    var out_c = r.int()
    var out_sc = r.int()
    var has_y = y_addr != 0
    var nc_cap = n
    var lens_host = List[Int64](length=8, fill=Int64(0))
    lens_host[0] = Int64(n)
    var lens = ctx.enqueue_create_buffer[DType.int64](8)
    ctx.enqueue_copy(dst_buf=lens, src_ptr=MutPointer[Int64, MutUntrackedOrigin](
        unsafe_from_address=Int(lens_host.unsafe_ptr())))
    ctx.synchronize()
    var score = _up64(ctx, score_addr, n)
    var t = _up64(ctx, t_addr, n)
    var y = _up64(ctx, y_addr, n if has_y else 0)
    var mult_host = List[UInt64](length=1, fill=cal_sd)
    var mult = _up64(ctx, Int(mult_host.unsafe_ptr()), 1)
    # the caliper (st: [0] fold of the score, [1] fold of the squared deviations, [2] caliper, [3] fold of the
    # effects, [4] fold of their squared deviations, [5] ATT, [6] its standard error)
    var st = ctx.enqueue_create_buffer[DType.uint64](8)
    var sq = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    if has_caliper:
        dev_sums(ctx, score, n, 1, lens, 0, n, st, 0)
        ctx.enqueue_function[km_sq](score.unsafe_ptr(), Int32(n), st.unsafe_ptr(), sq.unsafe_ptr(),
                                    grid_dim=cf_grid(n), block_dim=CF_TPB)
        dev_sums(ctx, sq, n, 1, lens, 0, n, st, 1)
    ctx.enqueue_function[km_caliper](st.unsafe_ptr(), Int32(n), Int32(1 if has_caliper else 0), mult.unsafe_ptr(),
                                     grid_dim=1, block_dim=1)
    # the pools
    var flags = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    var ex = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    var ctrl = ctx.enqueue_create_buffer[DType.int64](max(n, 1))
    var trt = ctx.enqueue_create_buffer[DType.int64](max(n1, 1))
    for arm in range(2):  # driver-loop: over the two arms (controls, then treated)
        ctx.enqueue_function[km_flags](t.unsafe_ptr(), Int32(n), Int32(arm), flags.unsafe_ptr(),
                                       grid_dim=cf_grid(n), block_dim=CF_TPB)
        dev_iscan(ctx, flags, lens, 0, n, ex, 1 + arm)
        if arm == 0:
            ctx.enqueue_function[km_scatter](flags.unsafe_ptr(), ex.unsafe_ptr(), Int32(n), ctrl.unsafe_ptr(),
                                             grid_dim=cf_grid(n), block_dim=CF_TPB)
        else:
            ctx.enqueue_function[km_scatter](flags.unsafe_ptr(), ex.unsafe_ptr(), Int32(n), trt.unsafe_ptr(),
                                             grid_dim=cf_grid(n), block_dim=CF_TPB)
        ctx.synchronize()
    var nc = n - n1
    var keys = ctx.enqueue_create_buffer[DType.uint64](max(nc, 1))
    var ids = ctx.enqueue_create_buffer[DType.uint32](max(nc, 1))
    var s = ctx.enqueue_create_buffer[DType.uint64](max(nc, 1))
    var srow = ctx.enqueue_create_buffer[DType.int64](max(nc, 1))
    ctx.enqueue_function[km_gather_scores](score.unsafe_ptr(), ctrl.unsafe_ptr(), lens.unsafe_ptr(), keys.unsafe_ptr(),
                                           grid_dim=cf_grid(nc), block_dim=CF_TPB)
    device_sort_ids64(ctx, keys, nc, ids)
    ctx.enqueue_function[km_sorted](keys.unsafe_ptr(), ids.unsafe_ptr(), ctrl.unsafe_ptr(), lens.unsafe_ptr(),
                                    s.unsafe_ptr(), srow.unsafe_ptr(), grid_dim=cf_grid(nc), block_dim=CF_TPB)
    # the treated order
    var tkeys = ctx.enqueue_create_buffer[DType.uint64](max(n1, 1))
    var perm = ctx.enqueue_create_buffer[DType.uint32](max(n1, 1))
    var visit = ctx.enqueue_create_buffer[DType.int64](max(n1, 1))
    if shuffle:
        var key = resample_key(seed, _KIND_MATCH_ORDER)  # host only, once per call (as the host column)
        ctx.enqueue_function[km_order_keys](UInt32(key >> 32), UInt32(key & UInt64(0xFFFFFFFF)),
                                            lens.unsafe_ptr(), tkeys.unsafe_ptr(), grid_dim=cf_grid(n1),
                                            block_dim=CF_TPB)
        device_sort_ids64(ctx, tkeys, n1, perm)
    ctx.enqueue_function[km_visit](trt.unsafe_ptr(), perm.unsafe_ptr(), Int32(1 if shuffle else 0), lens.unsafe_ptr(),
                                   visit.unsafe_ptr(), grid_dim=cf_grid(n1), block_dim=CF_TPB)
    # the matching
    var counts = ctx.enqueue_create_buffer[DType.int64](max(n1, 1))
    var active = ctx.enqueue_create_buffer[DType.int64](max(n1, 1))
    var taken = ctx.enqueue_create_buffer[DType.uint8](max(nc, 1))
    var picks = ctx.enqueue_create_buffer[DType.int64](max(n1 * ratio, 1))
    var dists = ctx.enqueue_create_buffer[DType.uint64](max(n1 * ratio, 1))
    ctx.enqueue_function[km_init](lens.unsafe_ptr(), counts.unsafe_ptr(), active.unsafe_ptr(), taken.unsafe_ptr(),
                                  grid_dim=cf_grid(max(n1, nc)), block_dim=CF_TPB)
    if replace:
        ctx.enqueue_function[km_replace](score.unsafe_ptr(), visit.unsafe_ptr(), s.unsafe_ptr(), srow.unsafe_ptr(),
                                         lens.unsafe_ptr(), Int32(ratio), st.unsafe_ptr(), taken.unsafe_ptr(),
                                         counts.unsafe_ptr(), picks.unsafe_ptr(), dists.unsafe_ptr(),
                                         grid_dim=cf_grid(n1), block_dim=CF_TPB)
        ctx.synchronize()
    else:
        var prop_pos = ctx.enqueue_create_buffer[DType.int64](max(n1, 1))
        var prop_dist = ctx.enqueue_create_buffer[DType.uint64](max(n1, 1))
        var proposed = ctx.enqueue_create_buffer[DType.int64](max(n1, 1))
        var pex = ctx.enqueue_create_buffer[DType.int64](max(n1, 1))
        var ids1 = ctx.enqueue_create_buffer[DType.uint32](max(n1, 1))
        var ids2 = ctx.enqueue_create_buffer[DType.uint32](max(n1, 1))
        var ckeys = ctx.enqueue_create_buffer[DType.uint64](max(n1, 1))
        var last = List[Int64](length=1, fill=Int64(1))
        while last[0] > 0:  # driver-loop: over batches of matching rounds (one count word read per batch)
            for _round in range(MATCH_ROUND_BATCH):  # driver-loop: over the batch's rounds (launches only)
                ctx.enqueue_function[km_propose](score.unsafe_ptr(), visit.unsafe_ptr(), s.unsafe_ptr(),
                                                 srow.unsafe_ptr(), lens.unsafe_ptr(), st.unsafe_ptr(),
                                                 taken.unsafe_ptr(), active.unsafe_ptr(), prop_pos.unsafe_ptr(),
                                                 prop_dist.unsafe_ptr(), proposed.unsafe_ptr(),
                                                 grid_dim=cf_grid(n1), block_dim=CF_TPB)
                dev_iscan(ctx, proposed, lens, 2, n1, pex, 4)
                device_sort_ids64(ctx, prop_dist, n1, ids1)
                ctx.enqueue_function[km_ctrl_keys](prop_pos.unsafe_ptr(), ids1.unsafe_ptr(), lens.unsafe_ptr(),
                                                   ckeys.unsafe_ptr(), grid_dim=cf_grid(n1), block_dim=CF_TPB)
                device_sort_ids64(ctx, ckeys, n1, ids2)
                ctx.enqueue_function[km_accept](ids1.unsafe_ptr(), ids2.unsafe_ptr(), prop_pos.unsafe_ptr(),
                                                prop_dist.unsafe_ptr(), lens.unsafe_ptr(), Int32(ratio),
                                                counts.unsafe_ptr(), active.unsafe_ptr(), taken.unsafe_ptr(),
                                                picks.unsafe_ptr(), dists.unsafe_ptr(), grid_dim=cf_grid(n1),
                                                block_dim=CF_TPB)
            _downi(ctx, lens, 4, 1, Int(last.unsafe_ptr()))
        _ = prop_pos^
        _ = prop_dist^
        _ = proposed^
        _ = pex^
        _ = ids1^
        _ = ids2^
        _ = ckeys^
        _ = len(last)
    # the pairs, the matched rows and the effect on the treated
    var starts = ctx.enqueue_create_buffer[DType.int64](max(n1, 1))
    var mflags = ctx.enqueue_create_buffer[DType.int64](max(n1, 1))
    var mstart = ctx.enqueue_create_buffer[DType.int64](max(n1, 1))
    dev_iscan(ctx, counts, lens, 2, n1, starts, 3)
    ctx.enqueue_function[km_matched_flags](counts.unsafe_ptr(), lens.unsafe_ptr(), mflags.unsafe_ptr(),
                                           grid_dim=cf_grid(n1), block_dim=CF_TPB)
    dev_iscan(ctx, mflags, lens, 2, n1, mstart, 5)
    var pt = ctx.enqueue_create_buffer[DType.int64](max(n1 * ratio, 1))
    var pc = ctx.enqueue_create_buffer[DType.int64](max(n1 * ratio, 1))
    var yeff = ctx.enqueue_create_buffer[DType.uint64](max(n1, 1))
    ctx.enqueue_function[km_emit](lens.unsafe_ptr(), counts.unsafe_ptr(), picks.unsafe_ptr(), Int32(ratio),
                                  srow.unsafe_ptr(), visit.unsafe_ptr(), starts.unsafe_ptr(), mstart.unsafe_ptr(),
                                  y.unsafe_ptr(), Int32(1 if has_y else 0), pt.unsafe_ptr(), pc.unsafe_ptr(),
                                  yeff.unsafe_ptr(), grid_dim=cf_grid(n1), block_dim=CF_TPB)
    if has_y:
        dev_sums(ctx, yeff, n1, 1, lens, 5, n1, st, 3)
        ctx.enqueue_function[km_att_sq](yeff.unsafe_ptr(), lens.unsafe_ptr(), st.unsafe_ptr(), sq.unsafe_ptr(),
                                        grid_dim=cf_grid(n1), block_dim=CF_TPB)
        dev_sums(ctx, sq, n1, 1, lens, 5, n1, st, 4)
        ctx.enqueue_function[km_att_final](lens.unsafe_ptr(), st.unsafe_ptr(), grid_dim=1, block_dim=1)
    ctx.synchronize()
    var counts_host = List[Int64](length=8, fill=Int64(0))
    _downi(ctx, lens, 0, 8, Int(counts_host.unsafe_ptr()))
    var pairs = Int(counts_host[3])
    _downi(ctx, pt, 0, pairs, out_t)
    _downi(ctx, pc, 0, pairs, out_c)
    var sc = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=out_sc)
    sc[unsafe_offset=0] = counts_host[3]
    sc[unsafe_offset=1] = counts_host[5]
    _down64(ctx, st, 2, 1, out_sc + 16)
    if has_y:
        _down64(ctx, st, 5, 2, out_sc + 24)
    _ = len(lens_host)
    _ = len(mult_host)
    _ = len(counts_host)
    _ = lens^
    _ = score^
    _ = t^
    _ = y^
    _ = mult^
    _ = st^
    _ = sq^
    _ = flags^
    _ = ex^
    _ = ctrl^
    _ = trt^
    _ = keys^
    _ = ids^
    _ = s^
    _ = srow^
    _ = tkeys^
    _ = perm^
    _ = visit^
    _ = counts^
    _ = active^
    _ = taken^
    _ = picks^
    _ = dists^
    _ = starts^
    _ = mflags^
    _ = mstart^
    _ = pt^
    _ = pc^
    _ = yeff^
