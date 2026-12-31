# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""LogisticRegressionCV wholly on the device (lane/neural-pass127,
2026-10-02: the row passes; cgr-linear: the folds, rows and scores; lane
cgr4-device-optim, 2026-10-03: the minimizer and the driver).

`logcv_fit_device` runs `logcv_fit`'s schedule (x_linear/logcv.mojo) with
every value on the device:
  * the objective `LcvObjective` (an `LbObjective`): the rows' terms
    (`logcv_map_row`, a thread per training row), every (block, cell)
    partial (`logcv_part_rows`), the partials folded per cell in block
    order (`fold_parts`), then one block finishing (`logcv_finish_t`: the
    scale, the penalty in the vfold order, the loss);
  * the minimizer x_linear/lbfgs_device.mojo (warm starts across Cs are
    the device theta carried over; a fold starts from zeros);
  * the held-out accuracy, float64, into the device score table
    (`lcv_hit_row` a thread a row, a thread a leaf, the leaves folded);
  * elastic-net ratios (ip[10], lane w999): a path of Cs per fold and
    ratio, each from zeros, by the minimizer's OWL-QN when one is above 0;
  * the fold's training rows compacted on the grid (block counts, a block
    scan, the writes); the count comes home, a scalar per fold;
  * the best C (`lcv_best_kernel`: the sums over the folds and the first best, the
    host column's statements) and the result words.
The StratifiedKFold ids are built on the grid from the labels
(`lcv_fold_ids_device`). Per line-search trial two flag words come home,
per fold one count, and the result once. The host column runs `logcv_fit`:
the same statements on the same rows in the same order: the same words.
"""
from core.fold_x_device import fold_x_fill, fold_x_fill_i32, fold_x_store_into
from x_linear.logcv import lcv_caller_folds, LCV_IP_SEED, LCV_IP_SOLVER, LCV_ROLES_AFTER, lcv_solver_word
from x_linear.logcv_newton import lcv_newton_device, lcv_newton_rows
from x_linear.cv_roles import cv_train
from max.gpu import block_idx, block_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from x_decomp.ops import FP, IP, ld, st, ldi, i2f
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from x_linear.scan import SC_NT, _sc_block_excl
from x_linear.team import team_at
from x_linear.tops import fold_blocks, fold_parts
from x_linear.finite_device import XLIN_IDN_DEV_FINITE, xlin_finite_device
from x_linear.witness import Witness, witness_end, WITNESS_TRIES
from x_linear.vfold import vscratch
from x_linear.lbfgs_device import (
    LbObjective, lbfgs_device, lbd_words, lbd_th, lbd_witness_words, LBD_TPB, lbd_live,
    LBD_LAM_WORDS, lbd_lam, lbd_owl_words,  # an elastic-net ratio above 0 (lane w999)
)
from core.d64_words import D64_ZERO, dadd, dlt
from x_linear.logcv import (
    LCV_INTERCEPT_PENALIZED, logcv_map_row, logcv_part_rows, logcv_finish_t, logcv_finish_l1_t, lcv_scaling_at,
    lcv_fold_table, lcv_fold_of, lcv_hit_row, lcv_score_leaf, lcv_score_word,
)
from x_linear.ridgecv import kf_leaves_fold
from x_metrics.tail import ld64, st64
from x_metrics.wsum import wsum_blocks

comptime LCV_TPB = 256


def _blocks(count: Int) -> Int:
    return max((count + LCV_TPB - 1) // LCV_TPB, 1)


def lcv_map_kernel(x: FP, y: FP, n: Int32, d: Int32, kp: Int32, fi: Int32, sw: Int32, th: FP, ix: IP,
                   cnt: Int32, fold: Int32, rows: FP, wf: IP, woff: Int32, nonce: Int32, halt: FP, gated: Int32):
    var q = Int(block_idx.x) * LCV_TPB + Int(thread_idx.x)
    if q < Int(cnt) and lbd_live(halt, gated):
        var i = Int(ix.unsafe_load(q)) if Int(fold) >= 0 else q
        logcv_map_row(i, x, y, Int(n), Int(d), Int(kp), fi != 0, sw != 0, th, 0, rows)
    witness_end(wf, woff, nonce)

def lcv_part_kernel(x: FP, y: FP, n: Int32, d: Int32, kp: Int32, fi: Int32, sw: Int32, fold: Int32, ix: IP,
                    cnt: Int32, rows: FP, scr: FP, nbk: Int32, wf: IP, woff: Int32, nonce: Int32, halt: FP,
                    gated: Int32):
    var q = Int(block_idx.x) * LCV_TPB + Int(thread_idx.x)
    var p = Int(kp) * (Int(d) + 1)
    var nb = Int(nbk)
    if q < (p + 2) * nb and lbd_live(halt, gated):
        var bk = q // (p + 2)
        var o = q - bk * (p + 2)
        st(scr, o * nb + bk, logcv_part_rows(o, x, y, Int(n), Int(d), Int(kp), fi != 0, sw != 0, Int(fold), ix,
                                             Int(cnt), bk, rows))
    witness_end(wf, woff, nonce)

def lcv_fold_kernel(scr: FP, nbk: Int32, p: Int32, g: FP, sums: FP, wf: IP, woff: Int32, nonce: Int32,
                    halt: FP, gated: Int32):
    var o = Int(block_idx.x) * LCV_TPB + Int(thread_idx.x)
    var pp = Int(p)
    if o < pp + 2 and lbd_live(halt, gated):
        var v = fold_parts(scr, o * Int(nbk), Int(nbk))
        if o < pp:
            st(g, o, v)
        else:
            st(sums, o - pp, v)
    witness_end(wf, woff, nonce)

def lcv_hit_kernel(x: FP, y: FP, n: Int32, d: Int32, kpp: Int32, fi: Int32, sw: Int32, th: FP, f: Int32, hit: FP,
                   wf: IP, woff: Int32, nonce: Int32):
    var i = Int(block_idx.x) * LCV_TPB + Int(thread_idx.x)
    if i < Int(n):
        lcv_hit_row(i, x, y, Int(n), Int(d), Int(kpp), fi != 0, th, 0, Int(f), sw != 0, hit)
    witness_end(wf, woff, nonce)

# ------------------------------------------------ StratifiedKFold ids (cgr-linear)
def lcv_class_count_kernel(y: FP, n: Int32, nk: Int32, bc: IP, bf: IP, wf: IP, woff: Int32, nonce: Int32):
    """Block b: each class's count and first row among its LCV_TPB rows."""
    var nn = Int(n)
    var nbk = _blocks(nn)
    var b = Int(block_idx.x)
    var lo = b * LCV_TPB
    var hi = min(lo + LCV_TPB, nn)
    for c in range(Int(thread_idx.x), Int(nk), LCV_TPB):
        var cnt = 0
        var fst = nn
        for i in range(lo, hi):
            if Int(ld(y, i)) == c:
                if cnt == 0:
                    fst = i
                cnt += 1
        bc.unsafe_store(c * nbk + b, Int32(cnt))
        bf.unsafe_store(c * nbk + b, Int32(fst))
    witness_end(wf, woff, nonce)


def lcv_class_scan_kernel(bc: IP, bf: IP, nbk: Int32, counts: IP, first: IP, wf: IP, woff: Int32, nonce: Int32):
    """Block c: class c's block counts to exclusive offsets (a block scan),
    its total and its first row."""
    var part = stack_allocation[SC_NT, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var c = Int(block_idx.x)
    var nb = Int(nbk)
    var tid = Int(thread_idx.x)
    var total = _sc_block_excl(bc, bc, c * nb, nb, Int32(0), part)
    var mn = Int32(0x7FFFFFFF)
    for b in range(tid, nb, SC_NT):
        mn = min(mn, bf.unsafe_load(c * nb + b))
    part[unsafe_offset=tid] = mn
    barrier()
    var h = SC_NT // 2
    while h > 0:
        if tid < h:
            part[unsafe_offset=tid] = min(part[unsafe_offset=tid], part[unsafe_offset=tid + h])
        barrier()
        h //= 2
    if tid == 0:
        counts.unsafe_store(c, total)
        first.unsafe_store(c, part[unsafe_offset=0])
    witness_end(wf, woff, nonce)


def lcv_fold_table_kernel(counts: IP, first: IP, nk: Int32, k: Int32, order: IP, table: IP,
                          wf: IP, woff: Int32, nonce: Int32):
    """One thread: the K x k fold table (`lcv_fold_table`)."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        lcv_fold_table(counts, first, Int(nk), Int(k), order, table)
    witness_end(wf, woff, nonce)


def lcv_fold_id_kernel(y: FP, n: Int32, k: Int32, bc: IP, table: IP, wf: IP, woff: Int32, nonce: Int32):
    """Thread per row: its rank in its class (the class's block offset plus
    the earlier rows of its block), then its fold into y[n + i]."""
    var nn = Int(n)
    var i = Int(block_idx.x) * LCV_TPB + Int(thread_idx.x)
    if i < nn:
        var nbk = _blocks(nn)
        var c = Int(ld(y, i))
        var b = i // LCV_TPB
        var r = Int(bc.unsafe_load(c * nbk + b))
        for j in range(b * LCV_TPB, i):
            if Int(ld(y, j)) == c:
                r += 1
        st(y, nn + i, i2f(lcv_fold_of(table, c, Int(k), r)))
    witness_end(wf, woff, nonce)


def lcv_fold_ids_device(var ctx: DeviceContext, y: FP, n: Int, nk: Int, k: Int) raises:
    """The fold ids into the device labels' y[n, 2n) (classes 0..nk-1, k folds)."""
    var nbk = _blocks(n)
    var dbc = ctx.enqueue_create_buffer[DType.int32](max(nk * nbk, 1))
    var dbf = ctx.enqueue_create_buffer[DType.int32](max(nk * nbk, 1))
    var dcn = ctx.enqueue_create_buffer[DType.int32](max(nk, 1))
    var dfs = ctx.enqueue_create_buffer[DType.int32](max(nk, 1))
    var dord = ctx.enqueue_create_buffer[DType.int32](max(nk, 1))
    var dtab = ctx.enqueue_create_buffer[DType.int32](max(nk * (k + 1), 1))
    var wit = Witness(ctx, 2 * nbk + nk + 2)
    var tries = 0
    while True:
        var nonce = wit.begin()
        var wo = 0
        ctx.enqueue_function[lcv_class_count_kernel](
            y, Int32(n), Int32(nk), dbc.unsafe_ptr(), dbf.unsafe_ptr(), wit.p(), Int32(wo), nonce,
            grid_dim=nbk, block_dim=LCV_TPB,
        )
        wo += nbk
        ctx.enqueue_function[lcv_class_scan_kernel](
            dbc.unsafe_ptr(), dbf.unsafe_ptr(), Int32(nbk), dcn.unsafe_ptr(), dfs.unsafe_ptr(), wit.p(), Int32(wo), nonce,
            grid_dim=nk, block_dim=SC_NT,
        )
        wo += nk
        ctx.enqueue_function[lcv_fold_table_kernel](
            dcn.unsafe_ptr(), dfs.unsafe_ptr(), Int32(nk), Int32(k), dord.unsafe_ptr(), dtab.unsafe_ptr(),
            wit.p(), Int32(wo), nonce, grid_dim=1, block_dim=1,
        )
        wo += 1
        ctx.enqueue_function[lcv_fold_id_kernel](
            y, Int32(n), Int32(k), dbc.unsafe_ptr(), dtab.unsafe_ptr(), wit.p(), Int32(wo), nonce,
            grid_dim=nbk, block_dim=LCV_TPB,
        )
        wo += nbk
        if wit.ok(ctx, wo, "LogisticRegressionCV folds"):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()
    ctx.synchronize()
    _ = dbc^
    _ = dbf^
    _ = dcn^
    _ = dfs^
    _ = dord^
    _ = dtab^
    _ = wit^


def lcv_codes_labels_kernel(codes: IP, n: Int32, y: FP):
    """Thread per row: the int32 class code as the fold body's float32 label."""
    var i = Int(block_idx.x) * LCV_TPB + Int(thread_idx.x)
    if i < Int(n):
        st(y, i, i2f(Int(ldi(codes, i))))


def lcv_fold_ints_kernel(y: FP, n: Int32, ids: IP):
    """Thread per row: its fold as an int32 word."""
    var i = Int(block_idx.x) * LCV_TPB + Int(thread_idx.x)
    if i < Int(n):
        ids.unsafe_store(i, Int32(Int(ld(y, Int(n) + i))))


def lcv_fold_ids_slot(var ctx: DeviceContext, codes: Int, dst: Int, n: Int, k: Int, folds: Int) raises:
    """XL_OP_FOLD_IDS (lane w1090f): each row's int32 fold (`lcv_fold_ids_device`) into the slot the negative word `dst`
    names, from the int32 class codes at `codes` (a host address, or a slot's word). Waits."""
    var dcodes = ctx.enqueue_create_buffer[DType.int32](n)
    var dy = ctx.enqueue_create_buffer[DType.float32](2 * n)
    var dids = ctx.enqueue_create_buffer[DType.float32](n)  # (four-byte words, the store's type; written as int32)
    fold_x_fill_i32(ctx, dcodes, codes, n)
    ctx.enqueue_function[lcv_codes_labels_kernel](dcodes.unsafe_ptr(), Int32(n), dy.unsafe_ptr(),
                                                  grid_dim=_blocks(n), block_dim=LCV_TPB)
    lcv_fold_ids_device(ctx.copy(), FP(unsafe_from_address=Int(dy.unsafe_ptr())), n, max(k, 2), folds)
    ctx.enqueue_function[lcv_fold_ints_kernel](dy.unsafe_ptr(), Int32(n), dids.unsafe_ptr().unsafe_bitcast[Int32](),
                                               grid_dim=_blocks(n), block_dim=LCV_TPB)
    fold_x_store_into(ctx, dst, dids, n)
    _ = dcodes^
    _ = dy^
    _ = dids^


# ------------------------------------------------ a fold's training rows (cgr-linear)
@always_inline
def _lcv_train(y: FP, n: Int, fold: Int, i: Int) -> Int:
    return 1 if (i < n and cv_train(y.unsafe_offset(n), i, fold, LCV_ROLES_AFTER)) else 0


def lcv_rows_count_kernel(y: FP, n: Int32, fold: Int32, bcnt: IP, wf: IP, woff: Int32, nonce: Int32):
    var tid = Int(thread_idx.x)
    var i = Int(block_idx.x) * LCV_TPB + tid
    var sh = stack_allocation[LCV_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    sh[unsafe_offset=tid] = Int32(_lcv_train(y, Int(n), Int(fold), i))
    barrier()
    if tid == 0:
        var c = Int32(0)
        for u in range(LCV_TPB):
            c += sh[unsafe_offset=u]
        bcnt.unsafe_store(Int(block_idx.x), c)
    witness_end(wf, woff, nonce)


def lcv_rows_scan_kernel(bcnt: IP, nbk: Int32, tot: IP, wf: IP, woff: Int32, nonce: Int32):
    var part = stack_allocation[SC_NT, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var total = _sc_block_excl(bcnt, bcnt, 0, Int(nbk), Int32(0), part)
    if Int(thread_idx.x) == 0:
        tot.unsafe_store(0, total)
    witness_end(wf, woff, nonce)


def lcv_rows_write_kernel(y: FP, n: Int32, fold: Int32, bcnt: IP, ix: IP, wf: IP, woff: Int32, nonce: Int32):
    """The training rows ascending: row i at its block's offset plus the
    training rows before it in the block."""
    var tid = Int(thread_idx.x)
    var i = Int(block_idx.x) * LCV_TPB + tid
    var sh = stack_allocation[LCV_TPB, Scalar[DType.int32], address_space=AddressSpace.SHARED]()
    var f = _lcv_train(y, Int(n), Int(fold), i)
    sh[unsafe_offset=tid] = Int32(f)
    barrier()
    if f != 0:
        var r = Int32(0)
        for u in range(tid):
            r += sh[unsafe_offset=u]
        ix.unsafe_store(Int(bcnt.unsafe_load(Int(block_idx.x)) + r), Int32(i))
    witness_end(wf, woff, nonce)


# ------------------------------------------------ the held-out score (x_linear/logcv.mojo: accuracy_score's body)
def lcv_score_parts_kernel(n: Int32, sw: Int32, hit: FP, sp: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread per leaf of rows: the test rows' two sums."""
    var b = Int(block_idx.x) * LCV_TPB + Int(thread_idx.x)
    if b < wsum_blocks(Int(n)):
        lcv_score_leaf(b, hit, Int(n), sw != 0, sp)
    witness_end(wf, woff, nonce)


def lcv_score_fin_kernel(sp: FP, nb: Int32, res: FP, wf: IP, woff: Int32, nonce: Int32):
    """One thread: the nb leaves' fold, the score (float64, two words)."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        kf_leaves_fold(sp, Int(nb))
        st64(res, 0, lcv_score_word(sp))
    witness_end(wf, woff, nonce)


# TOMBSTONE: MOJOLEARN_CLASSICAL_C13_LOGCV_WEIGHTS (unmeasured opt-in arm; non-owner sites) deleted 2026-11-15 by lane/expdel2-21-linear; code recoverable at e7b27dab14.
# Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C13_LOGCV_WEIGHTS.expdel2-21-linear.patch; record in docs/TOMBSTONES.md.
def lcv_finish_kernel(th: FP, g: FP, f: FP, outs: FP, cs: FP, kp: Int32, d: Int32, sw: Int32, cnt: Int32,
                      parts: FP, scaling: Float32, wf: IP, woff: Int32, nonce: Int32, halt: FP, gated: Int32):
    """One block: `logcv_finish_t` on the folded sums; f[0] by the lead.
    Nothing for a queued unit after the halt (every thread reads the same
    word at entry, as `lbd_step_kernel` does)."""
    var t = team_at(Int(thread_idx.x), Int(block_dim.x), parts, 0, 0, 0)
    if lbd_live(halt, gated):
        var swb = sw != 0
        var fv = logcv_finish_t(t, g, 0, th, 0, Int(kp), Int(d), swb, ld(cs, 0), Int(cnt), ld(outs, 0),
                                ld(outs, 1) if swb else Float32(0), parts, scaling)
        if t.lead():
            st(f, 0, fv)
    witness_end(wf, woff, nonce)


def lcv_finish_l1_kernel(th: FP, g: FP, f: FP, outs: FP, cs: FP, lam: FP, ratio: Float32, kp: Int32, d: Int32, sw: Int32,
                         cnt: Int32, parts: FP, scaling: Float32, wf: IP, woff: Int32, nonce: Int32, halt: FP, gated: Int32):
    """`lcv_finish_kernel` with an elastic-net ratio above 0 (`logcv_finish_l1_t`): the l1 weights into lam[0, 2)."""
    var t = team_at(Int(thread_idx.x), Int(block_dim.x), parts, 0, 0, 0)
    if lbd_live(halt, gated):
        var swb = sw != 0
        var fv = logcv_finish_l1_t(t, g, 0, th, 0, Int(kp), Int(d), swb, ld(cs, 0), Int(cnt), ld(outs, 0),
                                   ld(outs, 1) if swb else Float32(0), parts, ratio, lam, scaling)
        if t.lead():
            st(f, 0, fv)
    witness_end(wf, woff, nonce)

def lcv_theta_kernel(lw: FP, p: Int32, c: Int32):
    """theta[0] = theta[c] (c = 1), or zeros (c < 0): a thread an entry."""
    var j = Int(block_idx.x) * LCV_TPB + Int(thread_idx.x)
    var pp = Int(p)
    if j < pp:
        if Int(c) < 0:
            st(lw, lbd_th(pp, 0) + j, Float32(0))
        elif Int(c) == 1:
            st(lw, lbd_th(pp, 0) + j, ld(lw, lbd_th(pp, 1) + j))


def lcv_path_kernel(lw: FP, p: Int32, c: Int32, paths: FP, off: Int32):
    """coefs_paths_ (lane w520-s1a): the fold's and C's theta (slot c of the L-BFGS words) into paths[off, off + p),
    a thread an entry: a store of the words the fit holds (x_linear/logcv_host.mojo's copy)."""
    var j = Int(block_idx.x) * LCV_TPB + Int(thread_idx.x)
    var pp = Int(p)
    if j < pp:
        st(paths, Int(off) + j, ld(lw, lbd_th(pp, Int(c)) + j))


def lcv_setc_kernel(cs: FP, cvals: FP, ci: Int32):
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        st(cs, 0, ld(cvals, Int(ci)))


def lcv_best_kernel(scores: FP, nf: Int32, nc: Int32, per: Int32, cvals: FP, cs: FP):
    """`logcv_fit`'s choice: each C's sum over the folds (float64, as
    scikit-learn's), the first of equal sums (DEVIATION 5005),
    C_ = Cs[best] into cs[0]. `per` scores a fold, the
    first ratio's nc first. nc x nf scalars: the one thread is the choice,
    not a pass over rows."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        var best = 0
        var bs = D64_ZERO
        var f = Int(nf)
        var c = Int(nc)
        for ci in range(c):
            var acc = D64_ZERO
            for k in range(f):
                acc = dadd(acc, ld64(scores, 2 * (k * Int(per) + ci)))
            if ci == 0 or dlt(bs, acc):
                best = ci
                bs = acc
        st(cs, 0, ld(cvals, best))


def lcv_result_kernel(lw: FP, c: Int32, res: FP, kp: Int32, d: Int32, fi: Int32, cs: FP, iters: Int32,
                      scores: FP, nsc: Int32):
    """res: coef K'*d | intercept K' | C_ | n_iter | the nsc words of the scores."""
    var q = Int(block_idx.x) * LCV_TPB + Int(thread_idx.x)
    var k1 = Int(kp)
    var dd = Int(d)
    var stride = dd + 1
    var p = k1 * stride
    var th = lw.unsafe_offset(lbd_th(p, Int(c)))
    if q < k1 * dd:
        var k = q // dd
        st(res, q, ld(th, k * stride + (q - k * dd)))
    elif q < k1 * dd + k1:
        var k = q - k1 * dd
        st(res, q, ld(th, k * stride + dd) if fi != 0 else Float32(0))
    elif q == k1 * dd + k1:
        st(res, q, ld(cs, 0))
    elif q == k1 * dd + k1 + 1:
        var it = Int(iters)
        st(res, q, i2f(it if it >= 0 else -it))
    elif q < k1 * dd + k1 + 2 + Int(nsc):
        st(res, q, ld(scores, q - (k1 * dd + k1 + 2)))


struct LcvObjective(LbObjective):
    var x: DeviceBuffer[DType.float32]
    var y: DeviceBuffer[DType.float32]
    var rows: DeviceBuffer[DType.float32]
    var scr: DeviceBuffer[DType.float32]
    var outs: DeviceBuffer[DType.float32]
    var parts: DeviceBuffer[DType.float32]
    var cs: DeviceBuffer[DType.float32]
    var ix: DeviceBuffer[DType.int32]
    #: the elastic-net ratio of the current fit, and where one above 0 leaves the l1 weight: `lbd_lam` of the state
    var ratio: Float32
    var lam: DeviceBuffer[DType.float32]
    var n: Int
    var d: Int
    var kp: Int
    var fi: Bool
    #: the penalized intercept's column value, 0: no penalty (`lcv_scaling_at`)
    var scaling: Float32
    var sw: Bool
    var fold: Int
    var cnt: Int
    #: the request's solver (`lcv_solver_word`)
    var solver: Int
    #: with such a solver, the current fold's training rows and their labels, then weights (`lcv_newton_rows`); else a word each
    var kept_x: DeviceBuffer[DType.float32]
    var kept_y: DeviceBuffer[DType.float32]

    def __init__(out self, mut ctx: DeviceContext, x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int, kp: Int,
                 fi: Bool, scaling: Float32, sw: Bool, var lam: DeviceBuffer[DType.float32], solver: Int, folds: Int) raises:
        var p = kp * (d + 1)
        var kept = n if solver != 0 and folds > 0 else 0
        self.kept_x = ctx.enqueue_create_buffer[DType.float32](max(kept * d, 1))
        self.kept_y = ctx.enqueue_create_buffer[DType.float32](max(2 * kept, 1))
        self.x = ctx.enqueue_create_buffer[DType.float32](max(n_x, 1))
        self.y = ctx.enqueue_create_buffer[DType.float32](max(n_y, 1))
        self.rows = ctx.enqueue_create_buffer[DType.float32](max((kp + 1) * n, 1))
        self.scr = ctx.enqueue_create_buffer[DType.float32](max((p + 2) * fold_blocks(n), 1))
        self.outs = ctx.enqueue_create_buffer[DType.float32](2)
        self.parts = ctx.enqueue_create_buffer[DType.float32](vscratch(p) + 16)
        self.cs = ctx.enqueue_create_buffer[DType.float32](2)
        self.ix = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
        self.ratio = 0.0
        self.lam = lam^
        if n_x > 0:
            fold_x_fill(ctx, self.x, Int(x), n_x)  # THE FOLD X WORD (core/fold_x_device.mojo): host X as before, or a fold slot
        if n_y > 0:
            fold_x_fill(ctx, self.y, Int(y), n_y)  # (lane w1090f) host words as before, or the fit's target block in a slot
        self.n = n
        self.d = d
        self.kp = kp
        self.fi = fi
        self.scaling = scaling
        self.sw = sw
        self.fold = -1
        self.cnt = n
        self.solver = solver

    def _p(self) -> Int:
        return self.kp * (self.d + 1)

    def blocks_at(self, cnt: Int) -> Int:
        var p = self._p()
        return _blocks(cnt) + _blocks((p + 2) * fold_blocks(cnt)) + _blocks(p + 2) + 1

    def blocks(self) -> Int:
        return self.blocks_at(self.cnt)

    def enqueue(mut self, mut ctx: DeviceContext, th: FP, g: FP, f: FP, wf: IP, woff: Int, nonce: Int32,
                halt: FP, gated: Int32) raises:
        var n = self.n
        var d = self.d
        var kp = self.kp
        var p = self._p()
        var cnt = self.cnt
        var nbk = fold_blocks(cnt)
        var fi = Int32(1 if self.fi else 0)
        var sw = Int32(1 if self.sw else 0)
        var b1 = _blocks(cnt)
        var b2 = _blocks((p + 2) * nbk)
        var b3 = _blocks(p + 2)
        ctx.enqueue_function[lcv_map_kernel](
            self.x.unsafe_ptr(), self.y.unsafe_ptr(), Int32(n), Int32(d), Int32(kp), fi, sw, th,
            self.ix.unsafe_ptr(), Int32(cnt), Int32(self.fold), self.rows.unsafe_ptr(), wf, Int32(woff), nonce,
            halt, gated, grid_dim=b1, block_dim=LCV_TPB,
        )
        ctx.enqueue_function[lcv_part_kernel](
            self.x.unsafe_ptr(), self.y.unsafe_ptr(), Int32(n), Int32(d), Int32(kp), fi, sw, Int32(self.fold),
            self.ix.unsafe_ptr(), Int32(cnt), self.rows.unsafe_ptr(), self.scr.unsafe_ptr(), Int32(nbk), wf,
            Int32(woff + b1), nonce, halt, gated, grid_dim=b2, block_dim=LCV_TPB,
        )
        ctx.enqueue_function[lcv_fold_kernel](
            self.scr.unsafe_ptr(), Int32(nbk), Int32(p), g, self.outs.unsafe_ptr(), wf, Int32(woff + b1 + b2), nonce,
            halt, gated, grid_dim=b3, block_dim=LCV_TPB,
        )
        if self.ratio > 0:
            ctx.enqueue_function[lcv_finish_l1_kernel](  # small-launch(kp: classes): as lcv_finish_kernel
                th, g, f, self.outs.unsafe_ptr(), self.cs.unsafe_ptr(), self.lam.unsafe_ptr(), self.ratio, Int32(kp),
                Int32(d), sw, Int32(cnt), self.parts.unsafe_ptr(), self.scaling, wf,
                Int32(woff + b1 + b2 + b3), nonce, halt, gated,
                grid_dim=1, block_dim=LBD_TPB,
            )
            return
        ctx.enqueue_function[lcv_finish_kernel](  # small-launch(kp: classes): one block strides the K-prime by d+1 gradient cells and one vfold sum
            th, g, f, self.outs.unsafe_ptr(), self.cs.unsafe_ptr(), Int32(kp), Int32(d), sw, Int32(cnt),
            self.parts.unsafe_ptr(), self.scaling, wf, Int32(woff + b1 + b2 + b3), nonce, halt,
            gated, grid_dim=1, block_dim=LBD_TPB,
        )


def _lcv_rows(mut ctx: DeviceContext, mut obj: LcvObjective, mut wit: Witness, mut bcnt: DeviceBuffer[DType.int32],
              mut tot: DeviceBuffer[DType.int32], fold: Int) raises -> Int:
    """The fold's training rows ascending into obj.ix; the count home."""
    var n = obj.n
    var nbk = _blocks(n)
    var cnt = List[Int32](length=1, fill=Int32(0))
    var tries = 0
    while True:
        var nonce = wit.begin()
        var wf = wit.p()
        ctx.enqueue_function[lcv_rows_count_kernel](
            obj.y.unsafe_ptr(), Int32(n), Int32(fold), bcnt.unsafe_ptr(), wf, Int32(0), nonce,
            grid_dim=nbk, block_dim=LCV_TPB,
        )
        ctx.enqueue_function[lcv_rows_scan_kernel](
            bcnt.unsafe_ptr(), Int32(nbk), tot.unsafe_ptr(), wf, Int32(nbk), nonce, grid_dim=1, block_dim=SC_NT,
        )
        ctx.enqueue_function[lcv_rows_write_kernel](
            obj.y.unsafe_ptr(), Int32(n), Int32(fold), bcnt.unsafe_ptr(), obj.ix.unsafe_ptr(), wf, Int32(nbk + 1),
            nonce, grid_dim=nbk, block_dim=LCV_TPB,
        )
        ctx.enqueue_copy(dst_ptr=cnt.unsafe_ptr(), src_buf=tot)
        if wit.ok(ctx, 2 * nbk + 1, "LogisticRegressionCV rows"):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()
    ctx.synchronize()
    var c = Int(cnt[0])
    _ = cnt^
    return c


def _lcv_score(mut ctx: DeviceContext, mut obj: LcvObjective, mut wit: Witness, lw: FP, c: Int,
               mut hit: DeviceBuffer[DType.float32], mut sp: DeviceBuffer[DType.float32], f: Int, weighted: Bool,
               dst: FP) raises:
    """The held-out accuracy of theta[c] on fold f into dst[0, 2) (device)."""
    var n = obj.n
    var d = obj.d
    var kpp = obj.kp if obj.kp > 1 else 1
    var nb = wsum_blocks(n)
    var g = _blocks(nb)
    var tries = 0
    while True:
        var nonce = wit.begin()
        var wf = wit.p()
        ctx.enqueue_function[lcv_hit_kernel](
            obj.x.unsafe_ptr(), obj.y.unsafe_ptr(), Int32(n), Int32(d), Int32(kpp), Int32(1 if obj.fi else 0),
            Int32(1 if weighted else 0), lw.unsafe_offset(lbd_th(obj._p(), c)), Int32(f), hit.unsafe_ptr(), wf, Int32(0), nonce, grid_dim=_blocks(n),
            block_dim=LCV_TPB,
        )
        ctx.enqueue_function[lcv_score_parts_kernel](
            Int32(n), Int32(1 if weighted else 0), hit.unsafe_ptr(), sp.unsafe_ptr(), wf, Int32(_blocks(n)), nonce, grid_dim=g, block_dim=LCV_TPB,
        )
        ctx.enqueue_function[lcv_score_fin_kernel](
            sp.unsafe_ptr(), Int32(nb), dst, wf, Int32(_blocks(n) + g), nonce, grid_dim=1, block_dim=1,
        )
        if wit.ok(ctx, _blocks(n) + g + 1, "LogisticRegressionCV score"):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()


def _lcv_minimize(mut ctx: DeviceContext, mut obj: LcvObjective, mut wit: Witness, lw: DeviceBuffer[DType.float32],
                  p: Int, max_iter: Int, tol: Float32) raises -> Tuple[Int, Int]:
    """One fit at obj's C and ratio: the plain minimizer for ratio 0, OWL-QN above it (`lbfgs_device`'s answer), or
    Newton's method, 'sag' or 'saga' (`LCV_IP_SOLVER`), whose theta is slot 0's; one compare a fit."""
    if obj.solver != 0:
        var home = List[Float32](length=1, fill=Float32(0))
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=obj.cs.create_sub_buffer[DType.float32](0, 1))
        ctx.synchronize()  # the C of this fit, which the device chose for the last one
        var th = FP(unsafe_from_address=Int(lw.unsafe_ptr()))
        if obj.fold < 0:  # the final fit: every row, where it lies
            return (lcv_newton_device(ctx, obj.x, obj.y, 2 * obj.n, obj.n, obj.d, obj.kp, obj.fi, obj.sw, home[0], obj.ratio,
                                      th, max_iter, tol, obj.solver), 0)
        return (lcv_newton_device(ctx, obj.kept_x, obj.kept_y, obj.cnt, obj.cnt, obj.d, obj.kp, obj.fi, obj.sw, home[0],
                                  obj.ratio, th, max_iter, tol, obj.solver), 0)
    if obj.ratio > 0:
        return lbfgs_device[LcvObjective, False, True](ctx, obj, wit, lw, p, max_iter, tol, "LogisticRegressionCV fit",
                                                       obj.d + 1)
    return lbfgs_device(ctx, obj, wit, lw, p, max_iter, tol, "LogisticRegressionCV fit")


def logcv_fit_grid(
    ctx: DeviceContext, algo: Int, x: FP, n_x: Int, y: FP, n_y: Int, n: Int, d: Int,
    ip: List[Int32], fp: List[Float32], n_out: Int, n_fw: Int, n_iw: Int, res: FP,
) raises:
    """`logcv_fit` on the device (see the module notes)."""
    var max_iter = Int(ip[0])
    var fi = Int(ip[1]) != 0
    var kp = Int(ip[2])
    var nc = Int(ip[3])
    var nf = Int(ip[4])
    var sw = Int(ip[5]) != 0
    var tol = fp[0]
    var p = kp * (d + 1)
    var c = ctx.copy()
    # ip[10] = L (lane w999): L elastic-net ratios after the Cs, L paths of Cs a fold (x_linear/logcv_host.mojo)
    var ratios = Int(ip[10]) if len(ip) > 10 else 0
    var per = max(ratios, 1) * nc
    var l1 = False
    for l in range(ratios):  # small-loop(the ratios)
        l1 = l1 or fp[1 + nc + l] > 0
    var lw = c.enqueue_create_buffer[DType.float32](lbd_owl_words(p) if l1 else lbd_words(p))
    lw.enqueue_fill(Float32(0))
    var scaling = fp[lcv_scaling_at(nc, ratios)] if Int(ip[1]) == LCV_INTERCEPT_PENALIZED else Float32(0)
    var solver = 0
    if len(ip) > LCV_IP_SOLVER:
        solver = lcv_solver_word(Int(ip[LCV_IP_SOLVER]), Int(ip[LCV_IP_SEED]) if len(ip) > LCV_IP_SEED else 0)
    var obj = LcvObjective(c, x, n_x, y, n_y, n, d, kp, fi, scaling, sw,
                           lw.create_sub_buffer[DType.float32](lbd_lam(p) if l1 else 0, LBD_LAM_WORDS), solver, nf)
    comptime if XLIN_IDN_DEV_FINITE:
        xlin_finite_device(c, obj.x, n_x, y, n_y)
    var wcap = max(lbd_witness_words(obj.blocks_at(n), p), 2 * _blocks(n) + _blocks(wsum_blocks(n)) + 2)
    var wit = Witness(c, wcap)
    var hit = c.enqueue_create_buffer[DType.float32](max(2 * n, 1))
    var sp = c.enqueue_create_buffer[DType.float32](4 * wsum_blocks(n))
    var bcnt = c.enqueue_create_buffer[DType.int32](_blocks(n) + 1)
    var tot = c.enqueue_create_buffer[DType.int32](1)
    var scores = c.enqueue_create_buffer[DType.float32](max(2 * nf * per, 1))
    scores.enqueue_fill(Float32(0))
    # ip[7] (lane w520-s1a): keep every fold's and C's theta (coefs_paths_) after the scores in the result
    var keep_paths = len(ip) > 7 and Int(ip[7]) != 0
    var paths = c.enqueue_create_buffer[DType.float32](max(nf * per * p, 1) if keep_paths else 1)
    # ip[9] (lane w708): keep every fold's and C's iteration count (n_iter_), which the L-BFGS driver returns to the host
    var keep_iters = len(ip) > 9 and Int(ip[9]) != 0
    var iters = List[Float32](length=nf * per if keep_iters else 0, fill=Float32(0))
    var cvals = c.enqueue_create_buffer[DType.float32](max(nc, 1))
    var hc = List[Float32](length=max(nc, 1), fill=Float32(0))
    for ci in range(nc):  # small-loop(nc: C grid values): the user's Cs list, one launch constant each
        hc[ci] = fp[1 + ci]
    c.enqueue_copy(dst_buf=cvals, src_ptr=hc.unsafe_ptr())
    # the StratifiedKFold ids from the device labels (the caller sent zeros),
    # unless an explicit cv's fold ids came in y (ip[6] = 1)
    if not lcv_caller_folds(len(ip), Int(ip[6]) if len(ip) > 6 else 0):
        lcv_fold_ids_device(c.copy(), FP(unsafe_from_address=Int(obj.y.unsafe_ptr())), n, max(kp, 2), nf)
    c.synchronize()
    _ = hc^
    var lp = FP(unsafe_from_address=Int(lw.unsafe_ptr()))
    var bt = _blocks(p)
    for f in range(nf):
        obj.fold = f
        obj.cnt = _lcv_rows(c, obj, wit, bcnt, tot, f)
        if obj.solver != 0:
            lcv_newton_rows(c, obj.x, obj.y, obj.ix, obj.kept_x, obj.kept_y, n, d, obj.cnt, sw)
        for at in range(per):  # driver-loop: over the fold's paths of Cs (each fit starts from the one before)
            var ci = at % nc
            if ci == 0:  # a path of Cs starts from zeros
                c.enqueue_function[lcv_theta_kernel](lp, Int32(p), Int32(-1), grid_dim=bt, block_dim=LCV_TPB)
                obj.ratio = fp[1 + nc + at // nc] if ratios > 0 else Float32(0)
            c.enqueue_function[lcv_setc_kernel](obj.cs.unsafe_ptr(), cvals.unsafe_ptr(), Int32(ci), grid_dim=1,  # small-launch(ci: the C index): one thread copies one scalar C into the objective slot
                                                block_dim=1)
            var r = _lcv_minimize(c, obj, wit, lw, p, max_iter, tol)
            var unit = f * per + at
            _lcv_score(c, obj, wit, lp, r[1], hit, sp, f, sw, FP(unsafe_from_address=Int(scores.unsafe_ptr())).unsafe_offset(2 * unit))
            if keep_paths:
                c.enqueue_function[lcv_path_kernel](lp, Int32(p), Int32(r[1]), paths.unsafe_ptr(),
                                                    Int32(unit * p), grid_dim=bt, block_dim=LCV_TPB)
            if keep_iters:
                iters[unit] = Float32(r[0] if r[0] >= 0 else -r[0])
            # the warm start: the next C starts from this theta
            c.enqueue_function[lcv_theta_kernel](lp, Int32(p), Int32(r[1]), grid_dim=bt, block_dim=LCV_TPB)
    c.enqueue_function[lcv_best_kernel](scores.unsafe_ptr(), Int32(nf), Int32(nc), Int32(per), cvals.unsafe_ptr(),  # small-launch(nc: the C grid): one thread folds the nf by nc score table and picks the first best C
                                        obj.cs.unsafe_ptr(), grid_dim=1, block_dim=1)
    obj.fold = -1
    obj.cnt = n
    obj.ratio = fp[1 + nc] if ratios > 0 else Float32(0)  # (L > 1: the caller's second request makes the final fit)
    c.enqueue_function[lcv_theta_kernel](lp, Int32(p), Int32(-1), grid_dim=bt, block_dim=LCV_TPB)
    # ip[8] = 1 (lane w706, refit=False): no final fit (0 iterations, the zero theta; the member averages the kept
    # paths), read once per fit
    var last_iter = 0 if len(ip) > 8 and Int(ip[8]) != 0 else max_iter
    var r = _lcv_minimize(c, obj, wit, lw, p, last_iter, tol)
    var dres = c.enqueue_create_buffer[DType.float32](max(n_out, 1))
    dres.enqueue_fill(Float32(0))
    var nsc = 2 * nf * per  # the scores' words (float64)
    c.enqueue_function[lcv_result_kernel](lp, Int32(r[1]), dres.unsafe_ptr(), Int32(kp), Int32(d),
                                          Int32(1 if fi else 0), obj.cs.unsafe_ptr(), Int32(r[0]),
                                          scores.unsafe_ptr(), Int32(nsc), grid_dim=_blocks(kp * d + kp + 2 + nsc),
                                          block_dim=LCV_TPB)
    if keep_paths and nf * per * p > 0:
        # the kept thetas after the scores (x_linear/logcv_host.mojo's layout): one device copy
        c.enqueue_copy(dst_buf=dres.create_sub_buffer[DType.float32](kp * d + kp + 2 + nsc, nf * per * p),
                       src_buf=paths)
    c.enqueue_copy(dst_ptr=res, src_buf=dres)
    c.synchronize()
    # the counts after the scores and the kept thetas (x_linear/logcv_host.mojo's layout), already on the host
    var iters_at = kp * d + kp + 2 + nsc + (nf * per * p if keep_paths else 0)
    for i in range(len(iters)):  # small-loop(the folds' Cs)
        res.unsafe_store(iters_at + i, iters[i])
    _ = obj^
    _ = wit^
    _ = lw^
    _ = hit^
    _ = sp^
    _ = bcnt^
    _ = tot^
    _ = scores^
    _ = paths^
    _ = cvals^
    _ = dres^
