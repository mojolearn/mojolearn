# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Ridge / RidgeClassifier / RidgeCV (leave-one-out) on the grid (cgr-linear,
2026-10-03).

The fit kernel ran these on ONE block: the weighted statistics (one thread a
cell over every row), every alpha's leave-one-out rows (256 threads, each a
d x d solve per row) and the error folds on the lead. Here:
  * unweighted: the moments of [X | Y] from x_linear/moments_grid.mojo (the
    host column's chains); weighted: the blocked statistics of
    x_linear/ridge.mojo (`ridge_w_part`, `ridge_wgram_part`,
    `ridge_wxty_part`), a thread per (statistic, row block), then a thread
    per statistic;
  * per alpha: the factor on one block team (`t_cholesky`, d-sized) and the
    lead's trust test and right-hand solve; each row's leave-one-out residual
    a thread (`_loo_rows`, its own d words of scratch, rows in slices); the
    error's FOLD_BLOCK partials a thread each; one thread folds them and
    keeps the first minimum;
  * the fit at the chosen alpha on one block team (`t_ridge_solve_best`).
The float-float refit (status 1) stays x_linear/device.mojo's `_ridge_ff_grid`.
"""
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceContext
from x_decomp.ops import FP, IP, fa, fd, ld, st, i2f, copy, chol_solve
from x_linear.tops import fold_parts, fold_blocks, FOLD_BLOCK, t_cholesky, upper_cell
from x_linear.team import device_team, team_work, LINEAR_TPB
from x_linear.witness import Witness, witness_end, WITNESS_TRIES
from x_linear.moments_grid import mg_means_kernel, mg_cross_kernel, mg_tiles, MG_NT, MOMENTS_GRID
from x_linear.fast_gram import fast_gram_into, XL_RIDGE_FAST_GRAM
from x_linear.ridge import (
    ridge_w_part, ridge_wgram_part, ridge_wxty_part, ridge_err_part, t_ridge_solve_best, _loo_rows,
    _chol_trusted, BIG_ERR,
)
from x_linear.ridge import ridge_rhs_at, ridge_loo_mean  # lane w550-a3a: the multi-target leave-one-out
from x_linear.ridge import RIDGE_IP_STORE, ridge_cv_at, ridge_cv_cell  # store_cv_results' per-sample errors
# alpha_per_target (lane w708): each target's own choice and coefficients
from x_linear.ridge import ridge_per_target_at, ridge_per_target_status, ridge_take_target
# positive=True (lane w708): the non-negative fit, one block of threads a target
from x_linear.ridge import RIDGE_IP_POSITIVE, RIDGE_IP_MAX_ITER
from x_linear.ridge_positive import (
    NN_RUN, NN_DONE, NN_UNTRUSTED, NN_CUT, NN_LAUNCH_STEPS, nn_words, nn_control, nn_step, nn_take,
    nn_ff_words, nn_ff_control, nn_ff_step, nn_ff_take,
)
from x_linear.ridge import ridge_predict_cell  # `scoring` with cv=None (lane w708a)
from core.fold_x_device import fold_x_store_into  # lane w708c: those predictions kept in a slot
from x_linear.ridge_words import RIDGE_LOO_NONE, RIDGE_LOO_KEEP, RIDGE_LOO_PREDICT

comptime RG_TPB = 256
comptime RS_TRUST = 0
comptime RS_BEST = 1
comptime RS_BERR = 2
comptime RS_WSUM = 3
comptime RS_WORDS = 8


@always_inline
def _rb(count: Int) -> Int:
    return max((count + RG_TPB - 1) // RG_TPB, 1)


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * RG_TPB + Int(thread_idx.x)


@always_inline
def _ridge_off(d: Int, t_n: Int) -> Array[Int, 6]:
    """fw: xm d | G d*d | M d*d | rhs d | ym T | xty d*T."""
    var o = Array[Int, 6](fill=0)
    o[0] = 0
    o[1] = d
    o[2] = d + d * d
    o[3] = o[2] + d * d
    o[4] = o[3] + d
    o[5] = o[4] + t_n
    return o^


def rw_parts_kernel(x: FP, y: FP, n: Int32, d: Int32, t_n: Int32, wp: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread (column of [X | Y | 1], block): the weighted block sums."""
    var nn = Int(n)
    var dd = Int(d)
    var tn = Int(t_n)
    var nb = fold_blocks(nn)
    var cols = dd + tn + 1
    var t = _gid()
    if t < cols * nb:
        var c = t % cols
        var b = t // cols
        var lo = b * FOLD_BLOCK
        st(wp, c * nb + b, ridge_w_part(x, y, dd, tn, nn * tn, c, lo, min(FOLD_BLOCK, nn - lo)))
    witness_end(wf, woff, nonce)


def rw_means_kernel(n: Int32, d: Int32, t_n: Int32, fi: Int32, wp: FP, fw: FP, state: FP,
                    wf: IP, woff: Int32, nonce: Int32):
    """Thread per column: the weighted mean (0 without an intercept); thread 0
    also keeps sum(w)."""
    var dd = Int(d)
    var tn = Int(t_n)
    var nb = fold_blocks(Int(n))
    var c = _gid()
    var wsum = fold_parts(wp, (dd + tn) * nb, nb)
    if c < dd + tn:
        var o = _ridge_off(dd, tn)
        var v = fd(fold_parts(wp, c * nb, nb), wsum) if fi != 0 else Float32(0)
        st(fw, (o[0] + c) if c < dd else (o[4] + c - dd), v)
    if c == 0:
        st(state, RS_WSUM, wsum)
    witness_end(wf, woff, nonce)


def rw_gram_parts_kernel(x: FP, y: FP, n: Int32, d: Int32, t_n: Int32, fw: FP, gp: FP,
                         wf: IP, woff: Int32, nonce: Int32):
    """Thread (statistic, block): an upper cell of the weighted Gram, or
    (after the cells) an X'Y entry."""
    var nn = Int(n)
    var dd = Int(d)
    var tn = Int(t_n)
    var nb = fold_blocks(nn)
    var cells = dd * (dd + 1) // 2
    var stats = cells + dd * tn
    var t = _gid()
    if t < stats * nb:
        var c = t % stats
        var b = t // stats
        var lo = b * FOLD_BLOCK
        var cnt = min(FOLD_BLOCK, nn - lo)
        var o = _ridge_off(dd, tn)
        if c < cells:
            var jk = upper_cell(c, dd)
            st(gp, c * nb + b, ridge_wgram_part(x, y, dd, nn * tn, fw, o[0], jk[0], jk[1], lo, cnt))
        else:
            var q = c - cells
            st(gp, c * nb + b, ridge_wxty_part(x, y, dd, tn, nn * tn, fw, o[0], o[4], q // dd, q % dd, lo, cnt))
    witness_end(wf, woff, nonce)


def rw_gram_fin_kernel(n: Int32, d: Int32, t_n: Int32, gp: FP, fw: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread per statistic: its partials folded blocks ascending into fw."""
    var dd = Int(d)
    var tn = Int(t_n)
    var nb = fold_blocks(Int(n))
    var cells = dd * (dd + 1) // 2
    var c = _gid()
    if c < cells + dd * tn:
        var o = _ridge_off(dd, tn)
        var v = fold_parts(gp, c * nb, nb)
        if c < cells:
            var jk = upper_cell(c, dd)
            st(fw, o[1] + jk[0] * dd + jk[1], v)
            st(fw, o[1] + jk[1] * dd + jk[0], v)
        else:
            st(fw, o[5] + (c - cells), v)
    witness_end(wf, woff, nonce)


def ra_factor_kernel(d: Int32, t_n: Int32, alpha: Float32, fw: FP, state: FP, tw: FP, wf: IP, woff: Int32,
                     nonce: Int32):
    """One block team: M = G + alpha I and its factor (d x d); the lead's
    trust test and every target's right-hand solve (rhs_tt = M^-1 X'y_tt at
    `ridge_rhs_at`: target 0 at rhs, the others after X'Y; lane w550-a3a,
    one target as before)."""
    var dd = Int(d)
    var tn = Int(t_n)
    var o = _ridge_off(dd, tn)
    var t = device_team(tw, 0, 3, 0)
    for c in range(t.tid, dd * dd, t.nt):
        var v = ld(fw, o[1] + c)
        if c // dd == c % dd:
            v = fa(v, alpha)
        st(fw, o[2] + c, v)
    t.sync()
    var ok = t_cholesky(t, fw, o[2], dd)
    if t.lead():
        var tr = _chol_trusted(ok, fw, o[2], o[1], dd, alpha)
        st(state, RS_TRUST, Float32(1) if tr else Float32(0))
        if tr:
            for tt in range(tn):  # driver-loop: over the targets (one factor for all)
                var at = ridge_rhs_at(o[3], o[5] + dd * tn, dd, tt)
                copy(fw, at, fw, o[5] + tt * dd, dd)
                chol_solve(fw, o[2], dd, fw, at)
    witness_end(wf, woff, nonce)


def ra_loo_kernel[MULTI: Bool](x: FP, y: FP, n: Int32, d: Int32, t_n: Int32, sw: Int32, fi: Int32, lo: Int32,
                               cnt: Int32, fw: FP, state: FP, scr: FP, la: FP, lb: FP, wf: IP, woff: Int32,
                               nonce: Int32):
    """Thread per row of [lo, lo + cnt): its leave-one-out terms of every
    target (its own d words of scratch; `_loo_rows`, the host's body)."""
    var q = _gid()
    if q < Int(cnt) and ld(state, RS_TRUST) != Float32(0):
        var dd = Int(d)
        var nn = Int(n)
        var tn = Int(t_n)
        var o = _ridge_off(dd, tn)
        var i = Int(lo) + q
        _loo_rows[MULTI](x, y, nn, dd, fw, o[4], o[0], o[3], scr.unsafe_offset(q * dd), o[2], sw != 0, fi != 0, nn * tn,
                         ld(state, RS_WSUM), la, lb, i, i + 1, tn, o[5] + dd * tn)
    witness_end(wf, woff, nonce)


def ra_err_parts_kernel(n: Int32, t_n: Int32, la: FP, lb: FP, state: FP, ep: FP, wf: IP, woff: Int32, nonce: Int32):
    """Thread per (target, block): target tt's block partial at ep[tt nb + b] (one target: ep[b], as before)."""
    var nn = Int(n)
    var nb = fold_blocks(nn)
    var u = _gid()
    if u < nb * Int(t_n) and ld(state, RS_TRUST) != Float32(0):
        var tt = u // nb
        var b = u - tt * nb
        var lo = b * FOLD_BLOCK
        st(ep, u, ridge_err_part(la.unsafe_offset(tt * nn), lb.unsafe_offset(tt * nn), lo, min(FOLD_BLOCK, nn - lo)))
    witness_end(wf, woff, nonce)


def ra_cv_store_kernel(n: Int32, t_n: Int32, a_n: Int32, a: Int32, at: Int32, la: FP, lb: FP, state: FP, res: FP,
                       wf: IP, woff: Int32, nonce: Int32):
    """Thread per (sample, target): store_cv_results' word of alpha a (`ridge_cv_cell`, the host's body); launched
    only with store_cv_results."""
    var u = _gid()
    if u < Int(n) * Int(t_n) and ld(state, RS_TRUST) != Float32(0):
        ridge_cv_cell(la, lb, Int(n), Int(t_n), Int(a_n), Int(a), u, res, Int(at))
    witness_end(wf, woff, nonce)


def ra_cv_predict_kernel(y: FP, n: Int32, t_n: Int32, a_n: Int32, a: Int32, at: Int32, lb: FP, state: FP, res: FP,
                         wf: IP, woff: Int32, nonce: Int32):
    """`ra_cv_store_kernel` with RIDGE_LOO_PREDICT: the leave-one-out prediction (`ridge_predict_cell`, the host's
    body); launched only for a `scoring` with cv=None."""
    var u = _gid()
    if u < Int(n) * Int(t_n) and ld(state, RS_TRUST) != Float32(0):
        ridge_predict_cell(y, lb, Int(n), Int(t_n), Int(a_n), Int(a), u, res, Int(at))
    witness_end(wf, woff, nonce)


def ra_err_fin_kernel(nb: Int32, nf: Float32, a: Int32, slot: Int32, d: Int32, t_n: Int32, a_n: Int32, ep: FP,
                      state: FP, res: FP, wf: IP, woff: Int32, nonce: Int32):
    """One thread: alpha a's error (each target's nb partials folded, the
    host's chain; with T > 1 the mean of the targets' errors is the choice's)
    and the first minimum."""
    if Int(block_idx.x) == 0 and Int(thread_idx.x) == 0:
        var ai = Int(a)
        var tn = Int(t_n)
        var nbb = Int(nb)
        if ld(state, RS_TRUST) == Float32(0):
            st(res, Int(slot), BIG_ERR)
            if ai == 0:
                st(state, RS_BERR, BIG_ERR)
        else:
            var err = Float32(0)
            for tt in range(tn):
                var e_t = fd(fold_parts(ep, tt * nbb, nbb), nf)
                err = e_t if tt == 0 else fa(err, e_t)
            err = ridge_loo_mean(err, tn)
            st(res, Int(slot), err)
            if ai == 0 or err < ld(state, RS_BERR):  # DEVIATION 5005: the first minimum
                st(state, RS_BEST, i2f(ai))
                st(state, RS_BERR, err)
    witness_end(wf, woff, nonce)


def ra_take_kernel(nb: Int32, nf: Float32, a: Int32, d: Int32, t_n: Int32, fi: Int32, pt: Int32, ep: FP, state: FP,
                   fw: FP, res: FP, wf: IP, woff: Int32, nonce: Int32):
    """alpha_per_target (lane w708): a thread per target, its error (the nb partials folded, `ra_err_fin_kernel`'s
    chain) and its own first minimum, whose solve becomes its coefficients (`ridge_take_target`, the host's body)."""
    var tt = _gid()
    var tn = Int(t_n)
    if tt < tn:
        var dd = Int(d)
        var nbb = Int(nb)
        var o = _ridge_off(dd, tn)
        var trusted = ld(state, RS_TRUST) != Float32(0)
        var e_t = fd(fold_parts(ep, tt * nbb, nbb), nf) if trusted else BIG_ERR
        ridge_take_target(tt, Int(a), e_t, trusted, fw, ridge_rhs_at(o[3], o[5] + dd * tn, dd, tt), o[0], o[4], dd,
                          tn, fi != 0, res, Int(pt))
    witness_end(wf, woff, nonce)


def ra_best_kernel(d: Int32, t_n: Int32, fi: Int32, a_n: Int32, fp: FP, res: FP, fw: FP, state: FP, scr: FP, tw: FP,
                   wf: IP, woff: Int32, nonce: Int32):
    """One block team: the fit at the chosen alpha (`t_ridge_solve_best`)."""
    var t = device_team(tw, 0, 3, 0)
    _ = t_ridge_solve_best(t, fp, res, fw, Int(d), Int(t_n), fi != 0, Int(ld(state, RS_BEST)),
                           ld(state, RS_BERR), Int(a_n), scr)
    witness_end(wf, woff, nonce)


# ------------------------------------------------ positive=True (lane w708; x_linear/ridge_positive.mojo)
#: float32 words of pivoting scratch one launch may hold (256 MB): the targets beyond it wait for the next launch
comptime NN_LAUNCH_WORDS = 1 << 26


def rn_step_kernel(lo: Int32, d: Int32, t_n: Int32, fi: Int32, alpha: Float32, tol: Float32, cap: Int32, fw: FP,
                   scr: FP, tw: FP, res: FP, state: FP, wf: IP, woff: Int32, nonce: Int32):
    """A block of threads per target lo + block: up to NN_LAUNCH_STEPS pivoting steps (`nn_step`, the host's body) of
    a target still running, and at its end its coefficients and intercept into res and its state at state[block]."""
    var b = Int(block_idx.x)
    var dd = Int(d)
    var tn = Int(t_n)
    var tt = Int(lo) + b
    var t = device_team(tw.unsafe_offset(b * team_work(0, 3, 0)), 0, 3, 0)
    var s = scr.unsafe_offset(b * nn_words(dd))
    # every thread reads the state before the team's first barrier; the lead writes it after
    if tt < tn and ld(nn_control(s, dd), 0) == Float32(NN_RUN):
        var o = _ridge_off(dd, tn)
        var now = NN_RUN
        for _ in range(NN_LAUNCH_STEPS):
            now = nn_step(t, fw.unsafe_offset(o[1]), fw.unsafe_offset(o[5] + tt * dd), dd, alpha, tol, Int(cap), s)
            if now != NN_RUN:
                break
        if t.lead():
            if now == NN_DONE or now == NN_CUT:
                nn_take(s, dd, tt, tn, fi != 0, fw.unsafe_offset(o[0]), ld(fw, o[4] + tt), res)
            st(state, b, i2f(now))
    witness_end(wf, woff, nonce)


def rn_ff_step_kernel(lo: Int32, cnt: Int32, d: Int32, t_n: Int32, fi: Int32, alpha: Float32, tol: Float32, cap: Int32,
                      sh: FP, sl: FP, scr: FP, res: FP, state: FP, wf: IP, woff: Int32, nonce: Int32):
    """A thread per target lo + thread: one float-float pivoting step (`nn_ff_step`) of a target still running."""
    var b = _gid()
    if b < Int(cnt):
        var dd = Int(d)
        var tn = Int(t_n)
        var tt = Int(lo) + b
        var s = scr.unsafe_offset(b * nn_ff_words(dd))
        if ld(nn_ff_control(s, dd), 0) == Float32(NN_RUN):
            var now = nn_ff_step(dd, tn, tt, alpha, tol, Int(cap), sh, sl, s)
            if now == NN_DONE or now == NN_CUT:
                nn_ff_take(dd, tn, tt, fi != 0, sh, sl, s, res)
            st(state, b, i2f(now))
    witness_end(wf, woff, nonce)


def ridge_positive_grid[FLOAT_FLOAT: Bool](
    mut ctx: DeviceContext, a: FP, b: FP, res: FP, d: Int, t_n: Int, fi: Int, alpha: Float32, tol: Float32, cap: Int,
) raises -> Int:
    """The non-negative fit of every target on the device: launches of `rn_step_kernel` over the statistics `a` (fw,
    `_ridge_off`'s layout; b unused), or with FLOAT_FLOAT of `rn_ff_step_kernel` over the pairs a / b, until no target
    runs. The coefficients and intercepts land in the device words `res`. Returns NN_UNTRUSTED when a free block did
    not factor, else NN_CUT when max_iter cut a target, else NN_DONE. The host reads one word a target per launch
    (model structure); buffers: `slice` targets of scratch, 16 team words a block, one state word each."""
    var words = nn_ff_words(d) if FLOAT_FLOAT else nn_words(d)
    var slice = max(1, min(t_n, NN_LAUNCH_WORDS // words))
    var ds = ctx.enqueue_create_buffer[DType.float32](slice * words)
    var dt = ctx.enqueue_create_buffer[DType.float32](slice * team_work(0, 3, 0))
    var df = ctx.enqueue_create_buffer[DType.float32](slice)
    var hf = List[Float32](length=slice, fill=Float32(0))
    var wit = Witness(ctx, slice)
    var answer = NN_DONE
    var lo = 0
    while lo < t_n:  # driver-loop: over the targets, a slice a launch
        var cnt = min(slice, t_n - lo)
        ds.enqueue_fill(Float32(0))
        df.enqueue_fill(Float32(0))
        var running = True
        while running:  # driver-loop: over the pivoting launches (their number is the data's)
            # in place (the step continues the last one): a cut raises
            var nonce = wit.begin()
            var blocks = cnt
            comptime if FLOAT_FLOAT:
                blocks = _rb(cnt)
                ctx.enqueue_function[rn_ff_step_kernel](
                    Int32(lo), Int32(cnt), Int32(d), Int32(t_n), Int32(fi), alpha, tol, Int32(cap), a, b,
                    ds.unsafe_ptr(), res, df.unsafe_ptr(), wit.p(), Int32(0), nonce, grid_dim=blocks, block_dim=RG_TPB)
            else:
                ctx.enqueue_function[rn_step_kernel](
                    Int32(lo), Int32(d), Int32(t_n), Int32(fi), alpha, tol, Int32(cap), a, ds.unsafe_ptr(),
                    dt.unsafe_ptr(), res, df.unsafe_ptr(), wit.p(), Int32(0), nonce, grid_dim=blocks,
                    block_dim=LINEAR_TPB)
            if not wit.ok(ctx, blocks, "Ridge positive"):
                wit.fail()
            ctx.enqueue_copy(dst_ptr=hf.unsafe_ptr(), src_buf=df)
            ctx.synchronize()
            running = False
            for k in range(cnt):  # small-loop(the slice's states)
                running = running or Int(hf[k]) == NN_RUN
        for k in range(cnt):  # small-loop(the slice's states)
            var now = Int(hf[k])
            if now == NN_UNTRUSTED or (now == NN_CUT and answer == NN_DONE):
                answer = now
        lo += cnt
    _ = hf^
    _ = ds^
    _ = dt^
    _ = df^
    _ = wit^
    return answer


def ridge_stats_queued(ctx: DeviceContext, xp: FP, yp: FP, n: Int, d: Int, t_n: Int, fi: Int, sw: Int, fw: FP, state: FP,
                       wp: FP, gp: FP, wf: IP, woff: Int, nonce: Int32) raises -> Int:
    """THE STATISTICS OF A RIDGE FIT, enqueued with NO wait (lane w1431: the one body of these launches, which
    `ridge_fit_grid` makes for a lone fit and x_linear/ridge_members.mojo once for the members of a fold): xm, G, ym and
    X'Y into `fw` (`_ridge_off`'s layout, zeros before), and with sample weights (`sw`) sum(w) into `state`. Weighted: the
    blocked statistics, whose launches write their witness words from `woff` on with `nonce`; else the moments of
    [X | Y] (x_linear/moments_grid.mojo), which take no witness. No alpha enters: a fit's alpha is read after these.
    Returns the witness words the launches write (0 unweighted). `wp`: (d + T + 1) x fold_blocks(n) words, `gp`:
    (d (d + 1) / 2 + d T) x fold_blocks(n), read by the weighted launches only."""
    var o = _ridge_off(d, t_n)
    if sw == 0:
        # the moments of [X | Y] (lane/neural-pass120): xm, G, ym, X'Y
        var tl = mg_tiles(d, t_n)
        ctx.enqueue_function[mg_means_kernel](
            xp, yp, Int32(n), Int32(d), Int32(t_n), Int32(fi), fw, Int32(o[0]), Int32(o[4]),
            grid_dim=tl, block_dim=MG_NT,
        )
        ctx.enqueue_function[mg_cross_kernel](
            xp, yp, Int32(n), Int32(d), Int32(t_n), fw, Int32(o[0]), Int32(o[4]), Int32(o[1]), Int32(o[5]),
            grid_dim=tl * (tl + 1) // 2, block_dim=MG_NT,
        )
        return 0
    var nb = fold_blocks(n)
    var cells = d * (d + 1) // 2
    var g_w = _rb((d + t_n + 1) * nb)
    var g_m = _rb(d + t_n)
    var g_g = _rb((cells + d * t_n) * nb)
    var g_f = _rb(cells + d * t_n)
    var wo = woff
    ctx.enqueue_function[rw_parts_kernel](xp, yp, Int32(n), Int32(d), Int32(t_n), wp,
                                          wf, Int32(wo), nonce, grid_dim=g_w, block_dim=RG_TPB)
    wo += g_w
    ctx.enqueue_function[rw_means_kernel](Int32(n), Int32(d), Int32(t_n), Int32(fi), wp, fw, state,
                                          wf, Int32(wo), nonce, grid_dim=g_m, block_dim=RG_TPB)
    wo += g_m
    ctx.enqueue_function[rw_gram_parts_kernel](xp, yp, Int32(n), Int32(d), Int32(t_n), fw, gp,
                                               wf, Int32(wo), nonce, grid_dim=g_g, block_dim=RG_TPB)
    wo += g_g
    ctx.enqueue_function[rw_gram_fin_kernel](Int32(n), Int32(d), Int32(t_n), gp, fw,
                                             wf, Int32(wo), nonce, grid_dim=g_f, block_dim=RG_TPB)
    wo += g_f
    return wo - woff


def ridge_stats_blocks(n: Int, d: Int, t_n: Int, sw: Int) -> Int:
    """The witness words `ridge_stats_queued` writes (0 unweighted): what its caller sizes its witness by."""
    if sw == 0:
        return 0
    var nb = fold_blocks(n)
    var cells = d * (d + 1) // 2
    return _rb((d + t_n + 1) * nb) + _rb(d + t_n) + _rb((cells + d * t_n) * nb) + _rb(cells + d * t_n)


def ridge_fit_grid[PER_TARGET: Bool](
    var ctx: DeviceContext, xp: FP, yp: FP, n: Int, d: Int, ip: List[Int32], fp: List[Float32],
    n_out: Int, res: FP, kept: Int = 0,
) raises:
    """xp, yp: the device X and Y (y: targets n*T | weights n). ip: [T,
    fit_intercept, A, sample_weight]; fp: alphas. res as x_linear/ridge.mojo
    `ridge_fit` says (status at T*d + T + 2 + A for the float-float refit).
    `kept` (lane w708c; 0: none), with RIDGE_LOO_PREDICT only: the fold X word of the slot that keeps the n x T x A
    leave-one-out predictions, which `res` (n_out) then does not hold: the scorer reads them on the device.
    PER_TARGET (alpha_per_target, lane w708; the caller's once-per-fit choice): `ra_take_kernel` in place of the one
    choice per alpha, no final fit; n_out then holds the 2 T words at `ridge_per_target_at` too."""
    comptime assert MOMENTS_GRID, "the moments grid's page must fit every GPU column"
    var t_n = Int(ip[0])
    var fi = Int(ip[1])
    var a_n = Int(ip[2])
    var sw = Int(ip[3]) if len(ip) > 3 else 0
    var o = _ridge_off(d, t_n)
    var nb = fold_blocks(n)
    var cells = d * (d + 1) // 2
    var hfp = fp.copy()
    var dfp = ctx.enqueue_create_buffer[DType.float32](max(len(hfp), 1))
    # ip[RIDGE_IP_STORE], once per fit: RIDGE_LOO_SCORE and RIDGE_LOO_KEEP run the leave-one-out for one alpha too;
    # KEEP (store_cv_results) adds one launch per alpha that keeps every sample's error (the host's rule,
    # x_linear/ridge_host.mojo)
    var loo_word = Int(ip[RIDGE_IP_STORE]) if len(ip) > RIDGE_IP_STORE else RIDGE_LOO_NONE
    var predicted = loo_word == RIDGE_LOO_PREDICT  # (lane w708a) the predictions a scorer reads, in the errors' place
    var store = loo_word == RIDGE_LOO_KEEP or predicted
    if kept != 0 and (PER_TARGET or not predicted):
        raise Error("RuntimeError: a ridge fit keeps the leave-one-out predictions of RIDGE_LOO_PREDICT only")
    var cv_at = 0 if kept != 0 else ridge_cv_at(d, t_n, a_n)
    var pt = ridge_per_target_at(n, d, t_n, a_n, store)  # the per-target choices' words (PER_TARGET only)
    var loo = a_n > 1 or loo_word != RIDGE_LOO_NONE or PER_TARGET
    # lane w550-a3a: a leave-one-out over T targets keeps the other targets' right-hand solves after X'Y
    # (`ridge_rhs_at`); one target, or a plain fit: the words of before
    var dfw = ctx.enqueue_create_buffer[DType.float32](o[5] + d * t_n + (d * (t_n - 1) if loo else 0))
    var dout = ctx.enqueue_create_buffer[DType.float32](max(n_out, 1))
    var dstate = ctx.enqueue_create_buffer[DType.float32](RS_WORDS)
    var dtw = ctx.enqueue_create_buffer[DType.float32](team_work(0, 3, 0))
    var dwp = ctx.enqueue_create_buffer[DType.float32](max((d + t_n + 1) * nb, 1) if sw != 0 else 1)
    var dgp = ctx.enqueue_create_buffer[DType.float32](max((cells + d * t_n) * nb, 1) if sw != 0 else 1)
    var dtscr = ctx.enqueue_create_buffer[DType.float32](max(t_n * d, 1))
    var slice = max(1, min(n, (1 << 24) // max(d, 1)))
    var dscr = ctx.enqueue_create_buffer[DType.float32](max(slice * d, 1) if loo else 1)
    var dla = ctx.enqueue_create_buffer[DType.float32](max(n * t_n, 1) if loo else 1)
    var dlb = ctx.enqueue_create_buffer[DType.float32](max(n * t_n, 1) if loo else 1)
    var dep = ctx.enqueue_create_buffer[DType.float32](max(nb * t_n, 1) if loo else 1)
    var dkept = ctx.enqueue_create_buffer[DType.float32](max(n * t_n * a_n, 1) if kept != 0 else 1)
    if kept != 0:
        dkept.enqueue_fill(Float32(0))  # (an alpha whose factor is not trusted writes none)
    ctx.enqueue_copy(dst_buf=dfp, src_ptr=hfp.unsafe_ptr())
    var fwp = dfw.unsafe_ptr()
    var stp = dstate.unsafe_ptr()
    var nf = i2f(n)
    var g_w = _rb((d + t_n + 1) * nb)
    var g_m = _rb(d + t_n)
    var g_g = _rb((cells + d * t_n) * nb)
    var g_f = _rb(cells + d * t_n)
    var nsl = (n + slice - 1) // slice
    # an alpha's launches: the factor, the rows' slices, the error partials, the choice (one thread, or with
    # PER_TARGET a thread per target) and store_cv_results' words
    var g_a = 1 + nsl * _rb(slice) + _rb(nb * t_n) + (_rb(t_n) if PER_TARGET else 1) + (_rb(n * t_n) if store else 0)
    var wit = Witness(ctx, max(g_w + g_m + g_g + g_f, g_a) + 2)
    var tries = 0
    while True:
        var nonce = wit.begin()
        var wo = 0
        dfw.enqueue_fill(Float32(0))
        dstate.enqueue_fill(Float32(0))
        dout.enqueue_fill(Float32(0))
        if sw == 0 and XL_RIDGE_FAST_GRAM:
            # lane/apple-fast-gram (FAST on Apple default; every other build takes main's path):
            # the same words from the shared grid Gram (row chunks x 32 x 32
            # tiles); it waits for its own launches (unwitnessed)
            var fwf = FP(unsafe_from_address=Int(fwp))
            fast_gram_into(ctx, xp, yp, 0, n, d, t_n, fi != 0, fwf.unsafe_offset(o[0]), fwf.unsafe_offset(o[4]), fwf.unsafe_offset(o[1]), fwf.unsafe_offset(o[5]))
        else:
            # (lane w1431) the weighted blocked statistics, or the moments of [X | Y]: the launches that stood here, in
            # their order, by the one body that the members of a fold share (`ridge_stats_queued`)
            wo += ridge_stats_queued(ctx, xp, yp, n, d, t_n, fi, sw, FP(unsafe_from_address=Int(fwp)),
                                     FP(unsafe_from_address=Int(stp)), FP(unsafe_from_address=Int(dwp.unsafe_ptr())),
                                     FP(unsafe_from_address=Int(dgp.unsafe_ptr())), wit.p(), wo, nonce)
        if wit.ok(ctx, wo, "Ridge statistics"):
            break
        tries += 1
        if tries >= WITNESS_TRIES:
            wit.fail()
    for a in range(a_n if loo else 0):
        # in place (the best so far): a cut raises
        var nonce = wit.begin()
        var wo = 0
        ctx.enqueue_function[ra_factor_kernel](Int32(d), Int32(t_n), hfp[a], fwp, stp, dtw.unsafe_ptr(), wit.p(),
                                               Int32(wo), nonce, grid_dim=1, block_dim=LINEAR_TPB)
        wo += 1
        var lo = 0
        while lo < n:
            var cnt = min(slice, n - lo)
            # (audit w550-a3a) the one-target kernel (RidgeCV: its old body) or the targets' kernel, one compare a launch
            if t_n == 1:
                ctx.enqueue_function[ra_loo_kernel[False]](
                    xp, yp, Int32(n), Int32(d), Int32(t_n), Int32(sw), Int32(fi), Int32(lo), Int32(cnt), fwp, stp,
                    dscr.unsafe_ptr(), dla.unsafe_ptr(), dlb.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                    grid_dim=_rb(cnt), block_dim=RG_TPB)
            else:
                ctx.enqueue_function[ra_loo_kernel[True]](
                    xp, yp, Int32(n), Int32(d), Int32(t_n), Int32(sw), Int32(fi), Int32(lo), Int32(cnt), fwp, stp,
                    dscr.unsafe_ptr(), dla.unsafe_ptr(), dlb.unsafe_ptr(), wit.p(), Int32(wo), nonce,
                    grid_dim=_rb(cnt), block_dim=RG_TPB)
            wo += _rb(cnt)
            lo += cnt
        ctx.enqueue_function[ra_err_parts_kernel](Int32(n), Int32(t_n), dla.unsafe_ptr(), dlb.unsafe_ptr(), stp,
                                                  dep.unsafe_ptr(), wit.p(), Int32(wo), nonce, grid_dim=_rb(nb * t_n),
                                                  block_dim=RG_TPB)
        wo += _rb(nb * t_n)
        if store:
            if kept != 0:
                ctx.enqueue_function[ra_cv_predict_kernel](yp, Int32(n), Int32(t_n), Int32(a_n), Int32(a), Int32(cv_at),
                                                           dlb.unsafe_ptr(), stp, dkept.unsafe_ptr(), wit.p(), Int32(wo),
                                                           nonce, grid_dim=_rb(n * t_n), block_dim=RG_TPB)
            elif predicted:
                ctx.enqueue_function[ra_cv_predict_kernel](yp, Int32(n), Int32(t_n), Int32(a_n), Int32(a), Int32(cv_at),
                                                           dlb.unsafe_ptr(), stp, dout.unsafe_ptr(), wit.p(), Int32(wo),
                                                           nonce, grid_dim=_rb(n * t_n), block_dim=RG_TPB)
            else:
                ctx.enqueue_function[ra_cv_store_kernel](Int32(n), Int32(t_n), Int32(a_n), Int32(a), Int32(cv_at),
                                                         dla.unsafe_ptr(), dlb.unsafe_ptr(), stp, dout.unsafe_ptr(),
                                                         wit.p(), Int32(wo), nonce, grid_dim=_rb(n * t_n),
                                                         block_dim=RG_TPB)
            wo += _rb(n * t_n)
        comptime if PER_TARGET:
            ctx.enqueue_function[ra_take_kernel](Int32(nb), nf, Int32(a), Int32(d), Int32(t_n), Int32(fi), Int32(pt),
                                                 dep.unsafe_ptr(), stp, fwp, dout.unsafe_ptr(), wit.p(), Int32(wo),
                                                 nonce, grid_dim=_rb(t_n), block_dim=RG_TPB)
            wo += _rb(t_n)
        else:
            ctx.enqueue_function[ra_err_fin_kernel](Int32(nb), nf, Int32(a), Int32(t_n * d + t_n + 2 + a), Int32(d),
                                                    Int32(t_n), Int32(a_n), dep.unsafe_ptr(), stp, dout.unsafe_ptr(),
                                                    wit.p(), Int32(wo), nonce, grid_dim=1, block_dim=1)
            wo += 1
        if not wit.ok(ctx, wo, "RidgeCV alpha"):
            wit.fail()
    # positive=True (lane w708; ip[RIDGE_IP_POSITIVE], one alpha): one length test and one compare a fit
    var positive = len(ip) > RIDGE_IP_MAX_ITER and ip[RIDGE_IP_POSITIVE] != 0
    var ended = NN_DONE
    comptime if not PER_TARGET:
        if positive:
            var stats = FP(unsafe_from_address=Int(dfw.unsafe_ptr()))
            var outp = FP(unsafe_from_address=Int(dout.unsafe_ptr()))
            ended = ridge_positive_grid[False](ctx, stats, stats, outp, d, t_n, fi, hfp[0], hfp[a_n],
                                               Int(ip[RIDGE_IP_MAX_ITER]))
        else:
            var nb2 = wit.begin()
            ctx.enqueue_function[ra_best_kernel](Int32(d), Int32(t_n), Int32(fi), Int32(a_n), dfp.unsafe_ptr(),
                                                 dout.unsafe_ptr(), fwp, stp, dtscr.unsafe_ptr(), dtw.unsafe_ptr(),
                                                 wit.p(), Int32(0), nb2, grid_dim=1, block_dim=LINEAR_TPB)
            if not wit.ok(ctx, 1, "Ridge fit"):
                wit.fail()
    if n_out > 0:
        ctx.enqueue_copy(dst_ptr=res, src_buf=dout)
    if kept != 0:
        fold_x_store_into(ctx, kept, dkept, n * t_n * a_n)  # device to device
    ctx.synchronize()
    if positive:
        # the alpha, score (1: max_iter cut a target) and status words, as x_linear/ridge_host.mojo
        # `_ridge_positive_host` writes them (three stores, once per fit)
        st(res, t_n * d + t_n, hfp[0])
        st(res, t_n * d + t_n + 1, Float32(1) if ended == NN_CUT else Float32(0))
        st(res, t_n * d + t_n + 2 + a_n, Float32(1) if ended == NN_UNTRUSTED else Float32(0))
    comptime if PER_TARGET:
        # the alpha, score and status words from the downloaded choices (one read, three stores, once per fit); the
        # caller's float-float refit reads status 1
        _ = ridge_per_target_status(res, FP(unsafe_from_address=Int(hfp.unsafe_ptr())), d, t_n, a_n, pt)
    _ = hfp^
    _ = dfp^
    _ = dfw^
    _ = dout^
    _ = dstate^
    _ = dtw^
    _ = dwp^
    _ = dgp^
    _ = dtscr^
    _ = dscr^
    _ = dla^
    _ = dlb^
    _ = dep^
    _ = dkept^
    _ = wit^
