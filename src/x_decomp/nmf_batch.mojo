# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MiniBatchNMF's solver on the host column (lane w736, 2026-12-23): scikit-learn 1.9.1's `MiniBatchNMF._fit_transform`,
`_minibatch_step`, `_minibatch_convergence`, `partial_fit` and `_solve_W` on `Kit[E]`, with NMF's one multiplicative
update (x_decomp/nmf.mojo `nmf_w_update`, `nmf_h_terms`). The GPU column runs x_decomp/nmf_batch_dev.mojo, the same
cells on resident matrices.

What scikit-learn does and this keeps: the mini-batches are the rows in their order, in runs of `batch` (the last run
may be shorter), visited round and round (no draw: the seed is read by the start alone); each step updates W on its
rows, takes the mini-batch's cost, then folds H's terms into the two accumulators, A = rho A + H^(1 / gamma) num and
B = rho B + den, and sets H = (A / B)^gamma (`nmf_gamma`: 1/2 for beta 0, 1 from beta 1 to 2); A starts as H and B as
ones. The penalties are scaled by the mini-batch's own rows.

X is kept once, as its mini-batches: a step copies nothing."""
from std.memory import unsafe_memcpy
from x_decomp.cells import F32Ptr, add, div0
from x_decomp.exec_trait import Exec
from x_decomp.kit import (
    Kit, Mat, OP_ADD, OP_AXPY, OP_DIV, OP_MUL, OP_SCALE, OP_SELECT, OP_SQ, OP_SQDIFF, OP_SQRT, mat_const,
    mat_from, mat_vec_t,
)
from x_decomp.nmf import (
    NMF_F32_EPS, NMF_ZEROS, nmf_beta_check, nmf_divergence_f32, nmf_divergence_words, nmf_err_kind, nmf_floor_small,
    nmf_gamma, nmf_h_terms, nmf_pow, nmf_w_beta, nmf_w_fro, nmf_w_is, nmf_w_kl, nmf_w_kl_num, nmf_w_update,
)
from x_decomp.nmf_batch_words import (
    NMF_BATCH_FIRST, NMF_BATCH_FIT, NMF_BATCH_SOLVE, NmfBatchArgs, NmfBatchTrack,
    nmf_batch_moved_f32, nmf_batch_track_f32,
)
from x_decomp.nmf_native_api import NMFRegularization, nmf_regularization
from x_decomp.select_ops import SEL_MIN


def nmf_batch_share(rows: Int, n: Int) -> Float32:
    """A mini-batch's weight in the smoothed cost: min(rows / (n_samples + 1), 1)."""
    return Float32(min(Float64(rows) / Float64(n + 1), 1.0))


def nmf_batch_count(n: Int, batch: Int) -> Int:
    """The mini-batches of a pass over n rows."""
    return (n + batch - 1) // batch


def nmf_batch_regs(n: Int, d: Int, a: NmfBatchArgs) -> List[NMFRegularization]:
    """Each mini-batch's penalties, made once per fit."""
    var regs = List[NMFRegularization]()
    for b in range(nmf_batch_count(n, a.batch)):  # driver-loop: over the mini-batches of one pass
        regs.append(nmf_regularization(min(a.batch, n - b * a.batch), d, a.alpha_w, a.alpha_h, a.l1_ratio))
    return regs^


def nmf_batch_check(n: Int, d: Int, nc: Int, a: NmfBatchArgs) raises:
    """The shape and option bounds both columns refuse."""
    if n < 1 or d < 1 or nc < 1 or n * d > 2147483647 or n * nc > 2147483647 or nc * d > 2147483647:
        raise Error("x_decomp: nmf shape out of range")
    if a.batch < 1 or a.batch > n:
        raise Error("x_decomp: nmf mini-batch rows out of range")
    nmf_beta_check(a.beta)


def _solve_start[E: Exec](k: Kit[E], M: Mat, nc: Int) raises -> Mat:
    """`_solve_w`'s start word, sqrt(mean(M) / nc), 1 x 1: M's rows alone decide it, so the passes make it once a
    mini-batch and not once a solve (audit w761)."""
    return k.ew1(OP_SQRT, k.ew1(OP_SCALE, k.total(M), 1.0 / (Float64(M.r * M.c) * Float64(nc))), 0.0)


def _solve_w[E: Exec](k: Kit[E], M: Mat, H: Mat, start: Mat, a: NmfBatchArgs, regs: NMFRegularization, bound: Int,
                      eps: Mat) raises -> Mat:
    """`_solve_W`: W of M's rows for a fixed H, from the constant `start` (`_solve_start`), by at most `bound` updates,
    until W moves by at most tol of itself. What does not change with W (X H^T and H H^T for beta 2, H's row sums for
    beta 1) is made once."""
    var W = k.ew2(OP_ADD, Mat(M.r, H.r), start)
    var fixed: Mat
    var gram: Mat
    if a.beta == 2.0:
        fixed = k.mm(M, H, False, True)
        gram = k.mm(H, H, False, True)
    elif a.beta == 1.0:
        fixed = mat_vec_t(k.rowsum(H))
        gram = Mat(0, 0)
    else:
        fixed = Mat(0, 0)
        gram = Mat(0, 0)
    for _ in range(bound):
        var Wn: Mat
        if a.beta == 2.0:
            Wn = nmf_w_fro(k, W, fixed, gram, regs.l1w, regs.l2w)
        elif a.beta == 1.0:
            Wn = nmf_w_kl(k, W, nmf_w_kl_num(k, M, W, H), fixed, regs.l1w, regs.l2w, eps)
        elif a.beta == 0.0:
            Wn = nmf_w_is(k, M, W, H, regs.l1w, regs.l2w, eps)
        else:
            Wn = nmf_w_beta(k, M, W, H, a.beta, regs.l1w, regs.l2w, eps)
        var stop = False
        if a.tol > 0:
            var moved = Float32(k.word(k.total(k.ew2(OP_SQDIFF, Wn, W))))
            var size = Float32(k.word(k.total(k.ew1(OP_SQ, Wn, 0.0))))
            stop = nmf_batch_moved_f32(moved, size, Float32(a.tol))
        W = Wn^
        if stop:
            break
    return W^


def _penalty[E: Exec](k: Kit[E], W: Mat, H: Mat, regs: NMFRegularization) raises -> Mat:
    """The mini-batch cost's penalties: l1w sum W + l1h sum H + l2w sum W^2 + l2h sum H^2, only the ones asked."""
    var p = Mat(1, 1)
    if regs.l1w > 0:
        p = k.ew2s(OP_AXPY, p, k.total(W), regs.l1w)
    if regs.l1h > 0:
        p = k.ew2s(OP_AXPY, p, k.total(H), regs.l1h)
    if regs.l2w > 0:
        p = k.ew2s(OP_AXPY, p, k.total(k.ew1(OP_SQ, W, 0.0)), regs.l2w)
    if regs.l2h > 0:
        p = k.ew2s(OP_AXPY, p, k.total(k.ew1(OP_SQ, H, 0.0)), regs.l2h)
    return p^


def _fold_h[E: Exec](k: Kit[E], M: Mat, W: Mat, H: Mat, mut A: Mat, mut B: Mat, a: NmfBatchArgs,
                     regs: NMFRegularization, eps: Mat, one: Mat, zero: Mat) raises -> Mat:
    """H after one mini-batch (`_multiplicative_update_h` with A, B and rho): the accumulators updated in place."""
    var t = nmf_h_terms(k, M, W, H, a.beta, regs.l1h, regs.l2h, one)
    # a zero denominator is EPSILON; no word of it is below zero (products and penalties of non-negative factors), so
    # the word itself is what is compared (audit w761: |den| was a pass of its own a step)
    var den = k.ew3(OP_SELECT, t.den, t.den, eps, 0.0)
    var gamma = nmf_gamma(a.beta)
    var num: Mat
    if gamma == 0.5:
        num = k.ew2(OP_MUL, t.num, k.ew1(OP_SQ, H, 0.0))
    elif gamma == 1.0:
        num = k.ew2(OP_MUL, t.num, H)
    else:
        num = k.ew2(OP_MUL, t.num, nmf_pow(k, H, 1.0 / gamma))
    A = k.ew2s(OP_AXPY, num, A, a.rho)
    B = k.ew2s(OP_AXPY, den, B, a.rho)
    var Hn = k.ew2(OP_DIV, A, B)
    if gamma == 0.5:
        Hn = k.ew1(OP_SQRT, Hn, 0.0)
    elif gamma != 1.0:
        Hn = nmf_pow(k, Hn, gamma)
    if a.beta <= 1.0:
        Hn = nmf_floor_small(k, Hn, zero)
    return Hn^


def _out(m: Mat, dst: F32Ptr, at: Int):
    """m's words into dst from word `at`."""
    unsafe_memcpy(dest=dst.unsafe_offset(at), src=m.d.unsafe_ptr(), count=m.n())


def nmf_batch_run[E: Exec](
    px: F32Ptr, pw: F32Ptr, ph: F32Ptr, pa: F32Ptr, pb: F32Ptr, n: Int, d: Int, nc: Int, what: Int, a: NmfBatchArgs
) raises -> Int:
    """One mini-batch request (`what`, NMF_BATCH_*) over x (n x d); w (n x nc), h, a and b (nc x d) in place. FIT reads
    and writes w and h and writes a and b; FIRST reads h and NEXT h, a and b, both write h, a and b (w unread); SOLVE
    reads h and writes w. Returns the steps made (0 for SOLVE)."""
    nmf_batch_check(n, d, nc, a)
    var k = Kit[E]()
    var eps = mat_const(NMF_F32_EPS, 1, 1)
    var H = mat_from(ph, nc, d)
    if what == NMF_BATCH_SOLVE:
        var whole = nmf_regularization(n, d, a.alpha_w, a.alpha_h, a.l1_ratio)
        var X = mat_from(px, n, d)
        _out(_solve_w(k, X, H, _solve_start(k, X, nc), a, whole, a.solve_iter, eps), pw, 0)
        return 0
    var one = mat_const(1.0, 1, 1)
    var zero = Mat(1, 1)
    var A: Mat
    var B: Mat
    if what == NMF_BATCH_FIT or what == NMF_BATCH_FIRST:
        A = H.copy()
        B = mat_const(1.0, nc, d)
    else:
        A = mat_from(pa, nc, d)
        B = mat_from(pb, nc, d)
    var steps = 1
    if what != NMF_BATCH_FIT:
        var X = mat_from(px, n, d)
        var whole = nmf_regularization(n, d, a.alpha_w, a.alpha_h, a.l1_ratio)
        var W = _solve_w(k, X, H, _solve_start(k, X, nc), a, whole, a.fresh_iter, eps)
        if a.beta < 1.0:
            W = nmf_floor_small(k, W, zero)
        H = _fold_h(k, X, W, H, A, B, a, whole, eps, one, zero)
    else:
        steps = _passes(k, px, pw, H, A, B, n, d, nc, a, eps, one, zero)
        if a.fresh:
            var whole = nmf_regularization(n, d, a.alpha_w, a.alpha_h, a.l1_ratio)
            var X = mat_from(px, n, d)
            _out(_solve_w(k, X, H, _solve_start(k, X, nc), a, whole, a.solve_iter, eps), pw, 0)
    _out(H, ph, 0)
    _out(A, pa, 0)
    _out(B, pb, 0)
    return steps


def _passes[E: Exec](
    k: Kit[E], px: F32Ptr, pw: F32Ptr, mut H: Mat, mut A: Mat, mut B: Mat, n: Int, d: Int, nc: Int, a: NmfBatchArgs,
    eps: Mat, one: Mat, zero: Mat,
) raises -> Int:
    """The passes over the mini-batches: H, A and B updated, W's words written back (without fresh restarts). Returns
    the steps made."""
    var regs = nmf_batch_regs(n, d, a)
    var count = len(regs)
    var X = List[Mat](capacity=count)
    var W = List[Mat](capacity=count)
    var starts = List[Mat](capacity=count if a.fresh else 0)
    for b in range(count):  # driver-loop: over the mini-batches of one pass
        var lo = b * a.batch
        var rows = min(a.batch, n - lo)
        X.append(mat_from(px.unsafe_offset(lo * d), rows, d))
        if a.fresh:
            starts.append(_solve_start(k, X[b], nc))
        else:
            W.append(mat_from(pw.unsafe_offset(lo * nc), rows, nc))
        if a.beta <= 0.0 and k.word(k.reduce(X[b], SEL_MIN)) == 0.0:
            raise Error(NMF_ZEROS)
    var kind = nmf_err_kind(a.beta)
    var track = NmfBatchTrack(Float32(0), Float32(0), Float32(0), Float32(0), Float32(0))
    var last = a.max_iter * count
    var steps = 0
    while steps < last:  # driver-loop: over the mini-batch steps, bounded by max_iter passes
        var b = steps % count
        steps += 1
        var Wb: Mat
        if a.fresh:
            Wb = _solve_w(k, X[b], H, starts[b], a, regs[b], a.fresh_iter, eps)
        else:
            Wb = nmf_w_update(k, X[b], W[b], H, a.beta, regs[b].l1w, regs[b].l2w, eps)
        if a.beta < 1.0:
            Wb = nmf_floor_small(k, Wb, zero)
        var Hn = _fold_h(k, X[b], Wb, H, A, B, a, regs[b], eps, one, zero)
        if steps > 1:  # scikit-learn tests nothing after the first step
            var rows = X[b].r
            var w = nmf_divergence_words(k, X[b], Wb, H, a.beta)
            var penalty = Float32(k.word(_penalty(k, Wb, H, regs[b])))
            var cost = nmf_batch_cost_f32(kind, w.a, w.b, w.c, penalty, Float32(rows * d), Float32(rows))
            var moved = Float32(k.word(k.total(k.ew2(OP_SQDIFF, Hn, H))))
            var size = Float32(k.word(k.total(k.ew1(OP_SQ, Hn, 0.0))))
            track = nmf_batch_track_f32(
                track, cost, moved, size, nmf_batch_share(rows, n), Float32(a.tol), Int32(a.max_no_improvement)
            )
        H = Hn^
        if not a.fresh:
            W[b] = Wb^
        if track.stop != Float32(0):
            break
    if not a.fresh:
        for b in range(count):  # driver-loop: over the mini-batches of one pass
            _out(W[b], pw, b * a.batch * nc)
    return steps


@always_inline
def nmf_batch_cost_f32(
    kind: Int, a: Float32, b: Float32, c: Float32, penalty: Float32, mc: Float32, rows: Float32
) -> Float32:
    """A mini-batch's mean cost: its divergence and penalties over its rows."""
    return div0(add(nmf_divergence_f32(kind, a, b, c, mc), penalty), rows)
