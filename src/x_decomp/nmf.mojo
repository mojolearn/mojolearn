# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""NMF's solver loops in Mojo (lane py-runtime-b, 2026-10-05): `_mu`
(frobenius), `_mu_beta` (KL and IS) and `_cd` of
`_expansion_decomp.NMF`, statement for statement on `Kit[E]`
(x_decomp/kit.mojo): the same cells with the same operands, broadcast modes
and float32 scalars (each Python double rounded once, as the binding
boundary rounded it). The scalar tail (the error, the convergence ratios,
the violation sums) is float32 cells (`nmf_err_f32`, `nmf_mu_stop_f32`,
`nmf_cd_stop_f32`, x_decomp/cells.mojo arithmetic), the functions the GPU
loop's criterion kernels call, so every column stops at the same iteration
(lane n4-mds-labelprop-nmf-loops, 2026-11-09: the GPU loop decides on the
device; this was Python's float64 tail, which a Metal kernel cannot run).
The GPU binding runs x_decomp/nmf_dev.mojo, the same statements on resident
matrices.

A zero first error (`err0`) made Python's convergence ratio raise
ZeroDivisionError; the drivers return NMF_ZERO_ERR0 and the caller raises it."""
from x_decomp.cells import F32Ptr, add, div0, mul, sqrt0, sub
from std.math import sqrt
from x_decomp.exec_trait import Exec
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from core.member_history import history_at
from x_decomp.kit import (
    Kit, Mat, OP_ABS, OP_ADD, OP_ADDS, OP_AXPY, OP_DIV, OP_GTS, OP_LOGS, OP_MAXS, OP_MUL, OP_MUZ, OP_RECIP,
    OP_MINS, OP_SCALE, OP_SELECT, OP_SQ, OP_SQDIFF, OP_SQRT, mat_const, mat_eye, mat_from, mat_rows, mat_t,
    mat_vec_t,
)

#: `_expansion_decomp._F32_EPS`
comptime NMF_F32_EPS: Float64 = 1.1920928955078125e-07
#: the `logs` floor of `_err` (FLT_MIN)
comptime NMF_LOG_FLOOR: Float64 = 1.1754943508222875e-38
#: the driver's return when err0 is 0 (Python's ZeroDivisionError)
comptime NMF_ZERO_ERR0 = -1
#: `_err`'s three forms: beta 2 (Frobenius), 1 (KL), 0 (IS)
comptime NMF_ERR_FRO = 0
comptime NMF_ERR_KL = 1
comptime NMF_ERR_IS = 2


def nmf_err_kind(beta: Float64) -> Int:
    """The `_err` form of beta (2, 1, else 0)."""
    if beta == 2.0:
        return NMF_ERR_FRO
    if beta == 1.0:
        return NMF_ERR_KL
    return NMF_ERR_IS


@always_inline
def nmf_err_f32(kind: Int, a: Float32, b: Float32, c: Float32, mc: Float32) -> Float32:
    """`_err` from its summed words, in float32 cells (host and device alike).
    FRO: a is already sqrt(sum (X - WH)^2). KL: a = sum X log(X / WH),
    b = sum WH, c = sum X, res = (a + b) - c. IS: a = sum X / WH,
    b = sum log(X / WH), res = (a - mc) - b with mc the element count.
    The error is sqrt(2 res), 0 when res <= 0."""
    if kind == NMF_ERR_FRO:
        return a
    var res: Float32
    if kind == NMF_ERR_KL:
        res = sub(add(a, b), c)
    else:
        res = sub(sub(a, mc), b)
    return sqrt0(mul(Float32(2), res))


@always_inline
def nmf_mu_stop_f32(prev: Float32, err: Float32, err0: Float32, tol: Float32) -> Bool:
    """`(prev - err) / err0 < tol` in float32 cells (err0 != 0)."""
    return div0(sub(prev, err), err0) < tol


@always_inline
def nmf_cd_stop_f32(viol: Float32, v_init: Float32, tol: Float32) -> Bool:
    """`_cd`'s stop: a zero first violation, or `viol / v_init <= tol`, in
    float32 cells."""
    if v_init == Float32(0):
        return True
    return div0(viol, v_init) <= tol


struct NmfArgs(Copyable, Movable):
    """The solver's Python scalars: beta 2 / 1 / 0, update_H, max_iter, tol,
    the regularization (l1W, l1H, l2W, l2H), shuffle and the seed."""
    var beta: Float64
    var update_h: Bool
    var max_iter: Int
    var tol: Float64
    var l1w: Float64
    var l1h: Float64
    var l2w: Float64
    var l2h: Float64
    var shuffle: Bool
    var seed: Int
    # THE FIT HISTORY (lane w530-t11b, store_history): the host address of the member state's core FitHistory
    # (core/member_history.mojo), begun by the member with the solver's columns (cd: [violation], mu: [error,
    # iteration]); 0 (the default, every transform and every caller that does not ask) runs the loops' [False]
    # variants, the old statements. Read once per solve to pick the variant.
    var history: Int

    def __init__(out self, beta: Float64, update_h: Bool, max_iter: Int, tol: Float64, l1w: Float64,
                 l1h: Float64, l2w: Float64, l2h: Float64, shuffle: Bool, seed: Int, history: Int = 0):
        self.beta = beta
        self.update_h = update_h
        self.max_iter = max_iter
        self.tol = tol
        self.l1w = l1w
        self.l1h = l1h
        self.l2w = l2w
        self.l2h = l2h
        self.shuffle = shuffle
        self.seed = seed
        self.history = history


def nmf_err[E: Exec](k: Kit[E], M: Mat, W: Mat, H: Mat, beta: Float64) raises -> Float32:
    """`NMF._err`: sklearn `_beta_divergence(..., square_root=True)`, the
    summed words combined by `nmf_err_f32`."""
    var kind = nmf_err_kind(beta)
    if kind == NMF_ERR_FRO:
        var e = Float32(k.word(k.ew1(OP_SQRT, k.total(k.ew2(OP_SQDIFF, M, k.mm(W, H, False, False))), 0.0)))
        return nmf_err_f32(kind, e, Float32(0), Float32(0), Float32(0))
    var WH = k.ew1(OP_MAXS, k.mm(W, H, False, False), NMF_F32_EPS)
    var keep = k.ew1(OP_GTS, M, NMF_F32_EPS)
    var div = k.ew2(OP_DIV, M, WH)
    if kind == NMF_ERR_KL:
        var sum_wh = Float32(k.word(k.mm(k.colsum(W), k.rowsum(H), False, False)))
        var xlog = Float32(k.word(k.total(k.ew2(OP_MUL, k.ew2(OP_MUL, M, k.ew1(OP_LOGS, div, NMF_LOG_FLOOR)), keep))))
        var xs = Float32(k.word(k.total(k.ew2(OP_MUL, M, keep))))
        return nmf_err_f32(kind, xlog, sum_wh, xs, Float32(0))
    var dsum = Float32(k.word(k.total(k.ew2(OP_MUL, div, keep))))
    var lsum = Float32(k.word(k.total(k.ew2(OP_MUL, k.ew1(OP_LOGS, div, NMF_LOG_FLOOR), keep))))
    return nmf_err_f32(kind, dsum, lsum, Float32(0), Float32(M.r * M.c))


def _mu_ratio[E: Exec](k: Kit[E], M: Mat, W: Mat, H: Mat, beta: Float64, mut P: Mat) raises -> Mat:
    """`NMF._mu_ratio`: X / WH (KL) or X / WH^2 (IS) with WH clamped at
    EPSILON; P = WH^-1 for IS."""
    var WH = k.ew1(OP_MAXS, k.mm(W, H, False, False), NMF_F32_EPS)
    if beta == 1.0:
        return k.ew2(OP_DIV, M, WH)
    P = k.ew1(OP_RECIP, WH, 0.0)
    return k.ew2(OP_DIV, k.ew2(OP_DIV, M, WH), WH)


def nmf_mu[E: Exec, HIST: Bool = False](M: Mat, mut W: Mat, mut H: Mat, a: NmfArgs, mut loop: FitLoop) raises -> Int:
    """`NMF._mu` (and `_mu_beta` for beta 1 / 0). Returns the iteration
    count, or NMF_ZERO_ERR0. `loop` receives the update loop's clock
    (core/fit_loop_clock.mojo: read once before the first update and once
    after the last). HIST (store_history, lane w530-t11b): each error test
    (every 10 iterations, tol > 0) adds the row [error, iteration] to the
    FitHistory at `a.history`, the error the test just compared; [False] is
    the old statements."""
    var k = Kit[E]()
    var beta = a.beta
    var err0 = nmf_err(k, M, W, H, beta)
    var prev = err0
    var it = 0
    var eps = mat_const(NMF_F32_EPS, 1, 1)
    var one = mat_const(1.0, 1, 1)
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C26_PRODUCTS (its use here: the fixed-H products computed once) deleted 2026-11-15 by lane/expdel2-17-decomposition (owner lane/expdel2-06-base); code recoverable at e46341292a.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C26_PRODUCTS.expdel2-17-decomposition.patch.
    var loop_start = fit_loop_start()
    for i in range(1, a.max_iter + 1):
        it = i
        if beta == 2.0:
            var num: Mat
            var den: Mat
            num = k.mm(M, H, False, True)
            den = k.mm(W, k.mm(H, H, False, True), False, False)
            if a.l1w > 0:
                den = k.ew1(OP_ADDS, den, a.l1w)
            if a.l2w > 0:
                den = k.ew2s(OP_AXPY, den, W, a.l2w)
            W = k.ew3(OP_MUZ, W, num, den, NMF_F32_EPS)
            if a.update_h:
                num = k.mm(W, M, True, False)
                den = k.mm(k.mm(W, W, True, False), H, False, False)
                if a.l1h > 0:
                    den = k.ew1(OP_ADDS, den, a.l1h)
                if a.l2h > 0:
                    den = k.ew2s(OP_AXPY, den, H, a.l2h)
                H = k.ew3(OP_MUZ, H, num, den, NMF_F32_EPS)
        else:
            var P = Mat(0, 0)
            var R = _mu_ratio(k, M, W, H, beta, P)
            var num = k.mm(R, H, False, True)
            var den: Mat
            if beta == 1.0:
                den = k.ew2(OP_ADD, Mat(W.r, W.c), mat_vec_t(k.rowsum(H)))
            else:
                den = k.mm(P, H, False, True)
            if a.l1w > 0:
                den = k.ew1(OP_ADDS, den, a.l1w)
            if a.l2w > 0:
                den = k.ew2s(OP_AXPY, den, W, a.l2w)
            # TOMBSTONE: MOJOLEARN_CLASSICAL_C26_UPDATE_FUSED (its use here: the fused multiplicative update cell) deleted 2026-11-15 by lane/expdel2-17-decomposition (owner lane/expdel2-06-base); code recoverable at 9eacb23639.
            # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C26_UPDATE_FUSED.expdel2-17-decomposition.patch.
            den = k.ew3(OP_SELECT, k.ew1(OP_ABS, den, 0.0), den, eps, 0.0)
            var delta = k.ew2(OP_DIV, num, den)
            if beta == 0.0:
                delta = k.ew1(OP_SQRT, delta, 0.0)
            W = k.ew2(OP_MUL, W, delta)
            if a.update_h:
                R = _mu_ratio(k, M, W, H, beta, P)
                num = k.mm(W, R, True, False)
                if beta == 1.0:
                    var ws = k.colsum(W)
                    ws = k.ew3(OP_SELECT, k.ew1(OP_ABS, ws, 0.0), ws, one, 0.0)
                    den = k.ew2(OP_ADD, Mat(H.r, H.c), mat_vec_t(ws^))
                else:
                    den = k.mm(W, P, True, False)
                if a.l1h > 0:
                    den = k.ew1(OP_ADDS, den, a.l1h)
                if a.l2h > 0:
                    den = k.ew2s(OP_AXPY, den, H, a.l2h)
                den = k.ew3(OP_SELECT, k.ew1(OP_ABS, den, 0.0), den, eps, 0.0)
                var delta = k.ew2(OP_DIV, num, den)
                if beta == 0.0:
                    delta = k.ew1(OP_SQRT, delta, 0.0)
                H = k.ew2(OP_MUL, H, delta)
        if a.tol > 0 and i % 10 == 0:
            var err = nmf_err(k, M, W, H, beta)
            if err0 == Float32(0):
                return NMF_ZERO_ERR0
            comptime if HIST:
                # store_history: the device criterion kernel stores the same float32 word (x_decomp/nmf_dev.mojo)
                history_at(a.history)[].add(Float64(err), Float64(i))
            if nmf_mu_stop_f32(prev, err, err0, Float32(a.tol)):
                break
            prev = err
    loop = fit_loop_stop(loop_start, it)
    return it


def _perm[E: Exec](k: Kit[E], kc: Int, a: NmfArgs, mut draws: Int) raises -> List[Int32]:
    """`NMF._perm`: the identity, or with shuffle a Philox draw's stable order."""
    if not a.shuffle:
        var p = List[Int32](length=max(kc, 1), fill=Int32(0))
        for j in range(kc):  # small-loop(kc: components): the identity coordinate order
            p[j] = Int32(j)
        return p^
    draws += 1
    return k.order_small(k.rand(1, kc, a.seed, 200 + draws, 0))


def _cd_side[E: Exec](k: Kit[E], M: Mat, mut W: Mat, Ht: Mat, l1: Float64, l2: Float64,
                      perm: List[Int32], trans: Bool) raises -> Float64:
    """`NMF._cd_side`: one half sweep of W against Ht (W in place)."""
    var HHt = k.mm(Ht, Ht, True, False)
    var XHt = k.mm(M, Ht, trans, False)
    if l2 != 0.0:
        HHt = k.ew2s(OP_AXPY, HHt, mat_eye(HHt.r), l2)
    if l1 != 0.0:
        XHt = k.ew1(OP_ADDS, XHt, -l1)
    return k.cd_rows(W, HHt, XHt, perm)


def nmf_cd[E: Exec, HIST: Bool = False](M: Mat, mut W: Mat, mut H: Mat, a: NmfArgs, mut loop: FitLoop) raises -> Int:
    """`NMF._cd`: W and (update_H) H replaced. Returns the iteration count;
    `loop` receives the sweep loop's clock. HIST (store_history, lane
    w530-t11b): each sweep adds the row [violation] (both halves summed, the
    value the stop divides by the first sweep's) to the FitHistory at
    `a.history`; [False] is the old statements."""
    var k = Kit[E]()
    var draws = 0
    var Ht = mat_t(H)
    var v_init = Float32(0)
    var have_init = False
    var it = 0
    var loop_start = fit_loop_start()
    for i in range(1, a.max_iter + 1):
        it = i
        var perm = _perm(k, W.c, a, draws)
        var viol = Float32(0)
        viol = Float32(_cd_side(k, M, W, Ht, a.l1w, a.l2w, perm, False))
        if a.update_h:
            viol = add(viol, Float32(_cd_side(k, M, Ht, W, a.l1h, a.l2h, _perm(k, W.c, a, draws), True)))
        if not have_init:
            v_init = viol
            have_init = True
        comptime if HIST:
            # store_history: the device criterion kernel stores the same float32 word (x_decomp/nmf_dev.mojo)
            history_at(a.history)[].add(Float64(viol))
        if nmf_cd_stop_f32(viol, v_init, Float32(a.tol)):
            break
    loop = fit_loop_stop(loop_start, it)
    if a.update_h:
        H = mat_t(Ht)
    return it


def nmf_args_checked(beta: Float64, update_h: Bool, max_iter: Int, tol: Float64, l1w: Float64, l1h: Float64,
                     l2w: Float64, l2h: Float64, shuffle: Bool, seed: Int, history: Int = 0) raises -> NmfArgs:
    """NmfArgs from the solver's scalars; beta must be 2, 1 or 0. `history`: NmfArgs.history."""
    if beta != 2.0 and beta != 1.0 and beta != 0.0:
        raise Error("x_decomp: nmf beta is 2, 1 or 0")
    return NmfArgs(beta, update_h, max_iter, tol, l1w, l1h, l2w, l2h, shuffle, seed, history)


def nmf_solve_run[E: Exec](
    px: F32Ptr, pw: F32Ptr, ph: F32Ptr, n: Int, d: Int, nc: Int, solver: Int, a: NmfArgs, mut loop: FitLoop
) raises -> Int:
    """`NMF._cd` (solver 0) / `_mu` over x (n x d): w (n x nc) and h (nc x d)
    replaced in place (h only when update_H). Returns the iteration count, or
    NMF_ZERO_ERR0 (the caller raises ZeroDivisionError); `loop` receives the
    solver loop's clock (the host column: no device to wait on)."""
    if n * d > 2147483647 or n * nc > 2147483647 or nc * d > 2147483647:
        raise Error("x_decomp: nmf shape out of range")
    if solver == 0 and a.beta != 2.0:
        raise Error("x_decomp: nmf cd takes beta 2")
    var it = 0
    var X = mat_from(px, n, d)
    var W = mat_from(pw, n, nc)
    var H = mat_from(ph, nc, d)
    # store_history (lane w530-t11b): the loop's variant chosen once per solve; 0 runs the old statements
    if solver == 0:
        if a.history != 0:
            it = nmf_cd[E, True](X, W, H, a, loop)
        else:
            it = nmf_cd[E](X, W, H, a, loop)
    elif a.history != 0:
        it = nmf_mu[E, True](X, W, H, a, loop)
    else:
        it = nmf_mu[E](X, W, H, a, loop)
    for i in range(n * nc):
        pw.unsafe_store(i, W.d[i])
    for i in range(nc * d):
        ph.unsafe_store(i, H.d[i])
    return it


def _nrm_or0(v: Float64) -> Float64:
    """Python's `1.0 / v if v else 0.0`."""
    return 1.0 / v if v != 0.0 else 0.0


def _f32_prod(a: Float64, b: Float64) -> Float64:
    """`_f32(_f32(a) * _f32(b))`: the binary64 product of two float32
    values (exact), rounded once to float32."""
    return Float64(Float32(Float64(Float32(a)) * Float64(Float32(b))))


def nmf_nndsvd[E: Exec](U: Mat, S: Mat, Vt: Mat, nc: Int, mut W: Mat, mut H: Mat) raises:
    """`NMF._init`'s per-component nndsvd loop (lane py-runtime-b): W (n x
    nc) the stacked factor columns, H (nc x d) the stacked factor rows, from
    the thin SVD (U n x r, S 1 x r, Vt r x d), the same cells per
    component."""
    var k = Kit[E]()
    var n = U.r
    var d = Vt.c
    var Ut = mat_t(U)
    W = Mat(n, nc)
    var Wt = Mat(nc, n)
    H = Mat(nc, d)
    for j in range(nc):  # small-loop(nc: components): one factor pair per component, each a whole-matrix cell chain
        var x = mat_vec_t(mat_rows(Ut, j, j + 1))
        var y = mat_rows(Vt, j, j + 1)
        var sj = Mat(1, 1)
        sj.d[0] = S.d[j]
        var wc: Mat
        var hr: Mat
        if j == 0:
            var r = k.ew1(OP_SQRT, sj, 0.0)
            wc = k.ew2(OP_MUL, k.ew1(OP_ABS, x, 0.0), r)
            hr = k.ew2(OP_MUL, k.ew1(OP_ABS, y, 0.0), r)
        else:
            var xp = k.ew1(OP_MAXS, x, 0.0)
            var yp = k.ew1(OP_MAXS, y, 0.0)
            var xn = k.ew1(OP_ABS, k.ew1(OP_MINS, x, 0.0), 0.0)
            var yn = k.ew1(OP_ABS, k.ew1(OP_MINS, y, 0.0), 0.0)
            var xpn = _vnorm(k, xp)
            var ypn = _vnorm(k, yp)
            var xnn = _vnorm(k, xn)
            var ynn = _vnorm(k, yn)
            var mp = _f32_prod(xpn, ypn)
            var mn = _f32_prod(xnn, ynn)
            var u: Mat
            var v: Mat
            var sigma: Float64
            if mp > mn:
                u = k.ew1(OP_SCALE, xp, _nrm_or0(xpn))
                v = k.ew1(OP_SCALE, yp, _nrm_or0(ypn))
                sigma = mp
            else:
                u = k.ew1(OP_SCALE, xn, _nrm_or0(xnn))
                v = k.ew1(OP_SCALE, yn, _nrm_or0(ynn))
                sigma = mn
            var lbd = k.ew1(OP_SQRT, k.ew1(OP_SCALE, sj, sigma), 0.0)
            wc = k.ew2(OP_MUL, u, lbd)
            hr = k.ew2(OP_MUL, v, lbd)
        Kit[E].place_row(Wt, wc, j)
        Kit[E].place_row(H, hr, j)
    W = mat_t(Wt)


def _vnorm[E: Exec](k: Kit[E], v: Mat) raises -> Float64:
    """`_norm`: sqrt(total(v^2)) read as a float."""
    return k.word(k.ew1(OP_SQRT, k.total(k.ew1(OP_SQ, v, 0.0)), 0.0))


def nmf_nndsvd_run[E: Exec](
    pu: F32Ptr, ps: F32Ptr, pv: F32Ptr, pw: F32Ptr, ph: F32Ptr, n: Int, d: Int, r: Int, nc: Int
) raises -> Int:
    """`nmf_nndsvd` over u (n x r), s (r), vt (r x d); w (n x nc) and h
    (nc x d) written. Returns nc."""
    if nc > r or n * r > 2147483647 or r * d > 2147483647 or n * nc > 2147483647:
        raise Error("x_decomp: nndsvd shape out of range")
    var W = Mat(0, 0)
    var H = Mat(0, 0)
    nmf_nndsvd[E](mat_from(pu, n, r), mat_from(ps, 1, r), mat_from(pv, r, d), nc, W, H)
    for i in range(n * nc):
        pw.unsafe_store(i, W.d[i])
    for i in range(nc * d):
        ph.unsafe_store(i, H.d[i])
    return nc
