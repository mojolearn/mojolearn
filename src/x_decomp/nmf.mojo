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

A zero first error (`err0`: the start is the factorization, a rank-one X from
its NNDSVD) never stops the multiplicative update: scikit-learn's ratio is then
NumPy's 0 / 0, which is below no tol, so the fit runs to max_iter and says so
(`nmf_mu_stop_f32`). The coordinate descent's zero first violation stops it, in
scikit-learn by a test of its own."""
from x_decomp.cells import F32Ptr, add, div0, mul, sqrt0, sub
from std.math import sqrt
from x_decomp.exec_trait import Exec
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from core.fit_history import history_at
from x_decomp.kit import (
    Kit, Mat, OP_ABS, OP_ADD, OP_ADDS, OP_AXPY, OP_DIV, OP_EXP, OP_GTS, OP_LOGS, OP_MAXS, OP_MUL, OP_MUZ, OP_RECIP,
    OP_MINS, OP_SCALE, OP_SELECT, OP_SQ, OP_SQDIFF, OP_SQRT, mat_const, mat_eye, mat_from, mat_rows, mat_t,
    mat_vec_t,
)

#: `_expansion_decomp._F32_EPS`
comptime NMF_F32_EPS: Float64 = 1.1920928955078125e-07
#: the `logs` floor of `_err` (FLT_MIN)
comptime NMF_LOG_FLOOR: Float64 = 1.1754943508222875e-38
#: scikit-learn's refusal of a zero in X with a beta at or below 0 (NMF's fit and transform, MiniBatchNMF's fit)
comptime NMF_ZEROS = "ValueError: When beta_loss <= 0 and X contains zeros, the solver may diverge. Please add small values to X, or use a positive beta_loss."
#: `_err`'s three forms: beta 2 (Frobenius), 1 (KL), 0 (IS)
comptime NMF_ERR_FRO = 0
comptime NMF_ERR_KL = 1
comptime NMF_ERR_IS = 2


def nmf_err_kind(beta: Float64) -> Int:
    """The `_err` form of beta: 2, 0, else 1. A beta with no name combines its sums into one word before the cell
    (`nmf_divergence_words`), which Kullback-Leibler's a + b - c returns as it is with b = c = 0: the criterion kernels
    and `nmf_err_f32` have no form of their own for it."""
    if beta == 2.0:
        return NMF_ERR_FRO
    if beta == 0.0:
        return NMF_ERR_IS
    return NMF_ERR_KL


def nmf_gamma(beta: Float64) -> Float64:
    """The exponent of the multiplicative update's ratio (scikit-learn's maximization-minimization gamma, Fevotte and
    Idier 2011): 1 / (2 - beta) below 1, 1 / (beta - 1) above 2, else 1."""
    if beta < 1.0:
        return 1.0 / (2.0 - beta)
    if beta > 2.0:
        return 1.0 / (beta - 1.0)
    return 1.0


def nmf_floors(beta: Float64) -> Bool:
    """Whether `nmf_mu` sets the factors' words below 2^-52 to 0 (`_fit_multiplicative_update`, "necessary for
    stability with beta_loss < 1"): the betas below 1 that have no name. The named losses run the statements they
    always ran, without that step."""
    return beta < 1.0 and beta != 0.0


@always_inline
def nmf_err_f32(kind: Int, a: Float32, b: Float32, c: Float32, mc: Float32) -> Float32:
    """`_err` from its summed words, in float32 cells (host and device alike).
    FRO: a is already sqrt(sum (X - WH)^2). KL: a = sum X log(X / WH),
    b = sum WH, c = sum X, res = (a + b) - c. IS: a = sum X / WH,
    b = sum log(X / WH), res = (a - mc) - b with mc the element count.
    The error is sqrt(2 res), 0 when res <= 0."""
    if kind == NMF_ERR_FRO:
        return a
    return sqrt0(mul(Float32(2), nmf_divergence_f32(kind, a, b, c, mc)))


@always_inline
def nmf_divergence_f32(kind: Int, a: Float32, b: Float32, c: Float32, mc: Float32) -> Float32:
    """scikit-learn's `_beta_divergence` without its square root, from the summed words of `nmf_divergence_words`. FRO:
    a = sum (X - WH)^2, half of it. KL and IS: `nmf_err_f32`'s words and res."""
    if kind == NMF_ERR_FRO:
        return mul(Float32(0.5), a)
    if kind == NMF_ERR_KL:
        return sub(add(a, b), c)
    return sub(sub(a, mc), b)


@always_inline
def nmf_mu_stop_f32(prev: Float32, err: Float32, err0: Float32, tol: Float32) -> Bool:
    """`_mu`'s stop, `(prev - err) / err0 < tol`, in float32 cells. By a zero
    first error the quotient is scikit-learn's: 0 / 0, no number, stops
    nothing, and an error that rose from 0 is minus infinity, below tol."""
    if err0 == Float32(0):
        return prev < err
    return div0(sub(prev, err), err0) < tol


@always_inline
def nmf_cd_stop_f32(viol: Float32, v_init: Float32, tol: Float32) -> Bool:
    """`_cd`'s stop: a zero first violation, or `viol / v_init <= tol`, in
    float32 cells."""
    if v_init == Float32(0):
        return True
    return div0(viol, v_init) <= tol


struct NmfArgs(Copyable, Movable):
    """The solver's Python scalars: beta (any finite number), update_H, max_iter, tol,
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
    var w = nmf_divergence_words(k, M, W, H, beta)
    if kind == NMF_ERR_FRO:
        return sqrt0(w.a)  # the OP_SQRT cell on the one word
    return nmf_err_f32(kind, w.a, w.b, w.c, Float32(M.r * M.c))


@fieldwise_init
struct NmfWords(ImplicitlyCopyable, Movable):
    """The summed words of a divergence, in `nmf_divergence_f32`'s order (0 where the form has none)."""
    var a: Float32
    var b: Float32
    var c: Float32


# ---- A POWER of a non-negative matrix (audit w736a, 2026-12-23: the betas that have no name), ONE body per kit
# (`nmf_pow_dev`: x_decomp/nmf_dev.mojo; x_decomp/nmf_owner.mojo `_err` on its own kit): exp(p log x), the family's own
# cells in this order on every column (OP_LOGS, OP_SCALE, OP_EXP: checks/numerics.mojo identical_log / identical_exp,
# never a vendor's pow). No op code of its own: the elementwise kernel chooses its formula by a run-time code, and one
# more float formula in it is paid by every family's shader (AGENTS.md part 6).


def nmf_pow_pos[E: Exec](k: Kit[E], A: Mat, p: Float64) raises -> Mat:
    """A^p for an A clamped above 0."""
    return k.ew1(OP_EXP, k.ew1(OP_SCALE, k.ew1(OP_LOGS, A, NMF_LOG_FLOOR), p), 0.0)


def nmf_pow[E: Exec](k: Kit[E], A: Mat, p: Float64) raises -> Mat:
    """A^p for A >= 0; a zero stays 0 (whatever p: a zero divisor yields 0 in this family)."""
    return k.ew3(OP_SELECT, A, nmf_pow_pos(k, A, p), A, 0.0)


def _beta_words[E: Exec](k: Kit[E], M: Mat, W: Mat, H: Mat, beta: Float64) raises -> NmfWords:
    """The divergence of a beta that has no name, combined into one word: (sum X^b - b sum X WH^(b-1) + (b-1) sum
    WH^b) / (b (b-1)), the first two sums over X > EPSILON with WH clamped there, the last over the whole product."""
    var P = k.mm(W, H, False, False)
    var kept = k.ew2(OP_MUL, M, k.ew1(OP_GTS, M, NMF_F32_EPS))
    var r = k.total(nmf_pow(k, kept, beta))
    var cross = k.total(k.ew2(OP_MUL, kept, nmf_pow_pos(k, k.ew1(OP_MAXS, P, NMF_F32_EPS), beta - 1.0)))
    r = k.ew2s(OP_AXPY, r, cross, -beta)
    r = k.ew2s(OP_AXPY, r, k.total(nmf_pow(k, P, beta)), beta - 1.0)
    return NmfWords(Float32(k.word(k.ew1(OP_SCALE, r, 1.0 / (beta * (beta - 1.0))))), Float32(0), Float32(0))


def nmf_divergence_words[E: Exec](k: Kit[E], M: Mat, W: Mat, H: Mat, beta: Float64) raises -> NmfWords:
    """The words of the beta-divergence between M and W H (the device's: `nmf_divergence_words_dev`)."""
    var kind = nmf_err_kind(beta)
    if kind == NMF_ERR_FRO:
        return NmfWords(Float32(k.word(k.total(k.ew2(OP_SQDIFF, M, k.mm(W, H, False, False))))), Float32(0), Float32(0))
    if kind == NMF_ERR_KL and beta != 1.0:
        return _beta_words(k, M, W, H, beta)
    var WH = k.ew1(OP_MAXS, k.mm(W, H, False, False), NMF_F32_EPS)
    var keep = k.ew1(OP_GTS, M, NMF_F32_EPS)
    var div = k.ew2(OP_DIV, M, WH)
    if kind == NMF_ERR_KL:
        var sum_wh = Float32(k.word(k.mm(k.colsum(W), k.rowsum(H), False, False)))
        var xlog = Float32(k.word(k.total(k.ew2(OP_MUL, k.ew2(OP_MUL, M, k.ew1(OP_LOGS, div, NMF_LOG_FLOOR)), keep))))
        var xs = Float32(k.word(k.total(k.ew2(OP_MUL, M, keep))))
        return NmfWords(xlog, sum_wh, xs)
    var dsum = Float32(k.word(k.total(k.ew2(OP_MUL, div, keep))))
    var lsum = Float32(k.word(k.total(k.ew2(OP_MUL, k.ew1(OP_LOGS, div, NMF_LOG_FLOOR), keep))))
    return NmfWords(dsum, lsum, Float32(0))


# ---- THE MULTIPLICATIVE UPDATE, one body (lane w736, 2026-12-23): the statements `nmf_mu` held inline, cell for cell
# in the same order, called by `nmf_mu` and by the mini-batch solver (x_decomp/nmf_batch.mojo), and inlined into both.
# The GPU twins (`nmf_w_update_dev`, `nmf_h_terms_dev`, ...) are x_decomp/nmf_dev.mojo's. The three named losses keep
# their own statements; any other beta takes `_beta_terms`.


#: `W[W < eps] = 0` and `H[H < eps] = 0` with NumPy's float64 eps = 2^-52: a word is kept when it is above the float32
#: just below 2^-52 (OP_SELECT keeps x > s)
comptime NMF_SMALL: Float64 = 2.220445916901415e-16


@always_inline
def nmf_floor_small[E: Exec](k: Kit[E], A: Mat, zero: Mat) raises -> Mat:
    """`A[A < eps] = 0` (NMF_SMALL); `zero` 1 x 1."""
    return k.ew3(OP_SELECT, A, A, zero, NMF_SMALL)


@fieldwise_init
struct NmfTerms(Movable):
    """The numerator and denominator of one factor's multiplicative update."""
    var num: Mat
    var den: Mat


@always_inline
def _mu_regs[E: Exec](k: Kit[E], var den: Mat, A: Mat, l1: Float64, l2: Float64) raises -> Mat:
    """The denominator with the penalties of the factor A: + l1, + l2 A."""
    if l1 > 0:
        den = k.ew1(OP_ADDS, den, l1)
    if l2 > 0:
        den = k.ew2s(OP_AXPY, den, A, l2)
    return den^


@always_inline
def _mu_scale[E: Exec](k: Kit[E], A: Mat, num: Mat, den: Mat, gamma: Float64, eps: Mat) raises -> Mat:
    """A (num / den)^gamma, a zero den replaced by EPSILON (`eps`, 1 x 1); `gamma` is `nmf_gamma`'s: 1 leaves the
    ratio, 1/2 (Itakura-Saito's) is its square root."""
    # TOMBSTONE: MOJOLEARN_CLASSICAL_C26_UPDATE_FUSED (its use here: the fused multiplicative update cell) deleted 2026-11-15 by lane/expdel2-17-decomposition (owner lane/expdel2-06-base); code recoverable at 9eacb23639.
    # Restore: git apply experiments/removed/MOJOLEARN_CLASSICAL_C26_UPDATE_FUSED.expdel2-17-decomposition.patch.
    var safe = k.ew3(OP_SELECT, k.ew1(OP_ABS, den, 0.0), den, eps, 0.0)
    var delta = k.ew2(OP_DIV, num, safe)
    if gamma == 0.5:
        delta = k.ew1(OP_SQRT, delta, 0.0)
    elif gamma != 1.0:
        delta = nmf_pow(k, delta, gamma)
    return k.ew2(OP_MUL, A, delta)


def _beta_terms[E: Exec](k: Kit[E], M: Mat, W: Mat, H: Mat, beta: Float64) raises -> NmfTerms:
    """For a beta that has no name: X WH^(beta - 2) and WH^(beta - 1), which the caller multiplies by the other factor.
    WH is clamped at EPSILON where its power is negative, as scikit-learn clamps it."""
    var P = k.mm(W, H, False, False)
    if beta > 2.0:
        return NmfTerms(k.ew2(OP_MUL, M, nmf_pow(k, P, beta - 2.0)), nmf_pow(k, P, beta - 1.0))
    var safe = k.ew1(OP_MAXS, P, NMF_F32_EPS)
    var num = k.ew2(OP_MUL, M, nmf_pow_pos(k, safe, beta - 2.0))
    if beta > 1.0:
        return NmfTerms(num^, nmf_pow(k, P, beta - 1.0))
    return NmfTerms(num^, nmf_pow_pos(k, safe, beta - 1.0))


def nmf_w_beta[E: Exec](k: Kit[E], M: Mat, W: Mat, H: Mat, beta: Float64, l1: Float64, l2: Float64,
                        eps: Mat) raises -> Mat:
    """W's update for a beta that has no name."""
    var t = _beta_terms(k, M, W, H, beta)
    var num = k.mm(t.num, H, False, True)
    var den = _mu_regs(k, k.mm(t.den, H, False, True), W, l1, l2)
    return _mu_scale(k, W, num, den, nmf_gamma(beta), eps)


@always_inline
def nmf_w_fro[E: Exec](k: Kit[E], W: Mat, num: Mat, gram: Mat, l1: Float64, l2: Float64) raises -> Mat:
    """W's update for beta 2 from X H^T (`num`) and H H^T (`gram`), which a caller whose H is fixed keeps."""
    var den = _mu_regs(k, k.mm(W, gram, False, False), W, l1, l2)
    return k.ew3(OP_MUZ, W, num, den, NMF_F32_EPS)


@always_inline
def nmf_w_kl_num[E: Exec](k: Kit[E], M: Mat, W: Mat, H: Mat) raises -> Mat:
    """The numerator of W's update for beta 1: (X / WH) H^T."""
    var WH = k.ew1(OP_MAXS, k.mm(W, H, False, False), NMF_F32_EPS)
    return k.mm(k.ew2(OP_DIV, M, WH), H, False, True)


@always_inline
def nmf_w_kl[E: Exec](k: Kit[E], W: Mat, num: Mat, h_sum: Mat, l1: Float64, l2: Float64, eps: Mat) raises -> Mat:
    """W's update for beta 1 from `nmf_w_kl_num`'s `num` and `h_sum` (1 x nc), the sums of H's rows, which a caller
    whose H is fixed keeps."""
    var den = _mu_regs(k, k.ew2(OP_ADD, Mat(W.r, W.c), h_sum), W, l1, l2)
    return _mu_scale(k, W, num, den, 1.0, eps)


@always_inline
def nmf_w_is[E: Exec](k: Kit[E], M: Mat, W: Mat, H: Mat, l1: Float64, l2: Float64, eps: Mat) raises -> Mat:
    """W's update for beta 0."""
    var WH = k.ew1(OP_MAXS, k.mm(W, H, False, False), NMF_F32_EPS)
    var P = k.ew1(OP_RECIP, WH, 0.0)
    var num = k.mm(k.ew2(OP_DIV, k.ew2(OP_DIV, M, WH), WH), H, False, True)
    var den = _mu_regs(k, k.mm(P, H, False, True), W, l1, l2)
    return _mu_scale(k, W, num, den, 0.5, eps)


@always_inline
def nmf_w_update[E: Exec](k: Kit[E], M: Mat, W: Mat, H: Mat, beta: Float64, l1: Float64, l2: Float64,
                          eps: Mat) raises -> Mat:
    """One multiplicative update of W against H (scikit-learn's `_multiplicative_update_w`)."""
    if beta == 2.0:
        return nmf_w_fro(k, W, k.mm(M, H, False, True), k.mm(H, H, False, True), l1, l2)
    if beta == 1.0:
        return nmf_w_kl(k, W, nmf_w_kl_num(k, M, W, H), mat_vec_t(k.rowsum(H)), l1, l2, eps)
    if beta == 0.0:
        return nmf_w_is(k, M, W, H, l1, l2, eps)
    return nmf_w_beta(k, M, W, H, beta, l1, l2, eps)


@always_inline
def nmf_h_terms[E: Exec](k: Kit[E], M: Mat, W: Mat, H: Mat, beta: Float64, l1: Float64, l2: Float64,
                         one: Mat) raises -> NmfTerms:
    """The terms of one multiplicative update of H against W (scikit-learn's `_multiplicative_update_h` up to its
    `denominator[denominator == 0]`, which each caller applies: OP_MUZ or `_mu_scale` in `nmf_mu`)."""
    var num: Mat
    var den: Mat
    if beta == 2.0:
        num = k.mm(W, M, True, False)
        den = k.mm(k.mm(W, W, True, False), H, False, False)
    elif beta != 1.0 and beta != 0.0:
        var t = _beta_terms(k, M, W, H, beta)
        num = k.mm(W, t.num, True, False)
        den = k.mm(W, t.den, True, False)
    else:
        var WH = k.ew1(OP_MAXS, k.mm(W, H, False, False), NMF_F32_EPS)
        if beta == 1.0:
            num = k.mm(W, k.ew2(OP_DIV, M, WH), True, False)
            var ws = k.colsum(W)
            ws = k.ew3(OP_SELECT, k.ew1(OP_ABS, ws, 0.0), ws, one, 0.0)
            den = k.ew2(OP_ADD, Mat(H.r, H.c), mat_vec_t(ws^))
        else:
            var P = k.ew1(OP_RECIP, WH, 0.0)
            num = k.mm(W, k.ew2(OP_DIV, k.ew2(OP_DIV, M, WH), WH), True, False)
            den = k.mm(W, P, True, False)
    den = _mu_regs(k, den^, H, l1, l2)
    return NmfTerms(num^, den^)


def nmf_mu[E: Exec, HIST: Bool = False](M: Mat, mut W: Mat, mut H: Mat, a: NmfArgs, mut loop: FitLoop) raises -> Int:
    """`NMF._mu` (and `_mu_beta` for any other beta). Returns the iteration
    count. `loop` receives the update loop's clock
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
    var gamma = nmf_gamma(beta)
    var floors = nmf_floors(beta)
    var zero = Mat(1, 1)
    var loop_start = fit_loop_start()
    for i in range(1, a.max_iter + 1):
        it = i
        W = nmf_w_update(k, M, W, H, beta, a.l1w, a.l2w, eps)
        if floors:
            W = nmf_floor_small(k, W, zero)
        if a.update_h:
            var t = nmf_h_terms(k, M, W, H, beta, a.l1h, a.l2h, one)
            if beta == 2.0:
                H = k.ew3(OP_MUZ, H, t.num, t.den, NMF_F32_EPS)
            else:
                H = _mu_scale(k, H, t.num, t.den, gamma, eps)
                if floors:
                    H = nmf_floor_small(k, H, zero)
        if a.tol > 0 and i % 10 == 0:
            var err = nmf_err(k, M, W, H, beta)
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


def nmf_beta_check(beta: Float64) raises:
    """A beta must be a finite number (beta - beta is 0 exactly then)."""
    if beta - beta != 0.0:
        raise Error("ValueError: beta_loss must be a finite number, 'frobenius', 'kullback-leibler' or 'itakura-saito'")


def nmf_args_checked(beta: Float64, update_h: Bool, max_iter: Int, tol: Float64, l1w: Float64, l1h: Float64,
                     l2w: Float64, l2h: Float64, shuffle: Bool, seed: Int, history: Int = 0) raises -> NmfArgs:
    """NmfArgs from the solver's scalars. `history`: NmfArgs.history."""
    nmf_beta_check(beta)
    return NmfArgs(beta, update_h, max_iter, tol, l1w, l1h, l2w, l2h, shuffle, seed, history)


def nmf_solve_run[E: Exec](
    px: F32Ptr, pw: F32Ptr, ph: F32Ptr, n: Int, d: Int, nc: Int, solver: Int, a: NmfArgs, mut loop: FitLoop
) raises -> Int:
    """`NMF._cd` (solver 0) / `_mu` over x (n x d): w (n x nc) and h (nc x d)
    replaced in place (h only when update_H). Returns the iteration count;
    `loop` receives the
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
