# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The matrix exponential of one small dense matrix (lane pk-ode-1): scaling and squaring with a Pade approximant of
degree 3, 5, 7, 9 or 13, chosen as SciPy's `scipy.linalg.expm` chooses it (Al-Mohy and Higham 2009, "A New Scaling and
Squaring Algorithm for the Matrix Exponential", SIAM J. Matrix Anal. Appl. 31(3), Algorithm 6.1, with the exact
1-norms of the powers that SciPy uses for small matrices and its backward-error correction `_ell`).

One call is one matrix: the batched forms run one matrix per device thread or per host task (pkpd/kernels.mojo,
pkpd/pkpd_run.mojo). The thresholds theta_m and the coefficients c_{2m+1} are SciPy's double-precision values, so the
degree and the scaling are SciPy's for the same norms (conservative for float32 words: the float32 result is never
under-scaled). The Pade solve (V - U) X = V + U is `lu_solve` (core/lu_inverse.mojo: the repo's one small LU with partial
pivoting, then the n right-hand columns solved in place, as SciPy's `solve(Q, P)`).

Workspace: `pk_expm_ws_words(n)` float32 words and n int32 pivot words per matrix.
"""
from core.lu_inverse import lu_solve
from pkpd.bodies import (
    FPtr, IPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_abs, pk_log2, pk_pow, pk_ceil, pk_mm, pk_copy, pk_identity,
    pk_onenorm, pk_finite, pk_max, pk_min, pk_fill, pk_exp,
)

#: Matrices of n x n words in the workspace: A, A2, A4, A6, A8, A10, U, V, T, Q, R.
comptime PK_EXPM_MATS = 10  # the inverse's slot (_W_R) went with the solve
from pkpd.expm_call import PK_EXPM_OK, PK_EXPM_SINGULAR, PK_EXPM_NONFINITE

comptime _W_A = 0
comptime _W_A2 = 1
comptime _W_A4 = 2
comptime _W_A6 = 3
comptime _W_A8 = 4
comptime _W_A10 = 5
comptime _W_U = 6
comptime _W_V = 7
comptime _W_T = 8
comptime _W_Q = 9


@always_inline
def pk_expm_ws_words(n: Int) -> Int:
    return PK_EXPM_MATS * n * n + n


# ---- the degree and scaling decisions, ONE body for both routes (lane w649): pkpd/expm_rules.mojo (the theta
# constants, pk_pade_b, pk_expm_log2_c, pk_expm_ell_from, pk_expm_s0, pk_expm_half_power; moved there unchanged by
# lane w653 so the gemm family's wide route reaches them through an allowed leaf), used by the per-matrix unit below
# (`pk_expm`) and by gemm/linalg_expm_wide.mojo `lin_expm_wide`.
from pkpd.expm_rules import (
    pk_pade_b, pk_expm_log2_c, PK_EXPM_THETA_3, PK_EXPM_THETA_5, PK_EXPM_THETA_7, PK_EXPM_THETA_9, PK_EXPM_THETA_13,
    pk_expm_ell_from, pk_expm_s0, pk_expm_half_power,
)


def _ell(ws: FPtr, wb: Int, n: Int, scale: Float32, m: Int) -> Int:
    """SciPy's `_ell(scale * A, m)`: max(ceil(log2(alpha / u) / (2m)), 0), alpha = ||abs(B)^(2m+1)||_1 /
    (||B||_1 c_m), u = 2^-53. The power's norm is carried as a log2 (each product's vector renormalised by its largest
    word), so the 27th power never overflows float32. Scratch: the T block (first 2n words)."""
    var a_at = wb + _W_A * n * n
    var v_at = wb + _W_T * n * n
    var w_at = v_at + n
    var na = pk_m(pk_onenorm(ws, a_at, n), scale)
    if not (na > Float32(0)):
        return 0
    pk_fill(ws, v_at, n, Float32(1.0))
    var log_norm = Float32(0)
    var p = 2 * m + 1
    for _ in range(p):
        # w = abs(B)^T v, B = scale * A
        var top = Float32(0)
        for j in range(n):
            var acc = Float32(0)
            for i in range(n):
                acc = pk_fma(pk_m(pk_abs(ws[unsafe_offset=a_at + i + j * n]), scale), ws[unsafe_offset=v_at + i], acc)
            ws[unsafe_offset=w_at + j] = acc
            if acc > top:
                top = acc
        if not (top > Float32(0)):
            return 0
        log_norm = pk_a(log_norm, pk_log2(top))
        for j in range(n):
            ws[unsafe_offset=v_at + j] = pk_q(ws[unsafe_offset=w_at + j], top)
    return pk_expm_ell_from(log_norm, na, m)


@always_inline
def _axpy_mat(ws: FPtr, dst: Int, alpha: Float32, src: Int, nn: Int):
    """dst += alpha * src over nn words."""
    for i in range(nn):
        ws[unsafe_offset=dst + i] = pk_fma(alpha, ws[unsafe_offset=src + i], ws[unsafe_offset=dst + i])


@always_inline
def _set_scaled_identity(ws: FPtr, dst: Int, alpha: Float32, n: Int):
    for j in range(n):
        for i in range(n):
            ws[unsafe_offset=dst + i + j * n] = alpha if i == j else Float32(0.0)


def _pade_low(ws: FPtr, wb: Int, n: Int, m: Int):
    """U and V of degree m in {3, 5, 7, 9}: U = A (sum b_{2k+1} A^{2k}), V = sum b_{2k} A^{2k}."""
    var nn = n * n
    var t_at = wb + _W_T * nn
    var v_at = wb + _W_V * nn
    _set_scaled_identity(ws, t_at, pk_pade_b(m, 1), n)
    _set_scaled_identity(ws, v_at, pk_pade_b(m, 0), n)
    var half = m // 2
    for k in range(1, half + 1):
        var power: Int
        if k == 1:
            power = _W_A2
        elif k == 2:
            power = _W_A4
        elif k == 3:
            power = _W_A6
        else:
            power = _W_A8
        _axpy_mat(ws, t_at, pk_pade_b(m, 2 * k + 1), wb + power * nn, nn)
        _axpy_mat(ws, v_at, pk_pade_b(m, 2 * k), wb + power * nn, nn)
    pk_mm(ws, wb + _W_A * nn, ws, t_at, ws, wb + _W_U * nn, n)


def _pade13(ws: FPtr, wb: Int, n: Int, s: Int):
    """U and V of degree 13 for B = 2^-s A (SciPy's `pade13_scaled`): the powers are scaled in place
    (B2 = 2^-2s A2, B4 = 2^-4s A4, B6 = 2^-6s A6)."""
    var nn = n * n
    var f = pk_expm_half_power(s)
    var f2 = pk_m(f, f)
    var f4 = pk_m(f2, f2)
    var f6 = pk_m(f4, f2)
    for i in range(nn):
        ws[unsafe_offset=wb + _W_A * nn + i] = pk_m(ws[unsafe_offset=wb + _W_A * nn + i], f)
        ws[unsafe_offset=wb + _W_A2 * nn + i] = pk_m(ws[unsafe_offset=wb + _W_A2 * nn + i], f2)
        ws[unsafe_offset=wb + _W_A4 * nn + i] = pk_m(ws[unsafe_offset=wb + _W_A4 * nn + i], f4)
        ws[unsafe_offset=wb + _W_A6 * nn + i] = pk_m(ws[unsafe_offset=wb + _W_A6 * nn + i], f6)
    var b2 = wb + _W_A2 * nn
    var b4 = wb + _W_A4 * nn
    var b6 = wb + _W_A6 * nn
    var t_at = wb + _W_T * nn
    var q_at = wb + _W_Q * nn
    # U2 = B6 (b13 B6 + b11 B4 + b9 B2) into Q via T
    for i in range(nn):
        var w = pk_m(pk_pade_b(13, 13), ws[unsafe_offset=b6 + i])
        w = pk_fma(pk_pade_b(13, 11), ws[unsafe_offset=b4 + i], w)
        ws[unsafe_offset=t_at + i] = pk_fma(pk_pade_b(13, 9), ws[unsafe_offset=b2 + i], w)
    pk_mm(ws, b6, ws, t_at, ws, q_at, n)
    # T = U2 + b7 B6 + b5 B4 + b3 B2 + b1 I ; U = B T
    for j in range(n):
        for i in range(n):
            var at = i + j * n
            var w = pk_fma(pk_pade_b(13, 7), ws[unsafe_offset=b6 + at], ws[unsafe_offset=q_at + at])
            w = pk_fma(pk_pade_b(13, 5), ws[unsafe_offset=b4 + at], w)
            w = pk_fma(pk_pade_b(13, 3), ws[unsafe_offset=b2 + at], w)
            if i == j:
                w = pk_a(w, pk_pade_b(13, 1))
            ws[unsafe_offset=t_at + at] = w
    pk_mm(ws, wb + _W_A * nn, ws, t_at, ws, wb + _W_U * nn, n)
    # V2 = B6 (b12 B6 + b10 B4 + b8 B2) into Q via T ; V = V2 + b6 B6 + b4 B4 + b2 B2 + b0 I
    for i in range(nn):
        var w = pk_m(pk_pade_b(13, 12), ws[unsafe_offset=b6 + i])
        w = pk_fma(pk_pade_b(13, 10), ws[unsafe_offset=b4 + i], w)
        ws[unsafe_offset=t_at + i] = pk_fma(pk_pade_b(13, 8), ws[unsafe_offset=b2 + i], w)
    pk_mm(ws, b6, ws, t_at, ws, q_at, n)
    var v_at = wb + _W_V * nn
    for j in range(n):
        for i in range(n):
            var at = i + j * n
            var w = pk_fma(pk_pade_b(13, 6), ws[unsafe_offset=b6 + at], ws[unsafe_offset=q_at + at])
            w = pk_fma(pk_pade_b(13, 4), ws[unsafe_offset=b4 + at], w)
            w = pk_fma(pk_pade_b(13, 2), ws[unsafe_offset=b2 + at], w)
            if i == j:
                w = pk_a(w, pk_pade_b(13, 0))
            ws[unsafe_offset=v_at + at] = w


def pk_expm(ws: FPtr, wb: Int, piv: IPtr, pb: Int, n: Int, a: FPtr, ab: Int, dst: FPtr, db: Int) -> Int:
    """dst = expm(A) for the n x n column-major matrix at a[ab..] (any n: the caller's workspace holds
    pk_expm_ws_words(n) words at wb and n pivot words at pb; lane w641). Returns PK_EXPM_OK, or
    PK_EXPM_NONFINITE for a non-finite input word, or PK_EXPM_SINGULAR when the Pade denominator has a zero pivot
    (SciPy raises for that case as well). `dst` may alias `a`."""
    var nn = n * n
    for i in range(nn):
        var v = a[unsafe_offset=ab + i]
        if not pk_finite(v):
            return PK_EXPM_NONFINITE
        ws[unsafe_offset=wb + _W_A * nn + i] = v
    if n == 1:
        dst[unsafe_offset=db] = pk_exp(ws[unsafe_offset=wb])
        return PK_EXPM_OK
    var a_at = wb + _W_A * nn
    pk_mm(ws, a_at, ws, a_at, ws, wb + _W_A2 * nn, n)
    pk_mm(ws, wb + _W_A2 * nn, ws, wb + _W_A2 * nn, ws, wb + _W_A4 * nn, n)
    pk_mm(ws, wb + _W_A4 * nn, ws, wb + _W_A2 * nn, ws, wb + _W_A6 * nn, n)
    var d4 = pk_pow(pk_onenorm(ws, wb + _W_A4 * nn, n), Float32(0.25))
    var d6 = pk_pow(pk_onenorm(ws, wb + _W_A6 * nn, n), Float32(1.0 / 6.0))
    var m = 0
    var s = 0
    var eta_1 = pk_max(d4, d6)
    if eta_1 < PK_EXPM_THETA_3 and _ell(ws, wb, n, Float32(1.0), 3) == 0:
        m = 3
    if m == 0 and eta_1 < PK_EXPM_THETA_5 and _ell(ws, wb, n, Float32(1.0), 5) == 0:
        m = 5
    var d8 = Float32(0)
    var eta_3 = Float32(0)
    if m == 0:
        pk_mm(ws, wb + _W_A4 * nn, ws, wb + _W_A4 * nn, ws, wb + _W_A8 * nn, n)
        d8 = pk_pow(pk_onenorm(ws, wb + _W_A8 * nn, n), Float32(0.125))
        eta_3 = pk_max(d6, d8)
        if eta_3 < PK_EXPM_THETA_7 and _ell(ws, wb, n, Float32(1.0), 7) == 0:
            m = 7
        elif eta_3 < PK_EXPM_THETA_9 and _ell(ws, wb, n, Float32(1.0), 9) == 0:
            m = 9
    if m == 0:
        pk_mm(ws, wb + _W_A4 * nn, ws, wb + _W_A6 * nn, ws, wb + _W_A10 * nn, n)
        var d10 = pk_pow(pk_onenorm(ws, wb + _W_A10 * nn, n), Float32(0.1))
        var eta_4 = pk_max(d8, d10)
        var eta_5 = pk_min(eta_3, eta_4)
        s = pk_expm_s0(eta_5)
        s = s + _ell(ws, wb, n, pk_expm_half_power(s), 13)
        m = 13
        _pade13(ws, wb, n, s)
    else:
        _pade_low(ws, wb, n, m)
    # Q = V - U (in place into Q), P = V + U (into T); X = Q^-1 P
    var q_at = wb + _W_Q * nn
    var t_at = wb + _W_T * nn
    var u_at = wb + _W_U * nn
    var v_at = wb + _W_V * nn
    for i in range(nn):
        ws[unsafe_offset=q_at + i] = pk_s(ws[unsafe_offset=v_at + i], ws[unsafe_offset=u_at + i])
        ws[unsafe_offset=t_at + i] = pk_a(ws[unsafe_offset=v_at + i], ws[unsafe_offset=u_at + i])
    # X = Q^-1 P as SciPy's `solve(Q, P)`: one LU of Q, the n columns of P solved in place (T). The earlier
    # inverse-then-multiply rounded the inverse's words first (exp of the nilpotent [[0, 3], [0, 0]] gave 3.0000002
    # where the solve's back substitution is exact: pkpd_check test_expm_rotation_and_nilpotent).
    var info = lu_solve(ws, q_at, ws, t_at, n, piv, pb, n)
    if info != Int32(0):
        return PK_EXPM_SINGULAR
    # X into U, then s squarings alternating U <-> V
    for i in range(nn):
        ws[unsafe_offset=u_at + i] = ws[unsafe_offset=t_at + i]
    var cur = u_at
    var other = v_at
    for _ in range(s):
        pk_mm(ws, cur, ws, cur, ws, other, n)
        var swap = cur
        cur = other
        other = swap
    for i in range(nn):
        var v = ws[unsafe_offset=cur + i]
        if not pk_finite(v):
            return PK_EXPM_NONFINITE
        dst[unsafe_offset=db + i] = v
    return PK_EXPM_OK


def _closed[A_ROW_MAJOR: Bool](a: FPtr, ab: Int, n: Int) -> Bool:
    """True when every column of the n x n A sums to 0 within the float32 rounding of its entries: |sum_i A_ij| <=
    (n + 2) 2^-23 sum_i |A_ij| (each entry carries up to three roundings of its own formation, the fold n - 1 more,
    and the factor 2 covers both). Such an A is a closed compartmental system, 1^T A = 0, so 1^T exp(t A) = 1^T: no
    float32 word can tell its total from a conserved one."""
    var gamma = pk_m(Float32(n + 2), Float32(1.1920928955078125e-07))  # (n + 2) 2^-23
    for j in range(n):
        var s = Float32(0)
        var mag = Float32(0)
        for i in range(n):
            var v: Float32
            comptime if A_ROW_MAJOR:
                v = a[unsafe_offset=ab + i * n + j]
            else:
                v = a[unsafe_offset=ab + i + j * n]
            s = pk_a(s, v)
            mag = pk_a(mag, pk_abs(v))
        if not (pk_abs(s) <= pk_m(gamma, mag)):
            return False
    return True


def _conserve(mat: FPtr, mb: Int, n: Int, t: Float32, u: FPtr, ub: Int):
    """The exact column totals of exp([[t A, t u], [0, 0]]) for a closed A (`_closed`), restored by scaling each column's
    n state words: column j < n carries a unit of mass, so its states sum to 1; the input column carries the infused
    amount t sum(u). The squaring phase of the exponential doubles the error of 1^T X along the conserved direction at
    every squaring (1^T X^2 = 1^T + 2 delta^T to first order), so a 14-compartment PBPK body at s ~ 10 lost 1.4e-4 of
    its mass per interval (pharmadev_check test_pbpk, 99.9857 of 100 at 8 h; BDF conserved it). The scaling is the
    multiplicative projection onto the invariant: relative accuracy and the sign of every word are kept, and the
    words of an open system (any elimination above float32 resolution) are untouched. fix-native-rest, 2026-12-04."""
    var m = n + 1
    var in_total = Float32(0)
    for i in range(n):
        in_total = pk_a(in_total, pk_m(t, u[unsafe_offset=ub + i]))
    for j in range(m):
        var target = Float32(1.0) if j < n else in_total
        var sigma = Float32(0)
        for i in range(n):
            sigma = pk_a(sigma, mat[unsafe_offset=mb + i + j * m])
        if sigma != Float32(0) and pk_finite(sigma) and target != Float32(0):
            var f = pk_q(target, sigma)
            for i in range(n):
                mat[unsafe_offset=mb + i + j * m] = pk_m(mat[unsafe_offset=mb + i + j * m], f)


def pk_expm_affine[A_ROW_MAJOR: Bool = False](ws: FPtr, wb: Int, piv: IPtr, pb: Int, n: Int, a: FPtr, ab: Int, u: FPtr,
                                             ub: Int, t: Float32, x0: FPtr, xb: Int, dst: FPtr, dbb: Int, mat: FPtr,
                                             mb: Int) -> Int:
    """dst = exp(t A) x0 + (integral_0^t exp(s A) ds) u: the exact solution at time t of dx/dt = A x + u with a
    constant input u (an infusion), from x0. One exponential of the augmented (n + 1) x (n + 1) matrix
    [[t A, t u], [0, 0]], whose last column carries the input integral (Van Loan 1978). `mat` holds (n+1)^2 scratch
    words at mb (the augmented matrix and then its exponential). `dst` must not alias `x0`.
    `A_ROW_MAJOR`: A's n x n words at ab are row-major (A[i, j] at i n + j: the caller's array, `expm_multiply`),
    else column-major (the engine's propagator words). smoke2-pharm, 2026-11-30: expm_multiply passed its row-major
    A to the column-major read and so returned exp(t A') x0 (test_pmx_numerics expm_multiply_grid_and_input: the
    second state stayed 0); plain `expm` is right either way (exp(A')' = exp(A))."""
    var m = n + 1
    for j in range(m):
        for i in range(m):
            var v = Float32(0)
            if i < n and j < n:
                comptime if A_ROW_MAJOR:
                    v = pk_m(t, a[unsafe_offset=ab + i * n + j])
                else:
                    v = pk_m(t, a[unsafe_offset=ab + i + j * n])
            elif i < n and j == n:
                v = pk_m(t, u[unsafe_offset=ub + i])
            mat[unsafe_offset=mb + i + j * m] = v
    var status = pk_expm(ws, wb, piv, pb, m, mat, mb, mat, mb)
    if status != PK_EXPM_OK:
        return status
    if _closed[A_ROW_MAJOR](a, ab, n):
        _conserve(mat, mb, n, t, u, ub)
    for i in range(n):
        var acc = Float32(0)
        for k in range(n):
            acc = pk_fma(mat[unsafe_offset=mb + i + k * m], x0[unsafe_offset=xb + k], acc)
        dst[unsafe_offset=dbb + i] = pk_a(acc, mat[unsafe_offset=mb + i + n * m])
    return PK_EXPM_OK
