# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""linalg.expm of one LARGE matrix on the parallel kit (lane w649, item 1; owed by audit w641a,
docs/plans/OPEN_WORK_0.9.2.md): the same algorithm as the per-matrix unit (pkpd/expm_bodies.mojo `pk_expm`: SciPy's
scaling and squaring with a Pade approximant of degree 3, 5, 7, 9 or 13, Al-Mohy and Higham 2009, Algorithm 6.1, the
exact 1-norms of the powers and SciPy's `_ell`), with every matrix product on the kit's GEMM (`LinKit.mm`: all host
cores on the CPU column, the device GEMM on a GPU column), every 1-norm a kit reduction (`LinKit.onenorm`: abs,
column sums, the max reduction), every elementwise step a kit operation (`LinKit.ew`) and the Pade solve the kit's
LU (`LinKit.gesv`, linalg.solve's body). The per-matrix unit runs one matrix in ONE thread (one device thread, one
host task); for a matrix of order at least `EXPM_WIDE_MIN_ORDER` that one thread is the whole call (AGENTS.md "The
GPU path": no serial one-thread default), so `_expm` (gemm/linalg_fn_entry.mojo) sends such matrices here, one
after another, each one spread over the column.

ONE BODY for the decisions: the degree and the scaling come from the shared scalar functions of
pkpd/expm_bodies.mojo (`PK_EXPM_THETA_*`, `pk_pade_b`, `pk_expm_ell_from`, `pk_expm_s0`, `pk_expm_half_power`) on
the norms this route computed. Every kit operation gives the same words on every column (the kit's contract), the
scalar decisions are host float32 arithmetic through the seams on those words, so the answer is the same on every
column. The route is chosen by the matrix order alone (never by the column, the core count or the stack's length),
so one matrix answers the same words wherever it runs. The words differ from the per-matrix unit's (the kit's GEMM
folds in its own order, and the 1-norms here are SciPy's ||A||_1 of the row-major A where the unit reads A's words
column-major); bits change for matrices of that order, on every column together.

The host scalar reads (`max_word`, `gesv`'s info) are a driver loop over the algorithm's fixed structure: a few
norms, the 2m + 1 powers of each `_ell` estimate, one pivot word; never over rows or elements."""
from std.memory import unsafe_memcpy
from core.host_finite_scan import host_all_finite_f32
from x_decomp.linalg_ops_kit_run import LinKit, OP_ABS, OP_SCALE, OP_DIV, OP_ADD, OP_SUB, OP_AXPY
from pkpd.bodies import pk_a, pk_m, pk_log2, pk_pow, pk_max, pk_min
from pkpd.expm_bodies import (
    PK_EXPM_THETA_3, PK_EXPM_THETA_5, PK_EXPM_THETA_7, PK_EXPM_THETA_9, pk_pade_b, pk_expm_ell_from, pk_expm_s0,
    pk_expm_half_power,
)
from pkpd.codes import PK_EXPM_OK, PK_EXPM_SINGULAR, PK_EXPM_NONFINITE

#: The order from which one matrix takes the wide route. Cost reasoning, every column alike: the per-matrix unit runs
#: about ten n x n products and one LU in one thread, about 10 n^3 fused operations in sequence; the wide route pays
#: about forty kit launches and thirty scalar reads per matrix whatever n is. At n = 64 the one thread's chain is about
#: 2.6e6 dependent operations, longer than the wide route's fixed cost on a GPU column and enough work to spread over
#: the host cores; below it a stack fills the column one matrix per unit and one matrix finishes in less time than the
#: launches would take. A size rule from cost, not a benchmark shape.
comptime EXPM_WIDE_MIN_ORDER = 64


def _scaled_identity(mut kit: LinKit, n: Int, alpha: Float32) raises -> Int:
    var eye = kit.eye(n, n)
    return kit.ew(OP_SCALE, eye, scalar=Float64(alpha))


def _ell(mut kit: LinKit, a: Int, na1: Float32, scale: Float32, m: Int) raises -> Int:
    """SciPy's `_ell(scale * A, m)` (pkpd/expm_bodies.mojo `_ell`'s steps on the kit): ||abs(B)^(2m+1)||_1 as the
    column sums of the power, w = abs(B)^T v from v = 1, each power's vector renormalised by its largest word so the
    27th power never overflows float32. `na1` is ||A||_1."""
    var na = pk_m(na1, scale)
    if not (na > Float32(0)):
        return 0
    var n = kit.r(a)
    var b_abs = kit.ew(OP_ABS, a)
    if scale != Float32(1.0):
        b_abs = kit.ew(OP_SCALE, b_abs, scalar=Float64(scale))
    var v = kit.constant(Float32(1.0), n, 1)
    var log_norm = Float32(0)
    for _ in range(2 * m + 1):  # driver-loop: over the 2m + 1 powers of the estimate
        var w = kit.mm(b_abs, v, ta=True)
        var top = kit.max_word(w)
        if not (top > Float32(0)):
            return 0
        log_norm = pk_a(log_norm, pk_log2(top))
        var c = kit.constant(top)
        v = kit.ew(OP_DIV, w, c)
    return pk_expm_ell_from(log_norm, na, m)


def _pade_low(mut kit: LinKit, a: Int, powers: List[Int], m: Int, mut u: Int, mut v: Int) raises:
    """U and V of degree m in {3, 5, 7, 9}: U = A (sum b_{2k+1} A^{2k}), V = sum b_{2k} A^{2k} (`_pade_low`'s
    steps: each term one fused multiply-add per word, the powers ascending)."""
    var n = kit.r(a)
    var t = _scaled_identity(kit, n, pk_pade_b(m, 1))
    v = _scaled_identity(kit, n, pk_pade_b(m, 0))
    for k in range(1, m // 2 + 1):  # driver-loop: over the approximant's even powers
        var p = powers[k - 1]
        t = kit.ew(OP_AXPY, t, p, scalar=Float64(pk_pade_b(m, 2 * k + 1)))
        v = kit.ew(OP_AXPY, v, p, scalar=Float64(pk_pade_b(m, 2 * k)))
    u = kit.mm(a, t)


def _pade13(mut kit: LinKit, a: Int, a2: Int, a4: Int, a6: Int, s: Int, mut u: Int, mut v: Int) raises:
    """U and V of degree 13 for B = 2^-s A (`_pade13`'s steps, SciPy's `pade13_scaled`)."""
    var n = kit.r(a)
    var f = pk_expm_half_power(s)
    var f2 = pk_m(f, f)
    var f4 = pk_m(f2, f2)
    var f6 = pk_m(f4, f2)
    var b = kit.ew(OP_SCALE, a, scalar=Float64(f))
    var b2 = kit.ew(OP_SCALE, a2, scalar=Float64(f2))
    var b4 = kit.ew(OP_SCALE, a4, scalar=Float64(f4))
    var b6 = kit.ew(OP_SCALE, a6, scalar=Float64(f6))
    var eye = kit.eye(n, n)
    # U2 = B6 (b13 B6 + b11 B4 + b9 B2); U = B (U2 + b7 B6 + b5 B4 + b3 B2 + b1 I)
    var t = kit.ew(OP_SCALE, b6, scalar=Float64(pk_pade_b(13, 13)))
    t = kit.ew(OP_AXPY, t, b4, scalar=Float64(pk_pade_b(13, 11)))
    t = kit.ew(OP_AXPY, t, b2, scalar=Float64(pk_pade_b(13, 9)))
    var q = kit.mm(b6, t)
    t = kit.ew(OP_AXPY, q, b6, scalar=Float64(pk_pade_b(13, 7)))
    t = kit.ew(OP_AXPY, t, b4, scalar=Float64(pk_pade_b(13, 5)))
    t = kit.ew(OP_AXPY, t, b2, scalar=Float64(pk_pade_b(13, 3)))
    t = kit.ew(OP_AXPY, t, eye, scalar=Float64(pk_pade_b(13, 1)))
    u = kit.mm(b, t)
    # V2 = B6 (b12 B6 + b10 B4 + b8 B2); V = V2 + b6 B6 + b4 B4 + b2 B2 + b0 I
    t = kit.ew(OP_SCALE, b6, scalar=Float64(pk_pade_b(13, 12)))
    t = kit.ew(OP_AXPY, t, b4, scalar=Float64(pk_pade_b(13, 10)))
    t = kit.ew(OP_AXPY, t, b2, scalar=Float64(pk_pade_b(13, 8)))
    q = kit.mm(b6, t)
    v = kit.ew(OP_AXPY, q, b6, scalar=Float64(pk_pade_b(13, 6)))
    v = kit.ew(OP_AXPY, v, b4, scalar=Float64(pk_pade_b(13, 4)))
    v = kit.ew(OP_AXPY, v, b2, scalar=Float64(pk_pade_b(13, 2)))
    v = kit.ew(OP_AXPY, v, eye, scalar=Float64(pk_pade_b(13, 0)))


def lin_expm_wide(mut kit: LinKit, a_addr: Int, dst: MutPointer[Float32, MutUntrackedOrigin], n: Int) raises -> Int:
    """dst = expm(A) for the n x n row-major float32 matrix at `a_addr` (n >= 2; the caller's buffer, read in place
    and never written): PK_EXPM_OK, PK_EXPM_SINGULAR (a zero pivot of the Pade denominator, SciPy raises there too)
    or PK_EXPM_NONFINITE (a non-finite answer word; the caller's finite scan refused a non-finite input before)."""
    var a = kit.borrow(a_addr, n, n)
    var a2 = kit.mm(a, a)
    var a4 = kit.mm(a2, a2)
    var a6 = kit.mm(a4, a2)
    var na1 = kit.onenorm(a)
    var d4 = pk_pow(kit.onenorm(a4), Float32(0.25))
    var d6 = pk_pow(kit.onenorm(a6), Float32(1.0 / 6.0))
    var eta_1 = pk_max(d4, d6)
    var m = 0
    var s = 0
    if eta_1 < PK_EXPM_THETA_3 and _ell(kit, a, na1, Float32(1.0), 3) == 0:
        m = 3
    if m == 0 and eta_1 < PK_EXPM_THETA_5 and _ell(kit, a, na1, Float32(1.0), 5) == 0:
        m = 5
    var a8 = -1
    var d8 = Float32(0)
    var eta_3 = Float32(0)
    if m == 0:
        a8 = kit.mm(a4, a4)
        d8 = pk_pow(kit.onenorm(a8), Float32(0.125))
        eta_3 = pk_max(d6, d8)
        if eta_3 < PK_EXPM_THETA_7 and _ell(kit, a, na1, Float32(1.0), 7) == 0:
            m = 7
        elif eta_3 < PK_EXPM_THETA_9 and _ell(kit, a, na1, Float32(1.0), 9) == 0:
            m = 9
    var u = -1
    var v = -1
    if m == 0:
        var a10 = kit.mm(a4, a6)
        var d10 = pk_pow(kit.onenorm(a10), Float32(0.1))
        var eta_5 = pk_min(eta_3, pk_max(d8, d10))
        s = pk_expm_s0(eta_5)
        s = s + _ell(kit, a, na1, pk_expm_half_power(s), 13)
        _pade13(kit, a, a2, a4, a6, s, u, v)
    else:
        var powers: List[Int] = [a2, a4, a6, a8]
        _pade_low(kit, a, powers, m, u, v)
    # X = (V - U)^-1 (V + U): one LU of Q, P's n columns solved (SciPy's `solve(Q, P)`)
    var q = kit.ew(OP_SUB, v, u)
    var p = kit.ew(OP_ADD, v, u)
    var singular = False
    var x = kit.gesv(q, p, singular)
    if singular:
        return PK_EXPM_SINGULAR
    for _ in range(s):  # driver-loop: over the s squarings
        x = kit.mm(x, x)
    # the answer down once into the caller's buffer, then the parallel finite scan (core/host_finite_scan.mojo)
    var words = kit.ptr(x)
    unsafe_memcpy(dest=dst, src=words, count=n * n)
    return PK_EXPM_OK if host_all_finite_f32(dst, n * n) else PK_EXPM_NONFINITE
