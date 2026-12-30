# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MATRIX EQUATIONS (lane w746, 2026-12-23): scipy.linalg's solve_sylvester, solve_continuous_lyapunov,
solve_discrete_lyapunov, solve_continuous_are and solve_discrete_are, float32, composed from the column's own bodies
(DEVICE False the host column, True this library's GPU).

  Sylvester       A X + X B = Q (Bartels and Stewart): A = U R U^H, B = V S V^H in complex Schur form, R Y + Y S = U^H Q V
                  by the recurrence of decomposition/tri_wave_cells.mojo, X = U Y V^H. SciPy's trsyl works on the real forms;
                  the equation solved is the same one, and X is real because the pairs of A and B cancel.
  Lyapunov        B = A^T = U R^H U^H is lower triangular in A's own basis; with the basis reversed it is upper: one Schur
                  form for both sides
  discrete        A X A^T - X + Q = 0: 'direct' (I - kron(A, A)) vec X = vec Q by the kit's LU; 'bilinear' the continuous
                  equation of (A + I)^-1 (A - I), as SciPy
  Riccati         SciPy's extended pencil (van Dooren): H - lambda J of order 2 m + n, balanced by powers of two that keep its
                  structure, its last n columns taken off by a QR factorization, the QZ form ordered with the stable
                  eigenvalues first (decomposition/qz_form_cells.mojo), X = U2 U1^-1 from the first m columns of Z

CARE: once per equation of a stack. Every block is laid out, turned and scaled by the kit, on the call's column. Host loops
are over one matrix's n eigenvalues, exponents or indices. No state."""
from std.memory import unsafe_memcpy
from decomposition.eig_general_cells import GE_EPS, GE_PIVOT_MIN, ge_hypot
from decomposition.eig_general_run import GeRun, ge_balance_exponents
from decomposition.cplx_factor_run import _flipped
from decomposition.cplx_run import cx_form
from core.neural_context import process_ctx
from decomposition.planar_kit import (
    KitPair, MxF32Ptr, MxIntPtr, mx_above, mx_adjoint, mx_at, mx_beside, mx_cols, mx_end, mx_ew, mx_joined,
    mx_joined_there, mx_keep, mx_lend, mx_mul, mx_on, mx_operand, mx_over, mx_parts, mx_qr, mx_scaled, mx_schur_of, mx_solve,
    mx_split, mx_split_there, mx_svd,
)
from decomposition.qz_form_run import GF_SDIM, GF_Z, gf_fields
from decomposition.qz_run import gq_run_device, gq_run_host
from decomposition.schur_order_cells import SO_IUC, SO_LHP
from decomposition.tri_wave_cells import TW_SYLVESTER
from decomposition.tri_wave_run import Planar, planar_on, tw_diagonal, tw_run
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from gemm.linalg_fn_entry import _kit, _permute_axes
from x_decomp.eigh_tridiag_cells import tf_ldexp, tf_mul
from x_decomp.linalg_ops_kit_run import F32_INDEX_MAX, LinKit, OP_ABS, OP_ADD, OP_ADDS, OP_MUL, OP_SCALE, OP_SUB


def _largest_eigenvalue[DEVICE: Bool](t: Planar) raises -> Float32:
    var diagonal = tw_diagonal[DEVICE](t)
    var top = Float32(0.0)
    for i in range(t.rows):  # small-loop(the diagonal: n eigenvalues, once per matrix)
        top = max(top, ge_hypot(diagonal[2 * i], diagonal[2 * i + 1]))
    return top


def _turned(a: MxIntPtr, r: Planar, reverse_only: Bool) raises -> Planar:
    """P R^H P, P the reversal of the order (R square); reverse_only: R P (a factor's columns reversed)."""
    var kit = _kit(a)
    try:
        var x = mx_lend(kit, r)
        if not reverse_only:
            var turned = mx_adjoint(kit, x)
            x = _flipped(kit, turned, True)
        var made = _flipped(kit, x, False)
        var s = mx_keep(kit, made, whole=True)
        _ = len(r.re)  # lent to the kit above
        return s^
    finally:
        kit.close()


def me_sylvester[DEVICE: Bool, PAIRS: Bool = False](a: MxIntPtr, left: Int, m: Int, right: Int, n: Int, q: Int, there: Int,
                                                    mut close: Bool) raises -> Planar:
    """X (m x n) with A X + X B = Q for the real matrices at `left` (m x m), `right` (n x n; 0: B = A^T) and `q`; PAIRS: the
    three are complex64 words (0: B = A^H). there: bits 0, 1 and 2, whether A, B and Q lie on the device. close: an eigenvalue
    of A and one of -B are the same to rounding, and the divisor was raised to the rounding (trsyl). On a GPU the two Schur
    forms, the right side and the solution stay on the device between the steps; the host reads the eigenvalues (the least
    divisor) and a word a row (was one raised)."""
    var r = Planar(0, 0, True)
    var u = Planar(0, 0, True)
    mx_schur_of[DEVICE, PAIRS](a, left, there & 1 != 0, m, r, u)
    var s = Planar(0, 0, True)
    var v = Planar(0, 0, True)
    if right != 0:
        mx_schur_of[DEVICE, PAIRS](a, right, there & 2 != 0, n, s, v)
    else:
        s = _turned(a, r, False)
        v = _turned(a, u, True)
    var c = Planar(0, 0, True)
    var kit = _kit(a)
    try:
        var uk = mx_lend(kit, u)
        var vk = mx_lend(kit, v)
        var qk = mx_operand[PAIRS](kit, q, m, n, there & 4 != 0)
        var half = mx_mul(kit, uk, qk, hx=True)
        var whole = mx_mul(kit, half, vk)
        c = mx_keep(kit, whole, whole=True)
    finally:
        kit.close()
    var top = _largest_eigenvalue[DEVICE](r)
    if right != 0:  # (else B's form is A's turned: its eigenvalues are A's conjugates, of the same sizes)
        top = max(top, _largest_eigenvalue[DEVICE](s))
    var least = max(tf_mul(GE_EPS, top), GE_PIVOT_MIN)
    close = tw_run[TW_SYLVESTER, DEVICE](r, s, c, least)
    var back = _kit(a)
    try:
        var uk = mx_lend(back, u)
        var vk = mx_lend(back, v)
        var ck = mx_lend(back, c)
        var half = mx_mul(back, uk, ck)
        var whole = mx_mul(back, half, vk, hy=True, want_im=PAIRS)
        var x = mx_end(a, back, whole)
        _ = len(u.re)  # lent to the kit above
        _ = len(v.re)
        _ = len(c.re)
        return x^
    finally:
        back.close()


def _kron_of(mut kit: LinKit, outer: Int, n: Int, mut kron: List[Float32]) raises -> Int:
    """The words (i, k, j, l) of an n^2 x n^2 outer product read as (i, j, k, l): a Kronecker product. kron holds them on a
    host kit."""
    var cells = n * n
    if kit.resident and cells * n < F32_INDEX_MAX:
        # on the device: the runs of n words (i, k, j) taken in the order (i, j, k), one gather, nothing downloaded
        var place = kit.zeros(1, cells * n)
        var p = kit.ptr(place)
        for t in range(cells * n):  # small-loop(the gather's index: one word per run of n of the n^4)
            var ij = t // n
            var i = ij // n
            p[unsafe_offset=t] = Float32((i * n + t - ij * n) * n + ij - i * n)
        var runs = kit.reshape(outer, cells * n, n)
        var turned = kit.take_rows(runs, place)
        return kit.reshape(turned, cells, cells)
    kron = List[Float32](unsafe_uninit_length=cells * cells)
    _permute_axes(kit.ptr(outer), mx_at(kron), [n, n, n, n], [0, 2, 1, 3])
    return kit.borrow(Int(kron.unsafe_ptr()), cells, cells)


def me_pair_lyapunov_direct(a: MxIntPtr, there: Bool, x: Int, q: Int, n: Int) raises -> Planar:
    """`me_lyapunov_direct` of complex64 matrices (there: both lie on the device): A X A^H - X + Q = 0 by
    (I - kron(A, conj A)) vec X = vec Q."""
    var cells = n * n
    var words = mx_parts(a, x, cells, 1, there)
    var right = mx_parts(a, q, cells, 1, there)
    var kron_re = List[Float32]()
    var kron_im = List[Float32]()
    var kit = _kit(a)
    try:
        var column = mx_lend(kit, words)
        # every product a_ik conj(a_jl) once
        var outer = mx_mul(kit, column, column, hy=True)
        var product = KitPair(_kron_of(kit, outer.re, n, kron_re), -1)
        if outer.im >= 0:
            product.im = _kron_of(kit, outer.im, n, kron_im)
        var eye = KitPair(kit.eye(cells, cells), -1)
        var lhs = mx_ew(kit, OP_SUB, eye, product)
        var rhs = mx_lend(kit, right)
        var singular = False
        var solved = mx_solve(kit, lhs, rhs, singular)
        if singular:
            raise Error("LinAlgError: A singular matrix detected: slice(s) [0] are singular.")
        var square = KitPair(kit.reshape(solved.re, n, n), kit.reshape(solved.im, n, n) if solved.im >= 0 else -1)
        var answer = mx_end(a, kit, square)
        _ = len(words.re)  # lent to the kit above
        _ = len(right.re)
        _ = len(kron_re)
        _ = len(kron_im)
        return answer^
    finally:
        kit.close()


def me_pair_lyapunov_bilinear[DEVICE: Bool](a: MxIntPtr, there: Bool, x: Int, q: Int, n: Int,
                                            mut close: Bool) raises -> Planar:
    """`me_lyapunov_bilinear` of complex64 matrices (there: both lie on the device): A X A^H - X + Q = 0 through
    C X + X C^H = -2 (A + I)^-1 Q (A + I)^-H. On a GPU C and the right side stay on the device for the second equation."""
    var own = mx_parts(a, x, n, n, there)
    var right = mx_parts(a, q, n, n, there)
    var c = Planar(0, 0, False)
    var d = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var xk = mx_lend(kit, own)
        var qk = mx_lend(kit, right)
        var eye = KitPair(kit.eye(n, n), -1)
        var up = mx_ew(kit, OP_ADD, xk, eye)
        var down = mx_ew(kit, OP_SUB, xk, eye)
        var both = mx_beside(kit, down, qk)
        var singular = False
        var solved = mx_solve(kit, up, both, singular)
        if singular:
            raise Error("LinAlgError: A singular matrix detected: slice(s) [0] are singular.")
        var ck = mx_cols(kit, solved, 0, n)
        var half = mx_cols(kit, solved, n, 2 * n)
        var turned = mx_adjoint(kit, half)
        var other = mx_solve(kit, up, turned, singular)
        var dk = mx_adjoint(kit, other)
        var scaled = mx_scaled(kit, dk, -2.0)
        c = mx_keep(kit, ck)
        d = mx_keep(kit, scaled)
        _ = len(own.re)  # lent to the kit above
        _ = len(right.re)
    finally:
        kit.close()
    comptime if DEVICE:
        var cw = mx_joined_there(a, c)
        var dw = mx_joined_there(a, d)
        # (its bits: A's and Q's)
        var answer = me_sylvester[DEVICE, True](a, Int(cw.unsafe_ptr()), n, 0, n, Int(dw.unsafe_ptr()), 1 | 4, close)
        _ = cw^  # read through their addresses above
        _ = dw^
        return answer^
    else:
        var cw = mx_joined(a, c)
        var dw = mx_joined(a, d)
        var answer = me_sylvester[DEVICE, True](a, Int(cw.unsafe_ptr()), n, 0, n, Int(dw.unsafe_ptr()), 0, close)
        _ = len(cw)  # read through their addresses above
        _ = len(dw)
        return answer^


def me_lyapunov_direct(a: MxIntPtr, x: Int, q: Int, there: Int, n: Int) raises -> Planar:
    """A X A^T - X + Q = 0 (there: bits 0 and 1, whether A and Q lie on the device) through the n^2 equations (I - kron(A, A)) vec X = vec Q (row by row). THE SIZE: four matrices of
    n^4 words (400 MB each at n = 100) and an LU of order n^2; the entry takes this route by itself below n = 10 only."""
    var cells = n * n
    var kron = List[Float32]()
    var kit = _kit(a)
    try:
        # every product a_ik a_jl once, as the outer product of A's words
        var column = mx_on(kit, x, cells, 1, there & 1 != 0)
        var row = kit.reshape(column, 1, cells)
        var outer = kit.mm(column, row)
        var k = _kron_of(kit, outer, n, kron)
        var eye = kit.eye(cells, cells)
        var lhs = kit.ew(OP_SUB, eye, k)
        var rhs = mx_on(kit, q, cells, 1, there & 2 != 0)
        var singular = False
        var solved = kit.gesv(lhs, rhs, singular)
        if singular:
            raise Error("LinAlgError: A singular matrix detected: slice(s) [0] are singular.")
        var square = kit.reshape(solved, n, n)
        var answer = mx_end(a, kit, KitPair(square, -1))
        _ = len(kron)  # lent to the kit above
        return answer^
    finally:
        kit.close()


def me_lyapunov_bilinear[DEVICE: Bool](a: MxIntPtr, x: Int, q: Int, there: Int, n: Int, mut close: Bool) raises -> Planar:
    """A X A^T - X + Q = 0 (there: bits 0 and 1, whether A and Q lie on the device) through C X + X C^T = -2 (A + I)^-1 Q
    (A + I)^-T, C = (A + I)^-1 (A - I)."""
    var c = Planar(0, 0, False)
    var d = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var xk = mx_on(kit, x, n, n, there & 1 != 0)
        var qk = mx_on(kit, q, n, n, there & 2 != 0)
        var eye = kit.eye(n, n)
        var up = kit.ew(OP_ADD, xk, eye)
        var down = kit.ew(OP_SUB, xk, eye)
        var both = kit.hstack2(down, qk)
        var singular = False
        var solved = kit.gesv(up, both, singular)
        if singular:
            raise Error("LinAlgError: A singular matrix detected: slice(s) [0] are singular.")
        var ck = kit.take_cols(solved, 0, n)
        var half = kit.take_cols(solved, n, 2 * n)
        var turned = kit.transpose(half)
        var other = kit.gesv(up, turned, singular)
        var dk = kit.transpose(other)
        var scaled = kit.ew(OP_SCALE, dk, scalar=-2.0)
        c = mx_keep(kit, KitPair(ck, -1))
        d = mx_keep(kit, KitPair(scaled, -1))
    finally:
        kit.close()
    var answer = me_sylvester[DEVICE](a, c.at(0), n, 0, n, d.at(0), 5 if c.on_device() else 0, close)
    _ = len(c.re)  # read through their addresses above
    _ = len(d.re)
    return answer^


# ---------------------------------------------------------------- the Riccati equations


@fieldwise_init
struct RiccatiInput(Copyable, Movable):
    """One equation's matrices by address (float32, row major): a, q, e (m x m), b, s (m x n), r (n x n); e and s 0 when
    they are not given."""
    var a: Int
    var b: Int
    var q: Int
    var r: Int
    var e: Int
    var s: Int
    var m: Int
    var n: Int
    #: which of a, b, q, r, e and s lie on the device: bits 0 to 5
    var there: Int

    @always_inline
    def lies(self, which: Int) -> Bool:
        return (self.there >> which) & 1 != 0


def me_is_symmetric(a: MxIntPtr, x: Int, there: Bool, n: Int) raises -> Bool:
    """SciPy's test of q and r: ||x - x^T||_1 <= 100 spacing(||x||_1). there: x lies on the device."""
    var kit = _kit(a)
    try:
        var xk = mx_on(kit, x, n, n, there)
        var turned = kit.transpose(xk)
        var gap = kit.ew(OP_SUB, xk, turned)
        var size = kit.onenorm(xk)
        var off = kit.onenorm(gap)
        # spacing(x) lies in (eps x / 2, eps x]: the upper end
        return off <= tf_mul(Float32(100.0) * GE_EPS, size)
    finally:
        kit.close()


def me_is_singular(a: MxIntPtr, x: Int, there: Bool, n: Int) raises -> Bool:
    """SciPy's test of r and e: the smallest singular value is 0 or below eps ||x||_1. there: x lies on the device."""
    var kit = _kit(a)
    try:
        var xk = mx_on(kit, x, n, n, there)
        var vt = 0
        var s = kit.svd(xk, vt)
        var least = kit.ptr(s)[unsafe_offset=n - 1]
        var size = kit.onenorm(xk)
        return least == Float32(0.0) or least < tf_mul(GE_EPS, size)
    finally:
        kit.close()


def _half_even(k: Int) -> Int:
    """k / 2 rounded to the nearest whole number, a half to the even one (numpy's round)."""
    var q = k // 2
    if k % 2 != 0 and q % 2 != 0:
        q += 1
    return q


def _pencil[PAIRS: Bool](mut kit: LinKit, x: RiccatiInput, discrete: Bool, mut h: KitPair, mut j: KitPair) raises:
    """The extended pencil h - lambda j of order 2 m + n, laid out by the kit (PAIRS: complex64 matrices; ^H is ^T of real
    ones):
        continuous  [[A, 0, B], [-Q, -A^H, -S], [S^H, B^H, R]] - lambda [[E, 0, 0], [0, E^H, 0], [0, 0, 0]]
        discrete    [[A, 0, B], [-Q, E^H, -S], [S^H, 0, R]] - lambda [[E, 0, 0], [0, A^H, 0], [0, -B^H, 0]]"""
    var m = x.m
    var n = x.n
    var state = mx_operand[PAIRS](kit, x.a, m, m, x.lies(0))
    var control = mx_operand[PAIRS](kit, x.b, m, n, x.lies(1))
    var cost = mx_operand[PAIRS](kit, x.q, m, m, x.lies(2))
    var weight = mx_operand[PAIRS](kit, x.r, n, n, x.lies(3))
    var state_h = mx_adjoint(kit, state)
    var control_h = mx_adjoint(kit, control)
    var mass = KitPair(kit.eye(m, m), -1)
    var mass_h = mass.copy()
    if x.e != 0:
        mass = mx_operand[PAIRS](kit, x.e, m, m, x.lies(4))
        mass_h = mx_adjoint(kit, mass)
    var square = KitPair(kit.zeros(m, m), -1)
    var tall = KitPair(kit.zeros(m, n), -1)
    var flat = KitPair(kit.zeros(n, m), -1)
    var corner = KitPair(kit.zeros(n, n), -1)
    var cross = tall.copy()  # -S
    var cross_h = flat.copy()
    if x.s != 0:
        var mixed = mx_operand[PAIRS](kit, x.s, m, n, x.lies(5))
        cross = mx_scaled(kit, mixed, -1.0)
        cross_h = mx_adjoint(kit, mixed)
    # the middle block column of h, and that of j
    var h_mid = mass_h.copy()
    var h_low = flat.copy()
    var j_mid = state_h.copy()
    var j_low = flat.copy()
    if discrete:
        j_low = mx_scaled(kit, control_h, -1.0)
    else:
        h_mid = mx_scaled(kit, state_h, -1.0)
        h_low = control_h.copy()
        j_mid = mass_h.copy()
    var minus_cost = mx_scaled(kit, cost, -1.0)
    h = _three_by_three(kit, [state^, square.copy(), control^, minus_cost^, h_mid^, cross^, cross_h^, h_low^, weight^])
    j = _three_by_three(kit, [mass^, square.copy(), tall.copy(), square.copy(), j_mid^, tall.copy(), flat^, j_low^, corner^])


def _three_by_three(mut kit: LinKit, blocks: List[KitPair]) raises -> KitPair:
    """The matrix of nine blocks, row by row."""
    var made = KitPair(-1, -1)
    for r in range(3):  # small-loop(the block rows)
        var left = mx_beside(kit, blocks[3 * r], blocks[3 * r + 1])
        var line = mx_beside(kit, left, blocks[3 * r + 2])
        made = line.copy() if r == 0 else mx_above(kit, made, line)
    return made^


def _powers(mut kit: LinKit, e: List[Int32], count: Int, columns: Int) raises -> Int:
    """The count x count matrix of 2^(e_i + columns e_k) (columns 1 or -1): the product of a column and a row of powers of
    two, exact (|e| is at most GE_BALANCE_MAX = 60)."""
    var left = kit.zeros(count, 1)
    var right = kit.zeros(1, count)
    var lp = kit.ptr(left)
    var rp = kit.ptr(right)
    for i in range(count):  # small-loop(one exponent a row)
        lp[unsafe_offset=i] = tf_ldexp(Float32(1.0), Int(e[i]))
        rp[unsafe_offset=i] = tf_ldexp(Float32(1.0), columns * Int(e[i]))
    return kit.mm(left, right)


def _weighed(mut kit: LinKit, x: KitPair, by: Int) raises -> KitPair:
    """x times the real matrix `by`, word by word."""
    return KitPair(kit.ew(OP_MUL, x.re, by), kit.ew(OP_MUL, x.im, by) if x.im >= 0 else -1)


def _moduli(mut kit: LinKit, x: KitPair) raises -> Int:
    """|re| + |im| of every word."""
    var re = kit.ew(OP_ABS, x.re)
    if x.im < 0:
        return re
    var im = kit.ew(OP_ABS, x.im)
    return kit.ew(OP_ADD, re, im)


def _balance[DEVICE: Bool](mut kit: LinKit, side: Int, m: Int, mut h: KitPair, mut j: KitPair) raises -> List[Int32]:
    """The powers of two e that balance |H| + |J| without its diagonal and keep the pencil's structure (Benner: e and -e
    for the two blocks of order m); H and J are scaled, entry (i, k) by 2^(e_i - e_k)."""
    var hs = _moduli(kit, h)
    var js = _moduli(kit, j)
    var sum = kit.ew(OP_ADD, hs, js)
    var eye = kit.eye(side, side)
    var minus = kit.ew(OP_SCALE, eye, scalar=-1.0)
    var mask = kit.ew(OP_ADDS, minus, scalar=1.0)
    var off = kit.ew(OP_MUL, sum, mask)
    var sizes = mx_keep(kit, KitPair(off, -1))
    var d = ge_balance_exponents[DEVICE](side, sizes.re, sizes.there)
    var e = d.copy()
    for i in range(m):  # small-loop(one exponent per state)
        var s = _half_even(Int(d[m + i]) - Int(d[i]))
        e[i] = Int32(s)
        e[m + i] = Int32(-s)
    var by = _powers(kit, e, side, -1)
    h = _weighed(kit, h, by)
    j = _weighed(kit, j, by)
    return e^


def _stable_basis[DEVICE: Bool](h: Planar, j: Planar, discrete: Bool, mut count: Int) raises -> Planar:
    """The factor Z of the ordered QZ form of the pencil, the eigenvalues in the left half plane (discrete: inside the
    unit circle) first, and their number (linalg.ordqz's run)."""
    var n = h.rows
    var run = GeRun()
    run.nb = 1
    run.n = n
    run.a = h.at(0)
    run.b = j.at(0)
    run.there = 3 if h.on_device() else 0
    run.schur = True
    run.left = True
    run.right = True
    run.sort = SO_IUC if discrete else SO_LHP
    var fields = gf_fields(False)
    var z = Planar(0, 0, False)
    comptime if DEVICE:
        # Z alone, left on the device; the number of stable eigenvalues is a host field
        z = planar_on(process_ctx[TD_CTX_SLOT](), n, n, False, False)
        for which in range(GF_SDIM):  # small-loop(the answers of a pencil's run)
            run.answers.append(z.at(0) if which == GF_Z else 0)
        gq_run_device[True](run, fields)
    else:
        z = Planar(n, n, False)
        gq_run_host[True](run, fields)
    _ = len(h.re)  # read through their addresses by the run
    _ = len(j.re)
    for k in range(len(fields.fields)):  # small-loop(the run's fields: at most seven)
        var at = Int(fields.fields[k].data.unsafe_ptr())
        if fields.fields[k].name == fields.names[GF_Z]:
            unsafe_memcpy(dest=mx_at(z.re), src=MxF32Ptr(unsafe_from_address=at), count=n * n)
        elif fields.fields[k].name == fields.names[GF_SDIM]:
            count = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[unsafe_offset=0])
    return z^


# ---------------------------------------------------------------- the Riccati equations of complex matrices (lane w797)


def _size_of(mut kit: LinKit, x: KitPair) raises -> Float32:
    """The largest column sum of |re| + |im|: the 1-norm, or up to sqrt(2) times it."""
    if x.im < 0:
        return kit.onenorm(x.re)
    var both = mx_over(kit, x.re, x.im)
    return kit.onenorm(both)


def me_pair_is_hermitian(a: MxIntPtr, x: Int, there: Bool, n: Int) raises -> Bool:
    """`me_is_symmetric` of a complex64 matrix: ||x - x^H|| <= 100 spacing(||x||), both norms `_size_of`'s."""
    var p = mx_parts(a, x, n, n, there)
    var kit = _kit(a)
    try:
        var xk = mx_lend(kit, p)
        var turned = mx_adjoint(kit, xk)
        var gap = mx_ew(kit, OP_SUB, xk, turned)
        var size = _size_of(kit, xk)
        var off = _size_of(kit, gap)
        _ = len(p.re)  # lent to the kit above
        return off <= tf_mul(Float32(100.0) * GE_EPS, size)
    finally:
        kit.close()


def _poor(sizes: List[Float32], count: Int) -> Bool:
    """Whether the smallest of the singular values is 0 or below eps times the largest."""
    return not (sizes[count - 1] >= tf_mul(GE_EPS, sizes[0])) or sizes[count - 1] == Float32(0.0)


def me_pair_is_singular[DEVICE: Bool](a: MxIntPtr, x: Int, there: Bool, n: Int) raises -> Bool:
    """`me_is_singular` of a complex64 matrix (its largest singular value in place of the 1-norm: within sqrt(n))."""
    var u = Planar(0, 0, False)
    var vh = Planar(0, 0, False)
    var sizes = List[Float32]()
    mx_svd[DEVICE](a, mx_parts(a, x, n, n, there), u, sizes, vh)
    return _poor(sizes, n)


def me_pair_riccati[DEVICE: Bool](a: MxIntPtr, x: RiccatiInput, discrete: Bool, balanced: Bool) raises -> Planar:
    """`me_riccati` of complex64 matrices: the same pencil with conjugate transposes, its QR factorization and its ordered QZ
    form the complex ones (decomposition/cplx_run.mojo). What stays on a GPU, and what the host reads, is `me_riccati`'s."""
    var m = x.m
    var n = x.n
    var side = 2 * m + n
    var e = List[Int32](length=side, fill=Int32(0))
    var whole = Planar(0, 0, False)
    var unused = Planar(0, 0, False)
    var hd = Planar(0, 0, False)
    var jd = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var h = KitPair(-1, -1)
        var j = KitPair(-1, -1)
        _pencil[True](kit, x, discrete, h, j)
        if balanced:
            e = _balance[DEVICE](kit, side, m, h, j)
        var tail = mx_cols(kit, h, 2 * m, side)
        var last = mx_keep(kit, tail)
        mx_qr[DEVICE](a, last, side, whole, unused)
        var wk = mx_lend(kit, whole)
        var rest = mx_cols(kit, wk, n, side)
        var hc = mx_cols(kit, h, 0, 2 * m)
        var jc = mx_cols(kit, j, 0, 2 * m)
        var one_side = mx_mul(kit, rest, hc, hx=True)
        var other_side = mx_mul(kit, rest, jc, hx=True)
        hd = mx_keep(kit, one_side)
        jd = mx_keep(kit, other_side)
        _ = len(whole.re)  # lent to the kit above
    finally:
        kit.close()
    var close = String("The associated Hamiltonian pencil has eigenvalues too close to the imaginary axis")
    if discrete:
        close = String("The associated symplectic pencil has eigenvalues too close to the unit circle")
    var sort = SO_IUC if discrete else SO_LHP
    var count = 0
    var z = Planar(0, 0, False)
    comptime if DEVICE:
        var h2 = mx_joined_there(a, hd)
        var j2 = mx_joined_there(a, jd)
        var form = cx_form[True, DEVICE](Int(h2.unsafe_ptr()), Int(j2.unsafe_ptr()), 2 * m, sort, True, True)
        _ = h2^  # read through their addresses above
        _ = j2^
        count = form.count
        z = mx_split_there(a, form.there[1], 2 * m, 2 * m)
    else:
        var h2 = mx_joined(a, hd)
        var j2 = mx_joined(a, jd)
        var form = cx_form[True, DEVICE](Int(h2.unsafe_ptr()), Int(j2.unsafe_ptr()), 2 * m, sort)
        _ = len(h2)  # read through their addresses above
        _ = len(j2)
        count = form.count
        z = mx_split(a, form.z, 2 * m, 2 * m)
    if count != m:
        raise Error("LinAlgError: " + close)
    var lead = Planar(0, 0, False)
    var low = Planar(0, 0, False)
    var cut = _kit(a)
    try:
        var zk = mx_lend(cut, z)
        var firsts = mx_cols(cut, zk, 0, m)
        var turned = mx_adjoint(cut, firsts)  # (U1^H, U2^H)
        var u1h = mx_cols(cut, turned, 0, m)
        if x.e != 0:
            # the generalized equation's X E = U2 U1^-1
            var ek = mx_operand[True](cut, x.e, m, m, x.lies(4))
            u1h = mx_mul(cut, u1h, ek, hy=True)
        lead = mx_keep(cut, u1h)
        var u2h = mx_cols(cut, turned, m, 2 * m)
        low = mx_keep(cut, u2h)
        _ = len(z.re)  # lent to the kit above
    finally:
        cut.close()
    var u = Planar(0, 0, False)
    var vh = Planar(0, 0, False)
    var sizes = List[Float32]()
    mx_svd[DEVICE](a, lead, u, sizes, vh)
    if _poor(sizes, m):
        raise Error("LinAlgError: Failed to find a finite solution.")
    var end = _kit(a)
    try:
        var u1h = mx_lend(end, lead)
        var u2h = mx_lend(end, low)
        var singular = False
        var xh = mx_solve(end, u1h, u2h, singular)
        if singular:
            raise Error("LinAlgError: Failed to find a finite solution.")
        var product = mx_mul(end, u1h, u2h, hy=True)
        var mirror = mx_adjoint(end, product)
        var gap = mx_ew(end, OP_SUB, product, mirror)
        # `me_riccati`'s threshold
        if _size_of(end, gap) > max(Float32(6.103515625e-05), tf_mul(Float32(0.1), _size_of(end, product))):
            raise Error("LinAlgError: " + close)
        var straight = mx_adjoint(end, xh)
        var sum = mx_ew(end, OP_ADD, xh, straight)
        var mean = mx_scaled(end, sum, 0.5)
        if balanced:
            var by = _powers(end, e, m, 1)
            mean = _weighed(end, mean, by)
        var answer = mx_end(a, end, mean)
        _ = len(lead.re)  # lent to the kit above
        _ = len(low.re)
        return answer^
    finally:
        end.close()


def me_riccati[DEVICE: Bool](a: MxIntPtr, x: RiccatiInput, discrete: Bool, balanced: Bool) raises -> Planar:
    """The stabilizing solution of one Riccati equation (the arguments checked by the entry). On a GPU the pencil, the reduced
    pencil, its basis and the solution stay on the device between the steps; the host reads the balancing's exponents, the
    number of stable eigenvalues, the singular values of U1 and four norms and statuses, which the refusals ask for."""
    var m = x.m
    var n = x.n
    var side = 2 * m + n
    var e = List[Int32](length=side, fill=Int32(0))
    var h2 = Planar(0, 0, False)
    var j2 = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var h = KitPair(-1, -1)
        var j = KitPair(-1, -1)
        _pencil[False](kit, x, discrete, h, j)
        if balanced:
            e = _balance[DEVICE](kit, side, m, h, j)
        var last = mx_cols(kit, h, 2 * m, side)
        var tau = 0
        var factored = kit.geqrf(last.re, tau)
        var whole = kit.orgqr(factored, tau, side)
        var rest = mx_cols(kit, KitPair(whole, -1), n, side)
        var hc = mx_cols(kit, h, 0, 2 * m)
        var jc = mx_cols(kit, j, 0, 2 * m)
        var hd = kit.mm(rest.re, hc.re, ta=True)
        var jd = kit.mm(rest.re, jc.re, ta=True)
        h2 = mx_keep(kit, KitPair(hd, -1))
        j2 = mx_keep(kit, KitPair(jd, -1))
    finally:
        kit.close()
    var close = String("The associated Hamiltonian pencil has eigenvalues too close to the imaginary axis")
    if discrete:
        close = String("The associated symplectic pencil has eigenvalues too close to the unit circle")
    var count = 0
    var z = _stable_basis[DEVICE](h2, j2, discrete, count)
    if count != m:
        raise Error("LinAlgError: " + close)
    var last = _kit(a)
    try:
        var zk = mx_on(last, z.at(0), 2 * m, 2 * m, z.on_device())
        var firsts = mx_cols(last, KitPair(zk, -1), 0, m)
        var turned = KitPair(last.transpose(firsts.re), -1)  # (U1^T, U2^T)
        var u1t = mx_cols(last, turned, 0, m).re
        var u2t = mx_cols(last, turned, m, 2 * m).re
        if x.e != 0:
            # the generalized equation's X E = U2 U1^-1
            var ek = mx_on(last, x.e, m, m, x.lies(4))
            u1t = last.mm(u1t, ek, tb=True)
        var vt = 0
        var sizes = last.svd(u1t, vt)
        var sp = last.ptr(sizes)
        if not (sp[unsafe_offset=m - 1] >= tf_mul(GE_EPS, sp[unsafe_offset=0])) or sp[unsafe_offset=m - 1] == Float32(0.0):
            raise Error("LinAlgError: Failed to find a finite solution.")
        var singular = False
        var xt = last.gesv(u1t, u2t, singular)
        if singular:
            raise Error("LinAlgError: Failed to find a finite solution.")
        var product = last.mm(u1t, u2t, tb=True)
        var mirror = last.transpose(product)
        var gap = last.ew(OP_SUB, product, mirror)
        var size = last.onenorm(product)
        var off = last.onenorm(gap)
        # SciPy's threshold: a tenth of the product's norm, at least spacing(1000) (float32's: 2^-14)
        if off > max(Float32(6.103515625e-05), tf_mul(Float32(0.1), size)):
            raise Error("LinAlgError: " + close)
        var straight = last.transpose(xt)
        var sum = last.ew(OP_ADD, xt, straight)
        var mean = KitPair(last.ew(OP_SCALE, sum, scalar=0.5), -1)
        if balanced:
            var by = _powers(last, e, m, 1)
            mean = _weighed(last, mean, by)
        var answer = mx_end(a, last, mean)
        _ = len(z.re)  # lent to the kit above
        return answer^
    finally:
        last.close()
