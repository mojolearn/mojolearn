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

CARE: once per equation of a stack. Host loops are copies split over the rows, or one matrix's n eigenvalues. No state."""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from decomposition.eig_general_cells import GE_EPS, GE_PIVOT_MIN, ge_hypot
from decomposition.eig_general_run import GeRun, ge_balance_exponents
from decomposition.cplx_run import cx_form
from decomposition.planar_kit import (
    KitPair, MxF32Ptr, MxIntPtr, mx_adjoint, mx_at, mx_beside, mx_cols, mx_ew, mx_filled, mx_joined, mx_lend, mx_mul,
    mx_over, mx_parts, mx_qr, mx_scaled, mx_schur_of, mx_solve, mx_split, mx_svd, mx_take,
)
from decomposition.qz_form_run import GF_SDIM, GF_Z, gf_fields
from decomposition.qz_run import gq_run_device, gq_run_host
from decomposition.schur_order_cells import SO_IUC, SO_LHP
from decomposition.tri_wave_cells import TW_SYLVESTER
from decomposition.tri_wave_run import Planar, tw_run
from gemm.linalg_fn_entry import _kit, _permute_axes
from x_decomp.eigh_tridiag_cells import tf_ldexp, tf_mul
from x_decomp.linalg_ops_kit_run import F32_INDEX_MAX, OP_ABS, OP_ADD, OP_MUL, OP_SCALE, OP_SUB


def _largest_eigenvalue(t: Planar) -> Float32:
    var top = Float32(0.0)
    for i in range(t.rows):  # small-loop(the diagonal: n eigenvalues, once per matrix)
        top = max(top, ge_hypot(t.re[i * t.cols + i], t.im[i * t.cols + i]))
    return top


def _turned(r: Planar, reverse_only: Bool) -> Planar:
    """P R^H P, P the reversal of the order; reverse_only: R P (a factor's columns reversed)."""
    var m = r.rows
    var n = r.cols
    var s = Planar(m, n, True)
    var re = mx_at(r.re)
    var im = mx_at(r.im)
    var to_re = mx_at(s.re)
    var to_im = mx_at(s.im)

    def row(i: Int) {imm re, imm im, imm to_re, imm to_im, imm m, imm n, imm reverse_only}:
        for j in range(n):  # parallel: this task's row
            var at = i * n + n - 1 - j if reverse_only else (n - 1 - j) * n + n - 1 - i
            to_re.unsafe_store(i * n + j, re.unsafe_load(at))
            to_im.unsafe_store(i * n + j, im.unsafe_load(at) if reverse_only else -im.unsafe_load(at))

    host_parallelize(row, m, m * n)
    return s^


def me_sylvester[DEVICE: Bool](a: MxIntPtr, left: Int, m: Int, right: Int, n: Int, q: Int,
                               mut close: Bool, pairs: Bool = False) raises -> Planar:
    """X (m x n) with A X + X B = Q for the real matrices at `left` (m x m), `right` (n x n; 0: B = A^T) and `q`; pairs: the
    three are complex64 words (0: B = A^H). close: an eigenvalue of A and one of -B are the same to rounding, and the divisor
    was raised to the rounding (trsyl)."""
    var r = Planar(0, 0, True)
    var u = Planar(0, 0, True)
    mx_schur_of[DEVICE](a, left, m, pairs, r, u)
    var s = Planar(0, 0, True)
    var v = Planar(0, 0, True)
    if right != 0:
        mx_schur_of[DEVICE](a, right, n, pairs, s, v)
    else:
        s = _turned(r, False)
        v = _turned(u, True)
    var c = Planar(0, 0, True)
    var held = Planar(0, 0, False)
    if pairs:
        held = mx_parts(a, q, m, n)
    var kit = _kit(a)
    try:
        var uk = mx_lend(kit, u)
        var vk = mx_lend(kit, v)
        var qk = mx_lend(kit, held) if pairs else KitPair(kit.borrow(q, m, n), -1)
        var half = mx_mul(kit, uk, qk, hx=True)
        var whole = mx_mul(kit, half, vk)
        c = mx_take(kit, whole)
        _ = len(held.re)  # lent to the kit above
    finally:
        kit.close()
    if not c.is_complex():
        c.im = List[Float32](length=m * n, fill=Float32(0.0))
    var least = max(tf_mul(GE_EPS, max(_largest_eigenvalue(r), _largest_eigenvalue(s))), GE_PIVOT_MIN)
    close = tw_run[TW_SYLVESTER, DEVICE](r, s, c, least)
    var back = _kit(a)
    try:
        var uk = mx_lend(back, u)
        var vk = mx_lend(back, v)
        var ck = mx_lend(back, c)
        var half = mx_mul(back, uk, ck)
        var whole = mx_mul(back, half, vk, hy=True, want_im=pairs)
        var x = mx_take(back, whole)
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
            p[t] = Float32((i * n + t - ij * n) * n + ij - i * n)
        var runs = kit.reshape(outer, cells * n, n)
        var turned = kit.take_rows(runs, place)
        return kit.reshape(turned, cells, cells)
    kron = List[Float32](unsafe_uninit_length=cells * cells)
    _permute_axes(kit.ptr(outer), mx_at(kron), [n, n, n, n], [0, 2, 1, 3])
    return kit.borrow(Int(kron.unsafe_ptr()), cells, cells)


def me_pair_lyapunov_direct(a: MxIntPtr, x: Int, q: Int, n: Int) raises -> Planar:
    """`me_lyapunov_direct` of complex64 matrices: A X A^H - X + Q = 0 by (I - kron(A, conj A)) vec X = vec Q."""
    var cells = n * n
    var words = mx_parts(a, x, cells, 1)
    var right = mx_parts(a, q, cells, 1)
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
        var answer = mx_take(kit, square)
        _ = len(words.re)  # lent to the kit above
        _ = len(right.re)
        _ = len(kron_re)
        _ = len(kron_im)
        return answer^
    finally:
        kit.close()


def me_pair_lyapunov_bilinear[DEVICE: Bool](a: MxIntPtr, x: Int, q: Int, n: Int, mut close: Bool) raises -> Planar:
    """`me_lyapunov_bilinear` of complex64 matrices: A X A^H - X + Q = 0 through C X + X C^H = -2 (A + I)^-1 Q (A + I)^-H."""
    var own = mx_parts(a, x, n, n)
    var right = mx_parts(a, q, n, n)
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
        c = mx_take(kit, ck)
        d = mx_take(kit, scaled)
        _ = len(own.re)  # lent to the kit above
        _ = len(right.re)
    finally:
        kit.close()
    var cw = mx_joined(a, c)
    var dw = mx_joined(a, d)
    var answer = me_sylvester[DEVICE](a, Int(cw.unsafe_ptr()), n, 0, n, Int(dw.unsafe_ptr()), close, True)
    _ = len(cw)  # read through their addresses above
    _ = len(dw)
    return answer^


def me_lyapunov_direct(a: MxIntPtr, x: Int, q: Int, n: Int) raises -> Planar:
    """A X A^T - X + Q = 0 through the n^2 equations (I - kron(A, A)) vec X = vec Q (row by row). THE SIZE: four matrices of
    n^4 words (400 MB each at n = 100) and an LU of order n^2; the entry takes this route by itself below n = 10 only."""
    var cells = n * n
    var kron = List[Float32]()
    var kit = _kit(a)
    try:
        # every product a_ik a_jl once, as the outer product of A's words
        var column = kit.borrow(x, cells, 1)
        var row = kit.borrow(x, 1, cells)
        var outer = kit.mm(column, row)
        var k = _kron_of(kit, outer, n, kron)
        var eye = kit.eye(cells, cells)
        var lhs = kit.ew(OP_SUB, eye, k)
        var rhs = kit.borrow(q, cells, 1)
        var singular = False
        var solved = kit.gesv(lhs, rhs, singular)
        if singular:
            raise Error("LinAlgError: A singular matrix detected: slice(s) [0] are singular.")
        var square = kit.reshape(solved, n, n)
        var answer = mx_take(kit, KitPair(square, -1))
        _ = len(kron)  # lent to the kit above
        return answer^
    finally:
        kit.close()


def me_lyapunov_bilinear[DEVICE: Bool](a: MxIntPtr, x: Int, q: Int, n: Int, mut close: Bool) raises -> Planar:
    """A X A^T - X + Q = 0 through C X + X C^T = -2 (A + I)^-1 Q (A + I)^-T, C = (A + I)^-1 (A - I)."""
    var c = Planar(0, 0, False)
    var d = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var xk = kit.borrow(x, n, n)
        var qk = kit.borrow(q, n, n)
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
        c = mx_take(kit, KitPair(ck, -1))
        d = mx_take(kit, KitPair(scaled, -1))
    finally:
        kit.close()
    var answer = me_sylvester[DEVICE](a, Int(c.re.unsafe_ptr()), n, 0, n, Int(d.re.unsafe_ptr()), close)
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


def _put(dst: MxF32Ptr, side: Int, r0: Int, c0: Int, src: Int, rows: Int, cols: Int, sign: Float32, turn: Bool):
    """The rows x cols block of a side x side matrix at (r0, c0) = sign src, or sign src^T (src cols x rows)."""
    var x = MxF32Ptr(unsafe_from_address=src)

    def row(r: Int) {imm dst, imm side, imm r0, imm c0, imm x, imm rows, imm cols, imm sign, imm turn}:
        var at = dst + ((r0 + r) * side + c0)
        for c in range(cols):  # parallel: this task's row
            at.unsafe_store(c, sign * x.unsafe_load(c * rows + r if turn else r * cols + c))

    host_parallelize(row, rows, rows * cols)


def _put_eye(dst: MxF32Ptr, side: Int, at: Int, count: Int):
    for i in range(at, at + count):  # small-loop(a diagonal)
        dst.unsafe_store(i * side + i, Float32(1.0))


def me_is_symmetric(a: MxIntPtr, x: Int, n: Int) raises -> Bool:
    """SciPy's test of q and r: ||x - x^T||_1 <= 100 spacing(||x||_1)."""
    var kit = _kit(a)
    try:
        var xk = kit.borrow(x, n, n)
        var turned = kit.transpose(xk)
        var gap = kit.ew(OP_SUB, xk, turned)
        var size = kit.onenorm(xk)
        var off = kit.onenorm(gap)
        # spacing(x) lies in (eps x / 2, eps x]: the upper end
        return off <= tf_mul(Float32(100.0) * GE_EPS, size)
    finally:
        kit.close()


def me_is_singular(a: MxIntPtr, x: Int, n: Int) raises -> Bool:
    """SciPy's test of r and e: the smallest singular value is 0 or below eps ||x||_1."""
    var kit = _kit(a)
    try:
        var xk = kit.borrow(x, n, n)
        var vt = 0
        var s = kit.svd(xk, vt)
        var least = kit.ptr(s)[n - 1]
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


def _balance[DEVICE: Bool](a: MxIntPtr, side: Int, m: Int, mut h: List[Float32],
                           mut j: List[Float32]) raises -> List[Int32]:
    """The powers of two e that balance |H| + |J| without its diagonal and keep the pencil's structure (Benner: e and -e
    for the two blocks of order m); H and J are scaled, entry (i, k) by 2^(e_i - e_k)."""
    var sizes = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var hk = kit.borrow(Int(h.unsafe_ptr()), side, side)
        var jk = kit.borrow(Int(j.unsafe_ptr()), side, side)
        var ha = kit.ew(OP_ABS, hk)
        var ja = kit.ew(OP_ABS, jk)
        var sum = kit.ew(OP_ADD, ha, ja)
        var ones = kit.constant(Float32(1.0), side, side)
        var eye = kit.eye(side, side)
        var mask = kit.ew(OP_SUB, ones, eye)
        var off = kit.ew(OP_MUL, sum, mask)
        sizes = mx_take(kit, KitPair(off, -1))
        _ = len(h)  # lent to the kit above
        _ = len(j)
    finally:
        kit.close()
    var d = ge_balance_exponents[DEVICE](side, sizes.re)
    var e = d.copy()
    for i in range(m):  # small-loop(one exponent per state)
        var s = _half_even(Int(d[m + i]) - Int(d[i]))
        e[i] = Int32(s)
        e[m + i] = Int32(-s)
    var hp = mx_at(h)
    var jp = mx_at(j)
    var ep = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(e.unsafe_ptr()))

    def row(i: Int) {imm hp, imm jp, imm ep, imm side}:
        var own = Int(ep.unsafe_load(i))
        for k in range(side):  # parallel: this task's row
            var by = own - Int(ep.unsafe_load(k))
            hp.unsafe_store(i * side + k, tf_ldexp(hp.unsafe_load(i * side + k), by))
            jp.unsafe_store(i * side + k, tf_ldexp(jp.unsafe_load(i * side + k), by))

    host_parallelize(row, side, 2 * side * side)
    _ = len(h)  # read through their pointers by the tasks above
    _ = len(j)
    return e^


def _stable_basis[DEVICE: Bool](h: Planar, j: Planar, discrete: Bool, mut count: Int) raises -> Planar:
    """The factor Z of the ordered QZ form of the pencil, the eigenvalues in the left half plane (discrete: inside the
    unit circle) first, and their number (linalg.ordqz's run)."""
    var n = h.rows
    var run = GeRun()
    run.nb = 1
    run.n = n
    run.a = Int(h.re.unsafe_ptr())
    run.b = Int(j.re.unsafe_ptr())
    run.schur = True
    run.left = True
    run.right = True
    run.sort = SO_IUC if discrete else SO_LHP
    var fields = gf_fields(False)
    comptime if DEVICE:
        gq_run_device[True](run, fields)
    else:
        gq_run_host[True](run, fields)
    var z = Planar(n, n, False)
    for k in range(len(fields.fields)):  # small-loop(the run's fields: at most seven)
        var at = Int(fields.fields[k].data.unsafe_ptr())
        if fields.fields[k].name == fields.names[GF_Z]:
            unsafe_memcpy(dest=mx_at(z.re), src=MxF32Ptr(unsafe_from_address=at), count=n * n)
        elif fields.fields[k].name == fields.names[GF_SDIM]:
            count = Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=at)[0])
    return z^


# ---------------------------------------------------------------- the Riccati equations of complex matrices (lane w797)


def _size_of(mut kit: LinKit, x: KitPair) raises -> Float32:
    """The largest column sum of |re| + |im|: the 1-norm, or up to sqrt(2) times it."""
    if x.im < 0:
        return kit.onenorm(x.re)
    var both = mx_over(kit, x.re, x.im)
    return kit.onenorm(both)


def me_pair_is_hermitian(a: MxIntPtr, x: Int, n: Int) raises -> Bool:
    """`me_is_symmetric` of a complex64 matrix: ||x - x^H|| <= 100 spacing(||x||), both norms `_size_of`'s."""
    var p = mx_parts(a, x, n, n)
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


def me_pair_is_singular[DEVICE: Bool](a: MxIntPtr, x: Int, n: Int) raises -> Bool:
    """`me_is_singular` of a complex64 matrix (its largest singular value in place of the 1-norm: within sqrt(n))."""
    var u = Planar(0, 0, False)
    var vh = Planar(0, 0, False)
    var sizes = List[Float32]()
    mx_svd[DEVICE](a, mx_parts(a, x, n, n), u, sizes, vh)
    return _poor(sizes, n)


def _put_pair(h: Planar, r0: Int, c0: Int, x: Planar, rows: Int, cols: Int, sign: Float32, turn: Bool):
    """`_put` of a complex block: sign x, or sign x^H."""
    _put(mx_at(h.re), h.cols, r0, c0, Int(x.re.unsafe_ptr()), rows, cols, sign, turn)
    _put(mx_at(h.im), h.cols, r0, c0, Int(x.im.unsafe_ptr()), rows, cols, -sign if turn else sign, turn)
    _ = len(x.re)  # read through their addresses above
    _ = len(h.re)


def _rescale(words: List[Float32], e: List[Int32], side: Int, columns: Int):
    """Entry (i, k) times 2^(e_i + columns e_k) (columns 1 or -1)."""
    var p = mx_at(words)
    var ep = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(e.unsafe_ptr()))

    def row(i: Int) {imm p, imm ep, imm side, imm columns}:
        var own = Int(ep.unsafe_load(i))
        for k in range(side):  # parallel: this task's row, exact powers of two
            p.unsafe_store(i * side + k, tf_ldexp(p.unsafe_load(i * side + k), own + columns * Int(ep.unsafe_load(k))))

    host_parallelize(row, side, side * side)
    _ = len(words)  # read through their pointers by the tasks above
    _ = len(e)


def _moduli(a: MxIntPtr, x: Planar) raises -> List[Float32]:
    """|re| + |im| of every word."""
    var kit = _kit(a)
    try:
        var re = kit.ew(OP_ABS, kit.borrow(Int(x.re.unsafe_ptr()), x.rows, x.cols))
        var im = kit.ew(OP_ABS, kit.borrow(Int(x.im.unsafe_ptr()), x.rows, x.cols))
        var held = mx_take(kit, KitPair(kit.ew(OP_ADD, re, im), -1))
        _ = len(x.re)  # lent to the kit above
        var words = List[Float32]()
        swap(words, held.re)
        return words^
    finally:
        kit.close()


def me_pair_riccati[DEVICE: Bool](a: MxIntPtr, x: RiccatiInput, discrete: Bool, balanced: Bool) raises -> Planar:
    """`me_riccati` of complex64 matrices: the same pencil with conjugate transposes, its QR factorization and its ordered QZ
    form the complex ones (decomposition/cplx_run.mojo)."""
    var m = x.m
    var n = x.n
    var side = 2 * m + n
    var one = Float32(1.0)
    var h = Planar(side, side, True)
    var j = Planar(side, side, True)
    var pa = mx_parts(a, x.a, m, m)
    var pb = mx_parts(a, x.b, m, n)
    var pq = mx_parts(a, x.q, m, m)
    var pr = mx_parts(a, x.r, n, n)
    var pe = Planar(0, 0, True)
    _put_pair(h, 0, 0, pa, m, m, one, False)
    _put_pair(h, 0, 2 * m, pb, m, n, one, False)
    _put_pair(h, m, 0, pq, m, m, -one, False)
    if x.s != 0:
        var ps = mx_parts(a, x.s, m, n)
        _put_pair(h, m, 2 * m, ps, m, n, -one, False)
        _put_pair(h, 2 * m, 0, ps, n, m, one, True)
    _put_pair(h, 2 * m, 2 * m, pr, n, n, one, False)
    if x.e != 0:
        pe = mx_parts(a, x.e, m, m)
        _put_pair(j, 0, 0, pe, m, m, one, False)
    else:
        _put_eye(mx_at(j.re), side, 0, m)
    # (the two pencils of `me_riccati`, E^H, A^H, B^H and S^H for its transposes)
    if discrete:
        if x.e != 0:
            _put_pair(h, m, m, pe, m, m, one, True)
        else:
            _put_eye(mx_at(h.re), side, m, m)
        _put_pair(j, m, m, pa, m, m, one, True)
        _put_pair(j, 2 * m, m, pb, n, m, -one, True)
    else:
        _put_pair(h, m, m, pa, m, m, -one, True)
        _put_pair(h, 2 * m, m, pb, n, m, one, True)
        if x.e != 0:
            _put_pair(j, m, m, pe, m, m, one, True)
        else:
            _put_eye(mx_at(j.re), side, m, m)
    var e = List[Int32](length=side, fill=Int32(0))
    if balanced:
        var hs = _moduli(a, h)
        var js = _moduli(a, j)
        e = _balance[DEVICE](a, side, m, hs, js)
        _rescale(h.re, e, side, -1)
        _rescale(h.im, e, side, -1)
        _rescale(j.re, e, side, -1)
        _rescale(j.im, e, side, -1)
    var last = Planar(0, 0, False)
    var first = _kit(a)
    try:
        var hk = mx_lend(first, h)
        var tail = mx_cols(first, hk, 2 * m, side)
        last = mx_take(first, tail)
        _ = len(h.re)  # lent to the kit above
    finally:
        first.close()
    var whole = Planar(0, 0, False)
    var unused = Planar(0, 0, False)
    mx_qr[DEVICE](a, last, side, whole, unused)
    var h2 = List[Float32]()
    var j2 = List[Float32]()
    var hd = Planar(0, 0, False)
    var jd = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var wk = mx_lend(kit, whole)
        var rest = mx_cols(kit, wk, n, side)
        var hk = mx_lend(kit, h)
        var jk = mx_lend(kit, j)
        var hc = mx_cols(kit, hk, 0, 2 * m)
        var jc = mx_cols(kit, jk, 0, 2 * m)
        var one_side = mx_mul(kit, rest, hc, hx=True)
        var other_side = mx_mul(kit, rest, jc, hx=True)
        hd = mx_take(kit, one_side)
        jd = mx_take(kit, other_side)
        _ = len(whole.re)  # lent to the kit above
        _ = len(h.re)
        _ = len(j.re)
    finally:
        kit.close()
    h2 = mx_joined(a, hd)
    j2 = mx_joined(a, jd)
    var close = String("The associated Hamiltonian pencil has eigenvalues too close to the imaginary axis")
    if discrete:
        close = String("The associated symplectic pencil has eigenvalues too close to the unit circle")
    var form = cx_form[True, DEVICE](Int(h2.unsafe_ptr()), Int(j2.unsafe_ptr()), 2 * m, SO_IUC if discrete else SO_LHP)
    _ = len(h2)  # read through their addresses above
    _ = len(j2)
    if form.count != m:
        raise Error("LinAlgError: " + close)
    var z = mx_split(a, form.z, 2 * m, 2 * m)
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
            var ek = mx_lend(cut, pe)
            u1h = mx_mul(cut, u1h, ek, hy=True)
        lead = mx_take(cut, u1h)
        var u2h = mx_cols(cut, turned, m, 2 * m)
        low = mx_take(cut, u2h)
        _ = len(z.re)  # lent to the kit above
        _ = len(pe.re)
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
        var answer = mx_filled(mx_take(end, mean))
        _ = len(lead.re)  # lent to the kit above
        _ = len(low.re)
        if balanced:
            _rescale(answer.re, e, m, 1)
            _rescale(answer.im, e, m, 1)
        return answer^
    finally:
        end.close()


def me_riccati[DEVICE: Bool](a: MxIntPtr, x: RiccatiInput, discrete: Bool, balanced: Bool) raises -> Planar:
    """The stabilizing solution of one Riccati equation (the arguments checked by the entry)."""
    var m = x.m
    var n = x.n
    var side = 2 * m + n
    var hl = List[Float32](length=side * side, fill=Float32(0.0))
    var jl = List[Float32](length=side * side, fill=Float32(0.0))
    var h = mx_at(hl)
    var j = mx_at(jl)
    var one = Float32(1.0)
    _put(h, side, 0, 0, x.a, m, m, one, False)
    _put(h, side, 0, 2 * m, x.b, m, n, one, False)
    _put(h, side, m, 0, x.q, m, m, -one, False)
    if x.s != 0:
        _put(h, side, m, 2 * m, x.s, m, n, -one, False)
        _put(h, side, 2 * m, 0, x.s, n, m, one, True)
    _put(h, side, 2 * m, 2 * m, x.r, n, n, one, False)
    if x.e != 0:
        _put(j, side, 0, 0, x.e, m, m, one, False)
    else:
        _put_eye(j, side, 0, m)
    if discrete:
        # [[A, 0, B], [-Q, E^T, -S], [S^T, 0, R]] - lambda [[E, 0, 0], [0, A^T, 0], [0, -B^T, 0]]
        if x.e != 0:
            _put(h, side, m, m, x.e, m, m, one, True)
        else:
            _put_eye(h, side, m, m)
        _put(j, side, m, m, x.a, m, m, one, True)
        _put(j, side, 2 * m, m, x.b, n, m, -one, True)
    else:
        # [[A, 0, B], [-Q, -A^T, -S], [S^T, B^T, R]] - lambda [[E, 0, 0], [0, E^T, 0], [0, 0, 0]]
        _put(h, side, m, m, x.a, m, m, -one, True)
        _put(h, side, 2 * m, m, x.b, n, m, one, True)
        if x.e != 0:
            _put(j, side, m, m, x.e, m, m, one, True)
        else:
            _put_eye(j, side, m, m)
    var e = List[Int32](length=side, fill=Int32(0))
    if balanced:
        e = _balance[DEVICE](a, side, m, hl, jl)
    var h2 = Planar(0, 0, False)
    var j2 = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var hk = kit.borrow(Int(hl.unsafe_ptr()), side, side)
        var jk = kit.borrow(Int(jl.unsafe_ptr()), side, side)
        var last = kit.take_cols(hk, 2 * m, side)
        var tau = 0
        var factored = kit.geqrf(last, tau)
        var whole = kit.orgqr(factored, tau, side)
        var rest = kit.take_cols(whole, n, side)
        var hc = kit.take_cols(hk, 0, 2 * m)
        var jc = kit.take_cols(jk, 0, 2 * m)
        var hd = kit.mm(rest, hc, ta=True)
        var jd = kit.mm(rest, jc, ta=True)
        h2 = mx_take(kit, KitPair(hd, -1))
        j2 = mx_take(kit, KitPair(jd, -1))
        _ = len(hl)  # lent to the kit above
        _ = len(jl)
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
        var zk = last.borrow(Int(z.re.unsafe_ptr()), 2 * m, 2 * m)
        var turned = last.transpose(zk)  # its first m rows hold (U1^T, U2^T)
        var turned_at = last.addr(turned)
        var top = last.borrow(turned_at, m, 2 * m)
        var u1t = last.take_cols(top, 0, m)
        var u2t = last.take_cols(top, m, 2 * m)
        if x.e != 0:
            # the generalized equation's X E = U2 U1^-1
            var ek = last.borrow(x.e, m, m)
            u1t = last.mm(u1t, ek, tb=True)
        var vt = 0
        var sizes = last.svd(u1t, vt)
        var sp = last.ptr(sizes)
        if not (sp[m - 1] >= tf_mul(GE_EPS, sp[0])) or sp[m - 1] == Float32(0.0):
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
        var mean = last.ew(OP_SCALE, sum, scalar=0.5)
        var answer = mx_take(last, KitPair(mean, -1))
        _ = len(z.re)  # lent to the kit above
        if balanced:
            var words = mx_at(answer.re)
            var ep = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(e.unsafe_ptr()))

            def row(i: Int) {imm words, imm ep, imm m}:
                var own = Int(ep.unsafe_load(i))
                for k in range(m):  # parallel: this task's row, exact powers of two
                    var by = own + Int(ep.unsafe_load(k))
                    words.unsafe_store(i * m + k, tf_ldexp(words.unsafe_load(i * m + k), by))

            host_parallelize(row, m, m * m)
            _ = len(e)  # read through its pointer above
        return answer^
    finally:
        last.close()
