# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COMPOSED FACTORIZATIONS OF A COMPLEX MATRIX (lane w797, 2026-12-23): scipy.linalg's qr_multiply, rq, pinvh,
subspace_angles, cossin and eig_banded, complex64. The steps are decomposition/factor_fn_run.mojo's (its module note states
them, with transposes for the conjugate transposes here), on the complex QR, singular values and Schur form of
decomposition/cplx_run.mojo.

  THE HERMITIAN EIGENPROBLEM  the Schur form of a Hermitian matrix is diagonal, so its iteration gives V diag(w) V^H: the
                   reduction makes the matrix tridiagonal and a sweep keeps it so (up to rounding)
  THE PHASES       a real factor's sign rule becomes a phase rule: qr_multiply's and rq's R has a real diagonal that is not
                   negative; cossin's largest entry of a row of V1h (and of a row of V2h beside an identity block) is real and
                   positive; an eigenvector's largest entry is real and positive (the first one of equal size in each)

CARE: once per matrix. A matrix's parts are turned and its columns ordered by the kit; the phases and the band's layout are
loops of the host's cores over rows, which a GPU library reports (`MfNotes.host_ran` in the entry). No state."""
from std.builtin.sort import sort
from std.memory import unsafe_memcpy
from astro.math import as_atan2
from core.host_parallel import host_parallelize
from decomposition.cplx_cells import cx_conj, cx_mul, cx_phase
from decomposition.eig_general_cells import CF, ge_hypot
from decomposition.factor_fn_run import CosSin, fx_angles, fx_sizes, _reversed
from decomposition.planar_kit import (
    KitPair, MxF32Ptr, MxIntPtr, mx_adjoint, mx_at, mx_ew, mx_filled, mx_lend, mx_mul, mx_over, mx_parts, mx_qr,
    mx_schur_of, mx_svd, mx_take, mx_turned,
)
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import _kit
from x_decomp.eigh_tridiag_cells import tf_add, tf_div, tf_mul, tf_sub
from x_decomp.linalg_ops_kit_run import LinKit, OP_MUL, OP_SUB
from x_decomp.pinv_cell import pinv_cutoff, pinv_rtol_default


# ---------------------------------------------------------------- one step on host matrices


def _product(a: MxIntPtr, x: Planar, y: Planar, hx: Bool = False, hy: Bool = False) raises -> Planar:
    """x y, each conjugate-transposed first when its flag says so."""
    var kit = _kit(a)
    try:
        var xk = mx_lend(kit, x)
        var yk = mx_lend(kit, y)
        var made = mx_mul(kit, xk, yk, hx=hx, hy=hy)
        var p = mx_filled(mx_take(kit, made))
        _ = len(x.re)  # lent to the kit above
        _ = len(y.re)
        return p^
    finally:
        kit.close()


def _slice(x: Planar, r0: Int, r1: Int, c0: Int, c1: Int) -> Planar:
    """Rows r0 .. r1 - 1 and columns c0 .. c1 - 1 of a complex x."""
    var p = Planar(r1 - r0, c1 - c0, True)
    var width = c1 - c0
    for i in range(r1 - r0):  # small-loop(two copies a row)
        var at = (r0 + i) * x.cols + c0
        unsafe_memcpy(dest=mx_at(p.re) + i * width, src=mx_at(x.re) + at, count=width)
        unsafe_memcpy(dest=mx_at(p.im) + i * width, src=mx_at(x.im) + at, count=width)
    return p^


def _place(p: Planar, r0: Int, c0: Int, x: Planar):
    """x into p at row r0 and column c0 (both complex)."""
    for i in range(x.rows):  # small-loop(two copies a row)
        var at = (r0 + i) * p.cols + c0
        unsafe_memcpy(dest=mx_at(p.re) + at, src=mx_at(x.re) + i * x.cols, count=x.cols)
        unsafe_memcpy(dest=mx_at(p.im) + at, src=mx_at(x.im) + i * x.cols, count=x.cols)


def _picked(x: Planar, columns: List[Int]) -> Planar:
    """The columns of a complex x in the order given."""
    var count = len(columns)
    var p = Planar(x.rows, count, True)
    var from_re = mx_at(x.re)
    var from_im = mx_at(x.im)
    var to_re = mx_at(p.re)
    var to_im = mx_at(p.im)
    var order = MxIntPtr(unsafe_from_address=Int(columns.unsafe_ptr()))
    var cols = x.cols

    def row(i: Int) {imm from_re, imm from_im, imm to_re, imm to_im, imm order, imm cols, imm count}:
        for j in range(count):  # parallel: this task's row
            to_re.unsafe_store(i * count + j, from_re.unsafe_load(i * cols + order[j]))
            to_im.unsafe_store(i * count + j, from_im.unsafe_load(i * cols + order[j]))

    host_parallelize(row, x.rows, 2 * x.rows * count)
    _ = len(columns)  # read through their pointers by the tasks above
    _ = len(x.re)
    return p^


def _times(x: Planar, by: List[Float32], columns: Bool, conjugate: Bool):
    """Row i of a complex x (or its column i) times the i-th pair of `by`, or its conjugate, in place."""
    var re = mx_at(x.re)
    var im = mx_at(x.im)
    var bp = mx_at(by)
    var cols = x.cols

    def row(i: Int) {imm re, imm im, imm bp, imm cols, imm columns, imm conjugate}:
        for j in range(cols):  # parallel: this task's row
            var k = j if columns else i
            var w = CF(bp.unsafe_load(2 * k), bp.unsafe_load(2 * k + 1))
            if conjugate:
                w = cx_conj(w)
            var z = cx_mul(w, CF(re.unsafe_load(i * cols + j), im.unsafe_load(i * cols + j)))
            re.unsafe_store(i * cols + j, z[0])
            im.unsafe_store(i * cols + j, z[1])

    host_parallelize(row, x.rows, 6 * x.rows * cols)
    _ = len(by)  # read through their pointers by the tasks above
    _ = len(x.re)


def _row_phases(x: Planar) -> List[Float32]:
    """The phase of the largest entry of each row of a complex x (the first one of equal size), a pair a row."""
    var phases = List[Float32](length=2 * max(x.rows, 1), fill=Float32(0.0))
    var re = mx_at(x.re)
    var im = mx_at(x.im)
    var dst = mx_at(phases)
    var cols = x.cols

    def row(i: Int) {imm re, imm im, imm dst, imm cols}:
        var most = Float32(-1.0)
        var held = CF(Float32(1.0), Float32(0.0))
        for j in range(cols):  # parallel: this task's row
            var z = CF(re.unsafe_load(i * cols + j), im.unsafe_load(i * cols + j))
            var size = ge_hypot(z[0], z[1])
            if size > most:
                most = size
                held = z
        var turn = cx_phase(held)
        dst.unsafe_store(2 * i, turn[0])
        dst.unsafe_store(2 * i + 1, turn[1])

    host_parallelize(row, x.rows, 4 * x.rows * cols)
    _ = len(x.re)  # read through its pointer by the tasks above
    return phases^


# ---------------------------------------------------------------- qr_multiply and rq


def fc_qr_multiply[DEVICE: Bool](a: MxIntPtr, x: Int, rows: Int, cols: Int, c: Int, c_rows: Int, c_cols: Int, left: Bool,
                                 conjugate: Bool, mut product: Planar, mut r_out: Planar) raises:
    """`fx_qr_multiply` of complex64 matrices; conjugate: with conj(Q) in place of Q."""
    var kk = min(rows, cols)
    var q = Planar(0, 0, False)
    mx_qr[DEVICE](a, mx_parts(a, x, rows, cols), c_rows if left else kk, q, r_out)
    var other = mx_parts(a, c, c_rows, c_cols)
    if conjugate:
        # conj(Q) c = conj(Q conj(c))
        _conjugated(other)
    product = _product(a, q, other) if left else _product(a, other, q)
    if conjugate:
        _conjugated(product)


def _conjugated(x: Planar):
    """x's imaginary part negated in place."""
    var im = mx_at(x.im)
    var cols = x.cols

    def row(i: Int) {imm im, imm cols}:
        for t in range(i * cols, (i + 1) * cols):  # parallel: this task's row
            im.unsafe_store(t, -im.unsafe_load(t))

    host_parallelize(row, x.rows, x.rows * cols)
    _ = len(x.im)  # read through its pointer by the tasks above


def _flipped(mut kit: LinKit, x: KitPair, rows: Bool) raises -> KitPair:
    """x with its rows (or its columns) in reverse order."""
    return KitPair(_reversed(kit, x.re, rows), _reversed(kit, x.im, rows) if x.im >= 0 else -1)


def fc_rq[DEVICE: Bool](a: MxIntPtr, x: Int, rows: Int, cols: Int, economic: Bool, want_q: Bool, mut r_out: Planar,
                        mut q_out: Planar) raises:
    """A = R Q: (E A)^H = Q1 R1, so R = E R1^H E and Q = E Q1^H, E the reversal."""
    var k = min(rows, cols) if economic else cols
    var own = mx_parts(a, x, rows, cols)
    var turned = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var xk = mx_lend(kit, own)
        var up = _flipped(kit, xk, True)
        var flat = mx_adjoint(kit, up)
        turned = mx_take(kit, flat)
        _ = len(own.re)  # lent to the kit above
    finally:
        kit.close()
    var q1 = Planar(0, 0, False)
    var r1 = Planar(0, 0, False)
    mx_qr[DEVICE](a, turned, k, q1, r1)
    var last = _kit(a)
    try:
        var rk = mx_lend(last, r1)
        var short = k - r1.rows
        if short > 0:
            # (R1 has min(M, N) rows; the full form's rows below them are zeros)
            var none = last.zeros(short, rows)
            rk.re = mx_over(last, rk.re, none)
            if rk.im >= 0:
                rk.im = mx_over(last, rk.im, none)
        var rt = mx_adjoint(last, rk)
        var up = _flipped(last, rt, True)
        var r = _flipped(last, up, False)
        r_out = mx_filled(mx_take(last, r))
        if want_q:
            var qk = mx_lend(last, q1)
            var qt = mx_adjoint(last, qk)
            var q = _flipped(last, qt, True)
            q_out = mx_filled(mx_take(last, q))
        _ = len(r1.re)  # lent to the kit above
        _ = len(q1.re)
    finally:
        last.close()


# ---------------------------------------------------------------- the Hermitian eigenproblem


def fc_hermitian(src: Int, n: Int, lower: Bool) -> List[Float32]:
    """The Hermitian matrix (pairs) that the lower (or upper) triangle of the complex64 matrix at `src` defines; the
    diagonal's imaginary parts are not read, as LAPACK's."""
    var words = List[Float32](unsafe_uninit_length=2 * n * n)
    var dst = mx_at(words)
    var x = MxF32Ptr(unsafe_from_address=src)

    def row(i: Int) {imm dst, imm x, imm n, imm lower}:
        for j in range(n):  # parallel: this task's row
            var own = (j <= i) == lower or i == j
            var at = i * n + j if own else j * n + i
            var im = x.unsafe_load(2 * at + 1)
            dst.unsafe_store(2 * (i * n + j), x.unsafe_load(2 * at))
            dst.unsafe_store(2 * (i * n + j) + 1, Float32(0.0) if i == j else (im if own else -im))

    host_parallelize(row, n, 2 * n * n)
    return words^


def fc_eigh[DEVICE: Bool](a: MxIntPtr, words: List[Float32], n: Int, mut w: List[Float32], mut v: Planar) raises:
    """w (ascending) and V of the Hermitian matrix of pairs `words`: V diag(w) V^H; every column of V a unit vector whose
    largest entry is real and positive."""
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur_of[DEVICE](a, Int(words.unsafe_ptr()), n, True, t, z)
    _ = len(words)  # read through its address above
    var order = List[Int]()
    for i in range(n):  # small-loop(the eigenvalues, once per matrix)
        order.append(i)
    var values = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):  # small-loop(the eigenvalues, once per matrix)
        values[i] = t.re[i * n + i]

    var keys = mx_at(values)

    def less(p: Int, q: Int) {imm keys} -> Bool:
        var one = keys.unsafe_load(p)
        var two = keys.unsafe_load(q)
        return one < two or (one == two and p < q)

    sort(Span(order), less)
    w = List[Float32](length=n, fill=Float32(0.0))
    for i in range(n):  # small-loop(the eigenvalues, once per matrix)
        w[i] = values[order[i]]
    v = _picked(z, order)
    # (a column's phase from the rows of V^T: the same words read the other way)
    var kit = _kit(a)
    var turned = Planar(0, 0, False)
    try:
        var vk = KitPair(kit.borrow(Int(v.re.unsafe_ptr()), n, n), kit.borrow(Int(v.im.unsafe_ptr()), n, n))
        turned = mx_take(kit, KitPair(kit.transpose(vk.re), kit.transpose(vk.im)))
        _ = len(v.re)  # lent to the kit above
    finally:
        kit.close()
    _times(v, _row_phases(turned), True, True)


def fc_columns(v: Planar, first: Int, last: Int) -> Planar:
    """Columns first .. last - 1 of a complex v."""
    return _slice(v, 0, v.rows, first, last)


def fc_pinvh[DEVICE: Bool](a: MxIntPtr, x: Int, n: Int, lower: Bool, atol: Float64, rtol: Float64,
                           mut rank: Int) raises -> Planar:
    """`fx_pinvh` of a complex64 Hermitian matrix: V diag(1 / w) V^H over the eigenvalues above the cutoff."""
    var w = List[Float32]()
    var v = Planar(0, 0, False)
    fc_eigh[DEVICE](a, fc_hermitian(x, n, lower), n, w, v)
    var top = max(abs(w[0]), abs(w[n - 1]))
    var cut = pinv_cutoff(top, Float32(atol), Float32(rtol) if rtol >= 0.0 else pinv_rtol_default(n, n))
    rank = 0
    var kit = _kit(a)
    try:
        var weights = kit.zeros(1, n)
        var p = kit.ptr(weights)
        for k in range(n):  # small-loop(the eigenvalues, once per matrix)
            if abs(w[k]) > cut:
                p[k] = tf_div(Float32(1.0), w[k])
                rank += 1
        var vk = mx_lend(kit, v)
        var scaled = KitPair(kit.ew(OP_MUL, vk.re, weights), kit.ew(OP_MUL, vk.im, weights) if vk.im >= 0 else -1)
        var b = mx_mul(kit, scaled, vk, hy=True)
        var made = mx_filled(mx_take(kit, b))
        _ = len(v.re)  # lent to the kit above
        return made^
    finally:
        kit.close()


# ---------------------------------------------------------------- subspace angles


def _basis[DEVICE: Bool](a: MxIntPtr, x: Planar) raises -> Planar:
    """linalg.orth's basis of x's range; no column for a zero x."""
    var u = Planar(0, 0, False)
    var vh = Planar(0, 0, False)
    var s = List[Float32]()
    mx_svd[DEVICE](a, x, u, s, vh)
    var cut = tf_mul(s[0], pinv_rtol_default(x.rows, x.cols))
    var count = 0
    while count < len(s) and s[count] > cut and s[count] > Float32(0.0):  # small-loop(the values, descending)
        count += 1
    return _slice(u, 0, x.rows, 0, count)


def fc_subspace_angles[DEVICE: Bool](a: MxIntPtr, x: Int, x_cols: Int, y: Int, y_cols: Int,
                                     rows: Int) raises -> List[Float32]:
    """`fx_subspace_angles` of complex64 matrices."""
    var qa = _basis[DEVICE](a, mx_parts(a, x, rows, x_cols))
    var qb = _basis[DEVICE](a, mx_parts(a, y, rows, y_cols))
    if qa.cols == 0 or qb.cols == 0:
        return List[Float32]()
    var c = _product(a, qa, qb, hx=True)
    var u = Planar(0, 0, False)
    var vh = Planar(0, 0, False)
    var sigma = List[Float32]()
    mx_svd[DEVICE](a, c, u, sigma, vh)
    var sines = List[Float32]()
    if tf_mul(sigma[0], sigma[0]) >= Float32(0.5):
        var rest = Planar(0, 0, False)
        var wide = qa.cols >= qb.cols
        var inside = _product(a, qa, c) if wide else _product(a, qb, c, hy=True)
        var kit = _kit(a)
        try:
            var whole = mx_lend(kit, qb) if wide else mx_lend(kit, qa)
            var part = mx_lend(kit, inside)
            var off = mx_ew(kit, OP_SUB, whole, part)
            rest = mx_filled(mx_take(kit, off))
            _ = len(inside.re)  # lent to the kit above
            _ = len(qa.re)
            _ = len(qb.re)
        finally:
            kit.close()
        mx_svd[DEVICE](a, rest, u, sines, vh)
    return fx_angles(sigma, sines)


# ---------------------------------------------------------------- the CS decomposition


def _complete[DEVICE: Bool](a: MxIntPtr, u: Planar, count: Int) raises -> Planar:
    """A unitary matrix whose first `count` columns are u's (which are orthonormal)."""
    if count == 0:
        var eye = Planar(u.rows, u.rows, True)
        for i in range(u.rows):  # small-loop(the identity's diagonal)
            eye.re[i * u.rows + i] = Float32(1.0)
        return eye^
    var q = Planar(0, 0, False)
    var r = Planar(0, 0, False)
    mx_qr[DEVICE](a, _slice(u, 0, u.rows, 0, count), u.rows, q, r)
    return q^


def _full_svd[DEVICE: Bool](a: MxIntPtr, x: Planar, mut u: Planar, mut s: List[Float32], mut vh: Planar) raises:
    """`mx_svd` with both factors square and unitary."""
    var thin = Planar(0, 0, False)
    var row = Planar(0, 0, False)
    mx_svd[DEVICE](a, x, thin, s, row)
    var count = 0
    while count < len(s) and s[count] > Float32(0.0):  # small-loop(the values, descending)
        count += 1
    if x.rows >= x.cols:
        u = _complete[DEVICE](a, thin, count)
        vh = row^
        return
    u = thin^
    vh = mx_turned(a, _complete[DEVICE](a, mx_turned(a, row), count))


def _backwards(count: Int) -> List[Int]:
    var order = List[Int]()
    for j in range(count):  # small-loop(the reversal's indices)
        order.append(count - 1 - j)
    return order^


def _whole_or_blocks(a: MxIntPtr, at: List[Int], m: Int, p: Int, q: Int, which: Int) raises -> Planar:
    """Block X11, X12, X21 or X22 (which 0 .. 3) of the matrix at at[0], or the matrix at at[which]."""
    var r0 = p if which >= 2 else 0
    var r1 = m if which >= 2 else p
    var c0 = q if which % 2 == 1 else 0
    var c1 = m if which % 2 == 1 else q
    if len(at) == 4:
        return mx_parts(a, at[which], r1 - r0, c1 - c0)
    return _slice(mx_parts(a, at[0] + r0 * m * 8, r1 - r0, m), 0, r1 - r0, c0, c1)


def _real_diagonal(x: Planar, k: Int) -> Float32:
    return x.re[k * x.cols + k]


def fc_cossin[DEVICE: Bool](a: MxIntPtr, at: List[Int], m: Int, p: Int, q: Int, swap_sign: Bool,
                            mut answer: CosSin) raises:
    """`fx_cossin` of a unitary matrix, step by step the same."""
    var sizes = fx_sizes(m, p, q)
    var r = sizes[0]
    var n11 = sizes[1]
    var n22 = sizes[4]
    var kk = n11 + r
    var x21 = _whole_or_blocks(a, at, m, p, q, 2)
    var u1 = Planar(0, 0, False)
    var v1h = Planar(0, 0, False)
    var c = List[Float32]()
    _full_svd[DEVICE](a, _whole_or_blocks(a, at, m, p, q, 0), u1, c, v1h)
    var s = List[Float32](length=kk, fill=Float32(0.0))
    var k1 = 0
    while k1 < kk and (k1 < n11 or c[k1] > Float32(0.70710677)):  # small-loop(the cosines, descending)
        k1 += 1
    var t = k1 - n11
    var firsts = Planar(m - p, 0, True)  # U2's columns of the first group
    if k1 > 0:
        var v1a = _slice(v1h, 0, k1, 0, q)
        var w1 = _product(a, x21, v1a, hy=True)
        var pw = Planar(0, 0, False)
        var gt = Planar(0, 0, False)
        var sine = List[Float32]()
        _full_svd[DEVICE](a, w1, pw, sine, gt)
        for j in range(n11, k1):  # small-loop(the first group's sines, ascending)
            if k1 - 1 - j < len(sine):
                s[j] = sine[k1 - 1 - j]
        # G^H's columns with the sines ascending; C G^H's rows are X11 V1's in U1's basis
        var g = _picked(mx_turned(a, gt), _backwards(k1))
        var v1b = _product(a, g, v1a, hx=True)
        var weights = List[Float32](length=2 * k1, fill=Float32(0.0))
        for j in range(k1):  # small-loop(the first group's cosines)
            weights[2 * j] = c[j]
        _times(g, weights, False, False)
        var qc = Planar(0, 0, False)
        var made = Planar(0, 0, False)
        mx_qr[DEVICE](a, g, k1, qc, made)
        for j in range(k1):  # small-loop(the first group's cosines)
            c[j] = _real_diagonal(made, j)
        _place(u1, 0, 0, _product(a, _slice(u1, 0, p, 0, k1), qc))
        _place(v1h, 0, 0, v1b)
        if t > 0:
            firsts = _picked(_slice(pw, 0, m - p, 0, t), _backwards(t))
    var rest = q - k1
    var u2: Planar
    if rest > 0:
        var w2 = _product(a, x21, _slice(v1h, k1, q, 0, q), hy=True)
        var both = Planar(m - p, rest + t, True)
        _place(both, 0, 0, w2)
        _place(both, 0, rest, firsts)
        var made = Planar(0, 0, False)
        u2 = Planar(0, 0, False)
        mx_qr[DEVICE](a, both, m - p, u2, made)
        for j in range(k1, kk):  # small-loop(the second group's sines)
            s[j] = _real_diagonal(made, j - k1)
    else:
        u2 = _complete[DEVICE](a, firsts, t)
    # U2's columns in the order of the form: the complement, the first group, the second and the rest of V1
    var order = List[Int]()
    for j in range(m - p):  # small-loop(the columns' order)
        if j >= n22 + t:
            order.append(j - n22 - t)
        elif j >= n22:
            order.append(rest + j - n22)
        else:
            order.append(rest + t + j)
    u2 = _picked(u2, order)
    # THE PHASES, first half: row k of V1h turns with the columns of U1 and U2 that hold its cosine and its sine
    var phases = _row_phases(v1h)
    _times(v1h, phases, False, True)
    var u1_turn = _ones(p)
    var u2_turn = _ones(m - p)
    for k in range(q):  # small-loop(V1h's rows, one phase each)
        if k < kk:
            u1_turn[2 * k] = phases[2 * k]
            u1_turn[2 * k + 1] = phases[2 * k + 1]
        if k >= n11:
            u2_turn[2 * (n22 + k - n11)] = phases[2 * k]
            u2_turn[2 * (n22 + k - n11) + 1] = phases[2 * k + 1]
    _times(u1, u1_turn, True, False)
    _times(u2, u2_turn, True, False)
    # row j of V2h is cw[j] (U2^H X22)[j] - sw[j] (U1^H X12)[n11 + j - n22]
    answer.theta = List[Float32](length=r, fill=Float32(0.0))
    var low = _product(a, u2, _whole_or_blocks(a, at, m, p, q, 3), hx=True)
    var top = _product(a, u1, _whole_or_blocks(a, at, m, p, q, 1), hx=True)
    var width = m - q
    var v2h = Planar(width, width, True)
    for j in range(width):  # driver-loop: over V2h's rows (a row's words are one pass below)
        var cw = Float32(1.0)
        var sw = Float32(0.0)
        if j >= n22 + r:
            cw = Float32(0.0)
            sw = Float32(1.0)
        elif j >= n22:
            var ci = c[n11 + j - n22]
            var si = s[n11 + j - n22]
            var size = ge_hypot(ci, si)
            cw = tf_div(ci, size)
            sw = tf_div(si, size)
            answer.theta[j - n22] = as_atan2(si, ci)
        for i in range(width):  # small-loop(the row's words)
            var re = Float32(0.0)
            var im = Float32(0.0)
            if j < n22 + r:
                re = tf_mul(cw, low.re[j * width + i])
                im = tf_mul(cw, low.im[j * width + i])
            if j >= n22:
                var from_row = (n11 + j - n22) * width + i
                re = tf_sub(re, tf_mul(sw, top.re[from_row]))
                im = tf_sub(im, tf_mul(sw, top.im[from_row]))
            v2h.re[j * width + i] = re
            v2h.im[j * width + i] = im
    if swap_sign:
        # -S and -I move to the lower left block: U2's and V2's other columns change sign
        var flips = _ones(m - p)
        for j in range(n22, m - p):  # small-loop(the columns that change their sign)
            flips[2 * j] = Float32(-1.0)
        _times(u2, flips, True, False)
        var turns = _ones(width)
        for j in range(n22, width):  # small-loop(the rows that change their sign)
            turns[2 * j] = Float32(-1.0)
        _times(v2h, turns, False, False)
    if r < width:
        # the rule's second half: a row of V2h beside an identity block turns with its one column of U2 or U1
        var own = _row_phases(v2h)
        var v2_turn = _ones(width)
        var u1_last = _ones(p)
        var u2_last = _ones(m - p)
        for j in range(width):  # small-loop(V2h's rows, one phase each)
            if j >= n22 and j < n22 + r:
                continue
            for part in range(2):  # small-loop(the pair)
                v2_turn[2 * j + part] = own[2 * j + part]
                if j < n22:
                    u2_last[2 * j + part] = own[2 * j + part]
                else:
                    u1_last[2 * (n11 + j - n22) + part] = own[2 * j + part]
        _times(v2h, v2_turn, False, True)
        _times(u1, u1_last, True, False)
        _times(u2, u2_last, True, False)
    swap(answer.u1, u1)
    swap(answer.u2, u2)
    swap(answer.v1h, v1h)
    swap(answer.v2h, v2h)


def _ones(count: Int) -> List[Float32]:
    """`count` pairs (1, 0)."""
    var words = List[Float32](length=2 * max(count, 1), fill=Float32(0.0))
    for k in range(count):  # small-loop(one word a pair)
        words[2 * k] = Float32(1.0)
    return words^
