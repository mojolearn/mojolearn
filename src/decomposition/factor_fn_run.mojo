# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""FACTORIZATIONS COMPOSED ON THE KIT (lane w746, 2026-12-23): scipy.linalg's qr_multiply, rq, pinvh, subspace_angles and
cossin, float32, on linalg.qr's reflectors, linalg.svd's factor and the kit's symmetric eigensolver (the same words on
every column). Nothing here is a factorization of its own.

  qr_multiply      Q c or c Q with linalg.qr's Q and its sign rule (R's diagonal non-negative), and R
  rq               A = R Q: with the rows of A reversed and transposed, (E A)^T = Q1 R1, so R = E R1^T E and Q = E Q1^T
  pinvh            V diag(1 / w) V^T over the eigenvalues above the cutoff
  subspace_angles  Knyazev and Argentati, as SciPy: arccos of the singular values of QA^T QB, or arcsin of those of the
                   residual where the cosine is large
  cossin           the CS decomposition from two singular value decompositions (Van Loan): X11 = U1 C V1^T; the columns with
                   a cosine above sqrt(1/2) have their small sines from a second one, of X21 V1, whose V turns V1 and,
                   through a QR of the well-conditioned C V, U1; U2 is a QR of the columns found so far; V2^T is what the
                   other two blocks say. THE SIGN RULE: the mathematics fixes the angles and leaves the factors' signs in
                   pairs; the largest entry of each row of V1h, and of each row of V2h beside an identity block, is
                   positive (the first one of equal size, linalg.svd's rule), and U1 and U2 turn with them

THE OTHER SIGNS: qr_multiply and rq take linalg.qr's rule (R's diagonal not negative); pinvh, the angles and polar have none
to choose.

CARE: once per matrix. Host loops are over the k angles or the reversal's k indices. No state."""
from std.memory import unsafe_memcpy
from astro.math import as_acos, as_asin, as_atan2
from decomposition.eig_general_cells import ge_hypot
from decomposition.planar_kit import KitPair, MxF32Ptr, MxIntPtr, MxOut, mx_at, mx_end, mx_keep, mx_on
from decomposition.tri_wave_run import Planar
from gemm.linalg_fn_entry import (
    _kit, _lin_call, _qr_diag_signs, _signs_to, _svd_kit, _svd_there, linalg_fn_entry_ref, linalg_order_row, linalg_pivot_order,
    LINALG_FN_LIN,
)
from x_decomp.eigh_tridiag_cells import tf_div, tf_mul
from x_decomp.linalg_ops_kit_run import LinKit, OP_ABS, OP_MUL, OP_RECIP, OP_SELECT, OP_SUB
from x_decomp.linalg_ops_lowbit_run import LIN_OP_SVDVALS
from x_decomp.pinv_cell import pinv_cutoff, pinv_rtol_default


def fx_qr(mut kit: LinKit, x: Int, q_cols: Int, r_rows: Int, mut r: Int) raises -> Int:
    """linalg.qr's two factors of the kit matrix x: Q with q_cols columns (answered) and R with r_rows rows, R's diagonal
    made non-negative."""
    var kk = min(kit.r(x), kit.c(x))
    var tau = 0
    var h = kit.geqrf(x, tau)
    var q = kit.orgqr(h, tau, q_cols)
    r = kit.triu(h, r_rows)
    var signs = _qr_diag_signs(kit, r, kk)
    var row_signs = _signs_to(kit, signs, kk, r_rows)
    var row_column = kit.reshape(row_signs, r_rows, 1)
    r = kit.ew(OP_MUL, r, row_column)
    var column_signs = _signs_to(kit, signs, kk, q_cols)
    return kit.ew(OP_MUL, q, column_signs)


def _reversed(mut kit: LinKit, x: Int, rows: Bool) raises -> Int:
    """x with its rows (or its columns) in reverse order."""
    var n = kit.r(x) if rows else kit.c(x)
    var index = kit.zeros(1, n)
    var p = kit.ptr(index)
    for k in range(n):  # small-loop(the reversal's index words)
        p[unsafe_offset=k] = Float32(n - 1 - k)
    if rows:
        return kit.take_rows(x, index)
    return kit.take_cols_m(x, index, n)


def _rows_of(mut kit: LinKit, x: Int, start: Int, stop: Int) raises -> Int:
    """Rows start .. stop - 1 of x (at least one)."""
    var index = kit.zeros(1, stop - start)
    var p = kit.ptr(index)
    for k in range(stop - start):  # small-loop(the index words)
        p[unsafe_offset=k] = Float32(start + k)
    return kit.take_rows(x, index)


def fx_qr_multiply(a: MxIntPtr, x: Int, x_there: Bool, rows: Int, cols: Int, c: Int, c_there: Bool, c_rows: Int,
                   c_cols: Int, left: Bool, pivoting: Bool, mut order: List[Int32], mut product: MxOut,
                   mut r_out: MxOut) raises:
    """Q @ c (left; Q as wide as c is high) or c @ Q (Q (M, K)), and R (K, N); pivoting: the factors of a[:, order], `order`
    linalg.qr's (lane w844). x_there, c_there: that matrix lies on the device."""
    var kk = min(rows, cols)
    var kit = _kit(a)
    try:
        var xk = mx_on(kit, x, rows, cols, x_there)
        if pivoting:
            order = kit.pivot_order(xk) if x_there else linalg_pivot_order(kit, x, rows, cols, False)
            var index = linalg_order_row(kit, order, cols)
            xk = kit.take_cols_m(xk, index, cols)
        var ck = mx_on(kit, c, c_rows, c_cols, c_there)
        var r = 0
        var q = fx_qr(kit, xk, c_rows if left else kk, kk, r)
        var made = kit.mm(q, ck) if left else kit.mm(ck, q)
        product.take(kit, made)
        r_out.take(kit, r)
    finally:
        kit.close()


def fx_rq(a: MxIntPtr, x: Int, x_there: Bool, rows: Int, cols: Int, economic: Bool, want_q: Bool, mut r_out: MxOut,
          mut q_out: MxOut) raises:
    """A = R Q (module note); x_there: A lies on the device."""
    var k = min(rows, cols) if economic else cols
    var kit = _kit(a)
    try:
        var xk = mx_on(kit, x, rows, cols, x_there)
        var turned = _reversed(kit, xk, True)
        var flat = kit.transpose(turned)  # (N, M)
        var r1 = 0
        var q1 = fx_qr(kit, flat, k, k, r1)
        var rt = kit.transpose(r1)  # (M, K)
        var up = _reversed(kit, rt, True)
        var r = _reversed(kit, up, False)
        r_out.take(kit, r)
        if want_q:
            var qt = kit.transpose(q1)
            var q = _reversed(kit, qt, True)
            q_out.take(kit, q)
    finally:
        kit.close()


def fx_pinvh(a: MxIntPtr, x: Int, x_there: Bool, n: Int, lower: Bool, atol: Float64, rtol: Float64, mut rank: Int,
             mut answer: MxOut) raises:
    """The pseudo-inverse of the symmetric matrix of one triangle; rtol below 0: SciPy's default; x_there: the matrix lies on
    the device. The eigenvalues come to the host on every column: the cutoff and the rank are decided by them."""
    var kit = _kit(a)
    try:
        var xk = mx_on(kit, x, n, n, x_there)
        var v = 0
        var w = kit.eigh(xk, 1 if lower else 2, v)
        var size = kit.ew(OP_ABS, w)
        var words = kit.ptr(size)
        var top = Float32(0.0)
        for k in range(n):  # small-loop(the eigenvalues, once per matrix)
            top = max(top, words[unsafe_offset=k])
        var cut = pinv_cutoff(top, Float32(atol), Float32(rtol) if rtol >= 0.0 else pinv_rtol_default(n, n))
        rank = 0
        for k in range(n):  # small-loop(the eigenvalues, once per matrix)
            if words[unsafe_offset=k] > cut:
                rank += 1
        var zero = kit.zeros(1, 1)
        var kept = kit.ew(OP_SELECT, size, w, zero, Float64(cut))
        var weight = kit.ew(OP_RECIP, kept)
        var scaled = kit.ew(OP_MUL, v, weight)
        var b = kit.mm(scaled, v, tb=True)
        answer.take(kit, b)
    finally:
        kit.close()


# ---------------------------------------------------------------- subspace angles


def _values_of(a: MxIntPtr, p: Planar) raises -> List[Float32]:
    """linalg.svdvals of p (at least one row and column), descending, by its one body: a matrix on the device is read there."""
    var wide = p.rows < p.cols
    var k = min(p.rows, p.cols)
    var values = List[Float32](length=k, fill=Float32(0.0))
    if p.on_device():
        var kit = _kit(a)
        try:
            var s = kit.svdvals(kit.lend(p.at(0), p.rows, p.cols))
            unsafe_memcpy(dest=mx_at(values), src=kit.ptr(s), count=k)
        finally:
            kit.close()
        return values^
    var params: List[Int] = [p.rows, p.cols]
    if wide:
        params = [p.cols, p.rows, 1]
    var addresses: List[Int] = [Int(p.re.unsafe_ptr()), Int(values.unsafe_ptr())]
    _ = _lin_call(linalg_fn_entry_ref(a, LINALG_FN_LIN), LIN_OP_SVDVALS, addresses, params)
    return values^


def _range_basis(mut kit: LinKit, x: Int, x_there: Bool, rows: Int, cols: Int) raises -> Int:
    """linalg.orth's basis of the rows x cols matrix at address x (its signs do not enter an angle); -1 for a zero one."""
    var u = 0
    var s = 0
    var vt = 0
    if x_there:
        var given = kit.lend(x, rows, cols)
        _svd_there(kit, given, rows, cols, False, False, u, s, vt)
    else:
        _svd_kit(kit, x, rows, cols, False, False, u, s, vt)
    var num = kit.rank_above(s, min(rows, cols), Float64(pinv_rtol_default(rows, cols)))
    if num == 0:
        return -1
    return kit.take_cols(u, 0, num) if num < kit.c(u) else u


def fx_subspace_angles(a: MxIntPtr, x: Int, x_there: Bool, x_cols: Int, y: Int, y_there: Bool, y_cols: Int,
                       rows: Int) raises -> List[Float32]:
    """The angles between the ranges, descending (none when one of the matrices is zero): host words, each the arccosine or
    the arcsine that its own cosine chooses. x_there, y_there: that matrix lies on the device."""
    var cosines = Planar(0, 0, False)
    var rest = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var qa = _range_basis(kit, x, x_there, rows, x_cols)
        var qb = _range_basis(kit, y, y_there, rows, y_cols)
        if qa < 0 or qb < 0:
            return List[Float32]()
        var c = kit.mm(qa, qb, ta=True)
        var off = 0
        if kit.c(qa) >= kit.c(qb):
            var inside = kit.mm(qa, c)
            off = kit.ew(OP_SUB, qb, inside)
        else:
            var inside = kit.mm(qb, c, tb=True)
            off = kit.ew(OP_SUB, qa, inside)
        cosines = mx_keep(kit, KitPair(c, -1))
        rest = mx_keep(kit, KitPair(off, -1))
    finally:
        kit.close()
    var sigma = _values_of(a, cosines)
    var sines = List[Float32]()
    if tf_mul(sigma[0], sigma[0]) >= Float32(0.5):
        sines = _values_of(a, rest)
    return fx_angles(sigma, sines)


def fx_angles(sigma: List[Float32], sines: List[Float32]) -> List[Float32]:
    """The angles, descending, from the cosines (descending) and the residual's singular values (read where a cosine is
    large)."""
    var k = len(sigma)
    var angles = List[Float32](length=k, fill=Float32(0.0))
    for i in range(k):  # small-loop(the angles)
        # SciPy compares sigma[i], descending, and takes the arccosine of the reversed list; the angle that belongs to a
        # place is decided here by its own cosine, sigma[k - 1 - i]
        var own = sigma[k - 1 - i]
        if tf_mul(own, own) >= Float32(0.5):
            angles[i] = as_asin(sines[i])
        else:
            angles[i] = as_acos(own)
    return angles^


# ---------------------------------------------------------------- the CS decomposition


struct CosSin(Movable):
    """X = diag(U1, U2) CS diag(V1h, V2h)."""
    var u1: Planar
    var u2: Planar
    var v1h: Planar
    var v2h: Planar
    var theta: List[Float32]

    def __init__(out self):
        self.u1 = Planar(0, 0, False)
        self.u2 = Planar(0, 0, False)
        self.v1h = Planar(0, 0, False)
        self.v2h = Planar(0, 0, False)
        self.theta = List[Float32]()


def fx_sizes(m: Int, p: Int, q: Int) -> List[Int]:
    """(r, n11, n12, n21, n22): the angles' number and the orders of the four identity blocks."""
    var r = min(min(p, m - p), min(q, m - q))
    var sizes: List[Int] = [r, min(p, q) - r, min(p, m - q) - r, min(m - p, q) - r, min(m - p, m - q) - r]
    return sizes^


def _column(mut kit: LinKit, words: List[Float32], count: Int) raises -> Int:
    """The first `count` words (at least one) as a kit column."""
    var out = kit.zeros(count, 1)
    unsafe_memcpy(dest=kit.ptr(out), src=mx_at(words), count=count)
    return out


def _columns_signed(mut kit: LinKit, x: Int, signs: List[Float32]) raises -> Int:
    """x with column j times signs[j] (1 or -1)."""
    var column = _column(kit, signs, len(signs))
    var row = kit.transpose(column)
    return kit.ew(OP_MUL, x, row)


def _joined(mut kit: LinKit, x: Int, y: Int, y_cols: Int) raises -> Int:
    """x beside y; -1 for either: the other alone."""
    if x < 0:
        return y
    if y < 0 or y_cols == 0:
        return x
    return kit.hstack2(x, y)


def _full_svd(mut kit: LinKit, x: Int, mut u: Int, mut s: Int, mut vt: Int) raises:
    """linalg.svd(full_matrices=True)'s factors of the kit matrix x, where it lies: a GPU kit's matrix does not come home."""
    if kit.resident:
        _svd_there(kit, x, kit.r(x), kit.c(x), True, False, u, s, vt)
    else:
        _svd_kit(kit, kit.addr(x), kit.r(x), kit.c(x), True, False, u, s, vt)


def fx_cossin(a: MxIntPtr, at: List[Int], there: Int, m: Int, p: Int, q: Int, swap_sign: Bool, mut answer: CosSin) raises:
    """The decomposition of an orthogonal m x m matrix with an upper left block of p x q: at holds the matrix's address, or
    the addresses of its blocks X11, X12, X21 and X22, which are read in place; there: bit k, whether at[k] is device memory.
    What comes home is the cosines, the sines and the rows' signs, a word an angle or a row: the angles are the host's."""
    var sizes = fx_sizes(m, p, q)
    var r = sizes[0]
    var n11 = sizes[1]
    var n22 = sizes[4]
    var kk = n11 + r
    var kit = _kit(a)
    try:
        var x11 = -1
        var x12 = -1
        var x21 = -1
        var x22 = -1
        if len(at) == 4:
            x11 = mx_on(kit, at[0], p, q, there & 1 != 0)
            x12 = mx_on(kit, at[1], p, m - q, there & 2 != 0)
            x21 = mx_on(kit, at[2], m - p, q, there & 4 != 0)
            x22 = mx_on(kit, at[3], m - p, m - q, there & 8 != 0)
        else:
            # (the two halves of the rows need no gather; on a GPU they go up once and the columns are taken there)
            var top = mx_on(kit, at[0], p, m, there & 1 != 0)
            var low = mx_on(kit, at[0] + p * m * 4, m - p, m, there & 1 != 0)
            if kit.resident:
                _ = kit.device(top)
                _ = kit.device(low)
            x11 = kit.take_cols(top, 0, q)
            x12 = kit.take_cols(top, q, m)
            x21 = kit.take_cols(low, 0, q)
            x22 = kit.take_cols(low, q, m)
        var u1 = 0
        var cosine = 0
        var v1h = 0
        _full_svd(kit, x11, u1, cosine, v1h)
        var c = List[Float32](length=kk, fill=Float32(0.0))
        unsafe_memcpy(dest=mx_at(c), src=kit.ptr(cosine), count=kk)
        var s = List[Float32](length=kk, fill=Float32(0.0))
        var k1 = 0
        while k1 < kk and (k1 < n11 or c[k1] > Float32(0.70710677)):  # small-loop(the cosines, descending)
            k1 += 1
        var t = k1 - n11
        var firsts = -1  # U2's columns of the first group
        if k1 > 0:
            var v1a = _rows_of(kit, v1h, 0, k1)
            var w1 = kit.mm(x21, v1a, tb=True)
            var pw = 0
            var sine = 0
            var gt = 0
            _full_svd(kit, w1, pw, sine, gt)
            var turn = _reversed(kit, gt, True)  # the sines ascending
            var known = kit.n(sine)
            var sp = kit.ptr(sine)
            for j in range(n11, k1):  # small-loop(the first group's sines)
                if k1 - 1 - j < known:
                    s[j] = sp[unsafe_offset=k1 - 1 - j]
            var v1b = kit.mm(turn, v1a)
            # X11 V1 = U1 (C G): its columns are orthogonal and no shorter than sqrt(1/2)
            var weights = _column(kit, c, k1)
            var g = kit.transpose(turn)
            var cg = kit.ew(OP_MUL, g, weights)
            var made = 0
            var qc = fx_qr(kit, cg, k1, k1, made)
            var diagonal = kit.strided(made, k1, k1 + 1, 0)
            var dp = kit.ptr(diagonal)
            for j in range(k1):  # small-loop(the first group's cosines)
                c[j] = dp[unsafe_offset=j]
            var u1a = kit.take_cols(u1, 0, k1)
            var u1b = kit.mm(u1a, qc)
            var u1c = kit.take_cols(u1, k1, p) if k1 < p else -1
            u1 = _joined(kit, u1b, u1c, p - k1)
            if k1 < q:
                var v1c = _rows_of(kit, v1h, k1, q)
                var left = kit.transpose(v1b)
                var right = kit.transpose(v1c)
                var both = kit.hstack2(left, right)
                v1h = kit.transpose(both)
            else:
                v1h = v1b
            if t > 0:
                var lead = kit.take_cols(pw, 0, t)
                firsts = _reversed(kit, lead, False)
        var rest = q - k1
        var u2 = -1
        if rest > 0:
            var v1c = _rows_of(kit, v1h, k1, q)
            var w2 = kit.mm(x21, v1c, tb=True)
            var both = _joined(kit, w2, firsts, t)
            var made = 0
            u2 = fx_qr(kit, both, m - p, rest + t, made)
            var diagonal = kit.strided(made, rest + t, rest + t + 1, 0)
            var dp = kit.ptr(diagonal)
            for j in range(k1, kk):  # small-loop(the second group's sines)
                s[j] = dp[unsafe_offset=j - k1]
        elif t > 0:
            var made = 0
            u2 = fx_qr(kit, firsts, m - p, t, made)
        else:
            u2 = kit.eye(m - p, m - p)
        # U2's columns in the order of the form: the complement, the first group, the second and the rest of V1
        var order = kit.zeros(1, m - p)
        var op = kit.ptr(order)
        for j in range(m - p):  # small-loop(the columns' order)
            var place = rest + t + j
            if j >= n22 + t:
                place = j - n22 - t
            elif j >= n22:
                place = rest + j - n22
            op[unsafe_offset=j] = Float32(place)
        u2 = kit.take_cols_m(u2, order, m - p)
        # THE SIGN RULE, first half: row k of V1h turns with the columns of U1 and U2 that hold its cosine and its sine
        var turned = kit.absmax_signs(v1h, False)
        v1h = kit.ew(OP_MUL, v1h, turned)
        var tw = kit.ptr(turned)
        var u1_signs = List[Float32](length=p, fill=Float32(1.0))
        var u2_signs = List[Float32](length=m - p, fill=Float32(1.0))
        for k in range(q):  # small-loop(V1h's rows, one word each)
            if k < kk:
                u1_signs[k] = tw[unsafe_offset=k]
            if k >= n11:
                u2_signs[n22 + k - n11] = tw[unsafe_offset=k]
        u1 = _columns_signed(kit, u1, u1_signs)
        u2 = _columns_signed(kit, u2, u2_signs)
        answer.theta = List[Float32](length=r, fill=Float32(0.0))
        var cw = List[Float32](length=m - q, fill=Float32(0.0))  # V2h's rows: what U2^T X22 and U1^T X12 contribute
        var sw = List[Float32](length=m - q, fill=Float32(0.0))
        for j in range(m - q):  # small-loop(V2h's rows)
            if j < n22:
                cw[j] = Float32(1.0)
            elif j < n22 + r:
                var ci = c[n11 + j - n22]
                var si = s[n11 + j - n22]
                var size = ge_hypot(ci, si)
                cw[j] = tf_div(ci, size)
                sw[j] = tf_div(si, size)
                answer.theta[j - n22] = as_atan2(si, ci)
            else:
                sw[j] = Float32(1.0)
        # row j of V2h is cw[j] (U2^T X22)[j] - sw[j] (U1^T X12)[n11 + j - n22]
        var from_low = kit.mm(u2, x22, ta=True)
        var from_top = kit.mm(u1, x12, ta=True)
        var low_index = kit.zeros(1, m - q)
        var top_index = kit.zeros(1, m - q)
        var lp = kit.ptr(low_index)
        var tp = kit.ptr(top_index)
        for j in range(m - q):  # small-loop(V2h's rows)
            lp[unsafe_offset=j] = Float32(j if j < n22 + r else 0)
            tp[unsafe_offset=j] = Float32(n11 + j - n22 if j >= n22 else 0)
        var low_rows = kit.take_rows(from_low, low_index)
        var top_rows = kit.take_rows(from_top, top_index)
        var cwk = _column(kit, cw, m - q)
        var swk = _column(kit, sw, m - q)
        var one = kit.ew(OP_MUL, low_rows, cwk)
        var two = kit.ew(OP_MUL, top_rows, swk)
        var v2h = kit.ew(OP_SUB, one, two)
        if swap_sign:
            # -S and -I move to the lower left block: U2's and V2's other columns change sign
            var flips = List[Float32](length=m - p, fill=Float32(-1.0))
            for j in range(n22):  # small-loop(the columns that keep their sign)
                flips[j] = Float32(1.0)
            u2 = _columns_signed(kit, u2, flips)
            var turns = List[Float32](length=m - q, fill=Float32(-1.0))
            for j in range(n22):  # small-loop(the rows that keep their sign)
                turns[j] = Float32(1.0)
            var tk = _column(kit, turns, m - q)
            v2h = kit.ew(OP_MUL, v2h, tk)
        if r < m - q:
            # the rule's second half: a row of V2h beside an identity block turns with its one column of U2 or U1 (a row
            # that holds an angle has no sign left to choose)
            var own = kit.absmax_signs(v2h, False)
            var wp = kit.ptr(own)
            var v2_signs = List[Float32](length=m - q, fill=Float32(1.0))
            var u1_last = List[Float32](length=p, fill=Float32(1.0))
            var u2_last = List[Float32](length=m - p, fill=Float32(1.0))
            for j in range(m - q):  # small-loop(V2h's rows, one word each)
                if j < n22:
                    v2_signs[j] = wp[unsafe_offset=j]
                    u2_last[j] = wp[unsafe_offset=j]
                elif j >= n22 + r:
                    v2_signs[j] = wp[unsafe_offset=j]
                    u1_last[n11 + j - n22] = wp[unsafe_offset=j]
            var rows_signed = _column(kit, v2_signs, m - q)
            v2h = kit.ew(OP_MUL, v2h, rows_signed)
            u1 = _columns_signed(kit, u1, u1_last)
            u2 = _columns_signed(kit, u2, u2_last)
        answer.u1 = mx_end(a, kit, KitPair(u1, -1))
        answer.u2 = mx_end(a, kit, KitPair(u2, -1))
        answer.v1h = mx_end(a, kit, KitPair(v1h, -1))
        answer.v2h = mx_end(a, kit, KitPair(v2h, -1))
    finally:
        kit.close()
