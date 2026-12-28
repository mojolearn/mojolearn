# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE COMPOSED FACTORIZATIONS OF A COMPLEX MATRIX (lane w797, 2026-12-23): scipy.linalg's qr_multiply, rq, pinvh,
subspace_angles, cossin and eig_banded, complex64. The steps are decomposition/factor_fn_run.mojo's (its module note states
them, with transposes for the conjugate transposes here), on the complex QR and singular values of
decomposition/cplx_run.mojo and the Hermitian eigensolver of cplx_eigh_run.mojo.

  THE PHASES       a real factor's sign rule becomes a phase rule: qr_multiply's and rq's R has a real diagonal that is not
                   negative; cossin's leading entry of a row of V1h (and of a row of V2h beside an identity block) is real and
                   positive, and so is an eigenvector's (cplx_cells.mojo `cx_lead_of` says which entry leads)

CARE: once per matrix. Every pass over a matrix's words is the kit's or a kernel of this file, on the call's column (lane
w801); the host's own loops are over k angles, a phase a row or the indices of a gather. No state."""
from std.memory import unsafe_memcpy
from astro.math import as_atan2
from core.host_parallel import host_parallelize
from core.neural_context import process_ctx
from decomposition.cplx_cells import cx_at, cx_lead_of, cx_phase, cx_put
from decomposition.cplx_eigh_run import CxVectors, cx_eigh
from decomposition.eig_general_cells import ge_hypot
from decomposition.eig_general_run import GE_TPB, _dfp, _fp, _gid, _grid
from decomposition.factor_fn_run import CosSin, fx_angles, fx_sizes, _reversed
from decomposition.planar_kit import (
    KitPair, MxIntPtr, mx_above, mx_adjoint, mx_at, mx_beside, mx_cols, mx_ew, mx_joined, mx_joined_there, mx_keep, mx_lend,
    mx_mul, mx_on, mx_operand, mx_over, mx_parts, mx_qr, mx_rows, mx_svd, mx_turned,
)
from decomposition.structured_run import StWords, st_wait
from decomposition.tri_wave_run import Planar
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from gemm.linalg_fn_entry import _kit
from x_decomp.lstsq_pivoted_run import linalg_order_row, linalg_pivot_order
from x_decomp.cells import F32Ptr
from x_decomp.eigh_tridiag_cells import tf_div, tf_mul
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_MUL, OP_SCALE, OP_SUB
from x_decomp.pinv_cell import pinv_cutoff, pinv_rtol_default


# BETWEEN TWO STEPS a matrix lies where the column's runs read it (`mx_keep`; lane w990): on a GPU nothing but singular values,
# eigenvalues, diagonals and phases, a few words a row, comes home. there, of the functions of the entry: the matrices by
# address are device memory.

# ---------------------------------------------------------------- one step


def _product(a: MxIntPtr, x: Planar, y: Planar, hx: Bool = False, hy: Bool = False) raises -> Planar:
    """x y, each conjugate-transposed first when its flag says so."""
    var kit = _kit(a)
    try:
        var xk = mx_lend(kit, x)
        var yk = mx_lend(kit, y)
        var made = mx_mul(kit, xk, yk, hx=hx, hy=hy)
        var p = mx_keep(kit, made, whole=True)
        _ = len(x.re)  # lent to the kit above
        _ = len(y.re)
        return p^
    finally:
        kit.close()


def _some_rows(mut kit: LinKit, x: KitPair, first: Int, last: Int) raises -> KitPair:
    """Rows first .. last - 1 of x."""
    return KitPair(mx_rows(kit, x.re, first, last), mx_rows(kit, x.im, first, last) if x.im >= 0 else -1)


def _rows_of(a: MxIntPtr, x: Planar, first: Int, last: Int) raises -> Planar:
    """Rows first .. last - 1 of x, at least one."""
    var kit = _kit(a)
    try:
        var xk = mx_lend(kit, x)
        var p = mx_keep(kit, _some_rows(kit, xk, first, last), whole=True)
        _ = len(x.re)  # lent to the kit above
        return p^
    finally:
        kit.close()


def _rows_replaced(a: MxIntPtr, x: Planar, y: Planar) raises -> Planar:
    """x with y, at least one row, in place of as many of its first rows."""
    if y.rows == x.rows:
        return y.copy()
    var kit = _kit(a)
    try:
        var xk = mx_lend(kit, x)
        var yk = mx_lend(kit, y)
        var p = mx_keep(kit, mx_above(kit, yk, _some_rows(kit, xk, y.rows, x.rows)), whole=True)
        _ = len(x.re)  # lent to the kit above
        _ = len(y.re)
        return p^
    finally:
        kit.close()


def _picked(a: MxIntPtr, x: Planar, columns: List[Int]) raises -> Planar:
    """The columns of x in the order given."""
    var count = len(columns)
    if count == 0:
        return Planar(x.rows, 0, True)
    var kit = _kit(a)
    try:
        var xk = mx_lend(kit, x)
        var place = kit.zeros(1, count)
        var p = kit.ptr(place)
        for j in range(count):  # small-loop(an index a column)
            p[unsafe_offset=j] = Float32(columns[j])
        var made = KitPair(kit.take_cols_m(xk.re, place, count), -1)
        if xk.im >= 0:
            made.im = kit.take_cols_m(xk.im, place, count)
        var picked = mx_keep(kit, made, whole=True)
        _ = len(x.re)  # lent to the kit above
        return picked^
    finally:
        kit.close()


def _run_of(first: Int, last: Int) -> List[Int]:
    """first, first + 1, .. last - 1."""
    var order = List[Int]()
    for j in range(first, last):  # small-loop(indices)
        order.append(j)
    return order^


def _backwards(count: Int) -> List[Int]:
    var order = List[Int]()
    for j in range(count):  # small-loop(the reversal's indices)
        order.append(count - 1 - j)
    return order^


def _joined(a: MxIntPtr, x: Planar, y: Planar) raises -> Planar:
    """x beside y (either may have no column)."""
    if x.cols == 0:
        return y.copy()
    if y.cols == 0:
        return x.copy()
    var kit = _kit(a)
    try:
        var xk = mx_lend(kit, x)
        var yk = mx_lend(kit, y)
        var both = mx_beside(kit, xk, yk)
        var p = mx_keep(kit, both, whole=True)
        _ = len(x.re)  # lent to the kit above
        _ = len(y.re)
        return p^
    finally:
        kit.close()


def _times(a: MxIntPtr, x: Planar, by: List[Float32], columns: Bool, conjugate: Bool) raises -> Planar:
    """Row i of a complex x (or its column i) times the i-th pair of `by`, or its conjugate."""
    var count = x.cols if columns else x.rows
    var kit = _kit(a)
    try:
        var xk = mx_lend(kit, x)
        var wr = kit.zeros(1, count) if columns else kit.zeros(count, 1)
        var wi = kit.zeros(1, count) if columns else kit.zeros(count, 1)
        var rp = kit.ptr(wr)
        var ip = kit.ptr(wi)
        for k in range(count):  # small-loop(one pair a line)
            rp[unsafe_offset=k] = by[2 * k]
            ip[unsafe_offset=k] = -by[2 * k + 1] if conjugate else by[2 * k + 1]
        var re = kit.ew(OP_MUL, xk.re, wr)
        var im = kit.ew(OP_MUL, xk.re, wi)
        if xk.im >= 0:
            var both = kit.ew(OP_MUL, xk.im, wi)
            var other = kit.ew(OP_MUL, xk.im, wr)
            re = kit.ew(OP_SUB, re, both)
            im = kit.ew(OP_ADD, im, other)
        var made = mx_keep(kit, KitPair(re, im))
        _ = len(x.re)  # lent to the kit above
        return made^
    finally:
        kit.close()


@always_inline
def fc_phase_unit(i: Int, x: F32Ptr, phases: F32Ptr, cols: Int):
    """The phase of the leading entry of row i of x."""
    var line = x.unsafe_offset(2 * i * cols)
    cx_put(phases, i, cx_phase(cx_at(line, cx_lead_of(line, 1, cols))))


def fck_phase_kernel(x: F32Ptr, phases: F32Ptr, cols: Int64, rows: Int64):
    var i = _gid()
    if i < Int(rows):
        fc_phase_unit(i, x, phases, Int(cols))


def _row_phases[DEVICE: Bool](a: MxIntPtr, x: Planar) raises -> List[Float32]:
    """The phase of the leading entry of each row of a complex x, a pair a row."""
    var rows = x.rows
    var cols = x.cols
    var phases = List[Float32](length=2 * max(rows, 1), fill=Float32(0.0))
    comptime if DEVICE:
        var src = mx_joined_there(a, x)
        var dst = StWords[DType.float32, DEVICE](len(phases))
        process_ctx[TD_CTX_SLOT]().enqueue_function[fck_phase_kernel](_dfp(src), dst.at(), Int64(cols), Int64(rows),
                                                                      grid_dim=_grid(rows), block_dim=GE_TPB)
        dst.store(Int(phases.unsafe_ptr()), len(phases))
        st_wait[DEVICE]()
        _ = src^  # read by the launch the wait ended
        dst.keep()
    else:
        var words = mx_joined(a, x)
        var sp = _fp(words)
        var dp = _fp(phases)

        def row(i: Int) {imm sp, imm dp, imm cols}:
            fc_phase_unit(i, sp, dp, cols)

        host_parallelize(row, rows, 8 * rows * cols)
        _ = len(words)  # read through its pointer above
    return phases^


# ---------------------------------------------------------------- qr_multiply and rq


def fc_qr_multiply[DEVICE: Bool](a: MxIntPtr, there: Bool, x: Int, rows: Int, cols: Int, c: Int, c_rows: Int, c_cols: Int,
                                 left: Bool, conjugate: Bool, pivoting: Bool, mut order: List[Int32], mut product: Planar,
                                 mut r_out: Planar) raises:
    """`fx_qr_multiply` of complex64 matrices; conjugate: with conj(Q) in place of Q."""
    var kk = min(rows, cols)
    var q = Planar(0, 0, False)
    var parts = mx_parts(a, x, rows, cols, there)
    if pivoting:
        var turn = _kit(a)
        try:
            if there:
                order = turn.pivot_order(turn.lend(x, rows, 2 * cols), 2)
            else:
                order = linalg_pivot_order(turn, x, rows, cols, True)
            var index = linalg_order_row(turn, order, cols)
            var pk = mx_lend(turn, parts)
            var im = turn.take_cols_m(pk.im, index, cols) if pk.im >= 0 else -1
            var moved = mx_keep(turn, KitPair(turn.take_cols_m(pk.re, index, cols), im), whole=True)
            swap(parts, moved)  # (the lent words live to here)
        finally:
            turn.close()
    mx_qr[DEVICE](a, parts, c_rows if left else kk, q, r_out)
    var kit = _kit(a)
    try:
        var ck = mx_operand[True](kit, c, c_rows, c_cols, there)
        var qk = mx_lend(kit, q)
        if conjugate and qk.im >= 0:
            qk.im = kit.ew(OP_SCALE, qk.im, scalar=-1.0)
        var made = mx_mul(kit, qk, ck) if left else mx_mul(kit, ck, qk)
        product = mx_keep(kit, made, whole=True)
        _ = len(q.re)  # lent to the kit above
    finally:
        kit.close()


def _flipped(mut kit: LinKit, x: KitPair, rows: Bool) raises -> KitPair:
    """x with its rows (or its columns) in reverse order."""
    return KitPair(_reversed(kit, x.re, rows), _reversed(kit, x.im, rows) if x.im >= 0 else -1)


def fc_rq[DEVICE: Bool](a: MxIntPtr, there: Bool, x: Int, rows: Int, cols: Int, economic: Bool, want_q: Bool,
                        mut r_out: Planar, mut q_out: Planar) raises:
    """A = R Q: (E A)^H = Q1 R1, so R = E R1^H E and Q = E Q1^H, E the reversal."""
    var k = min(rows, cols) if economic else cols
    var turned = Planar(0, 0, False)
    var kit = _kit(a)
    try:
        var xk = mx_operand[True](kit, x, rows, cols, there)
        var up = _flipped(kit, xk, True)
        var flat = mx_adjoint(kit, up)
        turned = mx_keep(kit, flat)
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
        r_out = mx_keep(last, r, whole=True)
        if want_q:
            var qk = mx_lend(last, q1)
            var qt = mx_adjoint(last, qk)
            var q = _flipped(last, qt, True)
            q_out = mx_keep(last, q, whole=True)
        _ = len(r1.re)  # lent to the kit above
        _ = len(q1.re)
    finally:
        last.close()


# ---------------------------------------------------------------- the Hermitian eigenproblem


def fc_columns(a: MxIntPtr, v: CxVectors, n: Int, first: Int, last: Int) raises -> Planar:
    """Columns first .. last - 1 of the n x n pairs of v."""
    if last == first:
        return Planar(n, 0, True)
    var kit = _kit(a)
    try:
        var vk = mx_operand[True](kit, v.at(), n, n, v.on_device())
        var cut = mx_cols(kit, vk, first, last)
        var p = mx_keep(kit, cut)
        _ = len(v.host)  # lent to the kit above
        return p^
    finally:
        kit.close()


def fc_pinvh[DEVICE: Bool](a: MxIntPtr, there: Bool, x: Int, n: Int, lower: Bool, atol: Float64, rtol: Float64,
                           mut rank: Int) raises -> Planar:
    """`fx_pinvh` of a complex64 Hermitian matrix: V diag(1 / w) V^H over the eigenvalues above the cutoff."""
    var w = List[Float32]()
    var v = CxVectors()
    cx_eigh[DEVICE](x, there, n, 0, lower, True, w, v)
    var top = max(abs(w[0]), abs(w[n - 1]))
    var cut = pinv_cutoff(top, Float32(atol), Float32(rtol) if rtol >= 0.0 else pinv_rtol_default(n, n))
    rank = 0
    var kit = _kit(a)
    try:
        var weights = kit.zeros(1, n)
        var p = kit.ptr(weights)
        for k in range(n):  # small-loop(the eigenvalues, once per matrix)
            if abs(w[k]) > cut:
                p[unsafe_offset=k] = tf_div(Float32(1.0), w[k])
                rank += 1
        var vk = mx_operand[True](kit, v.at(), n, n, v.on_device())
        var scaled = KitPair(kit.ew(OP_MUL, vk.re, weights), kit.ew(OP_MUL, vk.im, weights))
        var b = mx_mul(kit, scaled, vk, hy=True)
        var made = mx_keep(kit, b, whole=True)
        _ = len(v.host)  # lent to the kit above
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
    if count == u.cols:
        return u^
    return _picked(a, u, _run_of(0, count))


def fc_subspace_angles[DEVICE: Bool](a: MxIntPtr, there: Bool, x: Int, x_cols: Int, y: Int, y_cols: Int,
                                     rows: Int) raises -> List[Float32]:
    """`fx_subspace_angles` of complex64 matrices."""
    var qa = _basis[DEVICE](a, mx_parts(a, x, rows, x_cols, there))
    var qb = _basis[DEVICE](a, mx_parts(a, y, rows, y_cols, there))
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
            rest = mx_keep(kit, off, whole=True)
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
    if count == u.cols:
        mx_qr[DEVICE](a, u, u.rows, q, r)
    else:
        mx_qr[DEVICE](a, _picked(a, u, _run_of(0, count)), u.rows, q, r)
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


def _whole_or_blocks(a: MxIntPtr, there: Bool, at: List[Int], m: Int, p: Int, q: Int, which: Int) raises -> Planar:
    """Block X11, X12, X21 or X22 (which 0 .. 3) of the matrix at at[0], or the matrix at at[which]."""
    var r0 = p if which >= 2 else 0
    var r1 = m if which >= 2 else p
    var c0 = q if which % 2 == 1 else 0
    var c1 = m if which % 2 == 1 else q
    if len(at) == 4:
        return mx_parts(a, at[which], r1 - r0, c1 - c0, there)
    var kit = _kit(a)
    try:
        var half = mx_operand[True](kit, at[0] + r0 * m * 8, r1 - r0, m, there)
        var block = mx_cols(kit, half, c0, c1)
        return mx_keep(kit, block)
    finally:
        kit.close()


def _real_diagonal(a: MxIntPtr, x: Planar, count: Int) raises -> List[Float32]:
    """The real parts of x's first `count` >= 1 diagonal entries, on the host."""
    var kit = _kit(a)
    try:
        var line = kit.strided(mx_on(kit, x.at(0), x.rows, x.cols, x.on_device()), count, x.cols + 1)
        var words = List[Float32](length=count, fill=Float32(0.0))
        unsafe_memcpy(dest=mx_at(words), src=kit.ptr(line), count=count)
        _ = len(x.re)  # lent to the kit above
        return words^
    finally:
        kit.close()


def _second_rows(a: MxIntPtr, low: Planar, top: Planar, width: Int, n11: Int, n22: Int, r: Int, cosines: List[Float32],
                 sines: List[Float32]) raises -> Planar:
    """V2h: row j is cosines[j] (U2^H X22)[j] - sines[j] (U1^H X12)[n11 + j - n22]; a weight of 0 where there is no row."""
    var kit = _kit(a)
    try:
        var from_low = kit.zeros(1, width)
        var from_top = kit.zeros(1, width)
        var cw = kit.zeros(width, 1)
        var sw = kit.zeros(width, 1)
        var lp = kit.ptr(from_low)
        var tp = kit.ptr(from_top)
        var cp = kit.ptr(cw)
        var sp = kit.ptr(sw)
        for j in range(width):  # small-loop(two indices and two weights a row)
            if j < n22 + r:
                lp[unsafe_offset=j] = Float32(j)
            if j >= n22:
                tp[unsafe_offset=j] = Float32(n11 + j - n22)
            cp[unsafe_offset=j] = cosines[j]
            sp[unsafe_offset=j] = sines[j]
        var lk = mx_lend(kit, low)
        var tk = mx_lend(kit, top)
        var one = KitPair(kit.ew(OP_MUL, kit.take_rows(lk.re, from_low), cw), -1)
        if lk.im >= 0:
            one.im = kit.ew(OP_MUL, kit.take_rows(lk.im, from_low), cw)
        var two = KitPair(kit.ew(OP_MUL, kit.take_rows(tk.re, from_top), sw), -1)
        if tk.im >= 0:
            two.im = kit.ew(OP_MUL, kit.take_rows(tk.im, from_top), sw)
        var off = mx_ew(kit, OP_SUB, one, two)
        var made = mx_keep(kit, off, whole=True)
        _ = len(low.re)  # lent to the kit above
        _ = len(top.re)
        return made^
    finally:
        kit.close()


def fc_cossin[DEVICE: Bool](a: MxIntPtr, there: Bool, at: List[Int], m: Int, p: Int, q: Int, swap_sign: Bool,
                            mut answer: CosSin) raises:
    """`fx_cossin` of a unitary matrix, step by step the same."""
    var sizes = fx_sizes(m, p, q)
    var r = sizes[0]
    var n11 = sizes[1]
    var n22 = sizes[4]
    var kk = n11 + r
    var x21 = _whole_or_blocks(a, there, at, m, p, q, 2)
    var u1 = Planar(0, 0, False)
    var v1h = Planar(0, 0, False)
    var c = List[Float32]()
    _full_svd[DEVICE](a, _whole_or_blocks(a, there, at, m, p, q, 0), u1, c, v1h)
    var s = List[Float32](length=kk, fill=Float32(0.0))
    var k1 = 0
    while k1 < kk and (k1 < n11 or c[k1] > Float32(0.70710677)):  # small-loop(the cosines, descending)
        k1 += 1
    var t = k1 - n11
    var firsts = Planar(m - p, 0, True)  # U2's columns of the first group
    if k1 > 0:
        var v1a = _rows_of(a, v1h, 0, k1)
        var w1 = _product(a, x21, v1a, hy=True)
        var pw = Planar(0, 0, False)
        var gt = Planar(0, 0, False)
        var sine = List[Float32]()
        _full_svd[DEVICE](a, w1, pw, sine, gt)
        for j in range(n11, k1):  # small-loop(the first group's sines, ascending)
            if k1 - 1 - j < len(sine):
                s[j] = sine[k1 - 1 - j]
        # G^H's columns with the sines ascending; C G^H's rows are X11 V1's in U1's basis
        var g = _picked(a, mx_turned(a, gt), _backwards(k1))
        var v1b = _product(a, g, v1a, hx=True)
        var weights = List[Float32](length=2 * k1, fill=Float32(0.0))
        for j in range(k1):  # small-loop(the first group's cosines)
            weights[2 * j] = c[j]
        var cg = _times(a, g, weights, False, False)
        var qc = Planar(0, 0, False)
        var made = Planar(0, 0, False)
        mx_qr[DEVICE](a, cg, k1, qc, made)
        var cosines_of = _real_diagonal(a, made, k1)
        for j in range(k1):  # small-loop(the first group's cosines)
            c[j] = cosines_of[j]
        var u1a = _product(a, _picked(a, u1, _run_of(0, k1)), qc)
        var u1_rest = _picked(a, u1, _run_of(k1, p))
        u1 = _joined(a, u1a, u1_rest)
        v1h = _rows_replaced(a, v1h, v1b)
        if t > 0:
            firsts = _picked(a, pw, _backwards(t))
    var rest = q - k1
    var u2 = Planar(0, 0, False)
    if rest > 0:
        var w2 = _product(a, x21, _rows_of(a, v1h, k1, q), hy=True)
        var both = _joined(a, w2, firsts)
        var made = Planar(0, 0, False)
        mx_qr[DEVICE](a, both, m - p, u2, made)
        if kk > k1:
            var sines_of = _real_diagonal(a, made, kk - k1)
            for j in range(k1, kk):  # small-loop(the second group's sines)
                s[j] = sines_of[j - k1]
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
    # THE PHASES, first half: row k of V1h turns with the columns of U1 and U2 that hold its cosine and its sine
    var phases = _row_phases[DEVICE](a, v1h)
    var u1_turn = _ones(p)
    var u2_turn = _ones(m - p)
    for k in range(q):  # small-loop(V1h's rows, one phase each)
        if k < kk:
            u1_turn[2 * k] = phases[2 * k]
            u1_turn[2 * k + 1] = phases[2 * k + 1]
        if k >= n11:
            u2_turn[2 * (n22 + k - n11)] = phases[2 * k]
            u2_turn[2 * (n22 + k - n11) + 1] = phases[2 * k + 1]
    v1h = _times(a, v1h, phases, False, True)
    u1 = _times(a, u1, u1_turn, True, False)
    u2 = _times(a, _picked(a, u2, order), u2_turn, True, False)
    answer.theta = List[Float32](length=r, fill=Float32(0.0))
    var low = _product(a, u2, _whole_or_blocks(a, there, at, m, p, q, 3), hx=True)
    var top = _product(a, u1, _whole_or_blocks(a, there, at, m, p, q, 1), hx=True)
    var width = m - q
    var cosines = List[Float32](length=width, fill=Float32(0.0))
    var sines = List[Float32](length=width, fill=Float32(0.0))
    for j in range(width):  # small-loop(V2h's rows: the two weights of each)
        if j < n22:
            cosines[j] = Float32(1.0)
        elif j >= n22 + r:
            sines[j] = Float32(1.0)
        else:
            var ci = c[n11 + j - n22]
            var si = s[n11 + j - n22]
            var size = ge_hypot(ci, si)
            cosines[j] = tf_div(ci, size)
            sines[j] = tf_div(si, size)
            answer.theta[j - n22] = as_atan2(si, ci)
    var v2h = _second_rows(a, low, top, width, n11, n22, r, cosines, sines)
    # the last turns of U1's, U2's columns and V2h's rows, one phase each
    var u1_last = _ones(p)
    var u2_last = _ones(m - p)
    var v2_last = _ones(width)
    if r < width:
        # the rule's second half: a row of V2h beside an identity block turns with its one column of U2 or U1
        var own = _row_phases[DEVICE](a, v2h)
        # (swap_sign: the identity of the upper right block is +I, so U1's column changes sign for a row that keeps its rule)
        var sign = Float32(-1.0) if swap_sign else Float32(1.0)
        for j in range(width):  # small-loop(V2h's rows, one phase each)
            if j >= n22 and j < n22 + r:
                continue
            var re = own[2 * j]
            var im = own[2 * j + 1]
            v2_last[2 * j] = re
            v2_last[2 * j + 1] = -im
            if j < n22:
                u2_last[2 * j] = re
                u2_last[2 * j + 1] = im
            else:
                u1_last[2 * (n11 + j - n22)] = sign * re
                u1_last[2 * (n11 + j - n22) + 1] = sign * im
    if swap_sign:
        # -S and -I move to the lower left block: U2's columns from n22 on, and V2h's rows of the angles, change sign
        for j in range(n22, m - p):  # small-loop(the columns that change their sign)
            u2_last[2 * j] = -u2_last[2 * j]
            u2_last[2 * j + 1] = -u2_last[2 * j + 1]
        for j in range(n22, n22 + r):  # small-loop(the rows that change their sign)
            v2_last[2 * j] = Float32(-1.0)
    u1 = _times(a, u1, u1_last, True, False)
    u2 = _times(a, u2, u2_last, True, False)
    v2h = _times(a, v2h, v2_last, False, False)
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
