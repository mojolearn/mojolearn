# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GENERALIZED PROBLEM A x = w M x OF sparse.linalg.eigsh, AND THE OPERATORS Minv AND OPinv OF eigsh AND eigs (lane w844,
2026-12-24): dense, on the x_decomp kit (one body on the host column and on this library's GPU), as eigs' M and sigma are
(spectral/sparse_eigs_run.mojo THE DENSE ROUTE).

A symmetric problem is made from a factor of the positive (semi)definite matrix B whose product the vectors are orthonormal in
(B = R R^T, R = U d^(1/2) of its eigendecomposition B = U d U^T, the one dense symmetric eigensolver):
  no sigma          B = M: S = U d^(-1/2) has S S^T = M^-1; S^T A S y = w y and x = S y, so x^T M x = 1. Minv given: S is ITS
                    factor, and M is not factored
  sigma             P = (A - sigma M)^-1, given as OPinv or by one LU; R^T P R y = nu y and x = P R y / nu:
    'normal'        B = M (the identity without M): w = sigma + 1 / nu, `which` chooses among nu = 1 / (w - sigma)
    'cayley'        the same nu; `which` chooses among (w + sigma) / (w - sigma) = 1 + 2 sigma nu
    'buckling'      B = A, which is then the positive semidefinite one (SciPy's K x = w KG x): nu = w / (w - sigma), so
                    w = sigma nu / (nu - 1), and x^T A x = 1
A given OPinv is taken at its word, as SciPy takes it: A is then read by 'buckling' alone.

eigs has the general eigensolver for Minv A, and for OPinv M under sigma, whose eigenvalues nu = 1 / (w - sigma) `which` is about;
with a complex sigma `pencil_eigs`.

State: none; the products, the factors and the solve are the kit's, once per call."""
from std.memory import bitcast
from core.fn_entry_kit import FnResult, fn_lent
from core.host_parallel import host_parallelize
from spectral.krylov_cells import KRY_HUGE, kry_hypot
from spectral.krylov_small import dense_eigen
from spectral.sparse_eigs_run import EIGSH_BUCKLING, EIGSH_CAYLEY, EigsAsk, eigs_answer, eigsh_answer
from spectral.sparse_operand import sparse_dense_words
from x_decomp.eigh_tridiag_cells import tf_add, tf_div, tf_fma, tf_mul, tf_sqrt, tf_sub
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_AXPY, OP_MUL, OP_SUB

#: 2^-20: an eigenvalue of B below this part of the largest is its rounding's
comptime _RANK = Float32(9.5367431640625e-07)


def _factor(mut kit: LinKit, b: Int, n: Int, inverse: Bool, who: String, name: String) raises -> Int:
    """U d^(1/2) of the symmetric b = U d U^T, or with `inverse` U d^(-1/2). A negative eigenvalue, and with `inverse` a zero
    one, is refused."""
    var u = 0
    var d = kit.eigh(b, 1, u)
    var p = kit.ptr(d)
    var top = Float32(0.0)
    for i in range(n):  # small-loop(the eigenvalues of a dense matrix: n of its n^2 words)
        top = max(top, abs(p[unsafe_offset=i]))
    var words = List[Float32](capacity=n)
    for i in range(n):  # small-loop(the same)
        if p[unsafe_offset=i] < -_RANK * Float32(n) * top or (inverse and not (p[unsafe_offset=i] > _RANK * top)):
            raise Error("LinAlgError: mojolearn.sparse.linalg." + who + ": " + name + " must be positive "
                + ("definite" if inverse else "semidefinite"))
        var root = tf_sqrt(max(p[unsafe_offset=i], Float32(0.0)))
        words.append(tf_div(Float32(1.0), root) if inverse else root)
    var scale = kit.borrow(Int(words.unsafe_ptr()), 1, n)
    var made = kit.ew(OP_MUL, u, scale)
    _ = len(words)  # read through its address by the product above
    return made


def _operand(mut kit: LinKit, address: Int, dtype: Int, n: Int, who: String, mut held: List[Float32]) raises -> Int:
    return kit.borrow(sparse_dense_words(address, dtype, n, n, who, held), n, n)


def _shift_inverse(mut kit: LinKit, a: Int, m: Int, n: Int, sigma: Float32) raises -> Int:
    """(A - sigma M)^-1, m the kit's M or its identity."""
    var shifted = kit.ew(OP_AXPY, a, m, scalar=Float64(-sigma))
    var singular = False
    var one = kit.eye(n, n)
    var p = kit.gesv(shifted, one, singular)
    if singular:
        raise Error("RuntimeError: Factor is exactly singular")
    return p


def pencil_eigsh(mut kit: LinKit, n: Int, ask: EigsAsk, mut fields: FnResult) raises:
    """eigsh with M, Minv or OPinv: the fields w and v (module note)."""
    comptime who = "eigsh"
    var a_held = List[Float32]()
    var m_held = List[Float32]()
    var i_held = List[Float32]()
    var a = _operand(kit, ask.address, ask.dtype, n, who, a_held)
    var w = List[Float32](capacity=n)
    var keys = List[Float32](capacity=n)
    var x: Int
    if not ask.shifted:
        var s: Int
        if ask.minv != 0:
            var minv = _operand(kit, ask.minv, ask.minv_dtype, n, who, i_held)
            s = _factor(kit, minv, n, False, who, "Minv")
        else:
            s = _factor(kit, _operand(kit, ask.m, ask.m_dtype, n, who, m_held), n, True, who, "M")
        var c = kit.mm(s, kit.mm(a, s), ta=True)
        var y = 0
        var values = kit.eigh(c, 1, y)
        x = kit.mm(s, y)
        var p = kit.ptr(values)
        for i in range(n):  # small-loop(the eigenvalues of a dense matrix)
            w.append(p[unsafe_offset=i])
            keys.append(p[unsafe_offset=i])
    else:
        var m = _operand(kit, ask.m, ask.m_dtype, n, who, m_held) if ask.m != 0 else kit.eye(n, n)
        var solve = _operand(kit, ask.opinv, ask.opinv_dtype, n, who, i_held) if ask.opinv != 0 else _shift_inverse(
            kit, a, m, n, ask.sigma)
        var buckling = ask.mode == EIGSH_BUCKLING
        var r = m
        if buckling:
            r = _factor(kit, a, n, False, who, "A (with mode='buckling')")
        elif ask.m != 0:
            r = _factor(kit, m, n, False, who, "M")
        var pr = kit.mm(solve, r)
        var c = kit.mm(r, pr, ta=True)
        var y = 0
        var values = kit.eigh(c, 1, y)
        var p = kit.ptr(values)
        var over = List[Float32](capacity=n)
        for i in range(n):  # small-loop(the eigenvalues of a dense matrix)
            var nu = p[unsafe_offset=i]
            var none = nu == Float32(0.0)  # an infinite eigenvalue: B's null space
            over.append(Float32(0.0) if none else tf_div(Float32(1.0), nu))
            if buckling:
                var gap = tf_sub(nu, Float32(1.0))
                w.append(tf_div(tf_mul(ask.sigma, nu), gap) if gap != Float32(0.0) else KRY_HUGE)
                keys.append(nu)
            else:
                w.append(KRY_HUGE if none else tf_add(ask.sigma, over[i]))
                keys.append(tf_fma(tf_mul(Float32(2.0), ask.sigma), nu, Float32(1.0)) if ask.mode == EIGSH_CAYLEY else nu)
        var scale = kit.borrow(Int(over.unsafe_ptr()), 1, n)
        var turned = kit.mm(pr, y)
        x = kit.ew(OP_MUL, turned, scale)
        _ = len(over)  # read through its address by the product above
    eigsh_answer(kit, n, w, keys, x, ask, fields)
    _ = len(a_held)  # read through their addresses by the kit above
    _ = len(m_held)
    _ = len(i_held)


def _shift_part(mut kit: LinKit, n: Int, ask: EigsAsk, a_at: Int, m_at: Int) raises -> List[Float32]:
    """Re or, for OPpart 'i', Im of (A - sigma M)^-1 M for the complex sigma = p + i q, n x n words: X or Y of the real
    system [[C, q M], [-q M, C]] [X; Y] = [M; 0], C = A - p M, by one LU."""
    var big = List[Float32](length=4 * n * n, fill=Float32(0.0))
    var right = List[Float32](length=2 * n * n, fill=Float32(0.0))
    var big_at = Int(big.unsafe_ptr())
    var right_at = Int(right.unsafe_ptr())
    var p = ask.sigma
    var s = ask.sigma_im

    def row(i: Int) {imm a_at, imm m_at, imm big_at, imm right_at, imm n, imm p, imm s}:
        var a = fn_lent[DType.float32](a_at, n * n)
        var m = fn_lent[DType.float32](m_at, n * n)
        var to = fn_lent[DType.float32](big_at, 4 * n * n)
        var b = fn_lent[DType.float32](right_at, 2 * n * n)
        for j in range(n):  # native data loop (one row of each block)
            var mass = m[i * n + j] if m_at != 0 else (Float32(1.0) if i == j else Float32(0.0))
            var c = tf_fma(-p, mass, a[i * n + j])
            var turn = tf_mul(s, mass)
            to[2 * i * n + j] = c
            to[2 * i * n + n + j] = turn
            to[2 * (n + i) * n + j] = -turn
            to[2 * (n + i) * n + n + j] = c
            b[i * n + j] = mass

    host_parallelize(row, n, 5 * n * n)
    var singular = False
    var x = kit.gesv(kit.borrow(big_at, 2 * n, 2 * n), kit.borrow(right_at, 2 * n, n), singular)
    if singular:
        raise Error("RuntimeError: Factor is exactly singular")
    var part = List[Float32](capacity=n * n)
    part.extend(fn_lent[DType.float32](kit.addr(x) + (4 * n * n if ask.imaginary else 0), n * n))
    _ = len(big)  # read through their addresses above
    _ = len(right)
    return part^


def _quotient(mut kit: LinKit, x: Int, y: Int, m_x: Int, m_y: Int, mut re: List[Float32], mut im: List[Float32], n: Int) raises:
    """The columns' v^H (m v) for v = x + i y and m v = m_x + i m_y."""
    var real = kit.ew(OP_ADD, kit.ew(OP_MUL, x, m_x), kit.ew(OP_MUL, y, m_y))
    var imaginary = kit.ew(OP_SUB, kit.ew(OP_MUL, x, m_y), kit.ew(OP_MUL, y, m_x))
    var total = kit._sum(real, True)
    re.extend(fn_lent[DType.float32](kit.addr(total), n))
    var other = kit._sum(imaginary, True)
    im.extend(fn_lent[DType.float32](kit.addr(other), n))


def pencil_eigs[DEVICE: Bool](mut kit: LinKit, n: Int, ask: EigsAsk, mut fields: FnResult) raises:
    """eigs with a complex sigma (lane w844), as SciPy has ARPACK's modes 3 and 4 for a real A: `which` chooses among the
    eigenvalues nu of the real operator Re (OPpart None or 'r') or Im ('i') of (A - sigma M)^-1 M, or of OPinv M, whose
    vectors are A's; an eigenvalue w is then the quotient v^H A v / v^H M v of its vector, nu having two w's."""
    comptime who = "eigs"
    var a_held = List[Float32]()
    var m_held = List[Float32]()
    var a_at = sparse_dense_words(ask.address, ask.dtype, n, n, who, a_held)
    var m_at = sparse_dense_words(ask.m, ask.m_dtype, n, n, who, m_held) if ask.m != 0 else 0
    var part: List[Float32]
    if ask.opinv != 0:
        part = pencil_product(kit, n, ask.opinv, ask.opinv_dtype, ask.m, ask.m_dtype, who)
    else:
        part = _shift_part(kit, n, ask, a_at, m_at)
    var nu = List[Float32]()
    var v = List[Float32]()
    dense_eigen[DEVICE](n, Int(part.unsafe_ptr()), 0, True, nu, v)
    _ = len(part)  # read through its address above
    var kind = ask.which // 2
    var keys = List[Float32](capacity=n)
    for i in range(n):  # small-loop(the eigenvalues of a dense matrix: n of its n^2 words)
        keys.append(kry_hypot(nu[2 * i], nu[2 * i + 1]) if kind == 0 else (nu[2 * i] if kind == 1 else abs(nu[2 * i + 1])))
    var xs = List[Float32](length=n * n, fill=Float32(0.0))
    var ys = List[Float32](length=n * n, fill=Float32(0.0))
    var v_at = Int(v.unsafe_ptr())
    var x_at = Int(xs.unsafe_ptr())
    var y_at = Int(ys.unsafe_ptr())

    def split(i: Int) {imm v_at, imm x_at, imm y_at, imm n}:
        var pairs = fn_lent[DType.float32](v_at, 2 * n * n)
        var x = fn_lent[DType.float32](x_at, n * n)
        var y = fn_lent[DType.float32](y_at, n * n)
        for j in range(i * n, (i + 1) * n):  # native data loop (one row's pairs)
            x[j] = pairs[2 * j]
            y[j] = pairs[2 * j + 1]

    host_parallelize(split, n, 2 * n * n)
    var x = kit.borrow(x_at, n, n)
    var y = kit.borrow(y_at, n, n)
    var a = kit.borrow(a_at, n, n)
    var up_re = List[Float32](capacity=n)
    var up_im = List[Float32](capacity=n)
    var low_re = List[Float32](capacity=n)
    var low_im = List[Float32](capacity=n)
    var a_x = kit.mm(a, x)
    var a_y = kit.mm(a, y)
    _quotient(kit, x, y, a_x, a_y, up_re, up_im, n)
    if m_at != 0:
        var m = kit.borrow(m_at, n, n)
        var m_x = kit.mm(m, x)
        var m_y = kit.mm(m, y)
        _quotient(kit, x, y, m_x, m_y, low_re, low_im, n)
    else:
        _quotient(kit, x, y, x, y, low_re, low_im, n)
    var w = List[Float32](capacity=2 * n)
    for i in range(n):  # small-loop(the eigenvalues of a dense matrix)
        var size = kry_hypot(low_re[i], low_im[i])
        if size == Float32(0.0):
            w.append(bitcast[DType.float32](UInt32(0x7F800000)))
            w.append(Float32(0.0))
            continue
        # (up / size) (conj(low) / size)
        var c = tf_div(low_re[i], size)
        var d = tf_div(low_im[i], size)
        var re = tf_div(up_re[i], size)
        var im = tf_div(up_im[i], size)
        w.append(tf_fma(re, c, tf_mul(im, d)))
        w.append(tf_fma(im, c, -tf_mul(re, d)))
    _ = len(a_held)  # read through their addresses by the kit above
    _ = len(m_held)
    _ = len(xs)
    _ = len(ys)
    eigs_answer(n, w, keys, v, ask, fields)


def pencil_product(mut kit: LinKit, n: Int, left: Int, left_dtype: Int, right: Int, right_dtype: Int, who: String) raises -> List[Float32]:
    """left right as n x n words: eigs' Minv A, or OPinv M (right 0: OPinv itself)."""
    var l_held = List[Float32]()
    var r_held = List[Float32]()
    var made = _operand(kit, left, left_dtype, n, who, l_held)
    if right != 0:
        made = kit.mm(made, _operand(kit, right, right_dtype, n, who, r_held))
    var words = List[Float32](capacity=n * n)
    words.extend(fn_lent[DType.float32](kit.addr(made), n * n))
    _ = len(l_held)  # read through their addresses above
    _ = len(r_held)
    return words^
