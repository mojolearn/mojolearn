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

eigs has the general eigensolver for Minv A, and for OPinv M under sigma, whose eigenvalues nu = 1 / (w - sigma) `which` is about.

State: none; the products, the factors and the solve are the kit's, once per call."""
from core.fn_entry_kit import FnResult, fn_lent
from spectral.krylov_cells import KRY_HUGE
from spectral.sparse_eigs_run import EIGSH_BUCKLING, EIGSH_CAYLEY, EigsAsk, eigsh_answer
from spectral.sparse_operand import sparse_dense_words
from x_decomp.eigh_tridiag_cells import tf_add, tf_div, tf_fma, tf_mul, tf_sqrt, tf_sub
from x_decomp.linalg_ops_kit_run import LinKit, OP_AXPY, OP_MUL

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
        top = max(top, abs(p[i]))
    var words = List[Float32](capacity=n)
    for i in range(n):  # small-loop(the same)
        if p[i] < -_RANK * Float32(n) * top or (inverse and not (p[i] > _RANK * top)):
            raise Error("LinAlgError: mojolearn.sparse.linalg." + who + ": " + name + " must be positive "
                + ("definite" if inverse else "semidefinite"))
        var root = tf_sqrt(max(p[i], Float32(0.0)))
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
            w.append(p[i])
            keys.append(p[i])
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
            var nu = p[i]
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
