# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""eigsh AND eigs WITH sigma, M, Minv OR OPinv BY ITERATION ON A SPARSE FACTORIZATION (lane w990), on the host column and on this
library's GPU: SciPy's own way (ARPACK's modes 2 to 5, scipy/sparse/linalg/_eigen/arpack/arpack.py). The operator
  no sigma          M^-1 A, or Minv A
  sigma             (A - sigma M)^-1 M, or OPinv M: nu = 1 / (w - sigma)
    'buckling'      (A - sigma M)^-1 A:             nu = w / (w - sigma)
    'cayley'        (A - sigma M)^-1 (A + sigma M): nu = (w + sigma) / (w - sigma)
  complex sigma     Re or, for OPpart 'i', Im of (A - sigma M)^-1 M, w then the quotient v^H A v / v^H M v of its vector
is made by decomposition/sparse_shift_run.mojo in float64 words (its sparse LU is splu's), and the restarted Arnoldi iteration
of spectral/krylov.mojo `schur_iteration` runs on it, as it runs on A alone for eigs.

THE SYMMETRIC PROBLEM. eigsh's operator is symmetric in the inner product x^T B y (B = M; A with 'buckling'; the identity
without M), so its wanted Schur vectors Q span its eigenvectors, and what is left is a small symmetric problem: with
T = Q^T OP Q and G = Q^T B Q = U^T U, C = U T U^-1 = Z diag(nu) Z^T, X = Q U^-1 Z, X^T B X = I. Its eigenvalues are real and
its vectors orthonormal in B, whatever the rounding of the iteration left in T.

WHEN (`shift_iterates`). A basis as long as the matrix, or matrices that fill a sixteenth of their n^2 places, gain nothing
over the dense eigensolver (spectral/sparse_eigs_run.mojo THE DENSE ROUTE, spectral/sparse_pencil_run.mojo), which answers
every eigenvalue in one go: its n^2 words are then no more than what the matrices, their factors and the basis take.
Every other problem is iterated on, and so is every one whose n^2 words no array holds.

THE SCALE. The solver's bounds are absolute, for an operator of norm about 1: the operator answers times the power of two
that brings the estimate of its norm there, and nu is given back exactly. As with ARPACK, a repeated eigenvalue may be
answered fewer times than it occurs.

COST: the matrices are admitted twice, as the operator's float64 words and as the float32 ones of B and of the quotients. State:
none; the operator is closed when the value that owns it (`ShiftHandle`) ends, before the call does, by a refusal too."""
from checks.numerics import identical_mul64
from core.device_lent import LentAnswers
from core.entry_table import EntryRef, entry_ref_call
from core.fn_entry_kit import FnResult, fn_lent
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.neural_context import process_ctx
from core.sparse_admit import SPARSE_LAYOUT_BIT
from decomposition.seam_sparse_shift import seam_sparse_shift
from decomposition.sparse_shift_words import (
    SHIFT_APPLY, SHIFT_CLOSE, SHIFT_FACTOR_M, SHIFT_FACTOR_SHIFTED, SHIFT_OPEN, SHIFT_PART_IMAGINARY, SHIFT_PART_REAL,
    SHIFT_PART_WHOLE, SHIFT_RIGHT_A, SHIFT_RIGHT_M, SHIFT_RIGHT_NONE, SHIFT_RIGHT_SUM,
)
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from gemm.contract import OP_NN, OP_NT, OP_TN
from spectral.host.krylov_host import KrylovHostOps
from spectral.impl.sparse.solver.lanczos_types import LANCZOS_BE, LANCZOS_LA, LANCZOS_LM, LANCZOS_SM
from spectral.krylov import (
    AR_V, EG_E, EG_IM, EG_LM, EG_LR, EG_NEXT, EG_RE, EG_SM, EG_SR, KrylovCsr, KrylovMatrices, KrylovOps, KrylovWords, OF_A,
    OF_AT, OF_M, eigs_sizes, general_pairs, krylov_fetch, schur_iteration,
)
from spectral.krylov_cells import KRY_HUGE, kry_hypot
from spectral.krylov_device import KrylovDeviceOps
from spectral.small_sym import ss_product, ss_reduced, ss_symmetric_part
from spectral.sparse_eigs_run import (
    EIGSH_BUCKLING, EIGSH_CAYLEY, EIGSH_NORMAL, EigsAsk, _answer_columns, _bound, _no_convergence,
)
from core.member_dtypes import MEMBER_U32
from operators.measure import operator_block_device, operator_block_host
from operators.words import (
    OW_WORDS, OperatorView, op_int, op_words, operator_augmented, operator_identity, operator_matrix, operator_product,
    operator_scaled, operator_sum,
)
from spectral.lobpcg_block import LB_IO, LobpcgAnswer, LobpcgAsk, lobpcg_block, lobpcg_block_sizes
from spectral.sparse_lent import SolveMatrix
from spectral.sparse_operand import sparse_operand, sparse_unit_exponent
from x_decomp.eigh_tridiag_cells import tf_add, tf_div, tf_fma, tf_ldexp, tf_mul
from x_decomp.linalg_ops_kit_run import LinKit

#: the buffer of a quotient's products, after `eigs_sizes`'
comptime _SV_IMAGE = 11
comptime _I32_MAX = 2147483647
#: the part of the n^2 places the matrices fill, at most, for the iteration
comptime _SPARSE_PART = 16


# ---------------------------------------------------------------- the ops of the iteration


struct ShiftHandle(Movable):
    """The operator of the module note, which another unit holds: open while this value lives, closed by its end."""
    var entry: EntryRef
    var at: Int
    #: the estimate of the operator's norm
    var norm: Float64

    def __init__(out self, n: Int, ask: EigsAsk) raises:
        self.entry = EntryRef(seam_sparse_shift(), 0)
        var given = ask.opinv if ask.shifted else ask.minv
        var given_dtype = ask.opinv_dtype if ask.shifted else ask.minv_dtype
        var factor = SHIFT_FACTOR_SHIFTED if ask.shifted else SHIFT_FACTOR_M
        var right = SHIFT_RIGHT_A
        if ask.shifted and ask.mode == EIGSH_CAYLEY:
            right = SHIFT_RIGHT_SUM
        elif ask.shifted and ask.mode == EIGSH_NORMAL:
            right = SHIFT_RIGHT_M if ask.m != 0 else SHIFT_RIGHT_NONE
        var part = SHIFT_PART_WHOLE
        if ask.sigma_im != Float32(0.0) and given == 0:
            part = SHIFT_PART_IMAGINARY if ask.imaginary else SHIFT_PART_REAL
        var said = List[Float64](length=1, fill=0.0)
        self.at = entry_ref_call(self.entry, SHIFT_OPEN, [ask.address, ask.m, given, Int(said.unsafe_ptr())],
                                 [n, ask.dtype, ask.m_dtype, given_dtype, factor, right, part],
                                 [Float64(ask.sigma), Float64(ask.sigma_im)])
        self.norm = said[0]  # (written through its address by the call)

    def apply(self, src: Int, dst: Int, exponent: Int) raises:
        """dst = 2^exponent times the operator's product with src: one indirect call, no heap."""
        var at: Array[Int, 2] = [src, dst]
        var words: Array[Int, 2] = [self.at, exponent]
        var none: Array[Float64, 0] = []
        _ = entry_ref_call(self.entry, SHIFT_APPLY, at, words, none)

    def __deinit__(deinit self):
        try:
            _ = entry_ref_call(self.entry, SHIFT_CLOSE, List[Int](), [self.at], List[Float64]())
        except:
            pass


struct ShiftedOps[O: KrylovOps & Movable & Deinitable](KrylovOps):
    """The ops of `inner`, whose matrix OF_A is the operator `shift` times 2^exponent; `inner`'s own A is OF_AT, which no
    solver of this file asks for as a transpose."""
    var inner: Self.O
    var shift: ShiftHandle
    var exponent: Int

    def __init__(out self, var inner: Self.O, var shift: ShiftHandle, exponent: Int):
        self.inner = inner^
        self.shift = shift^
        self.exponent = exponent

    def dot(mut self, slot: Int, a: Int, b: Int, count: Int) raises:
        self.inner.dot(slot, a, b, count)

    def product(mut self, dst: Int, a: Int, b: Int, m: Int, n: Int, k: Int, op: Int) raises:
        self.inner.product(dst, a, b, m, n, k, op)

    def reserve(mut self, m: Int, n: Int, k: Int) raises:
        self.inner.reserve(m, n, k)

    def apply[OF: Int](mut self, dst: Int, dst_at: Int, src: Int, src_at: Int) raises:
        comptime if OF == OF_A:
            self.shift.apply(self.inner.place(src, src_at), self.inner.place(dst, dst_at), self.exponent)
        elif OF == OF_AT:
            self.inner.apply[OF_A](dst, dst_at, src, src_at)
        else:
            self.inner.apply[OF](dst, dst_at, src, src_at)

    def cells[CELL: Int, S: Int, T: Int](mut self, dst: Int, dst_at: Int, count: Int, a: Int, a_at: Int, b: Int,
                                         b_at: Int) raises:
        self.inner.cells[CELL, S, T](dst, dst_at, count, a, a_at, b, b_at)

    def step[STEP: Int](mut self, a: Int, b: Int, j: Int) raises:
        self.inner.step[STEP](a, b, j)

    def hashed(mut self, dst: Int, count: Int, seed: UInt64) raises:
        self.inner.hashed(dst, count, seed)

    def diagonal(mut self, dst: Int) raises:
        self.inner.diagonal(dst)

    def read(mut self, mut words: List[Float32]) raises:
        self.inner.read(words)

    def said(self, mut words: List[Float32]):
        self.inner.said(words)

    def put(mut self, dst: Int, src: Int, count: Int) raises:
        self.inner.put(dst, src, count)

    def take(mut self, dst: Int, src: KrylovWords, count: Int) raises:
        self.inner.take(dst, src, count)

    def give(mut self, src: Int, count: Int, dst: KrylovWords) raises:
        self.inner.give(src, count, dst)

    def load(mut self, dst: Int, words: List[Float32], count: Int) raises:
        self.inner.load(dst, words, count)

    def fetch(mut self, src: Int, count: Int, dst: Int) raises:
        self.inner.fetch(src, count, dst)

    def place(self, b: Int, at: Int) -> Int:
        return self.inner.place(b, at)

    def largest(mut self, b: Int, count: Int) raises -> Float32:
        return self.inner.largest(b, count)

    def ldexp(mut self, b: Int, count: Int, k: Int) raises:
        self.inner.ldexp(b, count, k)

    def schur(mut self, n: Int, h: List[Float32], mut t: List[Float32], mut z: List[Float32]) raises:
        self.inner.schur(n, h, t, z)

    def reorder(mut self, n: Int, mut t: List[Float32], mut z: List[Float32], sort: Int, level: Float32) raises:
        self.inner.reorder(n, t, z, sort, level)

    def eigen(mut self, n: Int, t: List[Float32], mut w: List[Float32], mut v: List[Float32]) raises:
        self.inner.eigen(n, t, w, v)

    def ritz(mut self, src: Int, d: Int, q: Int, k: Int, largest: Bool, dst: Int, said: Int, said_at: Int,
             again: Bool) raises:
        self.inner.ritz(src, d, q, k, largest, dst, said, said_at, again)

    def turned(mut self, re: Int, im: Int, n: Int, k: Int, dst: KrylovWords) raises:
        self.inner.turned(re, im, n, k, dst)


# ---------------------------------------------------------------- when, and on what


def _stored(address: Int, dtype: Int, n: Int) -> Int:
    """The entries a matrix argument stores (word 3 of a sparse one's descriptor, core/sparse_admit.mojo); 0 for none."""
    if address == 0:
        return 0
    if (dtype & SPARSE_LAYOUT_BIT) != 0:
        return Int(fn_lent[DType.int64](address, 4)[3])
    return n * n


def shift_iterates(n: Int, ask: EigsAsk) -> Bool:
    """Whether eigsh or eigs with sigma or M is iterated on a sparse factorization (module note WHEN)."""
    if not ask.shifted and ask.m == 0:
        return False
    if n > _I32_MAX // n:
        return True
    var stored = (_stored(ask.address, ask.dtype, n) + _stored(ask.m, ask.m_dtype, n)
                  + _stored(ask.minv, ask.minv_dtype, n) + _stored(ask.opinv, ask.opinv_dtype, n))
    return ask.ncv < n and stored <= n * n // _SPARSE_PART


def _unit_exponent(norm: Float64) -> Int:
    """The k with norm 2^k in [1/2, 1); 0 for the zero operator."""
    var k = 0
    var x = norm
    while x >= 1.0:  # small-loop(the halvings of one number)
        x *= 0.5
        k -= 1
    while x > 0.0 and x < 0.5:  # small-loop(its doublings)
        x *= 2.0
        k += 1
    return k


def _even_exponent(norm: Float32) -> Int:
    """An even power of two that brings a matrix of norm `norm` near 1: its square root is a power of two."""
    var k = sparse_unit_exponent(norm)
    return k + (k % 2)


def _power(k: Int) -> Float64:
    """2^k, -1022 <= k <= 1023, by its halvings and doublings."""
    var x = 1.0
    for _ in range(abs(k)):  # small-loop(the exponent of one number)
        x = x * 2.0 if k > 0 else x * 0.5
    return x


def _infinite(who: String) -> Error:
    return Error("ValueError: mojolearn.sparse.linalg." + who + ": M is singular to float32: a wanted eigenvalue is infinite")


# ---------------------------------------------------------------- the symmetric problem


def _real_eigenvalue(nu: Float64, ask: EigsAsk) raises -> Float32:
    """The eigenvalue w of the pencil for the operator's nu (module note)."""
    if not ask.shifted:
        return Float32(nu)
    var sigma = Float64(ask.sigma)
    var w: Float64
    if ask.mode == EIGSH_NORMAL:
        if nu == 0.0:
            raise _infinite(String("eigsh"))
        w = sigma + 1.0 / nu
    else:
        var gap = nu - 1.0
        if gap == 0.0:
            raise _infinite(String("eigsh"))
        w = identical_mul64(sigma, nu if ask.mode == EIGSH_BUCKLING else nu + 1.0) / gap
    if not (abs(w) <= Float64(KRY_HUGE)):
        raise _infinite(String("eigsh"))
    return Float32(w)


def _symmetric_end[DEVICE: Bool, O: KrylovOps](
    mut kit: LinKit, mut ops: O, n: Int, count: Int, which: Int, ask: EigsAsk, weighted: Bool, weight_exp: Int,
    unit: Float64, mut w: List[Float32], who: String = "eigsh",
) raises -> Int:
    """The `count` eigenpairs furthest out by `which` (EG_*): their eigenvalues after w's, their vectors the rows of a kit
    matrix, count x n (0 without vectors). unit: the operator's nu are the solver's times this."""
    var ncv = ask.ncv
    var t = List[Float32]()
    var z = List[Float32]()
    var lead = count
    var status = schur_iteration(ops, n, count, ncv, which, _bound(ask.tol, count), ask.maxiter, ask.v0, ask.seed, t, z, lead)
    if not status.converged:
        raise _no_convergence(who, status)
    # Q, the wanted Schur vectors, a row each
    var e = List[Float32](length=ncv * lead, fill=Float32(0.0))
    for i in range(ncv):  # small-loop(the wanted Schur vectors)
        for j in range(lead):
            e[i * lead + j] = z[i * ncv + j]
    ops.load(EG_E, e, ncv * lead)
    ops.product(EG_NEXT, EG_E, AR_V, lead, n, ncv, OP_TN)
    var block = List[Float32](length=lead * lead, fill=Float32(0.0))
    var basis = List[Float32](length=lead * lead, fill=Float32(0.0))
    for i in range(lead):  # small-loop(the wanted block)
        basis[i * lead + i] = Float32(1.0)
        for j in range(lead):
            block[i * lead + j] = t[i * ncv + j]
    if weighted:
        for c in range(lead):  # driver-loop: over the wanted vectors, one product each
            ops.apply[OF_M](EG_RE, c * n, EG_NEXT, c * n)
        ops.product(EG_E, EG_NEXT, EG_RE, lead, lead, n, OP_NT)
        var gram = krylov_fetch(ops, EG_E, lead * lead)
        ss_symmetric_part(gram, lead)
        var both = List[Float32]()
        if not ss_reduced(ss_product(gram, block, lead, lead, lead), gram, basis, lead, lead, both):
            raise Error("LinAlgError: mojolearn.sparse.linalg.eigsh: " + ("A (with mode='buckling')" if ask.shifted
                and ask.mode == EIGSH_BUCKLING else "M") + " must be positive " + ("semidefinite" if ask.shifted
                else "definite"))
        for i in range(lead * lead):  # small-loop(the reduced matrix, then U^-1)
            block[i] = both[i]
            basis[i] = both[lead * lead + i]
    else:
        ss_symmetric_part(block, lead)
    var values = List[Float32]()
    var small = List[Float32]()  # Z, an eigenvector a column
    if lead == 1:
        values.append(block[0])
        small.append(Float32(1.0))
    else:
        var turned = 0
        var d = kit.eigh(kit.borrow(Int(block.unsafe_ptr()), lead, lead), 1, turned)
        var dp = kit.ptr(d)
        for i in range(lead):  # small-loop(the wanted block's eigenvalues)
            values.append(dp[unsafe_offset=i])
        var zp = kit.ptr(turned)
        for i in range(lead * lead):  # small-loop(their vectors)
            small.append(zp[unsafe_offset=i])
        _ = len(block)  # read through its address by the kit above
    # a tie or a pair at the cut keeps one eigenvalue more: the furthest `count` stay
    var taken = List[Bool](length=lead, fill=False)
    var columns = List[Int]()
    for _ in range(count):  # small-loop(the wanted eigenvalues)
        var best = -1
        for i in range(lead):
            var key = abs(values[i]) if which // 2 == 0 else values[i]
            var held = Float32(0.0)
            if best >= 0:
                held = abs(values[best]) if which // 2 == 0 else values[best]
            if not taken[i] and (best < 0 or (key < held if which % 2 == 1 else key > held)):
                best = i
        taken[best] = True
        columns.append(best)
        w.append(_real_eigenvalue(identical_mul64(Float64(values[best]), unit), ask))
    if not ask.vectors:
        return 0
    var mixed = ss_product(basis, small, lead, lead, lead)
    for c in range(count):  # small-loop(the wanted vectors' coefficients, a row each)
        for i in range(lead):
            e[c * lead + i] = tf_ldexp(mixed[i * lead + columns[c]], weight_exp // 2)
    ops.load(EG_E, e, count * lead)
    ops.product(EG_IM, EG_E, EG_NEXT, count, n, lead, OP_NN)
    comptime if DEVICE:
        return kit.lend(ops.place(EG_IM, 0), count, n)
    else:
        return kit.copy(kit.borrow(ops.place(EG_IM, 0), count, n))  # (the next end's solve writes over the buffer)


def _symmetric[DEVICE: Bool, O: KrylovOps](
    mut kit: LinKit, mut ops: O, n: Int, ask: EigsAsk, weighted: Bool, weight_exp: Int, unit: Float64, there: Bool,
    mut fields: FnResult,
) raises:
    """eigsh's fields w, ascending, and v. 'BE' is the two ends, the high one the larger half."""
    var k = ask.k
    var w = List[Float32]()
    var rows: Int
    if ask.which == LANCZOS_BE:
        rows = _symmetric_end[DEVICE](kit, ops, n, (k + 1) // 2, EG_LR, ask, weighted, weight_exp, unit, w)
    else:
        var which = EG_LM if ask.which == LANCZOS_LM else (EG_SM if ask.which == LANCZOS_SM else (
            EG_LR if ask.which == LANCZOS_LA else EG_SR))
        rows = _symmetric_end[DEVICE](kit, ops, n, k, which, ask, weighted, weight_exp, unit, w)
    var v = kit.transpose(rows) if ask.vectors else 0
    if ask.which == LANCZOS_BE and k > 1:
        var low = _symmetric_end[DEVICE](kit, ops, n, k // 2, EG_SR, ask, weighted, weight_exp, unit, w)
        if ask.vectors:
            v = kit.hstack2(v, kit.transpose(low))
    var columns = List[Int]()
    for c in range(k):  # small-loop(the wanted pairs, by insertion: the eigenvalues ascending)
        columns.append(c)
        var j = c
        while j > 0 and w[columns[j]] < w[columns[j - 1]]:
            columns.swap_elements(j, j - 1)
            j -= 1
    var answers = LentAnswers(there)
    _answer_columns(kit, n, w, v, columns, ask, answers, fields)
    answers.give(fields)


# ---------------------------------------------------------------- the general problem


def _forms[OF: Int, O: KrylovOps](mut ops: O, n: Int, k: Int, mut re: List[Float32], mut im: List[Float32]) raises:
    """v^H X v of each vector v = r + i s (the rows of EG_RE and EG_IM) for the matrix OF (-1: the identity)."""
    var words = List[Float32](length=k * k, fill=Float32(0.0))
    re = List[Float32](length=k, fill=Float32(0.0))
    im = List[Float32](length=k, fill=Float32(0.0))
    for part in range(2):  # small-loop(X r, X s)
        var side = EG_RE if part == 0 else EG_IM
        var image = side
        comptime if OF >= 0:
            image = _SV_IMAGE
            for c in range(k):  # driver-loop: over the wanted vectors, one product each
                ops.apply[OF](_SV_IMAGE, c * n, side, c * n)
        for left in range(2):  # small-loop(r^T, s^T)
            ops.product(EG_E, EG_RE if left == 0 else EG_IM, image, k, k, n, OP_NT)
            ops.fetch(EG_E, k * k, Int(words.unsafe_ptr()))
            for c in range(k):  # small-loop(the wanted vectors)
                var word = words[c * k + c]
                if left == part:
                    re[c] = tf_add(re[c], word)
                else:
                    im[c] = tf_add(im[c], word if part == 1 else -word)


def _general[O: KrylovOps](mut ops: O, n: Int, ask: EigsAsk, scales: Int, unit: Float64, there: Bool,
                           mut fields: FnResult) raises:
    """eigs' fields w and v. scales: M's power of two less A's, for the quotients of a complex sigma."""
    comptime who = "eigs"
    var k = ask.k
    var quotients = ask.sigma_im != Float32(0.0)
    var t = List[Float32]()
    var z = List[Float32]()
    var lead = k
    var status = schur_iteration(ops, n, k, ask.ncv, ask.which, _bound(ask.tol, k), ask.maxiter, ask.v0, ask.seed, t, z, lead)
    if not status.converged:
        raise _no_convergence(who, status)
    var held = LentAnswers(there)
    var vectors = KrylovWords(held.alloc(fields, 1, [n, k]) if ask.vectors else 0, held.there)
    var values = List[Float32]()
    general_pairs(ops, n, k, ask.ncv, lead, ask.which, t, z, ask.shifted and not quotients, ask.vectors or quotients, values,
                  vectors)
    var up_re = List[Float32]()
    var up_im = List[Float32]()
    var low_re = List[Float32]()
    var low_im = List[Float32]()
    if quotients:
        _forms[OF_AT](ops, n, k, up_re, up_im)
        if ask.m != 0:
            _forms[OF_M](ops, n, k, low_re, low_im)
        else:
            _forms[-1](ops, n, k, low_re, low_im)
    var wp = fn_lent[DType.float32](fields.alloc(0, [k]), 2 * k)
    for c in range(k):  # small-loop(the wanted eigenvalues)
        var re: Float32
        var im: Float32
        if quotients:
            var size = kry_hypot(low_re[c], low_im[c])
            if size == Float32(0.0):
                raise _infinite(who)
            # (up / size) (conj(low) / size)
            var x = tf_div(low_re[c], size)
            var y = tf_div(low_im[c], size)
            var p = tf_div(up_re[c], size)
            var q = tf_div(up_im[c], size)
            re = tf_ldexp(tf_fma(p, x, tf_mul(q, y)), scales)
            im = tf_ldexp(tf_fma(q, x, -tf_mul(p, y)), scales)
        else:
            var a = identical_mul64(Float64(values[2 * c]), unit)
            var b = identical_mul64(Float64(values[2 * c + 1]), unit)
            if ask.shifted:  # w = sigma + 1 / nu
                var size = identical_mul64(a, a) + identical_mul64(b, b)
                if size == 0.0:
                    raise _infinite(who)
                a = Float64(ask.sigma) + a / size
                b = -(b / size)
            re = Float32(a)
            im = Float32(b)
        if not (abs(re) <= KRY_HUGE and abs(im) <= KRY_HUGE):
            raise _infinite(who)
        wp[2 * c] = re
        wp[2 * c + 1] = im
    held.give(fields)


# ---------------------------------------------------------------- the call


def _run[DEVICE: Bool, O: KrylovOps & Movable & Deinitable](
    mut kit: LinKit, var inner: O, var shift: ShiftHandle, n: Int, ask: EigsAsk, symmetric: Bool, a_exp: Int, m_exp: Int,
    there: Bool, mut fields: FnResult,
) raises:
    var exponent = _unit_exponent(shift.norm)
    var ops = ShiftedOps[O](inner^, shift^, exponent)
    ops.reserve(ask.k + 1, ask.k + 1, n)
    var unit = _power(-exponent)
    if symmetric:
        var buckling = ask.shifted and ask.mode == EIGSH_BUCKLING
        _symmetric[DEVICE](kit, ops, n, ask, buckling or ask.m != 0, a_exp if buckling else m_exp, unit, there, fields)
    else:
        _general(ops, n, ask, m_exp - a_exp, unit, there, fields)


# ---------------------------------------------------------------- linear operators (lane w1188)


def _operator_words(address: Int, dtype: Int, n: Int, who: String) raises -> List[UInt32]:
    """An n x n argument, whose numbers are host words, as an operator's words: its own, or a matrix' made."""
    if dtype == MEMBER_U32:
        var count = op_int(op_words(address), OW_WORDS)
        var words = List[UInt32](capacity=count)
        words.extend(fn_lent[DType.uint32](address, count))
        return words^
    var a = sparse_operand(address, dtype, n, n, who)
    var words = operator_matrix(n, n, a.csr.entries, a.csr.offsets, a.csr.columns, a.csr.values)
    _ = a^  # read through its addresses above
    return words^


def _operator_view(words: List[UInt32]) -> OperatorView:
    """The caller names the words again after the view's last use."""
    return OperatorView(Int(words.unsafe_ptr()), len(words))


def _acting(n: Int, ask: EigsAsk, who: String) raises -> List[UInt32]:
    """The operator the iteration runs on (module note), of arguments one of which at least is a linear operator: A; Minv A; or
    under sigma OPinv, OPinv M, OPinv A ('buckling') or OPinv (A + sigma M) ('cayley')."""
    if not ask.shifted and ask.m == 0:
        return _operator_words(ask.address, ask.dtype, n, who)
    var inverse = (_operator_words(ask.opinv, ask.opinv_dtype, n, who) if ask.shifted
                   else _operator_words(ask.minv, ask.minv_dtype, n, who))
    if ask.shifted and ask.mode == EIGSH_NORMAL and ask.m == 0:
        return inverse^
    var right: List[UInt32]
    if ask.shifted and ask.mode == EIGSH_NORMAL:
        right = _operator_words(ask.m, ask.m_dtype, n, who)
    else:
        right = _operator_words(ask.address, ask.dtype, n, who)
        if ask.shifted and ask.mode == EIGSH_CAYLEY:
            var weight = _operator_words(ask.m, ask.m_dtype, n, who) if ask.m != 0 else operator_identity(n)
            var shifted = operator_scaled(_operator_view(weight), ask.sigma)
            var whole = operator_sum(_operator_view(right), _operator_view(shifted))
            _ = len(weight)  # read through their addresses above
            _ = len(shifted)
            right = whole^
    var words = operator_product(_operator_view(inverse), _operator_view(right))
    _ = len(inverse)  # read through their addresses above
    _ = len(right)
    return words^


def operator_solve[DEVICE: Bool](mut kit: LinKit, n: Int, ask: EigsAsk, symmetric: Bool, there: Bool,
                                 mut fields: FnResult) raises:
    """eigsh (`symmetric`) or eigs where A, M, Minv or OPinv is a linear operator, matrix-free: the iteration of `shift_solve`
    on `_acting`, whose product is one operation of the solver's own ops (no factorization is made: under sigma OPinv is
    given, and with M alone Minv). A symmetric operator's basis is this Arnoldi iteration's, projected by the symmetric
    problem of the module note, where a matrix' is the Lanczos iteration's (spectral/sparse_eigs_run.mojo `eigsh_run`)."""
    var who = String("eigsh") if symmetric else String("eigs")
    var acting = SolveMatrix[DEVICE]()
    acting.take(_acting(n, ask, who))
    var exponent = sparse_unit_exponent(acting.norm(who))
    acting.scale(exponent)
    var matrices = KrylovMatrices.of(acting.csr())
    # B, and A for the quotients of a complex sigma, near 1 by even powers of two
    var buckling = symmetric and ask.shifted and ask.mode == EIGSH_BUCKLING
    var a = SolveMatrix[DEVICE]()
    var a_exp = 0
    if buckling or ask.sigma_im != Float32(0.0):
        a = SolveMatrix[DEVICE](ask.address, ask.dtype, n, n, who)
        a_exp = _even_exponent(a.norm(who))
        a.scale(a_exp)
        matrices.at = a.csr()
    var m = SolveMatrix[DEVICE]()
    var m_exp = 0
    if ask.m != 0:
        m = SolveMatrix[DEVICE](ask.m, ask.m_dtype, n, n, who)
        m_exp = _even_exponent(m.norm(who))
        m.scale(m_exp)
        matrices.m = m.csr()
    if buckling:
        matrices.m = a.csr()
    var sizes = eigs_sizes(n, ask.k + 1, ask.ncv)
    sizes.append(ask.k * n if ask.sigma_im != Float32(0.0) else 1)
    var unit = _power(-exponent)
    comptime if DEVICE:
        var ops = KrylovDeviceOps(process_ctx[TD_CTX_SLOT](), matrices, sizes, ask.ncv + 1)
        _operator_run[DEVICE](kit, ops, n, ask, symmetric, buckling or ask.m != 0, a_exp, m_exp, unit, there, fields)
        _ = ops^
    else:
        var ops = KrylovHostOps(matrices, sizes)
        _operator_run[DEVICE](kit, ops, n, ask, symmetric, buckling or ask.m != 0, a_exp, m_exp, unit, there, fields)
        _ = ops^
    acting.keep()  # read through their addresses above
    a.keep()
    m.keep()


def _operator_run[DEVICE: Bool, O: KrylovOps](
    mut kit: LinKit, mut ops: O, n: Int, ask: EigsAsk, symmetric: Bool, weighted: Bool, a_exp: Int, m_exp: Int, unit: Float64,
    there: Bool, mut fields: FnResult,
) raises:
    ops.reserve(ask.k + 1, ask.k + 1, n)
    if symmetric:
        _symmetric[DEVICE](kit, ops, n, ask, weighted, a_exp if ask.shifted and ask.mode == EIGSH_BUCKLING else m_exp, unit,
                           there, fields)
    else:
        _general(ops, n, ask, m_exp - a_exp, unit, there, fields)


def operator_top_rows[DEVICE: Bool](mut kit: LinKit, of: SolveMatrix[DEVICE], ask: EigsAsk, basis: Int) raises -> Int:
    """svds of a linear operator A by the same iteration: the vectors of the `ask.k` largest eigenvalues of [[0, A], [A^T, 0]]
    (spectral/sparse_eigs_run.mojo), the rows of a kit matrix."""
    var who = String("svds")
    var n = of.view().rows + of.view().cols
    var both = SolveMatrix[DEVICE]()
    both.take(operator_augmented(of.view()))
    var exponent = sparse_unit_exponent(both.norm(who))
    both.scale(exponent)
    var inner = EigsAsk()
    inner.k = ask.k
    inner.ncv = basis
    inner.maxiter = ask.maxiter
    inner.tol = ask.tol
    inner.seed = ask.seed
    inner.v0 = ask.v0.copy()
    inner.vectors = True
    var matrices = KrylovMatrices.of(both.csr())
    var sizes = eigs_sizes(n, ask.k + 1, basis)
    var w = List[Float32]()
    var rows = 0
    comptime if DEVICE:
        var ops = KrylovDeviceOps(process_ctx[TD_CTX_SLOT](), matrices, sizes, basis + 1)
        ops.reserve(ask.k + 1, ask.k + 1, n)
        rows = _symmetric_end[DEVICE](kit, ops, n, ask.k, EG_LR, inner, False, 0, _power(-exponent), w, who)
        _ = ops^  # (the kit's copy has been waited for)
    else:
        var ops = KrylovHostOps(matrices, sizes)
        rows = _symmetric_end[DEVICE](kit, ops, n, ask.k, EG_LR, inner, False, 0, _power(-exponent), w, who)
        _ = ops^
    both.keep()  # read through its addresses above
    return rows


def operator_block_rows[DEVICE: Bool](mut kit: LinKit, of: SolveMatrix[DEVICE], ask: EigsAsk, mut fields: FnResult) raises -> Int:
    """`operator_top_rows` by the block iteration of sparse.linalg.lobpcg (spectral/lobpcg_block.mojo): svds' solver 'lobpcg'
    of a linear operator. The first block is fixed vectors of a hash, the caller's v0 the first of them; its warnings are the
    call's."""
    var who = String("svds")
    var n = of.view().rows + of.view().cols
    var k = ask.k
    var both = SolveMatrix[DEVICE]()
    both.take(operator_augmented(of.view()))
    var exponent = sparse_unit_exponent(both.norm(who))
    both.scale(exponent)
    var tol = _bound(ask.tol, k)
    var answer = LobpcgAnswer()
    var sizes = lobpcg_block_sizes(n, k, 0, False, False)
    var matrices = KrylovMatrices.of(both.csr())
    var vectors: Int
    comptime if DEVICE:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var start = operator_block_device(ctx, n, k, ask.seed, ask.v0)
        var block = LobpcgAsk(n, k, 0, KrylovWords(Int(start.unsafe_ptr()), True), KrylovWords(0), False, False, tol,
                              ask.maxiter, True, 20)
        var ops = KrylovDeviceOps(ctx, matrices, sizes, 0)
        lobpcg_block(ops, block, 0, answer)
        vectors = kit.lend(ops.place(LB_IO, 0), n, k)  # (waits: the ops' buffers and the start may go)
        _ = ops^
        _ = start^
    else:
        var start = operator_block_host(n, k, ask.seed, ask.v0)
        var block = LobpcgAsk(n, k, 0, KrylovWords(Int(start.unsafe_ptr())), KrylovWords(0), False, False, tol,
                              ask.maxiter, True, 20)
        var ops = KrylovHostOps(matrices, sizes)
        lobpcg_block(ops, block, 0, answer)
        vectors = kit.copy(kit.borrow(ops.place(LB_IO, 0), n, k))
        _ = ops^
        _ = len(start)  # read through its address above
    both.keep()
    for i in range(len(answer.notices)):  # small-loop(the call's warnings: at most three)
        fields.notice(1, answer.notices[i].copy())
    return kit.transpose(vectors)


def shift_solve[DEVICE: Bool](mut kit: LinKit, n: Int, mut a: SolveMatrix[DEVICE], ask: EigsAsk, symmetric: Bool,
                              there: Bool, mut fields: FnResult) raises:
    """eigsh (`symmetric`) or eigs of the pencil (A, M) by iteration (module note). A's words are host words; `there`: the
    caller lent A on the device, so the vectors stay there."""
    var who = String("eigsh") if symmetric else String("eigs")
    var a_exp = _even_exponent(a.norm(who))
    a.scale(a_exp)
    var m = SolveMatrix[DEVICE]()
    var m_exp = 0
    if ask.m != 0:
        m = SolveMatrix[DEVICE](ask.m, ask.m_dtype, n, n, who)
        m_exp = _even_exponent(m.norm(who))
        m.scale(m_exp)
    var matrices = KrylovMatrices.of(a.csr())
    if symmetric and ask.shifted and ask.mode == EIGSH_BUCKLING:
        matrices.m = a.csr()
    elif ask.m != 0:
        matrices.m = m.csr()
    var shift = ShiftHandle(n, ask)
    comptime if HOST_RAN_REPORTS:
        if (ask.opinv if ask.shifted else ask.minv) == 0:
            fields.notice(MEMBER_NOTICE_CATEGORY_USER, host_ran_text(String("sparse.linalg.") + who,
                String("the ordering of the columns and the elimination tree"),
                String("each pivot of the ordering follows the ones taken before it; every number is made on the device")))
    var sizes = eigs_sizes(n, ask.k + 1, ask.ncv)
    sizes.append(ask.k * n if ask.sigma_im != Float32(0.0) else 1)
    comptime if DEVICE:
        _run[DEVICE](kit, KrylovDeviceOps(process_ctx[TD_CTX_SLOT](), matrices, sizes, ask.ncv + 1), shift^, n, ask, symmetric,
                     a_exp, m_exp, there, fields)
    else:
        _run[DEVICE](kit, KrylovHostOps(matrices, sizes), shift^, n, ask, symmetric, a_exp, m_exp, there, fields)
    a.keep()  # read through their addresses above
    m.keep()
