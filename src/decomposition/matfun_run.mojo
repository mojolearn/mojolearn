# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FUNCTIONS OF ONE MATRIX (lane w746, 2026-12-23): scipy.linalg's sqrtm, logm, signm, fractional_matrix_power, cosm,
sinm, tanm, coshm, sinhm, tanhm, expm_frechet and expm_cond (funm's named functions are these and linalg.expm), float32,
composed from bodies the library has: the complex Schur form (planar_kit.mojo `mx_schur`: linalg.schur's), the triangular
recurrences (tri_wave_cells.mojo), linalg.expm's routes (gemm/linalg_fn_entry.mojo `linalg_fn_expm_into`), and the kit's
products and LU solve. Every step is the column's own, so one file serves the host column and a GPU column (DEVICE).

  sqrtm, logm, signm   A = Z T Z^H, f(T) by its recurrence, Z f(T) Z^H. The answer is real unless an eigenvalue lies on
                       the negative real axis (sqrtm, logm), where the principal value leaves the reals: the complex pairs
                       of a real A cancel, so the imaginary part, rounding alone, is not computed.
  fractional powers    A^t = A^a A^r, a the integer part of t (towards zero) by repeated squaring (numpy's matrix_power), A^r =
                       Z exp(r log T) Z^H; of a singular A (t > 0) the product of the square roots r's bits name, where
                       SciPy falls back to Parlett's recurrence, which near eigenvalues spoil (kept here for the one case
                       without a square root, t > 1 and a zero eigenvalue with too few eigenvectors).
  cosm, sinm           the blocks of exp([[0, -A], [A, 0]]) = [[cos A, -sin A], [sin A, cos A]]: SciPy's expm(1j A) in real
                       words, one exponential for both
  coshm, sinhm         (exp(A) +- exp(-A)) / 2; tanm and tanhm solve(cos, sin) by the kit's LU, as SciPy
  expm_frechet         'SPS', the default: Al-Mohy and Higham's scaling-Pade-squaring; 'blockEnlarge': exp([[A, E], [0, A]]),
                       which expm_cond takes too (one exponential per direction, all of them one stack)
  funm's errest        SciPy's estimate for Parlett's recurrence, from the Schur form: eps ||N||_1 / the smallest distance of
                       two eigenvalues, N the part above the diagonal, between eps and 1

A COMPLEX MATRIX (lane w797): sqrtm, logm, signm and the fractional powers take its own Schur form (decomposition/
cplx_run.mojo) and the same recurrences; the exponential is that of its real form [[re, -im], [im, re]] of order 2 n, whose
functions and derivatives are the real forms of the complex ones; cosm to tanhm are SciPy's half sums and differences of two
exponentials.

CARE: the exponentials of a stack go in one call (one unit per matrix across the column); its blocks are laid out and read,
and cosh's and sinh's sums made, by a fixed number of the kit's operations for the stack. Host loops here are over the stack,
over the indices of a move, or over one matrix's n eigenvalues. No state."""
from std.memory import unsafe_memcpy
from checks.numerics import identical_cos, identical_exp, identical_sin
from decomposition.eig_general_cells import CF, GE_EPS, ge_hypot
from core.device_lent import LentAnswers
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from decomposition.planar_kit import (
    KitPair, MxF32Ptr, MxIntPtr, StackOut, mx_address, mx_at, mx_back, mx_blocks, mx_end, mx_gathered, mx_joined, mx_keep,
    mx_lend, mx_mul, mx_on, mx_operand, mx_over, mx_pairs_on, mx_put, mx_real_form, mx_real_put, mx_rows, mx_schur_of,
    mx_solve, mx_split, mx_stack_block, mx_stack_most,
)
from decomposition.tri_wave_cells import TW_PARLETT, TW_SIGN, TW_SQRT, tw_clog
from decomposition.tri_wave_run import (
    Planar, planar_on, planar_zeros, tw_diagonal, tw_log, tw_run, tw_set_diagonal, tw_spread,
)
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from gemm.linalg_fn_entry import (
    LINALG_FN_LIN, linalg_fn_entry_ref, linalg_fn_expm_into, linalg_fn_expm_pairs_into, linalg_fn_expm_there,
    _expm_pairs_there, _kit, _lin_call,
)
from x_decomp.eigh_tridiag_cells import tf_div, tf_mul
from x_decomp.linalg_ops_kit_run import F32_INDEX_MAX, LinKit, OP_ADD, OP_MUL, OP_SCALE, OP_SUB
from x_decomp.linalg_ops_lowbit_run import LIN_OP_SVDVALS

#: What stands for an exactly zero eigenvalue in logm (SciPy's ad hoc 1e-20)
comptime MF_TRI_EPS = Float32(1.0e-20)
#: signm: an eigenvalue whose real part is at most this times the largest modulus has the sign 0 (SciPy's 1e3 eps, the
#: float32 one)
comptime MF_SIGN_CUT = Float32(1.0e3) * GE_EPS


struct MfNotes(Movable):
    """The warnings of a call (core/result_array.mojo `result_notices_append`: 1 UserWarning, 2 RuntimeWarning)."""
    var texts: List[String]
    var categories: List[Int]

    def __init__(out self):
        self.texts = List[String]()
        self.categories = List[Int]()

    def add(mut self, category: Int, var text: String):
        self.texts.append(text^)
        self.categories.append(category)


struct _Spectrum(Movable):
    """What the diagonal of the complex Schur form says (n words, read once per matrix)."""
    var largest: Float32
    var zeros: Bool
    var negative: Bool  # the principal value leaves the reals: an eigenvalue on the negative real axis, a complex matrix
    var pairs: Bool  # a complex pair

    def __init__(out self, diagonal: List[Float32], complex: Bool = False):
        """diagonal: the eigenvalues as (re, im) pairs (decomposition/tri_wave_run.mojo `tw_diagonal`)."""
        self.largest = Float32(0.0)
        self.zeros = False
        self.negative = complex
        self.pairs = False
        for i in range(len(diagonal) // 2):  # small-loop(the diagonal: n eigenvalues, once per matrix)
            var re = diagonal[2 * i]
            var im = diagonal[2 * i + 1]
            self.largest = max(self.largest, ge_hypot(re, im))
            if im != Float32(0.0):
                self.pairs = True
            elif re < Float32(0.0):
                self.negative = True
            elif re == Float32(0.0):
                self.zeros = True


# PAIRS of the functions below: the matrix at `src` is complex64 words, and so is the answer. there: the matrix at `src` lies
# on the device. BETWEEN THE STEPS of sqrtm, logm, signm and the powers the Schur form, the function of T and the
# products stay on a GPU; the host reads the n eigenvalues (is the matrix singular, does the answer leave the reals), a flag
# word a complex factor, and the recurrence's zero divisors, a word a row.


def mf_estimate[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, src: Int, there: Bool, n: Int) raises -> Float32:
    """funm's errest (scipy/linalg/_matfuncs.py funm, disp=False) of the matrix at `src`."""
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur_of[DEVICE, PAIRS](a, src, there, n, t, z)
    var least = Float32(0.0)
    var size = Float32(0.0)
    tw_spread[DEVICE](t, least, size)
    if least == Float32(0.0):
        least = GE_EPS
    return min(Float32(1.0), max(GE_EPS, tf_mul(tf_div(GE_EPS, least), size)))


def _back(a: MxIntPtr, z: Planar, u: Planar, want_im: Bool) raises -> Planar:
    var kit = _kit(a)
    try:
        return mx_back(a, kit, z, u, want_im)
    finally:
        kit.close()


def mf_sqrt[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, src: Int, there: Bool, n: Int, mut notes: MfNotes) raises -> Planar:
    """The principal square root of the matrix at `src`."""
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur_of[DEVICE, PAIRS](a, src, there, n, t, z)
    var spectrum = _Spectrum(tw_diagonal[DEVICE](t), PAIRS)
    var none = Planar(1, 1, True)
    var r = planar_zeros[DEVICE](n, n)
    if tw_run[TW_SQRT, DEVICE](t, none, r, tf_mul(Float32(n) * GE_EPS, spectrum.largest)):
        raise Error("LinAlgError: mojolearn.linalg.sqrtm: the matrix has no square root (its zero eigenvalue has too few "
            + "eigenvectors)")
    if spectrum.zeros:
        notes.add(2, String("Matrix is singular. The result might be inaccurate or the array might not have a square "
            + "root."))
    return _back(a, z, r, spectrum.negative)


def mf_log[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, src: Int, there: Bool, n: Int, mut notes: MfNotes) raises -> Planar:
    """The principal logarithm of the matrix at `src`."""
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur_of[DEVICE, PAIRS](a, src, there, n, t, z)
    var diagonal = tw_diagonal[DEVICE](t)
    var spectrum = _Spectrum(diagonal, PAIRS)
    if spectrum.zeros:
        notes.add(1, String("The logm input matrix is exactly singular."))
        for i in range(n):  # small-loop(the diagonal, of a singular matrix)
            if diagonal[2 * i] == Float32(0.0) and diagonal[2 * i + 1] == Float32(0.0):
                diagonal[2 * i] = MF_TRI_EPS
        tw_set_diagonal[DEVICE](t, diagonal)
    var l = tw_log[DEVICE](t)
    return _back(a, z, l, spectrum.negative)


def mf_sign[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, src: Int, there: Bool, n: Int) raises -> Planar:
    """The matrix sign function of the matrix at `src`: real for a real matrix."""
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur_of[DEVICE, PAIRS](a, src, there, n, t, z)
    var diagonal = tw_diagonal[DEVICE](t)
    var cut = tf_mul(MF_SIGN_CUT, _Spectrum(diagonal).largest)
    var signs = List[Float32](length=2 * n, fill=Float32(0.0))
    for i in range(n):  # small-loop(the diagonal: n eigenvalues, once per matrix)
        var re = diagonal[2 * i]
        if re > cut:
            signs[2 * i] = Float32(1.0)
        elif re < -cut:
            signs[2 * i] = Float32(-1.0)
    var s = planar_zeros[DEVICE](n, n)
    tw_set_diagonal[DEVICE](s, signs)
    var none = Planar(1, 1, True)
    _ = tw_run[TW_SIGN, DEVICE](t, none, s, Float32(0.0))
    return _back(a, z, s, PAIRS)


# ---------------------------------------------------------------- powers


def _integer_power(mut kit: LinKit, x: Int, power: Int) raises -> Int:
    """x^power, power >= 1, by repeated squaring (numpy.linalg.matrix_power's order: the bits from the lowest)."""
    var z = x
    var result = -1
    var left = power
    while left > 0:  # driver-loop: over the exponent's bits
        if left % 2 == 1:
            result = z if result < 0 else kit.mm(result, z)
        left //= 2
        if left > 0:
            z = kit.mm(z, z)
    return result


def _whole_power(mut kit: LinKit, src: Int, there: Bool, n: Int, power: Int) raises -> Int:
    """A^power of the matrix at `src` for any integer: the identity for 0, the inverse's power below it."""
    if power == 0:
        return kit.eye(n, n)
    var x = mx_on(kit, src, n, n, there)
    if power > 0:
        return _integer_power(kit, x, power)
    var singular = False
    var one = kit.eye(n, n)
    var inverse = kit.gesv(x, one, singular)
    if singular:
        raise Error("LinAlgError: Singular matrix")
    return _integer_power(kit, inverse, -power)


def _pair_whole_power(mut kit: LinKit, src: Int, there: Bool, n: Int, power: Int) raises -> KitPair:
    """`_whole_power` of a complex64 matrix, its squares and products complex ones."""
    if power == 0:
        return KitPair(kit.eye(n, n), -1)
    var z = mx_operand[True](kit, src, n, n, there)
    if power < 0:
        var singular = False
        var one = KitPair(kit.eye(n, n), -1)
        var inverse = mx_solve(kit, z, one, singular)
        if singular:
            raise Error("LinAlgError: Singular matrix")
        z = inverse^
    var result = z.copy()
    var made = False
    var left = abs(power)
    while left > 0:  # driver-loop: over the exponent's bits
        if left % 2 == 1:
            result = mx_mul(kit, result, z) if made else z.copy()
            made = True
        left //= 2
        if left > 0:
            var square = mx_mul(kit, z, z)
            z = square^
    return result^


@always_inline
def _power_on[PAIRS: Bool](mut kit: LinKit, src: Int, there: Bool, n: Int, power: Int) raises -> KitPair:
    comptime if PAIRS:
        return _pair_whole_power(kit, src, there, n, power)
    else:
        return KitPair(_whole_power(kit, src, there, n, power), -1)


@always_inline
def _power_of(z: CF, t: Float32) -> CF:
    """lambda^t = exp(t log lambda), 0 for lambda 0 (t > 0)."""
    if z[0] == Float32(0.0) and z[1] == Float32(0.0):
        return CF(Float32(0.0), Float32(0.0))
    var l = tw_clog(z)
    var size = identical_exp(tf_mul(t, l[0]))
    var turn = tf_mul(t, l[1])
    if turn == Float32(0.0):
        return CF(size, Float32(0.0))
    return CF(tf_mul(size, identical_cos(turn)), tf_mul(size, identical_sin(turn)))


def _exp_planar_there(a: MxIntPtr, x: Planar) raises -> Planar:
    """`_exp_planar` of a matrix on the device: the same routes, and nothing comes home but their statuses."""
    var n = x.rows
    var made = planar_on(process_ctx[TD_CTX_SLOT](), n, n, x.is_complex(), False)
    if not x.is_complex():
        linalg_fn_expm_there(a, x.at(0), made.at(0), 1, n)
        return made^
    var rooms = LentAnswers(True)
    var kit = _kit(a)
    try:
        var source = mx_pairs_on(kit, x)
        var pairs = _expm_pairs_there(a, rooms, kit, source, 1, n, 0)
        # (turned, the pairs' two columns are the two parts, one behind the other)
        var parts = kit.transpose(pairs)
        kit.land(parts, made.at(0))
    finally:
        kit.close()
    _ = rooms^  # the forms' words: the copy above has waited
    return made^


def _exp_planar(a: MxIntPtr, x: Planar) raises -> Planar:
    """exp of an n x n matrix, complex (linalg.expm's own route) or real, where the matrix lies."""
    var n = x.rows
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if x.on_device():
            return _exp_planar_there(a, x)
    if not x.is_complex():
        var made = Planar(n, n, False)
        linalg_fn_expm_into(a, Int(x.re.unsafe_ptr()), made.re, 1, n)
        return made^
    var words = mx_joined(a, x)
    var made = List[Float32](length=2 * n * n, fill=Float32(0.0))
    linalg_fn_expm_pairs_into(a, Int(words.unsafe_ptr()), made, 1, n)
    _ = len(words)  # read through its address above
    return mx_split(a, made, n, n)


def _root_power[DEVICE: Bool](a: MxIntPtr, t: Planar, rest: Float32, mut u: Planar) raises -> Bool:
    """u = T^rest, 0 < rest < 1, of a singular upper triangular matrix: rest is a finite sum of powers 1/2, 1/4, .., and
    T^rest the product of those square roots of T. No difference of two eigenvalues is divided by, so near ones do not
    spoil the answer as they do Parlett's recurrence. False when T has no square root (then u is not made)."""
    var n = t.rows
    var root = t.copy()
    var left = rest
    var made = False
    var none = Planar(1, 1, True)
    while left > Float32(0.0):  # driver-loop: over the bits of the exponent (a float32's: 24 past its first)
        var next = planar_zeros[DEVICE](n, n)
        var size = _Spectrum(tw_diagonal[DEVICE](root)).largest
        if tw_run[TW_SQRT, DEVICE](root, none, next, tf_mul(Float32(n) * GE_EPS, size)):
            return False
        root = next^
        left = tf_mul(left, Float32(2.0))
        if left < Float32(1.0):
            continue
        left -= Float32(1.0)
        if not made:
            u = root.copy()
            made = True
            continue
        var kit = _kit(a)
        try:
            var uk = mx_lend(kit, u)
            var rk = mx_lend(kit, root)
            var product = mx_mul(kit, uk, rk)
            var held = mx_keep(kit, product)
            _ = len(root.re)  # lent to the kit above
            u = held^
        finally:
            kit.close()
    return True


def mf_power[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, src: Int, there: Bool, n: Int, power: Float64) raises -> Planar:
    """The matrix at `src` to the power `power` (finite)."""
    var whole = Int(power)
    var rest = Float32(power - Float64(whole))
    if rest == Float32(0.0):
        var kit = _kit(a)
        try:
            var made = _power_on[PAIRS](kit, src, there, n, whole)
            return mx_end(a, kit, made)
        finally:
            kit.close()
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur_of[DEVICE, PAIRS](a, src, there, n, t, z)
    var diagonal = tw_diagonal[DEVICE](t)
    var spectrum = _Spectrum(diagonal, PAIRS)
    var u = Planar(0, 0, False)
    if spectrum.zeros:
        if power < 0.0:
            raise Error("LinAlgError: mojolearn.linalg.fractional_matrix_power: a singular matrix has no negative power")
        if not _root_power[DEVICE](a, t, rest, u):
            if whole == 0:
                raise Error("LinAlgError: mojolearn.linalg.fractional_matrix_power: the matrix has no power "
                    + String(power) + " (its zero eigenvalue has too few eigenvectors)")
            # A^whole A^rest does not exist as a product, A^power as a function of A does: SciPy's recurrence
            for i in range(n):  # small-loop(the diagonal: n eigenvalues, once per matrix)
                var v = _power_of(CF(diagonal[2 * i], diagonal[2 * i + 1]), Float32(power))
                diagonal[2 * i] = v[0]
                diagonal[2 * i + 1] = v[1]
            var f = planar_zeros[DEVICE](n, n)
            tw_set_diagonal[DEVICE](f, diagonal)
            var none = Planar(1, 1, True)
            _ = tw_run[TW_PARLETT, DEVICE](t, none, f, Float32(0.0))
            return _back(a, z, f, spectrum.negative)
    else:
        var l = tw_log[DEVICE](t)
        var scaled = Planar(0, 0, False)
        var kit = _kit(a)
        try:
            # (a spectrum on the positive real axis: log T is real)
            var held = mx_lend(kit, l, spectrum.negative or spectrum.pairs)
            var re = kit.ew(OP_SCALE, held.re, scalar=Float64(rest))
            var im = -1
            if held.im >= 0:
                im = kit.ew(OP_SCALE, held.im, scalar=Float64(rest))
            scaled = mx_keep(kit, KitPair(re, im))
            _ = len(l.re)  # lent to the kit above
        finally:
            kit.close()
        u = _exp_planar(a, scaled)
    var last = _kit(a)
    try:
        var zk = mx_lend(last, z)
        var uk = mx_lend(last, u)
        var half = mx_mul(last, zk, uk)
        var made = mx_mul(last, half, zk, hy=True, want_im=spectrum.negative)
        if whole != 0:
            var left = _power_on[PAIRS](last, src, there, n, whole)
            made = mx_mul(last, left, made)
        var answer = mx_end(a, last, made)
        _ = len(z.re)  # lent to the kit above
        _ = len(u.re)
        return answer^
    finally:
        last.close()


# ---------------------------------------------------------------- the functions of the exponential


# The exponential's request is matrices by address (gemm/linalg_fn_entry.mojo `linalg_fn_expm_into`, of host memory;
# `linalg_fn_expm_there`, of device memory); the stacks that go in and the blocks that come out are moved by the kit, on the
# call's column, and on a GPU neither comes home.

#: which of the two functions of an exponential a call answers
comptime MF_EVEN = 0  # cos, cosh
comptime MF_ODD = 1  # sin, sinh
comptime MF_QUOTIENT = 2  # tan, tanh

#: The words of the block matrices one call of the exponential is given (256 MB): a longer stack goes in parts, so that the
#: memory of a call does not grow with the stack
comptime MF_STACK_WORDS = 1 << 26


def _stack_most(side: Int) -> Int:
    """How many matrices of order `side` go in one call of the exponential."""
    return min(mx_stack_most(side), max(MF_STACK_WORDS // (side * side), 1))


struct ExpWords(Movable):
    """The words of one call's exponentials, alive until its kit has read them: a list on the host column, device rooms on a
    GPU."""
    var host: List[Float32]
    var rooms: LentAnswers

    def __init__(out self):
        self.host = List[Float32]()
        self.rooms = LentAnswers(True)

    def exp(mut self, a: MxIntPtr, mut kit: LinKit, stack: Int, items: Int, side: Int) raises -> Int:
        """The exponentials of the `items` matrices of order `side` that lie one above the other in the kit matrix `stack`, as
        a matrix of the kit laid out the same. Once a value of this struct."""
        var words = items * side * side
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if kit.resident:
                var src = mx_address(kit, stack, self.rooms)
                var dst = self.rooms.room(words)
                linalg_fn_expm_there(a, src, dst, items, side)
                return kit.lend(dst, items * side, side)
        self.host = List[Float32](length=words, fill=Float32(0.0))
        linalg_fn_expm_into(a, kit.addr(stack), self.host, items, side)
        return kit.borrow(Int(self.host.unsafe_ptr()), items * side, side)

    def keep(self):
        """Named after the kit's last read."""
        pass


def _answered(mut kit: LinKit, even: Int, odd: Int, want: Int, first: Int, items: Int, n: Int, dst: StackOut) raises:
    """What the call answers of a part of its stack, `items` matrices from matrix `first` on: `even`, `odd` (stacks of the
    kit; the one that is not wanted may be -1) or solve(even, odd) per matrix (SciPy's tanm and tanhm)."""
    if want != MF_QUOTIENT:
        dst.put(kit, even if want == MF_EVEN else odd, first * n * n)
        return
    for k in range(items):  # driver-loop: over the stack's matrices
        var singular = False
        var c = mx_rows(kit, even, k * n, (k + 1) * n)
        var s = mx_rows(kit, odd, k * n, (k + 1) * n)
        var x = kit.gesv(c, s, singular)
        if singular:
            raise Error("LinAlgError: A singular matrix detected: slice(s) [" + String(first + k) + "] are singular.")
        dst.put(kit, x, (first + k) * n * n)


def mf_cos_sin(a: MxIntPtr, src: Int, there: Bool, items: Int, n: Int, want: Int, dst: StackOut) raises:
    """cos, sin or tan (`want`) of the `items` real matrices at `src` (there: on the device), one exponential of order 2 n
    each."""
    var most = _stack_most(2 * n)
    for first in range(0, items, most):  # driver-loop: over the parts of a large stack (one, else)
        var count = min(most, items - first)
        var made = ExpWords()
        var kit = _kit(a)
        try:
            var x = mx_on(kit, src + first * n * n * 4, count * n, n, there)
            var minus = kit.ew(OP_SCALE, x, scalar=-1.0)
            var zero = kit.zeros(count * n, n)
            var stack = mx_blocks(kit, zero, minus, x, zero, count, n)
            var whole = made.exp(a, kit, stack, count, 2 * n)
            var c = mx_stack_block(kit, whole, count, 2 * n, 0, 0, n) if want != MF_ODD else -1
            var s = mx_stack_block(kit, whole, count, 2 * n, n, 0, n) if want != MF_EVEN else -1
            _answered(kit, c, s, want, first, count, n, dst)
            made.keep()  # lent to the kit above
        finally:
            kit.close()


def mf_cosh_sinh(a: MxIntPtr, src: Int, there: Bool, items: Int, n: Int, want: Int, dst: StackOut) raises:
    """cosh, sinh or tanh (`want`) of the `items` real matrices at `src` (there: on the device), from exp(A) and exp(-A): the A
    of the stack, then the -A, so that the sum and the difference are one kit operation each for the whole stack."""
    var most = max(_stack_most(n) // 2, 1)
    for first in range(0, items, most):  # driver-loop: over the parts of a large stack (one, else)
        var count = min(most, items - first)
        var made = ExpWords()
        var kit = _kit(a)
        try:
            var x = mx_on(kit, src + first * n * n * 4, count * n, n, there)
            var minus = kit.ew(OP_SCALE, x, scalar=-1.0)
            var both = mx_over(kit, x, minus)
            var whole = made.exp(a, kit, both, 2 * count, n)
            var up = mx_rows(kit, whole, 0, count * n)
            var down = mx_rows(kit, whole, count * n, 2 * count * n)
            var c = -1
            var s = -1
            if want != MF_ODD:
                c = kit.ew(OP_SCALE, kit.ew(OP_ADD, up, down), scalar=0.5)
            if want != MF_EVEN:
                s = kit.ew(OP_SCALE, kit.ew(OP_SUB, up, down), scalar=0.5)
            _answered(kit, c, s, want, first, count, n, dst)
            made.keep()  # lent to the kit above
        finally:
            kit.close()


def mf_pair_quotient(a: MxIntPtr, cosines: List[Planar], sines: List[Planar], mut tangents: List[Planar]) raises:
    """solve(cos, sin) per complex matrix (SciPy's tanm and tanhm)."""
    var kit = _kit(a)
    try:
        for k in range(len(cosines)):  # driver-loop: over the stack's matrices
            var singular = False
            var c = mx_lend(kit, cosines[k])
            var s = mx_lend(kit, sines[k])
            var x = mx_solve(kit, c, s, singular)
            if singular:
                raise Error("LinAlgError: A singular matrix detected: slice(s) [" + String(k) + "] are singular.")
            tangents.append(mx_keep(kit, x))
    finally:
        kit.close()


def _pair_items(mut kit: LinKit, parts: Int, items: Int, n: Int, mut stack: List[Planar]) raises:
    """The matrices of a stack whose real parts are row 0 of `parts` and whose imaginary parts are row 1, one copy each, where
    the kit's column keeps them (a GPU's stack has fewer than 2^23 rows: `mf_pair_even_odd`)."""
    var cells = n * n
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if kit.resident:
            var rows = kit.reshape(parts, 2 * items * n, n)
            for k in range(items):  # driver-loop: over the stack's matrices
                var re = mx_rows(kit, rows, k * n, (k + 1) * n)
                var im = mx_rows(kit, rows, (items + k) * n, (items + k + 1) * n)
                stack.append(mx_keep(kit, KitPair(re, im)))
            return
    var words = kit.ptr(parts)
    for k in range(items):  # driver-loop: over the stack's matrices
        var p = Planar(n, n, True)
        unsafe_memcpy(dest=mx_at(p.re), src=words.unsafe_offset(k * cells), count=cells)
        unsafe_memcpy(dest=mx_at(p.im), src=words.unsafe_offset((items + k) * cells), count=cells)
        stack.append(p^)


def mf_pair_most(n: Int) -> Int:
    """The most complex matrices of order n >= 1 whose exponentials one kit run takes: the row numbers of their real forms are
    exact float32 numbers."""
    return max((F32_INDEX_MAX - 1) // (2 * n), 1)


def mf_pair_even_odd(a: MxIntPtr, src: Int, there: Bool, items: Int, n: Int, circular: Bool, want: Int, out_at: Int,
                     out_there: Bool, mut cosines: List[Planar], mut sines: List[Planar]) raises:
    """cosh and sinh, or (circular) cos and sin, of the complex64 matrices at `src` (there: on the device; items at most
    `mf_pair_most`): SciPy's half sums and differences of exp(A) and exp(-A), of exp(i A) and exp(-i A). One kit operation
    each for the whole stack. MF_EVEN, MF_ODD (`want`): the one of the two asked for, as the (re, im) pairs at `out_at`
    (out_there: device memory), one copy for the stack. MF_QUOTIENT: both, a matrix each, appended (out_at is not read). On
    a GPU A goes up once and nothing comes home."""
    var cells = items * n * n
    var turn = 1 if circular else 0  # exp(i A), or exp(A)
    var up = List[Float32]()
    var down = List[Float32]()
    var rooms = LentAnswers(True)
    var kit = _kit(a)
    try:
        var one = -1
        var two = -1
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if kit.resident:
                var source = mx_on(kit, src, cells, 2, there)
                one = _expm_pairs_there(a, rooms, kit, source, items, n, turn)
                two = _expm_pairs_there(a, rooms, kit, source, items, n, turn + 2)
        if one < 0:
            up = List[Float32](length=2 * cells, fill=Float32(0.0))
            down = List[Float32](length=2 * cells, fill=Float32(0.0))
            linalg_fn_expm_pairs_into(a, src, up, items, n, turn)
            linalg_fn_expm_pairs_into(a, src, down, items, n, turn + 2)
            one = kit.borrow(Int(up.unsafe_ptr()), cells, 2)
            two = kit.borrow(Int(down.unsafe_ptr()), cells, 2)
        if want != MF_ODD:
            var sum = kit.ew(OP_ADD, one, two)
            var c = kit.ew(OP_SCALE, sum, scalar=0.5)
            if want == MF_EVEN:
                mx_put(kit, c, out_at, out_there)
            else:
                _pair_items(kit, kit.transpose(c), items, n, cosines)
        if want != MF_EVEN:
            var difference = kit.ew(OP_SUB, one, two)
            var s = kit.ew(OP_SCALE, difference, scalar=0.5)
            if circular:
                # -i (d + i e) = e - i d
                var place = kit.zeros(1, 2)
                var signs = kit.zeros(1, 2)
                kit.ptr(place)[unsafe_offset=0] = Float32(1.0)
                kit.ptr(signs)[unsafe_offset=0] = Float32(1.0)
                kit.ptr(signs)[unsafe_offset=1] = Float32(-1.0)
                var turned = kit.take_cols_m(s, place, 2)
                s = kit.ew(OP_MUL, turned, signs)
            if want == MF_ODD:
                mx_put(kit, s, out_at, out_there)
            else:
                _pair_items(kit, kit.transpose(s), items, n, sines)
        _ = len(up)  # lent to the kit above
        _ = len(down)
    finally:
        kit.close()


def _weighted(mut kit: LinKit, terms: List[Int], weights: List[Float64], first: Int) raises -> Int:
    """The sum of weights[first + 2 k] terms[k] / weights[0], k ascending."""
    var total = -1
    for k in range(len(terms)):  # driver-loop: over the polynomial's terms (at most five)
        var term = kit.ew(OP_SCALE, terms[k], scalar=weights[first + 2 * k] / weights[0])
        total = term if total < 0 else kit.ew(OP_ADD, total, term)
    return total


def _both_ways(mut kit: LinKit, x: Int, dx: Int, y: Int, dy: Int) raises -> Int:
    """The derivative of x y: x dy + dx y."""
    var one = kit.mm(x, dy)
    var two = kit.mm(dx, y)
    return kit.ew(OP_ADD, one, two)


def _solved(mut kit: LinKit, lhs: Int, rhs: Int) raises -> Int:
    var singular = False
    var x = kit.gesv(lhs, rhs, singular)
    if singular:
        raise Error("ValueError: expm_frechet: a singular Pade denominator")
    return x


def mf_frechet_sps(a: MxIntPtr, src: Int, src_there: Bool, dir: Int, dir_there: Bool, n: Int, want_exp: Bool,
                   exp_out: StackOut, l_out: StackOut, item: Int) raises:
    """exp(A) and L(A, E) by the scaling-Pade-squaring algorithm of Al-Mohy and Higham (2009, algorithm 6.4), SciPy's
    method='SPS' with its degrees and its bounds (scipy/linalg/_expm_frechet.py, for float64: float32 needs no more): the
    diagonal Pade approximant of degree 3, 5, 7, 9 or 13 and its derivative term by term, then the squarings and theirs.
    The coefficients are taken over the constant one, so that no product leaves float32's range. src_there, dir_there: A,
    E lies on the device (lane w924). The two answers are matrix `item` of the stacks l_out and exp_out."""
    var kit = _kit(a)
    try:
        var x = mx_on(kit, src, n, n, src_there)
        var e = mx_on(kit, dir, n, n, dir_there)
        var size = kit.onenorm(x)
        if size - size != Float32(0.0):
            raise Error("ValueError: expm_frechet: A has a non-finite entry")
        var degree = 13
        if size <= Float32(1.08e-2):
            degree = 3
        elif size <= Float32(2.00e-1):
            degree = 5
        elif size <= Float32(7.83e-1):
            degree = 7
        elif size <= Float32(1.78):
            degree = 9
        var squarings = 0
        var by = Float64(1.0)
        while size > Float32(4.74):  # small-loop(halvings of the norm: at most 126)
            size = tf_mul(size, Float32(0.5))
            by *= 0.5
            squarings += 1
        if squarings > 0:
            x = kit.ew(OP_SCALE, x, scalar=by)
            e = kit.ew(OP_SCALE, e, scalar=by)
        var weights: List[Float64] = [120.0, 60.0, 12.0, 1.0]
        if degree == 5:
            weights = [30240.0, 15120.0, 3360.0, 420.0, 30.0, 1.0]
        elif degree == 7:
            weights = [17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0]
        elif degree == 9:
            weights = [17643225600.0, 8821612800.0, 2075673600.0, 302702400.0, 30270240.0, 2162160.0, 110880.0, 3960.0,
                       90.0, 1.0]
        elif degree == 13:
            weights = [64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0,
                       129060195264000.0, 10559470521600.0, 670442572800.0, 33522128640.0, 1323241920.0, 40840800.0,
                       960960.0, 16380.0, 182.0, 1.0]
        # A^2, A^4, .. and their derivatives
        var powers = List[Int]()
        var turns = List[Int]()
        powers.append(kit.mm(x, x))
        turns.append(_both_ways(kit, x, e, x, e))
        for k in range(1, min(degree // 2, 4 if degree == 9 else 3)):  # driver-loop: over the even powers
            # A^4 = A^2 A^2, A^6 = A^4 A^2, A^8 = A^4 A^4
            var left = 1 if k >= 2 else 0
            var right = k - left - 1
            powers.append(kit.mm(powers[left], powers[right]))
            turns.append(_both_ways(kit, powers[left], turns[left], powers[right], turns[right]))
        var eye = kit.eye(n, n)
        var plain: List[Int] = [eye]
        var moved = List[Int]()
        for k in range(len(powers)):  # small-loop(the even powers: at most four)
            plain.append(powers[k])
            moved.append(turns[k])
        var odd = _weighted(kit, plain, weights, 1)  # U = A times it
        var even = _weighted(kit, plain, weights, 0)
        var odd_turn = _weighted(kit, moved, weights, 3)
        var even_turn = _weighted(kit, moved, weights, 2)
        if degree == 13:
            var sixth = powers[2]
            var sixth_turn = turns[2]
            var odd_top = _weighted(kit, powers, weights, 9)
            var even_top = _weighted(kit, powers, weights, 8)
            var odd_top_turn = _weighted(kit, turns, weights, 9)
            var even_top_turn = _weighted(kit, turns, weights, 8)
            var odd_high = kit.mm(sixth, odd_top)
            var even_high = kit.mm(sixth, even_top)
            var odd_high_turn = _both_ways(kit, sixth, sixth_turn, odd_top, odd_top_turn)
            var even_high_turn = _both_ways(kit, sixth, sixth_turn, even_top, even_top_turn)
            odd = kit.ew(OP_ADD, odd_high, odd)
            even = kit.ew(OP_ADD, even_high, even)
            odd_turn = kit.ew(OP_ADD, odd_high_turn, odd_turn)
            even_turn = kit.ew(OP_ADD, even_high_turn, even_turn)
        var u = kit.mm(x, odd)
        var u_turn = _both_ways(kit, x, e, odd, odd_turn)
        var lhs = kit.ew(OP_SUB, even, u)
        var top = kit.ew(OP_ADD, u, even)
        var r = _solved(kit, lhs, top)
        var sum = kit.ew(OP_ADD, u_turn, even_turn)
        var difference = kit.ew(OP_SUB, u_turn, even_turn)
        var carried = kit.mm(difference, r)
        var rhs = kit.ew(OP_ADD, sum, carried)
        var l = _solved(kit, lhs, rhs)
        for _ in range(squarings):  # driver-loop: over the squarings
            l = _both_ways(kit, r, l, r, l)
            r = kit.mm(r, r)
        l_out.put(kit, l, item * n * n)
        if want_exp:
            exp_out.put(kit, r, item * n * n)
    finally:
        kit.close()


def mf_frechet(a: MxIntPtr, srcs: List[Int], src_there: Bool, dirs: List[Int], dir_there: Bool, n: Int, exp_out: StackOut,
               l_out: StackOut, want_exp: Bool) raises:
    """exp(A) and the derivative L(A, E) of the exponential at A in the direction E, for each pair of addresses, from the
    exponential of [[A, E], [0, A]] (SciPy's method='blockEnlarge'). src_there, dir_there: the A, the E lie on the device."""
    var items = len(srcs)
    var cells = n * n
    var most = _stack_most(2 * n)
    for first in range(0, items, most):  # driver-loop: over the parts of a large stack (one, else)
        var count = min(most, items - first)
        var held_a = List[Float32]()
        var held_e = List[Float32]()
        var made = ExpWords()
        var kit = _kit(a)
        try:
            var x = _one_run(kit, srcs, src_there, first, count, n, held_a)
            var e = _one_run(kit, dirs, dir_there, first, count, n, held_e)
            var zero = kit.zeros(count * n, n)
            var stack = mx_blocks(kit, x, e, zero, x, count, n)
            var whole = made.exp(a, kit, stack, count, 2 * n)
            if want_exp:
                var plain = mx_stack_block(kit, whole, count, 2 * n, 0, 0, n)
                exp_out.put(kit, plain, first * cells)
            var moved = mx_stack_block(kit, whole, count, 2 * n, 0, n, n)
            l_out.put(kit, moved, first * cells)
            made.keep()  # lent to the kit above
            _ = len(held_a)
            _ = len(held_e)
        finally:
            kit.close()


def _one_run(mut kit: LinKit, addresses: List[Int], there: Bool, first: Int, count: Int, n: Int,
             mut held: List[Float32]) raises -> Int:
    """`count` n x n matrices by address (there: on the device) as one kit matrix, one above the other: the caller's own words
    where they lie one after the other, else (a broadcast stack) `held`, a copy, or a gather on the device."""
    var cells = n * n
    var together = True
    for k in range(count):  # small-loop(one address a matrix)
        together = together and addresses[first + k] == addresses[first] + k * cells * 4
    if together:
        return mx_on(kit, addresses[first], count * n, n, there)
    if there:
        return mx_gathered(kit, addresses, first, count, n)
    held = List[Float32](unsafe_uninit_length=count * cells)
    for k in range(count):  # driver-loop: over the stack's matrices, one copy each
        unsafe_memcpy(dest=mx_at(held).unsafe_offset(k * cells), src=MxF32Ptr(unsafe_from_address=addresses[first + k]), count=cells)
    return kit.borrow(Int(held.unsafe_ptr()), count * n, n)


def mf_kronecker_norm[PAIRS: Bool](a: MxIntPtr, src: Int, there: Bool, n: Int) raises -> Float32:
    """The largest singular value of the n^2 x n^2 matrix K of the derivative of the exponential at the matrix at `src` (there:
    on the device; SciPy's expm_frechet_kronform): column i n + j holds L(A, e_i e_j^T) column by column. One exponential of
    [[A, E], [0, A]] per column, as many in one call as MF_STACK_WORDS holds. PAIRS: A is complex64 and taken as its real form,
    as is each (real) direction, and K as its real form [[re, -im], [im, re]] of order 2 n^2, whose largest singular value is
    K's. On a GPU K is made and read on the device, and the one value comes home."""
    var cells = n * n
    comptime parts = 2 if PAIRS else 1
    var form = parts * n
    var side = 2 * form
    var words = side * side
    var real = StackOut(words // 4 if PAIRS else 1)
    var at = src
    var lies = there
    comptime if PAIRS:
        mx_real_put(a, src, there, n, real, 0)
        at = real.at
        lies = real.there
    var per = min(max(MF_STACK_WORDS // words, 1), cells)
    # K^T, a row for each direction, a part after the other
    var turned = StackOut(parts * cells * cells)
    for first in range(0, cells, per):  # driver-loop: over the directions, `per` at a time
        var count = min(per, cells - first)
        var held = ExpWords()
        var kit = _kit(a)
        try:
            var x = mx_on(kit, at, form, form, lies)
            var zero = kit.zeros(form, form)
            var plain = kit.reshape(mx_blocks(kit, x, zero, zero, x, 1, form), 1, words)
            # one row a direction: E's words are 1 where column t of the identity is taken, else 0 (the column after it)
            var one = kit.eye(count, count)
            var none = kit.zeros(count, 1)
            var units = kit.hstack2(one, none)
            var place = kit.zeros(1, words)
            var p = kit.ptr(place)
            for w in range(words):  # small-loop(a column's index)
                p[unsafe_offset=w] = Float32(count)
            for t in range(count):  # small-loop(the directions: the words of each that are not zero)
                var i = (first + t) // n
                var j = first + t - i * n
                p[unsafe_offset=i * side + form + j] = Float32(t)
                comptime if PAIRS:
                    p[unsafe_offset=(n + i) * side + form + n + j] = Float32(t)
            var directions = kit.take_cols_m(units, place, words)
            var stack = kit.ew(OP_ADD, directions, plain)
            var made = kit.reshape(held.exp(a, kit, stack, count, side), count, words)
            for part in range(parts):  # small-loop(the real part, then the imaginary one)
                # the derivative's words, column by column
                var order = kit.zeros(1, cells)
                var o = kit.ptr(order)
                for t in range(cells):  # small-loop(a word's index)
                    var c = t // n
                    o[unsafe_offset=t] = Float32((part * n + t - c * n) * side + form + c)
                var got = kit.take_cols_m(made, order, cells)
                turned.put(kit, got, (part * cells + first) * cells)
            held.keep()  # lent to the kit above
            real.keep()
        finally:
            kit.close()
    var last = _kit(a)
    try:
        var re = last.transpose(mx_on(last, turned.at, cells, cells, turned.there))
        var k = re
        comptime if PAIRS:
            var im = last.transpose(mx_on(last, turned.at + cells * cells * 4, cells, cells, turned.there))
            k = mx_real_form(last, KitPair(re, im))
        var largest = Float32(0.0)
        if last.resident:
            largest = last.word(last.svdvals(k))
        else:
            var order = parts * cells
            var values = List[Float32](length=order, fill=Float32(0.0))
            var addresses: List[Int] = [last.addr(k), Int(values.unsafe_ptr())]
            var params: List[Int] = [order, order]
            _ = _lin_call(linalg_fn_entry_ref(a, LINALG_FN_LIN), LIN_OP_SVDVALS, addresses, params)
            largest = values[0]
        turned.keep()  # lent to the kit above
        return largest
    finally:
        last.close()
