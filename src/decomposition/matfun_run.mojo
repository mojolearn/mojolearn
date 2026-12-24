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

CARE: the exponentials of a stack go in one call (one unit per matrix across the column), its blocks are laid out in one
split over the stack's rows, and cosh's and sinh's sums are one kit operation each for the stack. Host loops here are over
the stack, over blocks being copied, or over one matrix's n eigenvalues. No state."""
from std.memory import unsafe_memcpy, unsafe_memset_zero
from checks.numerics import identical_cos, identical_exp, identical_sin
from core.host_parallel import host_parallelize
from core.host_ran import HOST_RAN_REPORTS, host_ran_text
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from decomposition.eig_general_cells import CF, GE_EPS, ge_hypot
from decomposition.planar_kit import (
    KitPair, MxF32Ptr, MxIntPtr, mx_at, mx_back, mx_joined, mx_lend, mx_mul, mx_operand, mx_real_words, mx_schur_of,
    mx_solve, mx_split, mx_take,
)
from decomposition.tri_wave_cells import TW_PARLETT, TW_SIGN, TW_SQRT, tw_clog
from decomposition.tri_wave_run import Planar, tw_log, tw_run, tw_spread
from gemm.linalg_fn_entry import linalg_fn_expm_into, linalg_fn_expm_pairs_into, _kit
from x_decomp.eigh_tridiag_cells import tf_div, tf_mul
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_MUL, OP_SCALE, OP_SUB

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

    def host_ran(mut self, name: String, part: StaticString, why: StaticString):
        """core/host_ran.mojo's notice that a data-sized part of linalg.`name` ran on the CPU, once a call; the parts are
        listed in docs/plans/OPEN_WORK_0.9.2.md until they run on the device."""
        comptime if HOST_RAN_REPORTS:
            var text = host_ran_text("linalg." + name, String(part), String(why))
            for k in range(len(self.texts)):  # small-loop(the call's notes: a few)
                if self.texts[k] == text:
                    return
            self.add(MEMBER_NOTICE_CATEGORY_USER, text^)


comptime MF_BLOCKS_PART: StaticString = "the layout of the block matrices around the exponential"
comptime MF_BLOCKS_WHY: StaticString = "the exponential's request is matrices in host memory"


struct _Spectrum(Movable):
    """What the diagonal of the complex Schur form says (n words, read once per matrix)."""
    var largest: Float32
    var zeros: Bool
    var negative: Bool  # the principal value leaves the reals: an eigenvalue on the negative real axis, a complex matrix
    var pairs: Bool  # a complex pair

    def __init__(out self, t: Planar, complex: Bool = False):
        var n = t.rows
        self.largest = Float32(0.0)
        self.zeros = False
        self.negative = complex
        self.pairs = False
        for i in range(n):  # small-loop(the diagonal: n eigenvalues, once per matrix)
            var re = t.re[i * n + i]
            var im = t.im[i * n + i]
            self.largest = max(self.largest, ge_hypot(re, im))
            if im != Float32(0.0):
                self.pairs = True
            elif re < Float32(0.0):
                self.negative = True
            elif re == Float32(0.0):
                self.zeros = True


# PAIRS of the functions below: the matrix at `src` is complex64 words, and so is the answer.


def mf_estimate[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, src: Int, n: Int) raises -> Float32:
    """funm's errest (scipy/linalg/_matfuncs.py funm, disp=False) of the matrix at `src`."""
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur_of[DEVICE, PAIRS](a, src, n, t, z)
    var least = Float32(0.0)
    var size = Float32(0.0)
    tw_spread[DEVICE](t, least, size)
    if least == Float32(0.0):
        least = GE_EPS
    return min(Float32(1.0), max(GE_EPS, tf_mul(tf_div(GE_EPS, least), size)))


def _back(a: MxIntPtr, z: Planar, u: Planar, want_im: Bool) raises -> Planar:
    var kit = _kit(a)
    try:
        return mx_back(kit, z, u, want_im)
    finally:
        kit.close()


def mf_sqrt[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, src: Int, n: Int, mut notes: MfNotes) raises -> Planar:
    """The principal square root of the matrix at `src`."""
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur_of[DEVICE, PAIRS](a, src, n, t, z)
    var spectrum = _Spectrum(t, PAIRS)
    var none = Planar(1, 1, True)
    var r = Planar(n, n, True)
    if tw_run[TW_SQRT, DEVICE](t, none, r, tf_mul(Float32(n) * GE_EPS, spectrum.largest)):
        raise Error("LinAlgError: mojolearn.linalg.sqrtm: the matrix has no square root (its zero eigenvalue has too few "
            + "eigenvectors)")
    if spectrum.zeros:
        notes.add(2, String("Matrix is singular. The result might be inaccurate or the array might not have a square "
            + "root."))
    return _back(a, z, r, spectrum.negative)


def mf_log[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, src: Int, n: Int, mut notes: MfNotes) raises -> Planar:
    """The principal logarithm of the matrix at `src`."""
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur_of[DEVICE, PAIRS](a, src, n, t, z)
    var spectrum = _Spectrum(t, PAIRS)
    if spectrum.zeros:
        notes.add(1, String("The logm input matrix is exactly singular."))
        for i in range(n):  # small-loop(the diagonal, of a singular matrix)
            if t.re[i * n + i] == Float32(0.0) and t.im[i * n + i] == Float32(0.0):
                t.re[i * n + i] = MF_TRI_EPS
    var l = tw_log[DEVICE](t)
    return _back(a, z, l, spectrum.negative)


def mf_sign[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, src: Int, n: Int) raises -> Planar:
    """The matrix sign function of the matrix at `src`: real for a real matrix."""
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur_of[DEVICE, PAIRS](a, src, n, t, z)
    var spectrum = _Spectrum(t)
    var cut = tf_mul(MF_SIGN_CUT, spectrum.largest)
    var s = Planar(n, n, True)
    for i in range(n):  # small-loop(the diagonal: n eigenvalues, once per matrix)
        var re = t.re[i * n + i]
        if re > cut:
            s.re[i * n + i] = Float32(1.0)
        elif re < -cut:
            s.re[i * n + i] = Float32(-1.0)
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


def _whole_power(mut kit: LinKit, src: Int, n: Int, power: Int) raises -> Int:
    """A^power of the matrix at `src` for any integer: the identity for 0, the inverse's power below it."""
    if power == 0:
        return kit.eye(n, n)
    var x = kit.borrow(src, n, n)
    if power > 0:
        return _integer_power(kit, x, power)
    var singular = False
    var one = kit.eye(n, n)
    var inverse = kit.gesv(x, one, singular)
    if singular:
        raise Error("LinAlgError: Singular matrix")
    return _integer_power(kit, inverse, -power)


def _pair_whole_power(mut kit: LinKit, src: Int, n: Int, power: Int) raises -> KitPair:
    """`_whole_power` of a complex64 matrix, its squares and products complex ones."""
    if power == 0:
        return KitPair(kit.eye(n, n), -1)
    var z = mx_operand[True](kit, src, n, n)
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
def _power_on[PAIRS: Bool](mut kit: LinKit, src: Int, n: Int, power: Int) raises -> KitPair:
    comptime if PAIRS:
        return _pair_whole_power(kit, src, n, power)
    else:
        return KitPair(_whole_power(kit, src, n, power), -1)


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


def _exp_planar(a: MxIntPtr, x: Planar) raises -> Planar:
    """exp of a complex n x n matrix X + i Y: the first block column of exp([[X, -Y], [Y, X]]); of a real one, exp."""
    var n = x.rows
    var cells = n * n
    if not x.is_complex():
        var made = Planar(n, n, False)
        linalg_fn_expm_into(a, Int(x.re.unsafe_ptr()), made.re, 1, n)
        return made^
    var re = Int(x.re.unsafe_ptr())
    var im = Int(x.im.unsafe_ptr())
    var srcs: List[Int] = [re, im, im, re]
    var signs: List[Float32] = [1.0, -1.0, 1.0, 1.0]
    var blocks = mf_blocks(srcs, signs, n)
    var whole = List[Float32](length=4 * cells, fill=Float32(0.0))
    linalg_fn_expm_into(a, Int(blocks.unsafe_ptr()), whole, 1, 2 * n)
    _ = len(blocks)  # read through its address by the exponential
    var parts = List[Planar]()
    mf_take_blocks(whole, 2 * n, 4 * cells, 0, n, 1, parts)
    mf_take_blocks(whole, 2 * n, 4 * cells, 2 * cells, n, 1, parts)
    var made = Planar(n, n, False)
    swap(made.re, parts[0].re)
    swap(made.im, parts[1].re)
    return made^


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
        var next = Planar(n, n, True)
        if tw_run[TW_SQRT, DEVICE](root, none, next, tf_mul(Float32(n) * GE_EPS, _Spectrum(root).largest)):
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
            var held = mx_take(kit, product)
            _ = len(root.re)  # lent to the kit above
            u = held^
        finally:
            kit.close()
    return True


def mf_power[DEVICE: Bool, PAIRS: Bool](a: MxIntPtr, src: Int, n: Int, power: Float64, mut notes: MfNotes) raises -> Planar:
    """The matrix at `src` to the power `power` (finite)."""
    var whole = Int(power)
    var rest = Float32(power - Float64(whole))
    if rest == Float32(0.0):
        var kit = _kit(a)
        try:
            var made = _power_on[PAIRS](kit, src, n, whole)
            return mx_take(kit, made)
        finally:
            kit.close()
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur_of[DEVICE, PAIRS](a, src, n, t, z)
    var spectrum = _Spectrum(t, PAIRS)
    var u = Planar(0, 0, False)
    if spectrum.zeros:
        if power < 0.0:
            raise Error("LinAlgError: mojolearn.linalg.fractional_matrix_power: a singular matrix has no negative power")
        if not _root_power[DEVICE](a, t, rest, u):
            if whole == 0:
                raise Error("LinAlgError: mojolearn.linalg.fractional_matrix_power: the matrix has no power "
                    + String(power) + " (its zero eigenvalue has too few eigenvectors)")
            # A^whole A^rest does not exist as a product, A^power as a function of A does: SciPy's recurrence
            var f = Planar(n, n, True)
            for i in range(n):  # small-loop(the diagonal: n eigenvalues, once per matrix)
                var at = i * n + i
                var v = _power_of(CF(t.re[at], t.im[at]), Float32(power))
                f.re[at] = v[0]
                f.im[at] = v[1]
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
            scaled = mx_take(kit, KitPair(re, im))
            _ = len(l.re)  # lent to the kit above
        finally:
            kit.close()
        comptime if PAIRS:
            var words = mx_joined(a, scaled)
            var made = List[Float32](length=2 * n * n, fill=Float32(0.0))
            linalg_fn_expm_pairs_into(a, Int(words.unsafe_ptr()), made, 1, n)
            _ = len(words)  # read through its address above
            u = mx_split(a, made, n, n)
        else:
            if scaled.is_complex():
                notes.host_ran("fractional_matrix_power", MF_BLOCKS_PART, MF_BLOCKS_WHY)
            u = _exp_planar(a, scaled)
    var last = _kit(a)
    try:
        var zk = mx_lend(last, z)
        var uk = mx_lend(last, u)
        var half = mx_mul(last, zk, uk)
        var made = mx_mul(last, half, zk, hy=True, want_im=spectrum.negative)
        if whole != 0:
            var left = _power_on[PAIRS](last, src, n, whole)
            made = mx_mul(last, left, made)
        var answer = mx_take(last, made)
        _ = len(z.re)  # lent to the kit above
        _ = len(u.re)
        return answer^
    finally:
        last.close()


# ---------------------------------------------------------------- the functions of the exponential


# The three functions below move words on the host's cores between the caller's matrices and the exponential, whose request
# is host words on every column (gemm/linalg_fn_entry.mojo `linalg_fn_expm_into`). On a GPU library the call says so
# (`MfNotes.host_ran`).


def mf_blocks(srcs: List[Int], signs: List[Float32], n: Int) -> List[Float32]:
    """The stack of 2 n x 2 n matrices [[b0, b1], [b2, b3]]: block q of matrix k is signs[q] times the n x n words at
    srcs[4 k + q] (address 0: zeros). One split over the rows of the whole stack."""
    var side = 2 * n
    var lines = len(srcs) // 4 * side
    var words = List[Float32](unsafe_uninit_length=lines * side)
    var dst = mx_at(words)
    var from_at = MxIntPtr(unsafe_from_address=Int(srcs.unsafe_ptr()))
    var sign_at = mx_at(signs)

    def row(t: Int) {imm dst, imm from_at, imm sign_at, imm n, imm side}:
        var item = t // side
        var r = t - item * side
        var first = 0
        if r >= n:
            first = 2
            r -= n
        for half in range(2):  # small-loop(the row's two blocks)
            var to = dst + (t * side + half * n)
            var address = from_at[4 * item + first + half]
            if address == 0:
                unsafe_memset_zero(to, n)
                continue
            var line = MxF32Ptr(unsafe_from_address=address) + r * n
            var sign = sign_at.unsafe_load(first + half)
            if sign == Float32(1.0):
                unsafe_memcpy(dest=to, src=line, count=n)
                continue
            for c in range(n):  # parallel: this task's row of the block
                to.unsafe_store(c, sign * line.unsafe_load(c))

    host_parallelize(row, lines, lines * side)
    return words^


def mf_take_blocks(whole: List[Float32], width: Int, stride: Int, first: Int, n: Int, items: Int,
                   mut parts: List[Planar]):
    """The n x n block that starts at word `first` of each of the `items` matrices of `whole` (`stride` words a matrix,
    `width` words a row), appended to parts. One split over the rows of the whole stack."""
    var start = len(parts)
    var to = List[Int](length=items, fill=0)
    for _ in range(items):  # small-loop(the stack's answers: one matrix each)
        parts.append(Planar(n, n, False))
    for k in range(items):  # small-loop(where each one's words are)
        to[k] = Int(parts[start + k].re.unsafe_ptr())
    var src = mx_at(whole)
    var to_at = MxIntPtr(unsafe_from_address=Int(to.unsafe_ptr()))

    def row(t: Int) {imm src, imm to_at, imm width, imm stride, imm first, imm n}:
        var item = t // n
        var r = t - item * n
        unsafe_memcpy(dest=MxF32Ptr(unsafe_from_address=to_at[item]) + r * n,
                      src=src + (item * stride + first + r * width), count=n)

    host_parallelize(row, items * n, items * n * n)
    _ = len(to)  # read through its pointer by the tasks above


def mf_cos_sin(a: MxIntPtr, src: Int, items: Int, n: Int, mut cosines: List[Planar], mut sines: List[Planar]) raises:
    """cos and sin of the `items` real matrices at `src`, one exponential of order 2 n each."""
    var cells = n * n
    var srcs = List[Int](length=4 * items, fill=0)
    for k in range(items):  # small-loop(the stack's matrices: two addresses each)
        srcs[4 * k + 1] = src + k * cells * 4
        srcs[4 * k + 2] = src + k * cells * 4
    var signs: List[Float32] = [1.0, -1.0, 1.0, 1.0]
    var blocks = mf_blocks(srcs, signs, n)
    var whole = List[Float32](length=items * 4 * cells, fill=Float32(0.0))
    linalg_fn_expm_into(a, Int(blocks.unsafe_ptr()), whole, items, 2 * n)
    _ = len(blocks)  # read through its address by the exponential
    mf_take_blocks(whole, 2 * n, 4 * cells, 0, n, items, cosines)
    mf_take_blocks(whole, 2 * n, 4 * cells, 2 * cells, n, items, sines)


def _apart(var stack: Planar, items: Int, n: Int, mut parts: List[Planar]):
    """The `items` n x n matrices that lie one after another in `stack` (one: the stack itself)."""
    if items == 1:
        parts.append(stack^)
        return
    mf_take_blocks(stack.re, n, n * n, 0, n, items, parts)


def mf_cosh_sinh(a: MxIntPtr, src: Int, items: Int, n: Int, mut cosines: List[Planar], mut sines: List[Planar]) raises:
    """cosh and sinh of the `items` real matrices at `src`, from exp(A) and exp(-A): the A of the stack, then the -A, so
    that the sums and differences are one kit operation each for the whole stack."""
    var words = items * n * n
    var both = List[Float32](unsafe_uninit_length=2 * words)
    var whole = List[Float32](length=2 * words, fill=Float32(0.0))
    var x = MxF32Ptr(unsafe_from_address=src)
    var dst = mx_at(both)

    def row(t: Int) {imm dst, imm x, imm n, imm words}:
        unsafe_memcpy(dest=dst + t * n, src=x + t * n, count=n)
        for c in range(t * n, (t + 1) * n):  # parallel: this task's row
            dst.unsafe_store(words + c, -x.unsafe_load(c))

    host_parallelize(row, items * n, 2 * words)
    linalg_fn_expm_into(a, Int(both.unsafe_ptr()), whole, 2 * items, n)
    _ = len(both)  # read through its address by the exponential
    var kit = _kit(a)
    try:
        var up = kit.borrow(Int(whole.unsafe_ptr()), items * n, n)
        var down = kit.borrow(Int(whole.unsafe_ptr()) + words * 4, items * n, n)
        var sum = kit.ew(OP_ADD, up, down)
        var difference = kit.ew(OP_SUB, up, down)
        var c = kit.ew(OP_SCALE, sum, scalar=0.5)
        var s = kit.ew(OP_SCALE, difference, scalar=0.5)
        _apart(mx_take(kit, KitPair(c, -1)), items, n, cosines)
        _apart(mx_take(kit, KitPair(s, -1)), items, n, sines)
        _ = len(whole)  # lent to the kit above
    finally:
        kit.close()


def mf_quotient(a: MxIntPtr, cosines: List[Planar], sines: List[Planar], mut tangents: List[Planar]) raises:
    """solve(cos, sin) per matrix (SciPy's tanm and tanhm)."""
    var kit = _kit(a)
    try:
        for k in range(len(cosines)):  # driver-loop: over the stack's matrices
            var singular = False
            var c = mx_lend(kit, cosines[k])
            var s = mx_lend(kit, sines[k])
            var x = kit.gesv(c.re, s.re, singular)
            if singular:
                raise Error("LinAlgError: A singular matrix detected: slice(s) [" + String(k) + "] are singular.")
            tangents.append(mx_take(kit, KitPair(x, -1)))
    finally:
        kit.close()


def mf_pair_quotient(a: MxIntPtr, cosines: List[Planar], sines: List[Planar], mut tangents: List[Planar]) raises:
    """`mf_quotient` of complex matrices."""
    var kit = _kit(a)
    try:
        for k in range(len(cosines)):  # driver-loop: over the stack's matrices
            var singular = False
            var c = mx_lend(kit, cosines[k])
            var s = mx_lend(kit, sines[k])
            var x = mx_solve(kit, c, s, singular)
            if singular:
                raise Error("LinAlgError: A singular matrix detected: slice(s) [" + String(k) + "] are singular.")
            tangents.append(mx_take(kit, x))
    finally:
        kit.close()


def _pair_items(mut kit: LinKit, parts: Int, items: Int, n: Int, mut stack: List[Planar]) raises:
    """The matrices of a stack whose real parts are row 0 of `parts` and whose imaginary parts are row 1, one copy each."""
    var words = kit.ptr(parts)
    var cells = n * n
    for k in range(items):  # driver-loop: over the stack's matrices
        var p = Planar(n, n, True)
        unsafe_memcpy(dest=mx_at(p.re), src=words + k * cells, count=cells)
        unsafe_memcpy(dest=mx_at(p.im), src=words + (items + k) * cells, count=cells)
        stack.append(p^)


def mf_pair_even_odd(a: MxIntPtr, src: Int, items: Int, n: Int, circular: Bool, mut cosines: List[Planar],
                     mut sines: List[Planar]) raises:
    """cosh and sinh, or (circular) cos and sin, of the complex64 matrices at `src`: SciPy's half sums and differences of
    exp(A) and exp(-A), of exp(i A) and exp(-i A). One kit operation each for the whole stack."""
    var cells = items * n * n
    var up = List[Float32](length=2 * cells, fill=Float32(0.0))
    var down = List[Float32](length=2 * cells, fill=Float32(0.0))
    linalg_fn_expm_pairs_into(a, src, up, items, n, 1 if circular else 0)
    linalg_fn_expm_pairs_into(a, src, down, items, n, 3 if circular else 2)
    var kit = _kit(a)
    try:
        var one = kit.borrow(Int(up.unsafe_ptr()), cells, 2)
        var two = kit.borrow(Int(down.unsafe_ptr()), cells, 2)
        var sum = kit.ew(OP_ADD, one, two)
        var c = kit.ew(OP_SCALE, sum, scalar=0.5)
        _pair_items(kit, kit.transpose(c), items, n, cosines)
        var difference = kit.ew(OP_SUB, one, two)
        var s = kit.ew(OP_SCALE, difference, scalar=0.5)
        var odd = kit.transpose(s)
        if circular:
            # -i (d + i e) = e - i d
            var place = kit.zeros(1, 2)
            var signs = kit.zeros(2, 1)
            kit.ptr(place)[0] = Float32(1.0)
            kit.ptr(signs)[0] = Float32(1.0)
            kit.ptr(signs)[1] = Float32(-1.0)
            var turned = kit.take_rows(odd, place)
            odd = kit.ew(OP_MUL, turned, signs)
        _pair_items(kit, odd, items, n, sines)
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


def mf_frechet_sps(a: MxIntPtr, src: Int, dir: Int, n: Int, want_exp: Bool, mut exp_out: Planar,
                   mut l_out: Planar) raises:
    """exp(A) and L(A, E) by the scaling-Pade-squaring algorithm of Al-Mohy and Higham (2009, algorithm 6.4), SciPy's
    method='SPS' with its degrees and its bounds (scipy/linalg/_expm_frechet.py, for float64: float32 needs no more): the
    diagonal Pade approximant of degree 3, 5, 7, 9 or 13 and its derivative term by term, then the squarings and theirs.
    The coefficients are taken over the constant one, so that no product leaves float32's range."""
    var kit = _kit(a)
    try:
        var x = kit.borrow(src, n, n)
        var e = kit.borrow(dir, n, n)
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
        l_out = mx_take(kit, KitPair(l, -1))
        if want_exp:
            exp_out = mx_take(kit, KitPair(r, -1))
    finally:
        kit.close()


def mf_frechet(a: MxIntPtr, srcs: List[Int], dirs: List[Int], n: Int, mut exps: List[Planar],
               mut frechets: List[Planar], want_exp: Bool) raises:
    """exp(A) and the derivative L(A, E) of the exponential at A in the direction E, for each pair of addresses, from the
    exponential of [[A, E], [0, A]] (SciPy's method='blockEnlarge')."""
    var items = len(srcs)
    var cells = n * n
    var four = List[Int](length=4 * items, fill=0)
    for k in range(items):  # small-loop(the stack's pairs: three addresses each)
        four[4 * k] = srcs[k]
        four[4 * k + 1] = dirs[k]
        four[4 * k + 3] = srcs[k]
    var signs: List[Float32] = [1.0, 1.0, 1.0, 1.0]
    var blocks = mf_blocks(four, signs, n)
    var whole = List[Float32](length=items * 4 * cells, fill=Float32(0.0))
    linalg_fn_expm_into(a, Int(blocks.unsafe_ptr()), whole, items, 2 * n)
    _ = len(blocks)  # read through its address by the exponential
    if want_exp:
        mf_take_blocks(whole, 2 * n, 4 * cells, 0, n, items, exps)
    mf_take_blocks(whole, 2 * n, 4 * cells, n, n, items, frechets)


def mf_kronecker(a: MxIntPtr, src: Int, n: Int) raises -> List[Float32]:
    """The n^2 x n^2 matrix K of the derivative of the exponential at the matrix at `src` (SciPy's expm_frechet_kronform):
    column i n + j holds L(A, e_i e_j^T) column by column. One exponential of order 2 n per column, in one call; its
    answers are read where they are made, with no matrix of its own for a direction or a derivative."""
    var cells = n * n
    var side = 2 * n
    var four = List[Int](length=4 * cells, fill=0)
    for k in range(cells):  # small-loop(the directions: two addresses each)
        four[4 * k] = src
        four[4 * k + 3] = src
    var signs: List[Float32] = [1.0, 1.0, 1.0, 1.0]
    var blocks = mf_blocks(four, signs, n)
    for k in range(cells):  # small-loop(the directions: the one word of each that is not zero)
        var i = k // n
        blocks[k * 4 * cells + i * side + n + k - i * n] = Float32(1.0)
    var whole = List[Float32](length=cells * 4 * cells, fill=Float32(0.0))
    linalg_fn_expm_into(a, Int(blocks.unsafe_ptr()), whole, cells, side)
    _ = len(blocks)  # read through its address by the exponential
    var made = List[Float32](unsafe_uninit_length=cells * cells)
    var dst = mx_at(made)
    var from_whole = mx_at(whole)

    def row(t: Int) {imm from_whole, imm dst, imm n, imm side, imm cells}:
        var c = t // n
        var at = (t - c * n) * side + n + c
        for k in range(cells):  # parallel: this task's row, the same word of every column's derivative
            dst.unsafe_store(t * cells + k, from_whole.unsafe_load(k * 4 * cells + at))

    host_parallelize(row, cells, cells * cells)
    _ = len(whole)  # read through its pointer by the tasks above
    return made^


def mf_pair_kronecker(a: MxIntPtr, x: Planar) raises -> List[Float32]:
    """`mf_kronecker` of a complex x, as K's real form [[re, -im], [im, re]] of order 2 n^2: each direction e_i e_j^T is
    real, so one exponential of order 4 n per column of K gives both of its parts."""
    var n = x.rows
    var cells = n * n
    var form = 2 * n
    var side = 2 * form
    var words = side * side
    var real = mx_real_words(a, x)
    var four = List[Int](length=4 * cells, fill=0)
    for k in range(cells):  # small-loop(the directions: two addresses each)
        four[4 * k] = Int(real.unsafe_ptr())
        four[4 * k + 3] = Int(real.unsafe_ptr())
    var signs: List[Float32] = [1.0, 1.0, 1.0, 1.0]
    var blocks = mf_blocks(four, signs, form)
    _ = len(real)  # read through its address above
    for k in range(cells):  # small-loop(the directions: the two words of each that are not zero)
        var i = k // n
        var j = k - i * n
        blocks[k * words + i * side + form + j] = Float32(1.0)
        blocks[k * words + (n + i) * side + form + n + j] = Float32(1.0)
    var whole = List[Float32](length=cells * words, fill=Float32(0.0))
    linalg_fn_expm_into(a, Int(blocks.unsafe_ptr()), whole, cells, side)
    _ = len(blocks)  # read through its address by the exponential
    var made = List[Float32](unsafe_uninit_length=4 * cells * cells)
    var dst = mx_at(made)
    var from_whole = mx_at(whole)

    def row(t: Int) {imm from_whole, imm dst, imm n, imm form, imm side, imm cells, imm words}:
        var c = t // n
        var r = t - c * n
        var re_at = r * side + form + c
        var im_at = (n + r) * side + form + c
        for k in range(cells):  # parallel: this task's two rows, the same word of every column's derivative
            var re = from_whole.unsafe_load(k * words + re_at)
            var im = from_whole.unsafe_load(k * words + im_at)
            dst.unsafe_store(t * 2 * cells + k, re)
            dst.unsafe_store(t * 2 * cells + cells + k, -im)
            dst.unsafe_store((cells + t) * 2 * cells + k, im)
            dst.unsafe_store((cells + t) * 2 * cells + cells + k, re)

    host_parallelize(row, cells, 4 * cells * cells)
    _ = len(whole)  # read through its pointer by the tasks above
    return made^
