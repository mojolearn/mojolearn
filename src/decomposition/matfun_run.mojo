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
                       Z exp(r log T) Z^H; a singular A (t > 0) by Parlett's recurrence on lambda^t, as SciPy falls back.
  cosm, sinm           the blocks of exp([[0, -A], [A, 0]]) = [[cos A, -sin A], [sin A, cos A]]: SciPy's expm(1j A) in real
                       words, one exponential for both
  coshm, sinhm         (exp(A) +- exp(-A)) / 2; tanm and tanhm solve(cos, sin) by the kit's LU, as SciPy
  expm_frechet         exp([[A, E], [0, A]]): SciPy's method='blockEnlarge'

CARE: the exponentials of a stack go in one call (one unit per matrix across the column). Host loops here are over the
stack, over blocks being copied, or over one matrix's n eigenvalues. No state."""
from std.memory import unsafe_memcpy
from checks.numerics import identical_cos, identical_exp, identical_sin
from core.host_parallel import host_parallelize
from decomposition.eig_general_cells import CF, GE_EPS, ge_hypot
from decomposition.planar_kit import (
    KitPair, MxF32Ptr, MxIntPtr, mx_at, mx_back, mx_lend, mx_mul, mx_schur, mx_take,
)
from decomposition.tri_wave_cells import TW_PARLETT, TW_SIGN, TW_SQRT, tw_clog
from decomposition.tri_wave_run import Planar, tw_log, tw_run
from gemm.linalg_fn_entry import linalg_fn_expm_into, _kit
from x_decomp.eigh_tridiag_cells import tf_mul
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_SCALE, OP_SUB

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
    var negative: Bool  # an eigenvalue on the negative real axis
    var pairs: Bool  # a complex pair

    def __init__(out self, t: Planar):
        var n = t.rows
        self.largest = Float32(0.0)
        self.zeros = False
        self.negative = False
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


def _back(a: MxIntPtr, z: Planar, u: Planar, want_im: Bool) raises -> Planar:
    var kit = _kit(a)
    try:
        return mx_back(kit, z, u, want_im)
    finally:
        kit.close()


def mf_sqrt[DEVICE: Bool](a: MxIntPtr, src: Int, n: Int, mut notes: MfNotes) raises -> Planar:
    """The principal square root of the matrix at `src`."""
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur[DEVICE](src, n, t, z)
    var spectrum = _Spectrum(t)
    var none = Planar(1, 1, True)
    var r = Planar(n, n, True)
    if tw_run[TW_SQRT, DEVICE](t, none, r, tf_mul(Float32(n) * GE_EPS, spectrum.largest)):
        raise Error("LinAlgError: mojolearn.linalg.sqrtm: the matrix has no square root (its zero eigenvalue has too few "
            + "eigenvectors)")
    if spectrum.zeros:
        notes.add(2, String("Matrix is singular. The result might be inaccurate or the array might not have a square "
            + "root."))
    return _back(a, z, r, spectrum.negative)


def mf_log[DEVICE: Bool](a: MxIntPtr, src: Int, n: Int, mut notes: MfNotes) raises -> Planar:
    """The principal logarithm of the matrix at `src`."""
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur[DEVICE](src, n, t, z)
    var spectrum = _Spectrum(t)
    if spectrum.zeros:
        notes.add(1, String("The logm input matrix is exactly singular."))
        for i in range(n):  # small-loop(the diagonal, of a singular matrix)
            if t.re[i * n + i] == Float32(0.0) and t.im[i * n + i] == Float32(0.0):
                t.re[i * n + i] = MF_TRI_EPS
    var l = tw_log[DEVICE](t)
    return _back(a, z, l, spectrum.negative)


def mf_sign[DEVICE: Bool](a: MxIntPtr, src: Int, n: Int) raises -> Planar:
    """The matrix sign function of the matrix at `src`: real."""
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur[DEVICE](src, n, t, z)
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
    return _back(a, z, s, False)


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
    var blocks = List[Float32](length=4 * cells, fill=Float32(0.0))
    var dst = mx_at(blocks)
    mf_put_block(dst, 2 * n, 0, 0, mx_at(x.re), n, Float32(1.0))
    mf_put_block(dst, 2 * n, n, n, mx_at(x.re), n, Float32(1.0))
    mf_put_block(dst, 2 * n, n, 0, mx_at(x.im), n, Float32(1.0))
    mf_put_block(dst, 2 * n, 0, n, mx_at(x.im), n, Float32(-1.0))
    var whole = List[Float32](length=4 * cells, fill=Float32(0.0))
    linalg_fn_expm_into(a, Int(dst), whole, 1, 2 * n)
    var made = Planar(n, n, True)
    mf_get_block(mx_at(whole), 2 * n, 0, 0, mx_at(made.re), n)
    mf_get_block(mx_at(whole), 2 * n, n, 0, mx_at(made.im), n)
    _ = len(blocks)  # read through their addresses above
    _ = len(whole)
    return made^


def mf_power[DEVICE: Bool](a: MxIntPtr, src: Int, n: Int, power: Float64) raises -> Planar:
    """The matrix at `src` to the power `power` (finite)."""
    var whole = Int(power)
    var rest = Float32(power - Float64(whole))
    if rest == Float32(0.0):
        var kit = _kit(a)
        try:
            var made = _whole_power(kit, src, n, whole)
            return mx_take(kit, KitPair(made, -1))
        finally:
            kit.close()
    var t = Planar(0, 0, True)
    var z = Planar(0, 0, True)
    mx_schur[DEVICE](src, n, t, z)
    var spectrum = _Spectrum(t)
    if spectrum.zeros:
        if power < 0.0:
            raise Error("LinAlgError: mojolearn.linalg.fractional_matrix_power: a singular matrix has no negative power")
        var f = Planar(n, n, True)
        for i in range(n):  # small-loop(the diagonal: n eigenvalues, once per matrix)
            var at = i * n + i
            var v = _power_of(CF(t.re[at], t.im[at]), Float32(power))
            f.re[at] = v[0]
            f.im[at] = v[1]
        var none = Planar(1, 1, True)
        _ = tw_run[TW_PARLETT, DEVICE](t, none, f, Float32(0.0))
        return _back(a, z, f, spectrum.negative)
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
    var u = _exp_planar(a, scaled)
    var last = _kit(a)
    try:
        var zk = mx_lend(last, z)
        var uk = mx_lend(last, u)
        var half = mx_mul(last, zk, uk)
        var made = mx_mul(last, half, zk, hy=True, want_im=spectrum.negative)
        if whole != 0:
            var left = _whole_power(last, src, n, whole)
            made = mx_mul(last, KitPair(left, -1), made)
        var answer = mx_take(last, made)
        _ = len(z.re)  # lent to the kit above
        _ = len(u.re)
        return answer^
    finally:
        last.close()


# ---------------------------------------------------------------- the functions of the exponential


def mf_put_block(dst: MxF32Ptr, side: Int, r0: Int, c0: Int, src: MxF32Ptr, n: Int, sign: Float32):
    """The n x n block of a side x side matrix at (r0, c0) = sign src (sign 1 or -1), a row per task."""

    def row(r: Int) {imm dst, imm side, imm r0, imm c0, imm src, imm n, imm sign}:
        var at = dst + ((r0 + r) * side + c0)
        for c in range(n):  # parallel: this task's row
            at.unsafe_store(c, sign * src.unsafe_load(r * n + c))

    host_parallelize(row, n, n * n)


def mf_get_block(src: MxF32Ptr, side: Int, r0: Int, c0: Int, dst: MxF32Ptr, n: Int):
    for r in range(n):  # small-loop(the block's rows, one copy each)
        unsafe_memcpy(dest=dst + r * n, src=src + ((r0 + r) * side + c0), count=n)


def mf_cos_sin(a: MxIntPtr, src: Int, items: Int, n: Int, mut cosines: List[Planar], mut sines: List[Planar]) raises:
    """cos and sin of the `items` real matrices at `src`, one exponential of order 2 n each."""
    var cells = n * n
    var side = 2 * n
    var blocks = List[Float32](length=items * 4 * cells, fill=Float32(0.0))
    var whole = List[Float32](length=items * 4 * cells, fill=Float32(0.0))
    var x = MxF32Ptr(unsafe_from_address=src)
    for k in range(items):  # driver-loop: over the stack's matrices
        var dst = mx_at(blocks) + k * 4 * cells
        mf_put_block(dst, side, 0, n, x + k * cells, n, Float32(-1.0))
        mf_put_block(dst, side, n, 0, x + k * cells, n, Float32(1.0))
    linalg_fn_expm_into(a, Int(blocks.unsafe_ptr()), whole, items, side)
    for k in range(items):  # driver-loop: over the stack's matrices
        var made = mx_at(whole) + k * 4 * cells
        var c = Planar(n, n, False)
        var s = Planar(n, n, False)
        mf_get_block(made, side, 0, 0, mx_at(c.re), n)
        mf_get_block(made, side, n, 0, mx_at(s.re), n)
        cosines.append(c^)
        sines.append(s^)
    _ = len(blocks)  # read through its address by the exponential
    _ = len(whole)


def mf_cosh_sinh(a: MxIntPtr, src: Int, items: Int, n: Int, mut cosines: List[Planar], mut sines: List[Planar]) raises:
    """cosh and sinh of the `items` real matrices at `src`, from exp(A) and exp(-A)."""
    var cells = n * n
    var both = List[Float32](length=items * 2 * cells, fill=Float32(0.0))
    var whole = List[Float32](length=items * 2 * cells, fill=Float32(0.0))
    var x = MxF32Ptr(unsafe_from_address=src)
    for k in range(items):  # driver-loop: over the stack's matrices
        var dst = mx_at(both) + k * 2 * cells
        mf_put_block(dst, n, 0, 0, x + k * cells, n, Float32(1.0))
        mf_put_block(dst, n, n, 0, x + k * cells, n, Float32(-1.0))
    linalg_fn_expm_into(a, Int(both.unsafe_ptr()), whole, 2 * items, n)
    var kit = _kit(a)
    try:
        for k in range(items):  # driver-loop: over the stack's matrices
            var at = Int(whole.unsafe_ptr()) + k * 2 * cells * 4
            var up = kit.borrow(at, n, n)
            var down = kit.borrow(at + cells * 4, n, n)
            var sum = kit.ew(OP_ADD, up, down)
            var difference = kit.ew(OP_SUB, up, down)
            var c = kit.ew(OP_SCALE, sum, scalar=0.5)
            var s = kit.ew(OP_SCALE, difference, scalar=0.5)
            cosines.append(mx_take(kit, KitPair(c, -1)))
            sines.append(mx_take(kit, KitPair(s, -1)))
    finally:
        kit.close()
    _ = len(both)  # read through their addresses above
    _ = len(whole)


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


def mf_frechet(a: MxIntPtr, srcs: List[Int], dirs: List[Int], n: Int, mut exps: List[Planar],
               mut frechets: List[Planar], want_exp: Bool) raises:
    """exp(A) and the derivative L(A, E) of the exponential at A in the direction E, for each pair of addresses."""
    var items = len(srcs)
    var cells = n * n
    var side = 2 * n
    var blocks = List[Float32](length=items * 4 * cells, fill=Float32(0.0))
    var whole = List[Float32](length=items * 4 * cells, fill=Float32(0.0))
    for k in range(items):  # driver-loop: over the stack's pairs
        var dst = mx_at(blocks) + k * 4 * cells
        var x = MxF32Ptr(unsafe_from_address=srcs[k])
        mf_put_block(dst, side, 0, 0, x, n, Float32(1.0))
        mf_put_block(dst, side, n, n, x, n, Float32(1.0))
        mf_put_block(dst, side, 0, n, MxF32Ptr(unsafe_from_address=dirs[k]), n, Float32(1.0))
    linalg_fn_expm_into(a, Int(blocks.unsafe_ptr()), whole, items, side)
    for k in range(items):  # driver-loop: over the stack's pairs
        var made = mx_at(whole) + k * 4 * cells
        if want_exp:
            var x = Planar(n, n, False)
            mf_get_block(made, side, 0, 0, mx_at(x.re), n)
            exps.append(x^)
        var f = Planar(n, n, False)
        mf_get_block(made, side, 0, n, mx_at(f.re), n)
        frechets.append(f^)
    _ = len(blocks)  # read through its address by the exponential
    _ = len(whole)


def mf_kronecker(a: MxIntPtr, src: Int, n: Int) raises -> List[Float32]:
    """The n^2 x n^2 matrix K of the derivative of the exponential at the matrix at `src` (SciPy's expm_frechet_kronform):
    column i n + j holds L(A, e_i e_j^T) column by column. One exponential of order 2 n per column, in one call."""
    var cells = n * n
    var units = List[Float32](length=cells * cells, fill=Float32(0.0))
    var srcs = List[Int](length=cells, fill=src)
    var dirs = List[Int](length=cells, fill=0)
    for k in range(cells):  # small-loop(the directions: one word of each)
        units[k * cells + k] = Float32(1.0)
        dirs[k] = Int(units.unsafe_ptr()) + k * cells * 4
    var exps = List[Planar]()
    var made = List[Planar]()
    mf_frechet(a, srcs, dirs, n, exps, made, False)
    var out = List[Float32](length=cells * cells, fill=Float32(0.0))
    var dst = mx_at(out)
    for k in range(cells):  # driver-loop: over the columns
        var f = mx_at(made[k].re)

        def column(c: Int) {imm f, imm dst, imm n, imm cells, imm k}:
            for r in range(n):  # parallel: this task's column of the derivative
                dst.unsafe_store((c * n + r) * cells + k, f.unsafe_load(r * n + c))

        host_parallelize(column, n, cells)
    _ = len(units)  # read through its address by the exponential
    _ = len(made)
    return out^
