# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SPECIAL MATRICES AND THE STRUCTURE TESTS (lane w746, 2026-12-23): the bodies of scipy.linalg's block_diag, circulant,
companion, convolution_matrix, dft, fiedler, fiedler_companion, hadamard, hankel, helmert, hilbert, invhilbert, leslie,
pascal, invpascal, toeplitz, diagsvd and khatri_rao, numpy's tri, and scipy.linalg's bandwidth, issymmetric and
ishermitian.

HOST ONLY, on every column: a constructor's answer is a new array on the host, each entry a copied word or one closed
formula of its row and column, so making it on a device would add the transfer and save nothing; the values are float64
or int64 (Metal has no float64). Each is one parallel fill over the rows; Pascal's triangle alone is a chain (each entry
the sum of two before it). Products go through `identical_mul64`, so x86-64 and Arm give the same words.

Searched before adding: rg toeplitz|hankel|hilbert|pascal over src/: none; the DFT's entries are the FFT's own twiddles
(x_fft/fft_plan.mojo `fft_cos_sin64`). No state."""
from std.math import sqrt
from checks.numerics import identical_mul64
from core.host_parallel import host_parallelize
from x_fft.fft_plan import fft_cos_sin64

comptime SMF64Ptr = MutPointer[Float64, MutUntrackedOrigin]
comptime SMI64Ptr = MutPointer[Int64, MutUntrackedOrigin]

# ---------------------------------------------------------------- copied words

comptime SM_TOEPLITZ = 0
comptime SM_CIRCULANT = 1
comptime SM_HANKEL = 2
comptime SM_CONVOLUTION = 3
comptime SM_DIAGONAL = 4


@always_inline
def sm_source[KIND: Int](i: Int, j: Int, na: Int, shift: Int) -> Int:
    """Where entry (i, j) comes from: a word of a (0 .. na - 1), of b (na ..), or -1 for a zero. shift: the first row of a
    convolution's 'full' matrix that is kept."""
    comptime if KIND == SM_TOEPLITZ:
        return i - j if i >= j else na + j - i
    elif KIND == SM_CIRCULANT:
        return i - j if i >= j else i - j + na
    elif KIND == SM_HANKEL:
        return i + j if i + j < na else na + i + j - na + 1
    elif KIND == SM_CONVOLUTION:
        var k = i + shift - j
        return k if k >= 0 and k < na else -1
    else:
        return i if i == j else -1


def sm_gather[KIND: Int, T: DType](a: Int, na: Int, b: Int, rows: Int, cols: Int, shift: Int, dst: Int):
    """The rows x cols matrix of words of type T at dst from the words at a and, for a source past na, at b (0: zeros)."""
    var ap = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=a)
    var bp = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=b if b != 0 else a)
    var dp = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=dst)
    var has_b = b != 0

    def row(i: Int) {imm ap, imm bp, imm dp, imm has_b, imm na, imm cols, imm shift}:
        for j in range(cols):  # parallel: this task's row
            var k = sm_source[KIND](i, j, na, shift)
            var v = Scalar[T](0)
            if k >= 0 and k < na:
                v = ap.unsafe_load(k)
            elif k >= na and has_b:
                v = bp.unsafe_load(k - na)
            dp.unsafe_store(i * cols + j, v)

    host_parallelize(row, rows, rows * cols)


def sm_place[T: DType](src: Int, rows: Int, cols: Int, dst: Int, r0: Int, c0: Int, width: Int):
    """A rows x cols block of words into a matrix `width` words wide at (r0, c0)."""
    var sp = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=src)
    var dp = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=dst)

    def row(i: Int) {imm sp, imm dp, imm cols, imm r0, imm c0, imm width}:
        for j in range(cols):  # parallel: this task's row
            dp.unsafe_store((r0 + i) * width + c0 + j, sp.unsafe_load(i * cols + j))

    host_parallelize(row, rows, rows * cols)


# ---------------------------------------------------------------- formulas

comptime SV_HILBERT = 0
comptime SV_HELMERT = 1
comptime SV_TRI = 2
comptime SV_FIEDLER = 3
comptime SV_INVHILBERT = 4


def _choose(n: Int, k: Int) -> Float64:
    """n over k as a product of k quotients; whole at every step, so exact up to 2^53."""
    if k < 0 or k > n:
        return Float64(0.0)
    var c = Float64(1.0)
    for t in range(1, min(k, n - k) + 1):
        c = identical_mul64(c, Float64(n - t + 1)) / Float64(t)
    return c


def _choose_int(n: Int, k: Int) -> Int64:
    if k < 0 or k > n:
        return Int64(0)
    var c = Int64(1)
    for t in range(1, min(k, n - k) + 1):
        c = c * Int64(n - t + 1) // Int64(t)
    return c


@always_inline
def sv_entry[KIND: Int](i: Int, j: Int, n: Int, a: SMF64Ptr) -> Float64:
    """Entry (i, j) of the matrix of order n. SV_TRI: n is k, the last diagonal of ones; SV_FIEDLER: a's words."""
    comptime if KIND == SV_HILBERT:
        return Float64(1.0) / Float64(1 + i + j)
    elif KIND == SV_HELMERT:
        if i == 0:
            return Float64(1.0) / sqrt(Float64(n))
        if j > i:
            return Float64(0.0)
        return Float64(1 if j < i else -i) / sqrt(Float64(i * (i + 1)))
    elif KIND == SV_TRI:
        return Float64(1.0) if j - i <= n else Float64(0.0)
    elif KIND == SV_FIEDLER:
        return abs(a.unsafe_load(i) - a.unsafe_load(j))
    else:
        var s = _choose(i + j, i)
        var v = identical_mul64(Float64(i + j + 1), _choose(n + i, n - j - 1))
        v = identical_mul64(identical_mul64(v, _choose(n + j, n - i - 1)), identical_mul64(s, s))
        return -v if (i + j) % 2 != 0 else v


def sv_fill[KIND: Int](dst: SMF64Ptr, first: Int, rows: Int, cols: Int, n: Int, a: SMF64Ptr):
    """Rows first .. first + rows - 1 of the matrix `sv_entry` names."""

    def row(i: Int) {imm dst, imm first, imm cols, imm n, imm a}:
        for j in range(cols):  # parallel: this task's row
            dst.unsafe_store(i * cols + j, sv_entry[KIND](first + i, j, n, a))

    host_parallelize(row, rows, 4 * rows * cols)


def sm_invhilbert_exact(dst: SMI64Ptr, n: Int):
    """The inverse of the Hilbert matrix of order n <= 14 in int64."""

    def row(i: Int) {imm dst, imm n}:
        for j in range(n):  # parallel: this task's row
            var s = _choose_int(i + j, i)
            var v = Int64(i + j + 1) * _choose_int(n + i, n - j - 1) * _choose_int(n + j, n - i - 1) * s * s
            dst.unsafe_store(i * n + j, -v if (i + j) % 2 != 0 else v)

    host_parallelize(row, n, 32 * n * n)


def sm_hadamard[T: DType](dst: Int, n: Int):
    """Sylvester's matrix of order n = 2^m: entry (i, j) is -1 to the number of ones the binary i and j share."""
    var dp = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=dst)

    def row(i: Int) {imm dp, imm n}:
        for j in range(n):  # parallel: this task's row
            var shared = i & j
            var odd = False
            while shared != 0:
                shared &= shared - 1
                odd = not odd
            dp.unsafe_store(i * n + j, Scalar[T](-1) if odd else Scalar[T](1))

    host_parallelize(row, n, 4 * n * n)


def sm_dft(dst: SMF64Ptr, n: Int, scale: Int):
    """exp(-2 pi i j k / n) as (re, im) pairs, over sqrt(n) (scale 1) or n (scale 2)."""
    var by = Float64(1.0)
    if scale == 1:
        by = sqrt(Float64(n))
    elif scale == 2:
        by = Float64(n)

    def row(i: Int) {imm dst, imm n, imm by}:
        for j in range(n):  # parallel: this task's row
            var cs = fft_cos_sin64((i * j) % n, n)
            dst.unsafe_store(2 * (i * n + j), cs[0] / by)
            dst.unsafe_store(2 * (i * n + j) + 1, (Float64(0.0) - cs[1]) / by)

    host_parallelize(row, n, 64 * n * n)


# ---------------------------------------------------------------- Pascal's matrices

comptime PA_SYMMETRIC = 0
comptime PA_LOWER = 1
comptime PA_UPPER = 2


def sm_pascal[T: DType](dst: Int, n: Int, kind: Int, inverse: Bool):
    """Pascal's matrix of order n (its inverse): L_ij = i over j, U = L^T or S_ij = i + j over i, from Pascal's rule (a
    chain of additions); the inverse of L has the entries (-1)^(i - j) L_ij and the inverse of S is the sum over m of its
    column products."""
    var dp = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=dst)
    if kind == PA_SYMMETRIC and not inverse:
        for i in range(n):  # (each entry the sum of its left and its upper neighbour)
            for j in range(n):
                var v = Scalar[T](1)
                if i > 0 and j > 0:
                    v = dp.unsafe_load((i - 1) * n + j) + dp.unsafe_load(i * n + j - 1)
                dp.unsafe_store(i * n + j, v)
        return
    var low = List[Scalar[T]](length=n * n, fill=Scalar[T](0))
    var lp = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=Int(low.unsafe_ptr()))
    for i in range(n):  # (each entry the sum of the two above it)
        lp.unsafe_store(i * n, Scalar[T](1))
        for j in range(1, i + 1):
            lp.unsafe_store(i * n + j, lp.unsafe_load((i - 1) * n + j - 1) + lp.unsafe_load((i - 1) * n + j))
    var both = kind == PA_SYMMETRIC
    var upper = kind == PA_UPPER

    def row(i: Int) {imm dp, imm lp, imm n, imm both, imm upper, imm inverse}:
        for j in range(n):  # parallel: this task's row
            var v = lp.unsafe_load(j * n + i if upper else i * n + j)
            if both:
                v = Scalar[T](0)
                for m in range(max(i, j), n):
                    var x = lp.unsafe_load(m * n + i)
                    var y = lp.unsafe_load(m * n + j)
                    comptime if T == DType.float64:
                        v += Scalar[T](identical_mul64(Float64(x), Float64(y)))
                    else:
                        v += x * y
            dp.unsafe_store(i * n + j, -v if inverse and (i + j) % 2 != 0 and v != Scalar[T](0) else v)

    host_parallelize(row, n, 2 * n * n * (n if both else 1))
    _ = len(low)  # read through its pointer by the tasks above


# ---------------------------------------------------------------- the structure tests


def st_bandwidth[T: DType, WIDTH: Int](a: Int, rows: Int, cols: Int, mut lower: Int, mut upper: Int):
    """The largest i - j and j - i of an entry that is not zero (WIDTH words an entry: 2 for a complex one)."""
    var p = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=a)
    var lows = List[Int](length=max(rows, 1), fill=0)
    var highs = List[Int](length=max(rows, 1), fill=0)
    var lp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(lows.unsafe_ptr()))
    var hp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(highs.unsafe_ptr()))

    def row(i: Int) {imm p, imm cols, imm lp, imm hp}:
        for j in range(cols):  # parallel: this task's row
            var some = p.unsafe_load(WIDTH * (i * cols + j)) != Scalar[T](0)
            comptime if WIDTH == 2:
                some = some or p.unsafe_load(WIDTH * (i * cols + j) + 1) != Scalar[T](0)
            if some:
                lp.unsafe_store(i, max(lp.unsafe_load(i), i - j))
                hp.unsafe_store(i, max(hp.unsafe_load(i), j - i))

    host_parallelize(row, rows, rows * cols)
    lower = 0
    upper = 0
    for i in range(rows):  # small-loop(one pair of words per row)
        lower = max(lower, lows[i])
        upper = max(upper, highs[i])


def st_symmetric[T: DType, WIDTH: Int](a: Int, n: Int, conjugate: Bool, close: Bool, atol: Float64,
                                       rtol: Float64) -> Bool:
    """Whether a_ij = a_ji (its conjugate) for every pair; close: |a_ij - a_ji| <= atol + rtol |a_ji|, numpy's allclose
    of the matrix and its transpose (both orders of a pair are tested; NaN is equal to nothing)."""
    var p = MutPointer[Scalar[T], MutUntrackedOrigin](unsafe_from_address=a)
    var bad = List[Int32](length=max(n, 1), fill=Int32(0))
    var bp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))

    def row(i: Int) {imm p, imm n, imm conjugate, imm close, imm atol, imm rtol, imm bp}:
        for j in range(n):  # parallel: this task's row
            var x = p.unsafe_load(WIDTH * (i * n + j))
            var y = p.unsafe_load(WIDTH * (j * n + i))
            var same: Bool
            comptime if WIDTH == 2:
                var u = p.unsafe_load(WIDTH * (i * n + j) + 1)
                var v = p.unsafe_load(WIDTH * (j * n + i) + 1)
                if conjugate:
                    v = -v
                same = x == y and u == v
                if close and not same:
                    same = _length(Float64(x) - Float64(y), Float64(u) - Float64(v)) <= atol + identical_mul64(
                        rtol, _length(Float64(y), Float64(v)))
            else:
                same = x == y
                if close and not same:
                    same = abs(Float64(x) - Float64(y)) <= atol + identical_mul64(rtol, abs(Float64(y)))
            if not same:
                bp.unsafe_store(i, Int32(1))
                return

    host_parallelize(row, n, 2 * n * n)
    for i in range(n):  # small-loop(one word per row)
        if bad[i] != Int32(0):
            return False
    return True


@always_inline
def _length(a: Float64, b: Float64) -> Float64:
    var w = max(abs(a), abs(b))
    if w == Float64(0.0) or w - w != Float64(0.0):
        return w  # (0; an infinity or a NaN is its own length)
    var x = a / w
    var y = b / w
    return identical_mul64(w, sqrt(identical_mul64(x, x) + identical_mul64(y, y)))
