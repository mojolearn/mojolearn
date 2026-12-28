# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE BODIES OF linalg's STRUCTURED SOLVES, QR UPDATES, SPECIAL MATRICES AND STRUCTURE TESTS (lanes w746 and w746a,
2026-12-23), the same functions on the host's cores and in every kernel (run by decomposition/structured_run.mojo). A
float64 is its UInt64 word and every operation core/d64_words.mojo's (the IEEE operation on every vendor: the binary64 unit
on the host, NVIDIA and AMD, correctly rounded integer arithmetic on Apple, whose GPU has no float64), so every column
makes the same words.

FOUR FAMILIES, each one compile-time code per launch:
  sg_  an entry COPIED from the caller's words, whatever their dtype (a 4 or 8 byte word): toeplitz, circulant, hankel,
       convolution_matrix, diagsvd, leslie, dft (from its n scaled roots of unity), tri and hadamard (from their one or
       two values); block_diag
  sf_  an entry that is a FORMULA of its place: hilbert, helmert, fiedler, invhilbert, companion, fiedler_companion,
       khatri_rao; Pascal's triangle by waves
  su_  one pass of a QR update over the factors' words
  tm_  a TEAM STEP: a chain of steps (a column of a banded factorization or substitution, an order of Levinson's
       recursion, a rotation of a QR update), each step a few phases, each phase units that are independent of each other;
       a phase whose count is 1 is the step's lead. On the GPU one team of threads takes a line's steps, a barrier after
       each phase; on the host one task

The chains: LAPACK gbtrf / gbtrs (partial pivoting; the first largest entry), pbtrf / pbtrs; scipy.linalg._solve_toeplitz's
recursion, its sums in LV_LANES runs of consecutive terms folded in order; Givens rotations. No launch, no allocation and
no state in this file."""
from std.memory import bitcast
from std.sys.info import is_apple_gpu
from core.d64_words import (
    D64, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_f32, dfrom_int, dgt, dle, dlt, dmax, dmul, dneg, dsqrt, dsub, dw,
)
from cholesky.trsm_cell import trsm_term_d64  # lane w886: the one step of a float64 factor or substitution
from core.fn_entry_kit import FN_C128, FN_C64, FN_F32, FN_F64, FN_I32, FN_I64
from core.soft_f64 import sf64_from_i64
from x_decomp.cells import F32Ptr, I32Ptr
from x_decomp.eigh_tridiag_cells import tf_add, tf_mul, tf_sub

comptime StPtr = MutPointer[UInt64, MutAnyOrigin]

#: 2^-52
comptime ST_EPS = UInt64(0x3CB0000000000000)


# ---------------------------------------------------------------- entries that are copied words

comptime SG_TOEPLITZ = 0
comptime SG_CIRCULANT = 1
comptime SG_HANKEL = 2
comptime SG_CONVOLUTION = 3
comptime SG_DIAGONAL = 4
comptime SG_LESLIE = 5
comptime SG_DFT = 6
comptime SG_TRI = 7
comptime SG_HADAMARD = 8
#: added to a code: the same matrix of complex128 numbers, every one two words beside each other (na, nb and the columns
#: count words). A complex64 number is one 8 byte word and needs no code of its own.
comptime SG_PAIRS = 16


@always_inline
def sg_source[OP: Int](i: Int, j: Int, na: Int, shift: Int) -> Int:
    """Where entry (i, j) comes from: a word of a (0 .. na - 1), of b (na ..), or -1 for a zero. shift: the first row of a
    convolution's 'full' matrix that is kept; tri's last diagonal of ones."""
    comptime if OP >= SG_PAIRS:
        var s = sg_source[OP - SG_PAIRS](i, j >> 1, na >> 1, shift)
        return 2 * s + (j & 1) if s >= 0 else -1
    elif OP == SG_TOEPLITZ:
        return i - j if i >= j else na + j - i
    elif OP == SG_CIRCULANT:
        return i - j if i >= j else i - j + na
    elif OP == SG_HANKEL:
        return i + j if i + j < na else na + i + j - na + 1
    elif OP == SG_CONVOLUTION:
        var k = i + shift - j
        return k if k >= 0 and k < na else -1
    elif OP == SG_DIAGONAL:
        return i if i == j else -1
    elif OP == SG_LESLIE:
        # the rates of birth along the first row, of survival below the diagonal
        if i == 0:
            return j
        return na + j if i == j + 1 else -1
    elif OP == SG_DFT:
        # a: the na / 2 roots exp(-2 pi i t / n) as (re, im) pairs; the columns are pairs too
        return 2 * ((i * (j >> 1)) % (na >> 1)) + (j & 1)
    elif OP == SG_TRI:
        return 0 if j - i <= shift else -1
    else:
        # Sylvester's matrix: a holds 1 and -1; the sign is the parity of the ones the binary i and j share
        var shared = i & j
        var odd = 0
        while shared != 0:
            shared &= shared - 1
            odd = 1 - odd
        return odd


@always_inline
def sg_line[T: DType](k: Int, words: MutPointer[Scalar[T], MutAnyOrigin], of: I32Ptr,
                      width: Int) -> MutPointer[Scalar[T], MutAnyOrigin]:
    """The line of `words` (`width` words each) that matrix k of the stack is made of (width 0: none)."""
    if width == 0:
        return words
    return words.unsafe_offset(Int(of.unsafe_load(k)) * width)


@always_inline
def sg_word[OP: Int, T: DType](i: Int, j: Int, a: MutPointer[Scalar[T], MutAnyOrigin],
                               b: MutPointer[Scalar[T], MutAnyOrigin], na: Int, nb: Int, shift: Int) -> Scalar[T]:
    """Entry (i, j) of a matrix made of its line a (na words) and its line b (nb; 0: none, zeros): `sg_line`, which the
    caller finds once for a row's entries."""
    var s = sg_source[OP](i, j, na, shift)
    if s < 0:
        return Scalar[T](0)
    if s < na:
        return a.unsafe_load(s)
    if nb > 0:
        return b.unsafe_load(s - na)
    return Scalar[T](0)


#: block_diag's table: BD_WORDS words a block
comptime BD_ROW = 0
comptime BD_COL = 1
comptime BD_ROWS = 2
comptime BD_COLS = 3
comptime BD_AT = 4  # its first word among all the blocks' words
comptime BD_WORDS = 5

comptime StIntPtr = MutPointer[Int64, MutAnyOrigin]


@always_inline
def bd_block(i: Int, table: StIntPtr, blocks: Int) -> Int:
    """The block that holds row i: the last one that starts at or above it."""
    var lo = 0
    var hi = blocks
    while hi - lo > 1:
        var mid = (lo + hi) // 2
        if Int(table.unsafe_load(mid * BD_WORDS + BD_ROW)) <= i:
            lo = mid
        else:
            hi = mid
    return lo


@always_inline
def bd_line(which: Int, k: Int, i: Int, table: StIntPtr, items: I32Ptr, blocks: Int) -> SIMD[DType.int64, 4]:
    """Row i of matrix k, a row of block `which`: its first column that is not a zero of the answer, how many there are,
    and the first one's place among the blocks' words; every other entry of the row is 0. items[k blocks + b]: the matrix
    of block b's own stack. The host copies the row by it, a kernel's thread its one entry."""
    var t = table.unsafe_offset(which * BD_WORDS)
    var cols = Int(t.unsafe_load(BD_COLS))
    var cells = Int(t.unsafe_load(BD_ROWS)) * cols
    var own = Int(items.unsafe_load(k * blocks + which))
    var at = Int(t.unsafe_load(BD_AT)) + own * cells + (i - Int(t.unsafe_load(BD_ROW))) * cols
    return SIMD[DType.int64, 4](t.unsafe_load(BD_COL), Int64(cols), Int64(at), Int64(0))


# ---------------------------------------------------------------- entries that are formulas

comptime SF_HILBERT_ENTRY = 0
comptime SF_HELMERT_ENTRY = 1
comptime SF_FIEDLER_ENTRY = 2
comptime SF_INVHILBERT_ENTRY = 3
comptime SF_INVHILBERT_WHOLE = 4
comptime SF_COMPANION_ENTRY = 5
comptime SF_FIEDLER_COMPANION_ENTRY = 6
comptime SF_KHATRI_RAO_ENTRY = 7
#: the same matrices of complex numbers: a's (and b's) words and the answer's columns are the parts beside each other (the
#: Fiedler matrix's entries are real)
comptime SF_COMPANION_PAIRS = 8
comptime SF_FIEDLER_COMPANION_PAIRS = 9
comptime SF_KHATRI_RAO_PAIRS = 10
comptime SF_FIEDLER_PAIRS = 11


@always_inline
def sf_choose(n: Int, k: Int) -> D64:
    """n over k as a product of k quotients."""
    if k < 0 or k > n:
        return D64_ZERO
    var c = D64_ONE
    for t in range(1, min(k, n - k) + 1):
        c = ddiv(dmul(c, dfrom_int(n - t + 1)), dfrom_int(t))
    return c


@always_inline
def sf_choose_whole(n: Int, k: Int) -> Int:
    if k < 0 or k > n:
        return 0
    var c = 1
    for t in range(1, min(k, n - k) + 1):
        c = c * (n - t + 1) // t
    return c


@always_inline
def sf_first[OP: Int](k: Int, i: Int, a: StPtr, ao: I32Ptr, p0: Int, p1: Int) -> StPtr:
    """The words of a that row i of matrix k reads: its line of coefficients, or (khatri_rao) its row of a. ao[k]: the
    matrix's line among a's (khatri_rao: its first row)."""
    comptime if (OP == SF_FIEDLER_ENTRY or OP == SF_COMPANION_ENTRY or OP == SF_FIEDLER_COMPANION_ENTRY
                 or OP == SF_COMPANION_PAIRS or OP == SF_FIEDLER_COMPANION_PAIRS or OP == SF_FIEDLER_PAIRS):
        return a.unsafe_offset(Int(ao.unsafe_load(k)) * p0)
    elif OP == SF_KHATRI_RAO_ENTRY or OP == SF_KHATRI_RAO_PAIRS:
        return a.unsafe_offset((Int(ao.unsafe_load(k)) + i // p0) * p1)
    else:
        return a


@always_inline
def sf_second[OP: Int](k: Int, i: Int, b: StPtr, bo: I32Ptr, p0: Int, p1: Int) -> StPtr:
    """khatri_rao's row of b for row i of matrix k (bo[k]: the first row of its matrix); no other formula reads b."""
    comptime if OP == SF_KHATRI_RAO_ENTRY or OP == SF_KHATRI_RAO_PAIRS:
        return b.unsafe_offset((Int(bo.unsafe_load(k)) + i % p0) * p1)
    else:
        return b


@always_inline
def sf_fiedler_place(i: Int, j: Int) -> Int:
    """What entry (i, j) of a complex Fiedler companion matrix holds: the coefficient a_k (k > 0), a 1 (0), a zero (-1): the
    places of `sf_word`'s SF_FIEDLER_COMPANION_ENTRY, which finds and divides a real entry in one pass of its own."""
    if i == 0 and j == 0:
        return 1
    if i % 2 == 0 and j == i + 1:
        return i + 2
    if i % 2 == 0 and j == i - 1:
        return i + 1
    if (i == 1 and j == 0) or (i % 2 == 0 and j == i + 2) or (i % 2 == 1 and i >= 3 and j == i - 2):
        return 0
    return -1


@always_inline
def sf_minus_quotient(line: StPtr, k: Int, part: Int) -> D64:
    """The real (part 0) or imaginary part of -a_k / a_0 of the pairs in line: a_k over a_0's length, times the conjugate of
    a_0's direction."""
    var size = _ss_length(line.unsafe_load(0), line.unsafe_load(1))
    var c = ddiv(line.unsafe_load(0), size)
    var s = ddiv(line.unsafe_load(1), size)
    var re = ddiv(line.unsafe_load(2 * k), size)
    var im = ddiv(line.unsafe_load(2 * k + 1), size)
    if part == 0:
        return dneg(dadd(dmul(re, c), dmul(im, s)))
    return dsub(dmul(re, s), dmul(im, c))


@always_inline
def sf_word[OP: Int](i: Int, j: Int, line: StPtr, other: StPtr, p0: Int, p1: Int) -> D64:
    """Entry (i, j) of a matrix. line, other: `sf_first` and `sf_second` of its row, which the caller finds once for a
    row's entries. p0: the order n (the companions: the number of coefficients; khatri_rao: b's rows); p1: helmert's first
    row, khatri_rao's columns. SF_INVHILBERT_WHOLE's word is an int64."""
    comptime if OP == SF_HILBERT_ENTRY:
        return ddiv(D64_ONE, dfrom_int(1 + i + j))
    elif OP == SF_HELMERT_ENTRY:
        var r = i + p1
        if r == 0:
            return ddiv(D64_ONE, dsqrt(dfrom_int(p0)))
        if j > r:
            return D64_ZERO
        return ddiv(dfrom_int(1 if j < r else -r), dsqrt(dfrom_int(r * (r + 1))))
    elif OP == SF_FIEDLER_ENTRY:
        return dabs(dsub(line.unsafe_load(i), line.unsafe_load(j)))
    elif OP == SF_INVHILBERT_ENTRY:
        var s = sf_choose(i + j, i)
        var v = dmul(dfrom_int(i + j + 1), sf_choose(p0 + i, p0 - j - 1))
        v = dmul(dmul(v, sf_choose(p0 + j, p0 - i - 1)), dmul(s, s))
        return dneg(v) if (i + j) % 2 != 0 else v
    elif OP == SF_INVHILBERT_WHOLE:
        var s = sf_choose_whole(i + j, i)
        var v = (i + j + 1) * sf_choose_whole(p0 + i, p0 - j - 1) * sf_choose_whole(p0 + j, p0 - i - 1) * s * s
        return UInt64(-v if (i + j) % 2 != 0 else v)
    elif OP == SF_COMPANION_ENTRY:
        if i == 0:
            return ddiv(dneg(line.unsafe_load(j + 1)), line.unsafe_load(0))
        return D64_ONE if i == j + 1 else D64_ZERO
    elif OP == SF_FIEDLER_COMPANION_ENTRY:
        # the first column holds a_1 and a 1; even rows hold a_2, a_4, .. right of their diagonal and a 1 beside it, and
        # a_3, a_5, .. left of it; odd rows from the third a 1 two columns left of their diagonal
        var which = -1
        if i == 0 and j == 0:
            which = 1
        elif i % 2 == 0 and j == i + 1:
            which = i + 2
        elif i % 2 == 0 and j == i - 1:
            which = i + 1
        if which >= 0:
            return ddiv(dneg(line.unsafe_load(which)), line.unsafe_load(0))
        if (i == 1 and j == 0) or (i % 2 == 0 and j == i + 2) or (i % 2 == 1 and i >= 3 and j == i - 2):
            return D64_ONE
        return D64_ZERO
    elif OP == SF_COMPANION_PAIRS or OP == SF_FIEDLER_COMPANION_PAIRS:
        var column = j >> 1
        var which = -1
        comptime if OP == SF_COMPANION_PAIRS:
            which = column + 1 if i == 0 else (0 if i == column + 1 else -1)
        else:
            which = sf_fiedler_place(i, column)
        if which > 0:
            return sf_minus_quotient(line, which, j & 1)
        return D64_ONE if which == 0 and (j & 1) == 0 else D64_ZERO
    elif OP == SF_FIEDLER_PAIRS:
        return _ss_length(dsub(line.unsafe_load(2 * i), line.unsafe_load(2 * j)),
                          dsub(line.unsafe_load(2 * i + 1), line.unsafe_load(2 * j + 1)))
    elif OP == SF_KHATRI_RAO_PAIRS:
        var at = j & ~1
        var ar = line.unsafe_load(at)
        var ai = line.unsafe_load(at + 1)
        var br = other.unsafe_load(at)
        var bi = other.unsafe_load(at + 1)
        if (j & 1) == 0:
            return dsub(dmul(ar, br), dmul(ai, bi))
        return dadd(dmul(ar, bi), dmul(ai, br))
    else:
        # column j of the answer is the Kronecker product of the columns j
        return dmul(line.unsafe_load(j), other.unsafe_load(j))


# ---------------------------------------------------------------- Pascal's matrices

comptime PA_SYMMETRIC = 0
comptime PA_LOWER = 1
comptime PA_UPPER = 2


@always_inline
def pa_waves(n: Int, symmetric: Bool) -> Int:
    return 2 * n - 1 if symmetric else n


@always_inline
def pa_units(d: Int, n: Int, symmetric: Bool) -> Int:
    """The entries of wave d: an antidiagonal of the symmetric matrix, a row of the lower one."""
    return min(d, n - 1) - max(0, d - n + 1) + 1 if symmetric else d + 1


@always_inline
def pa_wave_unit[WHOLE: Bool](t: Int, d: Int, n: Int, symmetric: Bool, p: StPtr):
    """Entry t of wave d by Pascal's rule, the sum of two entries of the waves before it: exact in int64 (WHOLE) while it
    fits, in float64 to 2^53."""
    var i = d
    var j = t
    if symmetric:
        i = max(0, d - n + 1) + t
        j = d - i
    var edge = j == 0 or (i == 0 if symmetric else j == i)
    if edge:
        p.unsafe_store(i * n + j, UInt64(1) if WHOLE else D64_ONE)
        return
    var x = p.unsafe_load((i - 1) * n + j)
    var y = p.unsafe_load(i * n + j - 1 if symmetric else (i - 1) * n + j - 1)
    comptime if WHOLE:
        p.unsafe_store(i * n + j, x + y)
    else:
        p.unsafe_store(i * n + j, dadd(x, y))


@always_inline
def pa_out_word[WHOLE: Bool](i: Int, j: Int, n: Int, kind: Int, inverse: Bool, low: StPtr) -> UInt64:
    """Entry (i, j) of the lower or upper matrix, or of an inverse, from the lower matrix L (zeros above its diagonal):
    L^-1 has the entries (-1)^(i - j) L_ij, and the symmetric inverse is the sum over m of its column products."""
    var v = low.unsafe_load(j * n + i if kind == PA_UPPER else i * n + j)
    if kind == PA_SYMMETRIC:
        v = UInt64(0)
        for m in range(max(i, j), n):
            var x = low.unsafe_load(m * n + i)
            var y = low.unsafe_load(m * n + j)
            comptime if WHOLE:
                v += x * y
            else:
                v = dadd(v, dmul(x, y))
    if not inverse or (i + j) % 2 == 0 or v == UInt64(0):
        return v
    comptime if WHOLE:
        return UInt64(0) - v
    else:
        return dneg(v)


# ---------------------------------------------------------------- cdf2rdf (float32)


@always_inline
def cr_value(r: Int, j: Int, base: Int, w: MutPointer[UInt32, MutAnyOrigin], w_step: Int, other: I32Ptr) -> UInt32:
    """Word j of row r of the stack of real block diagonal forms (base: the first row of its matrix): the real parts on the
    diagonal, the imaginary part of eigenvalue i at (i, its partner)."""
    if r - base == j:
        return w.unsafe_load(w_step * r)
    if w_step == 2 and Int(other.unsafe_load(r)) == j:
        return w.unsafe_load(2 * r + 1)
    return UInt32(0)


@always_inline
def cr_vector(r: Int, j: Int, base: Int, n: Int, v: F32Ptr, v_step: Int, other: I32Ptr) -> Float32:
    """Word j of row r of the stack of real vectors V u (base: the first row of its matrix), u's block of a pair [[i, 1],
    [-i, 1]] / 2: the pair's first column is (Im v_k - Im v_j) / 2, its second (Re v_j + Re v_k) / 2; a real eigenvalue's
    column is its real part."""
    var t = r * n + j
    var k = Int(other.unsafe_load(base + j))
    if k == j:
        return v.unsafe_load(v_step * t)
    var to = r * n + k
    if j > k:
        return tf_mul(Float32(0.5), tf_add(v.unsafe_load(v_step * t), v.unsafe_load(v_step * to)))
    if v_step == 2:
        return tf_mul(Float32(0.5), tf_sub(v.unsafe_load(2 * to + 1), v.unsafe_load(2 * t + 1)))
    return Float32(0.0)


# ---------------------------------------------------------------- the structure tests


@always_inline
def ss_parts[DT: Int]() -> Int:
    """The words of a number of dtype DT: two for a complex one."""
    return 2 if DT == FN_C64 or DT == FN_C128 else 1


@always_inline
def _mask[DT: Int]() -> UInt64:
    """The bits of a word of dtype DT that make it nonzero: a float's without its sign."""
    comptime if DT == FN_F64 or DT == FN_C128:
        return UInt64(0x7FFFFFFFFFFFFFFF)
    elif DT == FN_F32 or DT == FN_C64:
        return UInt64(0x7FFFFFFF)
    else:
        return UInt64(0xFFFFFFFFFFFFFFFF)


@always_inline
def ss_same[DT: Int](x: UInt64, y: UInt64) -> Bool:
    """x == y of two words of dtype DT (both zeros are equal, a NaN is equal to nothing), without the arithmetic that
    takes a float32 subnormal for a zero on some GPUs."""
    comptime if DT == FN_I32 or DT == FN_I64:
        return x == y
    else:
        comptime top = UInt64(0x7FF0000000000000) if DT == FN_F64 or DT == FN_C128 else UInt64(0x7F800000)
        if x == y:
            return (x & _mask[DT]()) <= top
        return ((x | y) & _mask[DT]()) == 0


@always_inline
def ss_number[DT: Int](x: UInt64) -> D64:
    """The float64 of a word of dtype DT."""
    comptime if DT == FN_F64 or DT == FN_C128:
        return x
    elif DT == FN_I64:
        comptime if is_apple_gpu():
            return sf64_from_i64(Int(bitcast[DType.int64](x)))
        else:
            return dw(Float64(bitcast[DType.int64](x)))
    elif DT == FN_I32:
        return dfrom_int(Int(bitcast[DType.int32](UInt32(x))))
    else:
        return dfrom_f32(bitcast[DType.float32](UInt32(x)))


@always_inline
def _ss_length(a: D64, b: D64) -> D64:
    """sqrt(a^2 + b^2) without overflow."""
    var w = dmax(dabs(a), dabs(b))
    if deq(w, D64_ZERO) or not deq(dsub(w, w), D64_ZERO):
        return w  # (0; an infinity or a NaN is its own length)
    var x = ddiv(a, w)
    var y = ddiv(b, w)
    return dmul(w, dsqrt(dadd(dmul(x, x), dmul(y, y))))


@always_inline
def ss_band_unit[DT: Int, T: DType](i: Int, a: MutPointer[Scalar[T], MutAnyOrigin], cols: Int, lows: I32Ptr,
                                    highs: I32Ptr):
    """Row i's largest i - j and j - i of an entry that is not zero (0: none)."""
    comptime width = ss_parts[DT]()
    var low = 0
    var high = 0
    for j in range(cols):
        var bits = a.unsafe_load(width * (i * cols + j)).cast[DType.uint64]()
        comptime if width == 2:
            bits |= a.unsafe_load(width * (i * cols + j) + 1).cast[DType.uint64]()
        if (bits & _mask[DT]()) != 0:
            low = max(low, i - j)
            high = max(high, j - i)
    lows.unsafe_store(i, Int32(low))
    highs.unsafe_store(i, Int32(high))


@always_inline
def ss_symmetric_unit[DT: Int, T: DType](i: Int, a: MutPointer[Scalar[T], MutAnyOrigin], n: Int, conjugate: Bool,
                                         close: Bool, atol: D64, rtol: D64, bad: I32Ptr):
    """bad[i] = 1 when an entry of row i differs from its mirror a_ji (its conjugate); close: when |a_ij - a_ji| > atol +
    rtol |a_ji|, numpy's allclose of the matrix and its transpose (both orders of a pair are tested)."""
    var wrong = Int32(0)
    for j in range(n):
        var same: Bool
        comptime if ss_parts[DT]() == 2:
            var x = a.unsafe_load(2 * (i * n + j)).cast[DType.uint64]()
            var y = a.unsafe_load(2 * (j * n + i)).cast[DType.uint64]()
            var u = a.unsafe_load(2 * (i * n + j) + 1).cast[DType.uint64]()
            var v = a.unsafe_load(2 * (j * n + i) + 1).cast[DType.uint64]()
            if conjugate:
                v ^= UInt64(0x8000000000000000) if DT == FN_C128 else UInt64(0x80000000)
            same = ss_same[DT](x, y) and ss_same[DT](u, v)
            if close and not same:
                var yy = ss_number[DT](y)
                var vv = ss_number[DT](v)
                var gap = _ss_length(dsub(ss_number[DT](x), yy), dsub(ss_number[DT](u), vv))
                same = dle(gap, dadd(atol, dmul(rtol, _ss_length(yy, vv))))
        else:
            var x = a.unsafe_load(i * n + j).cast[DType.uint64]()
            var y = a.unsafe_load(j * n + i).cast[DType.uint64]()
            same = ss_same[DT](x, y)
            if close and not same:
                var yy = ss_number[DT](y)
                same = dle(dabs(dsub(ss_number[DT](x), yy)), dadd(atol, dmul(rtol, dabs(yy))))
        if not same:
            wrong = Int32(1)
            break
    bad.unsafe_store(i, wrong)


# ---------------------------------------------------------------- the passes of a QR update

comptime SU_RESIZE = 0  # b = a without some of its rows and columns, zeros past it
comptime SU_OPEN = 1  # b = a with a row and a column of zeros opened
comptime SU_PUT_COLUMN = 2  # column p1 of a = b
comptime SU_PUT_ROW = 3  # row p1 of a = b
comptime SU_ADD_ROW = 4  # row 0 of a += c[0] b
comptime SU_DOT_PART = 5  # a chunk of rows' share of a^T b
comptime SU_DOT_FOLD = 6  # the chunks' sums, into b and added to c
comptime SU_LESS = 7  # b -= a c
comptime SU_SQUARE_PART = 8  # a chunk's sum of a's squares
comptime SU_LENGTH = 9  # b[p1] = the root of the chunks' sum
comptime SU_REST = 10  # a[1], the length of what is left of a vector of length a[0], 0 when it is rounding alone
comptime SU_SCALE = 11  # b over a[1] (0 for 0)
comptime SU_PUT_SIZE = 12  # b[p0] = a[1]
comptime SU_UNIT = 13  # a = the unit vector p0
comptime SU_OUTSIDE = 14  # a[2] = 1 where the new column is outside Q's span, p0 its coefficients in c, b[0] rcond
comptime SU_SIGN = 15  # c = whether R's diagonal is negative
comptime SU_FINISH_R = 16  # b = a, zeros below the diagonal, the rows of a negative diagonal turned
comptime SU_FINISH_Q = 17  # b = a, those columns turned
comptime SU_LINE_IN = 18  # line i of a solve's work: right-hand side i of b's stack
comptime SU_BAND_IN = 19  # the banded matrix below its l rows of fill

#: rows a thread of a dot product takes (the chunks are folded in order)
comptime SU_CHUNK = 256


@always_inline
def su_chunks(rows: Int) -> Int:
    return max((rows + SU_CHUNK - 1) // SU_CHUNK, 1)


@always_inline
def su_unit[OP: Int](i: Int, j: Int, a: StPtr, b: StPtr, c: StPtr, mp: I32Ptr, p0: Int, p1: Int, p2: Int, p3: Int,
                     p4: Int, p5: Int, p6: Int):
    """Unit (i, j) of one pass; the parameters are the pass's (below)."""
    comptime if OP == SU_RESIZE:
        # p0 x p1 a, p2 columns of b; without the p4 rows from p3 and the p6 columns from p5
        var r = i if i < p3 else i + p4
        var s = j if j < p5 else j + p6
        b.unsafe_store(i * p2 + j, a.unsafe_load(r * p1 + s) if r < p0 and s < p1 else D64_ZERO)
    elif OP == SU_OPEN:
        # p0 x p1 a, p2 columns of b; the opened row p3 and column p4
        var r = i if i < p3 else i - 1
        var s = j if j < p4 else j - 1
        var inside = i != p3 and j != p4 and r < p0 and s < p1
        b.unsafe_store(i * p2 + j, a.unsafe_load(r * p1 + s) if inside else D64_ZERO)
    elif OP == SU_PUT_COLUMN:
        a.unsafe_store(i * p0 + p1, b.unsafe_load(i))
    elif OP == SU_PUT_ROW:
        a.unsafe_store(p1 * p0 + i, b.unsafe_load(i))
    elif OP == SU_ADD_ROW:
        a.unsafe_store(i, dadd(a.unsafe_load(i), dmul(c.unsafe_load(0), b.unsafe_load(i))))
    elif OP == SU_DOT_PART:
        var s = D64_ZERO
        for r in range(i * SU_CHUNK, min((i + 1) * SU_CHUNK, p0)):
            s = dadd(s, dmul(a.unsafe_load(r * p1 + j), b.unsafe_load(r)))
        c.unsafe_store(i * p1 + j, s)
    elif OP == SU_DOT_FOLD:
        var s = D64_ZERO
        for r in range(p0):
            s = dadd(s, a.unsafe_load(r * p1 + i))
        b.unsafe_store(i, s)
        c.unsafe_store(i, dadd(c.unsafe_load(i), s))
    elif OP == SU_LESS:
        var s = b.unsafe_load(i)
        for k in range(p1):
            s = dsub(s, dmul(a.unsafe_load(i * p1 + k), c.unsafe_load(k)))
        b.unsafe_store(i, s)
    elif OP == SU_SQUARE_PART:
        var s = D64_ZERO
        for r in range(i * SU_CHUNK, min((i + 1) * SU_CHUNK, p0)):
            var v = a.unsafe_load(r)
            s = dadd(s, dmul(v, v))
        b.unsafe_store(i, s)
    elif OP == SU_LENGTH:
        var s = D64_ZERO
        for r in range(p0):
            s = dadd(s, a.unsafe_load(r))
        b.unsafe_store(p1, dsqrt(s))
    elif OP == SU_REST:
        if dle(a.unsafe_load(1), dmul(a.unsafe_load(0), dmul(dfrom_int(p0), ST_EPS))):
            a.unsafe_store(1, D64_ZERO)
    elif OP == SU_SCALE:
        var size = a.unsafe_load(1)
        b.unsafe_store(i, D64_ZERO if deq(size, D64_ZERO) else ddiv(b.unsafe_load(i), size))
    elif OP == SU_PUT_SIZE:
        b.unsafe_store(p0, a.unsafe_load(1))
    elif OP == SU_UNIT:
        a.unsafe_store(i, D64_ONE if i == p0 else D64_ZERO)
    elif OP == SU_OUTSIDE:
        var size = a.unsafe_load(1)
        var whole = dmul(size, size)
        for k in range(p0):
            whole = dadd(whole, dmul(c.unsafe_load(k), c.unsafe_load(k)))
        a.unsafe_store(2, D64_ONE if dgt(size, dmul(b.unsafe_load(0), dsqrt(whole))) else D64_ZERO)
    elif OP == SU_SIGN:
        c.unsafe_store(i, D64_ONE if dlt(a.unsafe_load(i * p0 + i), D64_ZERO) else D64_ZERO)
    elif OP == SU_FINISH_R:
        var v = D64_ZERO
        if j >= i:
            v = a.unsafe_load(i * p1 + j)
            if i < p0 and c.unsafe_load(i) != D64_ZERO:
                v = dneg(v)
        b.unsafe_store(i * p1 + j, v)
    elif OP == SU_FINISH_Q:
        var v = a.unsafe_load(i * p1 + j)
        if j < p0 and c.unsafe_load(j) != D64_ZERO:
            v = dneg(v)
        b.unsafe_store(i * p1 + j, v)
    elif OP == SU_LINE_IN:
        # p0 the order n, p1 the right-hand sides of a system, p2 the words between two lines
        var item = i // p1
        a.unsafe_store(i * p2 + j, b.unsafe_load((Int(mp.unsafe_load(item)) * p0 + j) * p1 + i - item * p1))
    else:
        # p0 the order n, p1 l, p2 the rows kept of a system, p3 the rows given
        var s = i // p2
        var q = i - s * p2
        b.unsafe_store(i * p0 + j, D64_ZERO if q < p1 else a.unsafe_load((s * p3 + q - p1) * p0 + j))


# ---------------------------------------------------------------- the team steps

comptime TM_BAND_LU = 0  # a: the systems; st: ST_BAND + n words a system. p0 n, p1 l, p2 u, p3 the rows kept
comptime TM_BAND_CHOLESKY = 1  # the same words. p0 n, p1 lower, p2 u, p3 the rows kept (u + 1)
comptime TM_LU_SOLVE = 2  # a, st: the factors; b: one line of n words a right-hand side, mp[line] its system
comptime TM_CHOLESKY_SOLVE = 3
comptime TM_LEVINSON = 4  # a: the first columns, b: the first rows, c: the lines; mp: two words a line. p0 n
comptime TM_TURN_W = 5  # a: Q (p0 x p1), b: R (p2 x p3), c: w, d: the rotation. w becomes a multiple of e1
comptime TM_TURN_ROW = 6  # row p4 of Q becomes a multiple of e1
comptime TM_RESTORE = 7  # R with p5 entries below the diagonal of the columns from p4 becomes upper trapezoidal
comptime TM_TURN_NEW = 8  # the last row of R is taken into the ones above it
comptime TM_TURN_COLUMN = 9  # the entries of column p4 below row p4 are taken out, from the bottom
comptime TM_FULL_LU = 10  # TM_BAND_LU of full systems, each its n x n words row by row: p1 = p2 = n - 1, p3 = n
comptime TM_FULL_SOLVE = 11  # TM_LU_SOLVE over them

#: a system's state words before its pivots: the failed step (0: none), the last column an exchange has reached
comptime ST_FAILED = 0
comptime ST_LAST = 1
comptime ST_BAND = 2

#: Levinson's sums: LV_LANES runs of consecutive terms, folded in order; a line's words are x's right-hand side (n), x,
#: g, h (n each), then the runs of the five sums, then the step's scalars
comptime LV_LANES = 64
comptime LV_SCALARS = 4


@always_inline
def lv_words(n: Int) -> Int:
    return 4 * n + 5 * LV_LANES + LV_SCALARS


@always_inline
def tm_phases[OP: Int]() -> Int:
    comptime if OP == TM_LEVINSON:
        return 6
    else:
        return 2


@always_inline
def tm_steps[OP: Int](p0: Int, p1: Int, p2: Int, p3: Int, p4: Int, p5: Int) -> Int:
    comptime if OP == TM_LU_SOLVE or OP == TM_CHOLESKY_SOLVE or OP == TM_FULL_SOLVE:
        return 2 * p0
    elif OP == TM_TURN_W or OP == TM_TURN_ROW:
        return p1 - 1
    elif OP == TM_RESTORE:
        return max(min(p2 - 1, p3) - p4, 0) * p5
    elif OP == TM_TURN_NEW:
        return min(p2 - 1, p3)
    elif OP == TM_TURN_COLUMN:
        return max(p2 - 1 - p4, 0)
    else:
        return p0


@always_inline
def _low(n: Int, u: Int, lower: Bool, i: Int, j: Int) -> Int:
    """Where the entry (i, j), i >= j, of the lower factor is kept: below the diagonal (lower), or as (j, i) of the upper
    one."""
    return (i - j) * n + j if lower else (u - (i - j)) * n + i


@always_inline
def tm_turn[OP: Int](s: Int, p1: Int, p2: Int, p3: Int, p4: Int, p5: Int) -> SIMD[DType.int64, 4]:
    """Step s's rotation: the lines x and y (columns of Q, rows of R), R's first column it reaches, and 1 (0: the step has
    none)."""
    var x = p1 - 2 - s
    var y = x + 1
    var first = x
    var live = 1
    comptime if OP == TM_RESTORE:
        var step = s // p5
        first = p4 + step
        y = min(first + p5, p2 - 1) - (s - step * p5)
        x = y - 1
        live = 1 if y > first else 0
    elif OP == TM_TURN_NEW:
        x = s
        y = p2 - 1
        first = s
    elif OP == TM_TURN_COLUMN:
        y = p2 - 1 - s
        x = y - 1
        first = p4
    return SIMD[DType.int64, 4](Int64(x), Int64(y), Int64(first), Int64(live))


@always_inline
def tm_count[OP: Int, PHASE: Int](s: Int, line: Int, st: I32Ptr, d: StPtr, p0: Int, p1: Int, p2: Int, p3: Int, p4: Int,
                                  p5: Int) -> Int:
    """The units of a phase of step s (read after the phases before it are done)."""
    comptime if OP == TM_BAND_LU or OP == TM_BAND_CHOLESKY or OP == TM_FULL_LU:
        if st.unsafe_load(line * (ST_BAND + p0) + ST_FAILED) != Int32(0):
            return 0
        comptime if PHASE == 0:
            return 1
        elif OP == TM_BAND_LU or OP == TM_FULL_LU:
            return min(p1, p0 - 1 - s)
        else:
            return min(p2, p0 - 1 - s)
    elif OP == TM_LU_SOLVE or OP == TM_FULL_SOLVE:
        comptime if PHASE == 0:
            return 1
        else:
            return min(p1, p0 - 1 - s) if s < p0 else min(p1 + p2, 2 * p0 - 1 - s)
    elif OP == TM_CHOLESKY_SOLVE:
        comptime if PHASE == 0:
            return 1
        else:
            return min(p2, p0 - 1 - s) if s < p0 else min(p2, 2 * p0 - 1 - s)
    elif OP == TM_LEVINSON:
        if st.unsafe_load(line) != Int32(0):
            return 0
        if s == 0:
            return 1 if PHASE == 1 else 0
        comptime if PHASE == 0:
            return LV_LANES
        elif PHASE == 1:
            return 1
        elif PHASE == 2:
            return s
        else:
            if s == p0 - 1:
                return 0
            comptime if PHASE == 3:
                return LV_LANES
            elif PHASE == 4:
                return 1
            else:
                return (s + 1) // 2
    else:
        comptime if PHASE == 0:
            return 1
        else:
            if deq(d.unsafe_load(1), D64_ZERO):
                return 0  # (nothing to turn)
            return max(p3 - Int(tm_turn[OP](s, p1, p2, p3, p4, p5)[2]), 0) + p0


@always_inline
def tm_where[OP: Int](s: Int, line: Int, mp: I32Ptr, p0: Int, p1: Int, p2: Int, p3: Int, p4: Int,
                      p5: Int) -> SIMD[DType.int64, 4]:
    """What the units of every phase of step s of a line look up alike, found once by the caller: a rotation's lines
    (`tm_turn`), a substitution's system, a recursion's first column and first row."""
    comptime if OP == TM_BAND_LU or OP == TM_BAND_CHOLESKY or OP == TM_FULL_LU:
        return SIMD[DType.int64, 4](Int64(0), Int64(0), Int64(0), Int64(0))
    elif OP == TM_LU_SOLVE or OP == TM_CHOLESKY_SOLVE or OP == TM_FULL_SOLVE:
        return SIMD[DType.int64, 4](Int64(Int(mp.unsafe_load(line))), Int64(0), Int64(0), Int64(0))
    elif OP == TM_LEVINSON:
        return SIMD[DType.int64, 4](Int64(Int(mp.unsafe_load(2 * line))), Int64(Int(mp.unsafe_load(2 * line + 1))),
                                    Int64(0), Int64(0))
    else:
        return tm_turn[OP](s, p1, p2, p3, p4, p5)


@always_inline
def tm_words[OP: Int, PHASE: Int](s: Int, line: Int, b: StPtr, c: StPtr, d: StPtr, p0: Int) -> SIMD[DType.uint64, 2]:
    """The words the units of a phase all read and none writes, read once by the caller after the phases before it: a
    rotation's cosine and sine, a substitution's solved word, a recursion's scalars (zeros where there are none)."""
    comptime if (OP == TM_LU_SOLVE or OP == TM_CHOLESKY_SOLVE or OP == TM_FULL_SOLVE) and PHASE == 1:
        return SIMD[DType.uint64, 2]((b.unsafe_offset(line * p0)).unsafe_load(s if s < p0 else 2 * p0 - 1 - s), UInt64(0))
    elif OP == TM_LEVINSON and (PHASE == 2 or PHASE == 5):
        var scalars = c.unsafe_offset(line * lv_words(p0) + 4 * p0 + 5 * LV_LANES)
        comptime at = 0 if PHASE == 2 else 2
        return SIMD[DType.uint64, 2](scalars.unsafe_load(at), scalars.unsafe_load(at + 1))
    elif OP >= TM_TURN_W and OP <= TM_TURN_COLUMN and PHASE == 1:
        return SIMD[DType.uint64, 2](d.unsafe_load(0), d.unsafe_load(1))
    else:
        return SIMD[DType.uint64, 2](UInt64(0), UInt64(0))


@always_inline
def tm_unit[OP: Int, PHASE: Int](t: Int, s: Int, line: Int, place: SIMD[DType.int64, 4], words: SIMD[DType.uint64, 2],
                                 a: StPtr, b: StPtr, c: StPtr, d: StPtr, st: I32Ptr, p0: Int, p1: Int, p2: Int, p3: Int,
                                 p4: Int, p5: Int):
    """Unit t of a phase of step s of a line; place and words: `tm_where` and `tm_words`."""
    comptime if OP == TM_BAND_LU or OP == TM_FULL_LU:
        _band_lu[PHASE, OP == TM_FULL_LU](t, s, a.unsafe_offset(line * p3 * p0), st.unsafe_offset(line * (ST_BAND + p0)), p0, p1, p2)
    elif OP == TM_BAND_CHOLESKY:
        _band_cholesky[PHASE](t, s, a.unsafe_offset(line * p3 * p0), st.unsafe_offset(line * (ST_BAND + p0)), p0, p2, p1 != 0)
    elif OP == TM_LU_SOLVE or OP == TM_FULL_SOLVE:
        var system = Int(place[0])
        _lu_solve[PHASE, OP == TM_FULL_SOLVE](t, s, a.unsafe_offset(system * p3 * p0), b.unsafe_offset(line * p0),
                                              st.unsafe_offset(system * (ST_BAND + p0)).unsafe_offset(ST_BAND), p0, p1, p2, words[0])
    elif OP == TM_CHOLESKY_SOLVE:
        _cholesky_solve[PHASE](t, s, a.unsafe_offset(Int(place[0]) * p3 * p0), b.unsafe_offset(line * p0), p0, p2, p1 != 0, words[0])
    elif OP == TM_LEVINSON:
        _levinson[PHASE](t, s, a.unsafe_offset(Int(place[0]) * p0), b.unsafe_offset(Int(place[1]) * p0), c.unsafe_offset(line * lv_words(p0)), st.unsafe_offset(line), p0,
                         words[0], words[1])
    else:
        _turn_unit[OP, PHASE](t, place, words[0], words[1], a, b, c, d, p1, p3, p4)


@always_inline
def _lu_at[FULL: Bool](kv: Int, n: Int, i: Int, j: Int) -> Int:
    """Where entry (i, j) of a system of order n is kept: row by row (FULL), or in the band's rows (kv = l + u)."""
    comptime if FULL:
        return i * n + j
    else:
        return (kv + i - j) * n + j


@always_inline
def _band_lu[PHASE: Int, FULL: Bool = False](t: Int, j: Int, w: StPtr, st: I32Ptr, n: Int, l: Int, u: Int):
    """A = P L U in place: A(i, j) at w[(l + u + i - j) n + j], 2 l + u + 1 rows of n words (the first l rows, the fill,
    are zeros before); FULL: at w[i n + j], l = u = n - 1. Column j: the pivot and the exchange, then one unit per row
    below it."""
    var kv = l + u
    comptime if PHASE == 0:
        var p = 0
        var most = dabs(w.unsafe_load(_lu_at[FULL](kv, n, j, j)))
        for i in range(1, min(l, n - 1 - j) + 1):
            var v = dabs(w.unsafe_load(_lu_at[FULL](kv, n, j + i, j)))
            if dgt(v, most):
                most = v
                p = i
        st.unsafe_store(ST_BAND + j, Int32(j + p))
        if deq(most, D64_ZERO):
            st.unsafe_store(ST_FAILED, Int32(j + 1))
            return
        var last = max(Int(st.unsafe_load(ST_LAST)), min(j + u + p, n - 1))
        st.unsafe_store(ST_LAST, Int32(last))
        if p != 0:
            for k in range(j, last + 1):
                var one = _lu_at[FULL](kv, n, j, k)
                var two = one + p * n
                var held = w.unsafe_load(one)
                w.unsafe_store(one, w.unsafe_load(two))
                w.unsafe_store(two, held)
    else:
        var i = t + 1
        var own = _lu_at[FULL](kv, n, j + i, j)
        var f = ddiv(w.unsafe_load(own), w.unsafe_load(_lu_at[FULL](kv, n, j, j)))
        w.unsafe_store(own, f)
        if deq(f, D64_ZERO):
            return
        for k in range(j + 1, Int(st.unsafe_load(ST_LAST)) + 1):
            var at = _lu_at[FULL](kv, n, j + i, k)
            w.unsafe_store(at, trsm_term_d64(f, w.unsafe_load(_lu_at[FULL](kv, n, j, k)), w.unsafe_load(at)))


@always_inline
def _lu_solve[PHASE: Int, FULL: Bool = False](t: Int, s: Int, w: StPtr, x: StPtr, piv: I32Ptr, n: Int, l: Int,
                                              u: Int, own: D64):
    """x (n words) becomes A^-1 x from `_band_lu`'s words: the steps 0 .. n - 1 with L, then n .. 2 n - 1 with U. own: the
    step's solved word of x (phase 1)."""
    var kv = l + u
    if s < n:
        comptime if PHASE == 0:
            var p = Int(piv.unsafe_load(s))
            if p != s:
                var held = x.unsafe_load(s)
                x.unsafe_store(s, x.unsafe_load(p))
                x.unsafe_store(p, held)
        else:
            var i = t + 1
            x.unsafe_store(s + i, trsm_term_d64(w.unsafe_load(_lu_at[FULL](kv, n, s + i, s)), own, x.unsafe_load(s + i)))
        return
    var j = 2 * n - 1 - s
    comptime if PHASE == 0:
        x.unsafe_store(j, ddiv(x.unsafe_load(j), w.unsafe_load(_lu_at[FULL](kv, n, j, j))))
    else:
        var i = j - 1 - t
        x.unsafe_store(i, trsm_term_d64(w.unsafe_load(_lu_at[FULL](kv, n, i, j)), own, x.unsafe_load(i)))


@always_inline
def _band_cholesky[PHASE: Int](t: Int, j: Int, w: StPtr, st: I32Ptr, n: Int, u: Int, lower: Bool):
    """The Cholesky factor of a banded matrix in place, in its own form (u + 1 rows of n words). Column j: the root and the
    column, then one unit per column to its right."""
    var end = min(j + u, n - 1)
    comptime if PHASE == 0:
        var v = w.unsafe_load(_low(n, u, lower, j, j))
        if not dgt(v, D64_ZERO):
            st.unsafe_store(ST_FAILED, Int32(j + 1))
            return
        v = dsqrt(v)
        w.unsafe_store(_low(n, u, lower, j, j), v)
        for i in range(j + 1, end + 1):
            var at = _low(n, u, lower, i, j)
            w.unsafe_store(at, ddiv(w.unsafe_load(at), v))
    else:
        var k = j + 1 + t
        var f = w.unsafe_load(_low(n, u, lower, k, j))
        for i in range(k, end + 1):
            var at = _low(n, u, lower, i, k)
            w.unsafe_store(at, trsm_term_d64(w.unsafe_load(_low(n, u, lower, i, j)), f, w.unsafe_load(at)))


@always_inline
def _cholesky_solve[PHASE: Int](t: Int, s: Int, w: StPtr, x: StPtr, n: Int, u: Int, lower: Bool, own: D64):
    """x (n words) becomes (L L^T)^-1 x from `_band_cholesky`'s words. own: the step's solved word of x (phase 1)."""
    var j = s if s < n else 2 * n - 1 - s
    comptime if PHASE == 0:
        x.unsafe_store(j, ddiv(x.unsafe_load(j), w.unsafe_load(_low(n, u, lower, j, j))))
    else:
        if s < n:
            var i = j + 1 + t
            x.unsafe_store(i, trsm_term_d64(w.unsafe_load(_low(n, u, lower, i, j)), own, x.unsafe_load(i)))
        else:
            var i = j - 1 - t
            x.unsafe_store(i, trsm_term_d64(w.unsafe_load(_low(n, u, lower, j, i)), own, x.unsafe_load(i)))


@always_inline
def _levinson[PHASE: Int](t: Int, m: Int, c: StPtr, r: StPtr, y: StPtr, st: I32Ptr, n: Int, first: D64, second: D64):
    """T x = b for the Toeplitz matrix of first column c and first row r (r[0] unread): step m makes the solution of
    order m + 1 from the one of order m. g and h solve the leading systems with the reversed next row and column as
    right-hand sides. y: the line's words (`lv_words`); first, second: the scalars of phases 2 and 5 (`tm_words`). A
    leading minor that is exactly singular fails the line."""
    var x = y.unsafe_offset(n)
    var g = x.unsafe_offset(n)
    var h = g.unsafe_offset(n)
    var sums = h.unsafe_offset(n)
    var scalars = sums.unsafe_offset(5 * LV_LANES)
    comptime if PHASE == 0 or PHASE == 3:
        # lane t: the terms from t chunk on
        var chunk = (m + LV_LANES - 1) // LV_LANES
        var one = D64_ZERO
        var two = D64_ZERO
        var three = D64_ZERO
        for j in range(t * chunk, min((t + 1) * chunk, m)):
            comptime if PHASE == 0:
                one = dadd(one, dmul(c.unsafe_load(m - j), x.unsafe_load(j)))
                two = dadd(two, dmul(c.unsafe_load(m - j), g.unsafe_load(m - j - 1)))
            else:
                one = dadd(one, dmul(r.unsafe_load(m - j), g.unsafe_load(j)))
                two = dadd(two, dmul(c.unsafe_load(m - j), h.unsafe_load(j)))
                three = dadd(three, dmul(r.unsafe_load(m - j), h.unsafe_load(m - j - 1)))
        comptime base = 0 if PHASE == 0 else 2 * LV_LANES
        sums.unsafe_store(base + t, one)
        sums.unsafe_store(base + LV_LANES + t, two)
        comptime if PHASE == 3:
            sums.unsafe_store(base + 2 * LV_LANES + t, three)
    elif PHASE == 1:
        var d = c.unsafe_load(0)
        if m == 0:
            if deq(d, D64_ZERO):
                st.unsafe_store(0, Int32(1))
                return
            x.unsafe_store(0, ddiv(y.unsafe_load(0), d))
            if n > 1:
                g.unsafe_store(0, ddiv(r.unsafe_load(1), d))
                h.unsafe_store(0, ddiv(c.unsafe_load(1), d))
            return
        var num = dneg(y.unsafe_load(m))
        var den = dneg(d)
        for k in range(LV_LANES):
            num = dadd(num, sums.unsafe_load(k))
            den = dadd(den, sums.unsafe_load(LV_LANES + k))
        if deq(den, D64_ZERO):
            st.unsafe_store(0, Int32(1))
            return
        var v = ddiv(num, den)
        x.unsafe_store(m, v)
        scalars.unsafe_store(0, v)
        scalars.unsafe_store(1, den)
    elif PHASE == 2:
        x.unsafe_store(t, dsub(x.unsafe_load(t), dmul(first, g.unsafe_load(m - t - 1))))
    elif PHASE == 4:
        var gn = dneg(r.unsafe_load(m + 1))
        var hn = dneg(c.unsafe_load(m + 1))
        var gd = dneg(c.unsafe_load(0))
        for k in range(LV_LANES):
            gn = dadd(gn, sums.unsafe_load(2 * LV_LANES + k))
            hn = dadd(hn, sums.unsafe_load(3 * LV_LANES + k))
            gd = dadd(gd, sums.unsafe_load(4 * LV_LANES + k))
        if deq(gd, D64_ZERO):
            st.unsafe_store(0, Int32(1))
            return
        var g1 = ddiv(gn, gd)
        var h1 = ddiv(hn, scalars.unsafe_load(1))
        g.unsafe_store(m, g1)
        h.unsafe_store(m, h1)
        scalars.unsafe_store(2, g1)
        scalars.unsafe_store(3, h1)
    else:
        var k = m - 1 - t
        var gj = g.unsafe_load(t)
        var gk = g.unsafe_load(k)
        var hj = h.unsafe_load(t)
        var hk = h.unsafe_load(k)
        g.unsafe_store(t, dsub(gj, dmul(first, hk)))
        g.unsafe_store(k, dsub(gk, dmul(first, hj)))
        h.unsafe_store(t, dsub(hj, dmul(second, gk)))
        h.unsafe_store(k, dsub(hk, dmul(second, gj)))


@always_inline
def st_rotation(u: D64, v: D64, mut cosine: D64, mut sine: D64) -> D64:
    """The rotation that takes (u, v), v not 0, to (r, 0): r > 0, answered, cosine u / r and sine v / r (scaled by the
    larger, so no square leaves the doubles)."""
    var w = dmax(dabs(u), dabs(v))
    var uw = ddiv(u, w)
    var vw = ddiv(v, w)
    var r = dmul(w, dsqrt(dadd(dmul(uw, uw), dmul(vw, vw))))
    cosine = ddiv(u, r)
    sine = ddiv(v, r)
    return r


@always_inline
def _turn_unit[OP: Int, PHASE: Int](t: Int, turn: SIMD[DType.int64, 4], cosine: D64, sine: D64, a: StPtr, b: StPtr,
                                    c: StPtr, d: StPtr, p1: Int, p3: Int, p4: Int):
    """One rotation (`tm_turn`'s lines): the lead finds (cos, sin) that take the second of two words to 0, then one unit
    per column of R from the first on and one per row of Q turn the two lines together, so Q R is unchanged."""
    var x = Int(turn[0])
    var y = Int(turn[1])
    var first = Int(turn[2])
    comptime if PHASE == 0:
        d.unsafe_store(1, D64_ZERO)
        if turn[3] == Int64(0):
            return
        var u: D64
        var v: D64
        comptime if OP == TM_TURN_W:
            u = c.unsafe_load(x)
            v = c.unsafe_load(y)
        elif OP == TM_TURN_ROW:
            u = a.unsafe_load(p4 * p1 + x)
            v = a.unsafe_load(p4 * p1 + y)
        else:
            u = b.unsafe_load(x * p3 + first)
            v = b.unsafe_load(y * p3 + first)
        if deq(v, D64_ZERO):
            return
        var cos_word = D64_ZERO
        var sin_word = D64_ZERO
        var r = st_rotation(u, v, cos_word, sin_word)
        d.unsafe_store(0, cos_word)
        d.unsafe_store(1, sin_word)
        comptime if OP == TM_TURN_W:
            c.unsafe_store(x, r)
            c.unsafe_store(y, D64_ZERO)
    else:
        var wide = max(p3 - first, 0)
        if t < wide:
            var u = b.unsafe_load(x * p3 + first + t)
            var v = b.unsafe_load(y * p3 + first + t)
            b.unsafe_store(x * p3 + first + t, dadd(dmul(cosine, u), dmul(sine, v)))
            var under = dsub(dmul(cosine, v), dmul(sine, u))
            comptime if OP != TM_TURN_W and OP != TM_TURN_ROW:
                if t == 0:
                    under = D64_ZERO
            b.unsafe_store(y * p3 + first + t, under)
            return
        var row = (t - wide) * p1
        var u = a.unsafe_load(row + x)
        var v = a.unsafe_load(row + y)
        a.unsafe_store(row + x, dadd(dmul(cosine, u), dmul(sine, v)))
        var under = dsub(dmul(cosine, v), dmul(sine, u))
        comptime if OP == TM_TURN_ROW:
            if t - wide == p4:
                under = D64_ZERO
        a.unsafe_store(row + y, under)
