# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Sobol and Halton sequences with pinned scrambling (lane nf-randstreams, 2026-12-01; contract:
randstreams/INTERFACE.md).

INTEGER POINTS. A point is integer words until its last step: Sobol xors 32-bit direction words, Halton forms the
integer radical inverse `N` over `b^K` and divides once, exactly, in 64-bit integers. The float32 value is a 24-bit
integer times 2^-24 (exact). So no rounding happens anywhere and every column returns the same words; nothing here
needs a pinned float operation. A fill of 64-bit words (integrate.qmc_quad's sample; W uint64) holds the float64 of the
same integers: a Sobol word times 2^-32, exact, and N / b^K rounded once by core/d64_words.mojo's division.

POINT i IS A PURE FUNCTION OF i: Sobol in Gray-code order (`g = i ^ (i >> 1)`, the order of Joe and Kuo's
reference code and of scipy), Halton digit by digit. A fill of any slice equals those elements of the whole
sequence; `fast_forward` is an offset.

THE TABLE (`QmcTable`) is built once per sequence object, on the host: the Sobol direction words (scrambled once by
the linear matrix scramble) and shifts, or the Halton bases, digit counts and digit-scramble pairs. The device fill
uploads it once per call; every point reads it.

SCRAMBLING, pinned (the family's hazard rows: none of it is a floating decision):
  * Sobol: Matousek's linear matrix scramble (a random lower unit-triangular 32 x 32 bit matrix per dimension,
    applied to the direction words) plus a random digital shift per dimension: scipy's `scramble=True` method.
    Row b of dimension j's matrix is u32 draw `j * 33 + b` of stream `rs_stream(seed, RS_TAG_SOBOL)` masked to the
    bits above the diagonal, the shift is draw `j * 33 + 32`.
  * Halton: a random linear digit scramble `digit' = (a * digit + c) mod b` per (dimension j, digit position k),
    `a` in [1, b - 1] = integer draw `2 (j * 40 + k)`, `c` in [0, b - 1] = integer draw `2 (j * 40 + k) + 1` of
    stream `rs_stream(seed, RS_TAG_HALTON)` (Lemire's integers, randstreams/stream.mojo). scipy scrambles with
    random digit permutations: the distribution of the scrambled set is comparable, the words are not.

THE SOBOL TABLE: dimension 1 is van der Corput (every m = 1); dimensions 2..37 are every primitive polynomial up to
degree 7 with Joe and Kuo's `new-joe-kuo-6.21201` initial numbers m_1..m_s (S. Joe and F. Y. Kuo, "Constructing
Sobol sequences with better two-dimensional projections", SIAM J. Sci. Comput. 30, 2008), transcribed below. Every
m_k is odd and below 2^k (checked by `sobol_table`), so the sequence is a Sobol sequence whatever the transcription.
Dimensions 38..21201 (lane w788) are the same list's further rows, a data file of the package that the first engine to
need one reads, once per process (randstreams/sobol_numbers.mojo); the recurrence is the same body.
MORE THAN 32 BITS (SciPy's `bits` up to 64; lane w788): a wide table of 53 binary digits, what a float64 holds, in a kernel
of its own, chosen once per call by the table's length; the 32-bit body and its callers do what they did.
No module state.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from std.bit import pop_count
from std.memory import bitcast
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.d64_words import ddiv, dfrom_int, dmul, dto_f32
from randstreams.sobol_file import SOBOL_FILE_DIMS
from randstreams.sobol_numbers import sobol_numbers
from randstreams.stream import RandStream, rs_stream, rs_u32_at, rs_unit, rs_integer_at, rs_permutation_at

comptime RS_TAG_SOBOL: UInt64 = 0x50B0100000000001
#: the digits past the 32nd of a wide Sobol table: SOBOL_LOW_DRAWS u32 draws a dimension, two a row and the shift's
comptime RS_TAG_SOBOL_LOW: UInt64 = 0x50B0100000000002
comptime SOBOL_LOW_DRAWS = 2 * (SOBOL_WIDE_BITS - 32) + 1
comptime RS_TAG_HALTON: UInt64 = 0x4A17000000000001
comptime SOBOL_MAX_DIM = SOBOL_FILE_DIMS
#: the dimensions whose numbers are compiled in (`_sobol_rows`); the packaged file has those past them
comptime SOBOL_KEPT_DIM = 37
comptime SOBOL_BITS = 32
#: the binary digits of a table of more than 32 bits: a float64's
comptime SOBOL_WIDE_BITS = 53
comptime HALTON_MAX_DIM = 10000
comptime HALTON_MAX_DIGITS = 40
comptime HALTON_STRIDE = 2 + 2 * HALTON_MAX_DIGITS
#: Halton's integer inverse stays below 2^40 so that N * 2^24 fits in 64 bits
comptime HALTON_SPAN: UInt64 = UInt64(1) << 40

comptime QMC_SOBOL = 1
comptime QMC_HALTON = 2

comptime QmcWP = MutPointer[UInt32, MutAnyOrigin]
comptime QmcF32P = MutPointer[Float32, MutAnyOrigin]

comptime QMC_TPB = 256
comptime QMC_TWO_POW_M24_BITS: UInt32 = 0x33800000
comptime QMC_TWO_POW_M32_BITS64: UInt64 = 0x3DF0000000000000  # 2^-32, a float64's word
comptime QMC_TWO_POW_M53_BITS64: UInt64 = 0x3CA0000000000000  # 2^-53


struct QmcTable(Movable):
    """One sequence's table (module note)."""
    var kind: Int
    var d: Int
    var words: List[UInt32]
    var limit: UInt64

    def __init__(out self, kind: Int, d: Int, var words: List[UInt32], limit: UInt64):
        self.kind = kind
        self.d = d
        self.words = words^
        self.limit = limit


# ---------------------------------------------------------------- the Sobol initial numbers


def _sobol_rows() -> List[Int]:
    """Dimensions 2..37 as (s, a, m_1 .. m_s), flat (Joe-Kuo new-joe-kuo-6.21201)."""
    var r: List[Int] = [
        1, 0, 1,
        2, 1, 1, 3,
        3, 1, 1, 3, 1,
        3, 2, 1, 1, 1,
        4, 1, 1, 1, 3, 3,
        4, 4, 1, 3, 5, 13,
        5, 2, 1, 1, 5, 5, 17,
        5, 4, 1, 1, 5, 5, 5,
        5, 7, 1, 1, 7, 11, 19,
        5, 11, 1, 1, 5, 1, 1,
        5, 13, 1, 1, 1, 3, 11,
        5, 14, 1, 3, 5, 5, 31,
        6, 1, 1, 3, 3, 9, 7, 49,
        6, 13, 1, 1, 1, 15, 21, 21,
        6, 16, 1, 3, 1, 13, 27, 49,
        6, 19, 1, 1, 1, 15, 7, 5,
        6, 22, 1, 3, 1, 15, 13, 25,
        6, 25, 1, 1, 5, 5, 19, 61,
        7, 1, 1, 3, 7, 11, 23, 15, 103,
        7, 4, 1, 3, 7, 13, 13, 15, 69,
        7, 7, 1, 1, 3, 13, 7, 35, 63,
        7, 8, 1, 3, 5, 9, 1, 25, 53,
        7, 14, 1, 3, 1, 13, 9, 35, 107,
        7, 19, 1, 3, 1, 5, 27, 61, 31,
        7, 21, 1, 1, 5, 11, 19, 41, 61,
        7, 28, 1, 3, 5, 3, 3, 13, 69,
        7, 31, 1, 1, 7, 13, 1, 19, 1,
        7, 32, 1, 3, 7, 5, 13, 19, 59,
        7, 37, 1, 1, 3, 9, 25, 29, 41,
        7, 41, 1, 3, 5, 13, 23, 1, 55,
        7, 42, 1, 3, 7, 3, 13, 59, 17,
        7, 50, 1, 3, 1, 3, 5, 53, 69,
        7, 55, 1, 1, 5, 5, 23, 33, 13,
        7, 56, 1, 1, 7, 7, 1, 61, 123,
        7, 59, 1, 1, 7, 9, 13, 61, 49,
        7, 62, 1, 3, 3, 5, 3, 55, 33,
    ]
    return r^


@always_inline
def _sobol_extend(mut v: List[UInt64], base: Int, s: Int, a: UInt64, digits: Int):
    """One dimension's directions V_{s+1} .. V_digits at v[base ..] from its first s and its polynomial's middle bits `a`
    (Joe-Kuo's recurrence: V_k = V_{k-s} ^ (V_{k-s} >> s) ^ xor_{t=1}^{s-1} a_t V_{k-t}, a_t = bit (s - 1 - t) of a)."""
    for k in range(s, digits):
        var x = v[base + k - s] ^ (v[base + k - s] >> UInt64(s))
        for t in range(1, s):
            if ((a >> UInt64(s - 1 - t)) & 1) == 1:
                x = x ^ v[base + k - t]
        v[base + k] = x


def _sobol_packaged(mut v: List[UInt64], d: Int, digits: Int) raises:
    """The directions of dimensions SOBOL_KEPT_DIM + 1 .. d, from the packaged numbers (randstreams/sobol_numbers.mojo, whose
    sha256 vouches for every row: tools/ops/gen_sobol_table.py checked them), a part of the dimensions a core."""
    var numbers = sobol_numbers()
    var count = d - SOBOL_KEPT_DIM
    var tasks = max(host_predict_task_count_work(count, count * digits * 16), 1)
    var chunk = host_predict_chunk(count, tasks)

    def task(u: Int) {imm numbers, mut v, imm digits, imm count, imm chunk}:
        for i in range(u * chunk, min((u + 1) * chunk, count)):  # this task's dimensions
            var j = SOBOL_KEPT_DIM + i
            var polynomial = numbers[].word(j + 1, 0)
            var s = 1
            while (polynomial >> UInt32(s + 1)) != 0:  # small-loop(the degree, at most 18)
                s += 1
            for k in range(s):  # small-loop(the initial numbers, at most 18)
                v[j * digits + k] = UInt64(numbers[].word(j + 1, k + 1)) << UInt64(63 - k)
            _sobol_extend(v, j * digits, s, UInt64(polynomial ^ (UInt32(1) << UInt32(s))) >> 1, digits)

    host_parallelize(task, tasks)


def _sobol_directions(d: Int, digits: Int) raises -> List[UInt64]:
    """The unscrambled directions V_1 .. V_digits of dimensions 1 .. d, V_k's first binary digit in bit 63."""
    var v = List[UInt64](length=d * digits, fill=UInt64(0))
    for k in range(digits):  # dimension 1: van der Corput
        v[k] = UInt64(1) << UInt64(63 - k)
    var rows = _sobol_rows()
    var at = 0
    for j in range(1, min(d, SOBOL_KEPT_DIM)):  # driver-loop: over the compiled dimensions, once per sequence object
        var s = rows[at]
        for k in range(s):
            var m = rows[at + 2 + k]
            if m % 2 != 1 or m >= (1 << (k + 1)):
                raise Error("RuntimeError: randstreams: Sobol table row " + String(j + 1) + " is not valid")
            v[j * digits + k] = UInt64(m) << UInt64(63 - k)
        _sobol_extend(v, j * digits, s, UInt64(rows[at + 1]), digits)
        at += 2 + s
    if d > SOBOL_KEPT_DIM:
        _sobol_packaged(v, d, digits)
    return v^


def sobol_table(d: Int, scramble: Bool, seed: UInt64, bits: Int = SOBOL_BITS) raises -> QmcTable:
    """The Sobol table of `d` dimensions, 2**bits points (SciPy's `bits`, 1 to 64). Up to 32 bits: d * 32 direction words,
    then d shifts. Past them (lane w788) the words have SOBOL_WIDE_BITS digits, all a float64 holds: their high 32 bits in
    that layout, d * 53 and d, then their low ones in the same. A scrambled table's words keep their top `bits` bits, so
    every point is a multiple of 2**-bits as SciPy's `bits`-bit generator's are: output digit c of the linear matrix
    scramble reads input digits 0 .. c only, so the top bits are a `bits`-digit scramble and shift (and a wide table's high
    words begin with the 32-bit table's of the same seed). An unscrambled table needs no mask: its directions for points
    below 2**bits have zero low bits. Once per sequence object, a part of the dimensions a core; every point's body only
    reads the words."""
    if d > SOBOL_MAX_DIM:
        raise Error("ValueError: Maximum supported dimensionality is " + String(SOBOL_MAX_DIM) + ".")
    if d < 1:
        raise Error("ValueError: randstreams: Sobol needs 1 <= d <= " + String(SOBOL_MAX_DIM) + ", got " + String(d))
    if bits < 1 or bits > 64:
        raise Error("ValueError: Maximum supported 'bits' is 64")
    var wide = bits > SOBOL_BITS
    var digits = SOBOL_WIDE_BITS if wide else SOBOL_BITS
    # (a count of points is a float64 at the C interface: past 53 bits it ends where whole numbers do)
    var kept = min(bits, SOBOL_WIDE_BITS)
    var limit = UInt64(1) << UInt64(kept)
    var keep = ~UInt64(0) << UInt64(64 - kept)
    var v = _sobol_directions(d, digits)
    var half = d * (digits + 1)
    var words = List[UInt32](length=2 * half if wide else half, fill=UInt32(0))
    var s = rs_stream(seed, RS_TAG_SOBOL)
    var low = rs_stream(seed, RS_TAG_SOBOL_LOW)
    var tasks = max(host_predict_task_count_work(d, d * digits * (digits if scramble else 1) * 4), 1)
    var chunk = host_predict_chunk(d, tasks)

    def task(u: Int) {imm v, mut words, imm s, imm low, imm d, imm digits, imm half, imm keep, imm wide, imm scramble, imm chunk}:
        var rows = List[UInt64](length=digits, fill=UInt64(0))
        for j in range(u * chunk, min((u + 1) * chunk, d)):  # this task's dimensions
            if scramble:
                for b in range(digits):
                    # row b (output digit b, bit 63 - b): the diagonal bit and random bits above it
                    var draw = _joined(0, rs_u32_at(s, UInt64(j * 33 + b))) if b < 32 else _joined(
                        rs_u32_at(low, UInt64(j * SOBOL_LOW_DRAWS + 2 * (b - 32) + 1)),
                        rs_u32_at(low, UInt64(j * SOBOL_LOW_DRAWS + 2 * (b - 32))))
                    var diagonal = UInt64(1) << UInt64(63 - b)
                    rows[b] = (draw & ~(diagonal | (diagonal - 1))) | diagonal
            for k in range(digits):  # the directions
                var y = v[j * digits + k]
                if scramble:
                    var x = y
                    y = 0
                    for b in range(digits):
                        y = y | ((pop_count(rows[b] & x) & 1) << UInt64(63 - b))
                    y = y & keep
                words[j * digits + k] = UInt32(y >> 32)
                if wide:
                    words[half + j * digits + k] = UInt32(y & 0xFFFFFFFF)
            if scramble:  # the shift
                words[d * digits + j] = rs_u32_at(s, UInt64(j * 33 + 32)) & UInt32(keep >> 32)
                if wide:
                    words[half + d * digits + j] = (rs_u32_at(low, UInt64(j * SOBOL_LOW_DRAWS + SOBOL_LOW_DRAWS - 1))
                                                    & UInt32(keep & 0xFFFFFFFF))

    host_parallelize(task, tasks)
    return QmcTable(QMC_SOBOL, d, words^, limit)


@always_inline
def sobol_word_at(words: QmcWP, d: Int, j: Int, i: UInt64) -> UInt32:
    """The 32-bit word of dimension j of point i (i < 2^32): the shift xor the directions of the set bits of the
    Gray code of i."""
    var g = i ^ (i >> 1)
    var x = words.unsafe_load(d * SOBOL_BITS + j)
    for k in range(SOBOL_BITS):
        if ((g >> UInt64(k)) & 1) == 1:
            x = x ^ words.unsafe_load(j * SOBOL_BITS + k)
    return x


@always_inline
def _sobol_half_at(words: QmcWP, d: Int, j: Int, gray: UInt64) -> UInt32:
    """`sobol_word_at` of one half of a wide table: 32 bits of dimension j's word, from the point's Gray code."""
    var x = words.unsafe_load(d * SOBOL_WIDE_BITS + j)
    var at = j * SOBOL_WIDE_BITS
    var g = gray
    while g != 0:  # small-loop(the point's bits, at most 53)
        if (g & 1) == 1:
            x = x ^ words.unsafe_load(at)
        g = g >> 1
        at += 1
    return x


@always_inline
def sobol_wide_at[W: DType](words: QmcWP, d: Int, j: Int, i: UInt64) -> Scalar[W]:
    """Dimension j of point i of a wide table (more than 32 bits): the word's top 24 bits as a float32, its high half's; or
    all SOBOL_WIDE_BITS as the word of a float64 (W uint64). Both exact."""
    var g = i ^ (i >> 1)
    var high = _sobol_half_at(words, d, j, g)
    comptime if W == DType.uint64:
        var low = _sobol_half_at(words + d * (SOBOL_WIDE_BITS + 1), d, j, g)
        return rebind[Scalar[W]](dmul(dfrom_int(Int(_joined(low, high) >> 11)), QMC_TWO_POW_M53_BITS64))
    else:
        return rebind[Scalar[W]](rs_unit(high))


@always_inline
def sobol_is_wide(kind: Int, d: Int, table_words: Int) -> Bool:
    """Whether a table is a Sobol one of more than 32 bits: its length says so. Once per call."""
    return kind == QMC_SOBOL and table_words == 2 * d * (SOBOL_WIDE_BITS + 1)


@always_inline
def sobol_at[W: DType = DType.float32](words: QmcWP, d: Int, j: Int, i: UInt64) -> Scalar[W]:
    """The point's word times 2^-32: its top 24 bits as a float32, or all 32 as the word of a float64 (W uint64). Both
    exact."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](dmul(dfrom_int(Int(sobol_word_at(words, d, j, i))), QMC_TWO_POW_M32_BITS64))
    else:
        return rebind[Scalar[W]](rs_unit(sobol_word_at(words, d, j, i)))


# ---------------------------------------------------------------- Halton


def _first_primes(d: Int) -> List[Int]:
    """The first d primes, by trial division over the primes found (table build only)."""
    var p = List[Int]()
    var c = 2
    while len(p) < d:  # driver-loop: over candidates (table build)
        var prime = True
        for at in range(len(p)):
            var q = p[at]
            if q * q > c:
                break
            if c % q == 0:
                prime = False
                break
        if prime:
            p.append(c)
        c += 1
    return p^


def halton_table(d: Int, scramble: Bool, seed: UInt64) raises -> QmcTable:
    """The Halton table: per dimension HALTON_STRIDE words: base, K, then K (a, c) pairs (unused pairs 1, 0)."""
    if d < 1 or d > HALTON_MAX_DIM:
        raise Error("ValueError: randstreams: Halton needs 1 <= d <= " + String(HALTON_MAX_DIM) + ", got "
                    + String(d))
    var primes = _first_primes(d)
    var words = List[UInt32](length=d * HALTON_STRIDE, fill=UInt32(0))
    var s = rs_stream(seed, RS_TAG_HALTON)
    var limit = UInt64(1) << 40
    for j in range(d):  # driver-loop: over dimensions (table build, once per sequence object)
        var b = primes[j]
        var k = 0
        var bk = UInt64(1)
        while bk * UInt64(b) <= HALTON_SPAN:
            bk = bk * UInt64(b)
            k += 1
        if bk < limit:
            limit = bk
        var at = j * HALTON_STRIDE
        words[at] = UInt32(b)
        words[at + 1] = UInt32(k)
        for t in range(HALTON_MAX_DIGITS):
            var a = UInt32(1)
            var c = UInt32(0)
            if scramble and t < k:
                var e = UInt64(2 * (j * HALTON_MAX_DIGITS + t))
                a = UInt32(Int(rs_integer_at(s, e, Int64(1), UInt64(b - 1)))) if b > 2 else UInt32(1)
                c = UInt32(Int(rs_integer_at(s, e + 1, Int64(0), UInt64(b))))
            words[at + 2 + 2 * t] = a
            words[at + 3 + 2 * t] = c
    return QmcTable(QMC_HALTON, d, words^, limit)


@always_inline
def halton_at[W: DType = DType.float32](words: QmcWP, j: Int, i: UInt64) -> Scalar[W]:
    """Dimension j of point i: the scrambled radical inverse of the K low base-b digits of i, as the integer N over
    b^K, then floor(N * 2^24 / b^K) * 2^-24 (exact), or the word of the float64 nearest N / b^K (W uint64: one division
    of two whole numbers below 2^53, below 1 since N < b^K <= 2^40)."""
    var at = j * HALTON_STRIDE
    var b = words.unsafe_load(at).cast[DType.uint64]()
    var k = Int(words.unsafe_load(at + 1))
    var x = i
    var num = UInt64(0)
    var bk = UInt64(1)
    for t in range(k):
        var digit = x % b
        x = x // b
        var a = words.unsafe_load(at + 2 + 2 * t).cast[DType.uint64]()
        var c = words.unsafe_load(at + 3 + 2 * t).cast[DType.uint64]()
        num = num * b + (a * digit + c) % b
        bk = bk * b
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](ddiv(dfrom_int(Int(num)), dfrom_int(Int(bk))))
    else:
        var q = (num << 24) // bk
        var scale = bitcast[DType.float32](QMC_TWO_POW_M24_BITS)
        return rebind[Scalar[W]](Float32(Int(q)) * scale)


# ---------------------------------------------------------------- Latin hypercubes (lane w765b)

#: a Latin hypercube's words: [0] [1] its own seed, [2] n, [3] p (strength 2: n = p^2; 1: 0), [4] scramble
comptime QMC_LATIN = 3
comptime LATIN_WORDS = 5
comptime RS_TAG_LATIN: UInt64 = 0x1A71000000000001
#: the most points: every cell of a column holds a multiple of 2^-24
comptime LATIN_MAX_POINTS = 16777216
comptime LATIN_MAX_DIM = 65536


def _latin_side(d: Int, n: Int) raises -> Int:
    """Strength 2 (scipy/stats/_qmc.py LatinHypercube `_random_oa_lhs`): the prime p with n = p^2, or SciPy's refusals."""
    var p = 0
    while (p + 1) * (p + 1) <= n:  # small-loop(at most the root of LATIN_MAX_POINTS)
        p += 1
    var primes = List[Int]()  # the last two primes up to p
    for c in range(2, p + 1):  # small-loop(the numbers up to p <= 4096, once per call)
        var prime = True
        for b in range(2, c):  # small-loop(trial divisors)
            if b * b > c:
                break
            if c % b == 0:
                prime = False
                break
        if prime:
            primes.append(c)
    if p * p != n or len(primes) == 0 or primes[len(primes) - 1] != p:
        var text = String("")
        if len(primes) > 0:
            var last = String(primes[len(primes) - 1] * primes[len(primes) - 1])
            text = last
            if len(primes) > 1:
                var before = String(primes[len(primes) - 2] * primes[len(primes) - 2])
                while before.byte_length() < last.byte_length():  # small-loop(NumPy's print width)
                    before = " " + before
                text = before + " " + last
        raise Error("ValueError: n is not the square of a prime number. Close values are [" + text + "]")
    if d > p + 1:
        raise Error("ValueError: n is too small for d. Must be n > (d-1)**2")
    return p


def latin_begin(mut words: List[UInt32], seed: UInt64, call: UInt64):
    """A table's own seed, of the hypercube that starts at point `call` of an engine of `seed`: all that the place changes."""
    var own = rs_stream(seed, RS_TAG_LATIN)
    words[0] = rs_u32_at(own, 2 * call)
    words[1] = rs_u32_at(own, 2 * call + 1)


def latin_table(d: Int, strength: Int, scramble: Bool, seed: UInt64, call: UInt64, n: Int) raises -> QmcTable:
    """The words of the hypercube of n points that starts at point `call` of an engine of `seed`. Once per call."""
    if n > LATIN_MAX_POINTS:
        raise Error("ValueError: LatinHypercube.random: n=" + String(n) + " points are not served (at most "
                    + String(LATIN_MAX_POINTS) + " a hypercube)")
    var p = _latin_side(d, n) if strength == 2 and n > 0 else 0
    var words = List[UInt32](length=LATIN_WORDS, fill=UInt32(0))
    latin_begin(words, seed, call)
    words[2] = UInt32(n)
    words[3] = UInt32(p)
    words[4] = UInt32(1 if scramble else 0)
    return QmcTable(QMC_LATIN, d, words^, UInt64(n))


@always_inline
def latin_at[W: DType = DType.float32](words: QmcWP, j: Int, i: UInt64) -> Scalar[W]:
    """Coordinate j of point i, in its own cell of the column's n: the cell a permutation of the points (strength 1), or
    (strength 2) level p + rank, the level that of an orthogonal array of p^2 rows (its columns a, b, a + b, a + 2 b, ..
    mod p, each relabeled by a permutation), the rank a permutation of the p rows that share it. Every permutation is
    `rs_permutation_at`'s of a stream of its own, so a coordinate needs no other. Within the cell the place is 24 random
    bits, or the middle; the answer is the multiple of 2^-24 at or below it, never below the cell, or (W uint64) the word of
    the float64 nearest it: one division of two whole numbers below 2^49."""
    var seed = (UInt64(words[1]) << 32) | UInt64(words[0])
    var n = UInt64(words[2])
    var p = UInt64(words[3])
    var column = UInt64(j) << 32
    var cell: UInt64
    if p == 0:
        cell = rs_permutation_at(rs_stream(seed, column), n, i)
    else:
        var a = i % p
        var b = i // p
        var label = a
        var level = b
        if j == 0:
            label = b
            level = a
        elif j > 1:
            level = (a + UInt64(j - 1) * b) % p
        level = rs_permutation_at(rs_stream(seed, column | 1), p, level)
        cell = level * p + rs_permutation_at(rs_stream(seed, column | (level + 2)), p, label)
    var part = UInt64(1) << 23
    if words[4] != 0:
        part = UInt64(rs_u32_at(rs_stream(seed, column | 0xFFFFFFFF), i) >> 8)
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](ddiv(dfrom_int(Int((cell << 24) + part)), dfrom_int(Int(n << 24))))
    else:
        var q = ((cell << 24) + part) // n
        var least = ((cell << 24) + n - 1) // n
        if q < least:
            q = least
        return rebind[Scalar[W]](Float32(Int(q)) * bitcast[DType.float32](QMC_TWO_POW_M24_BITS))


# ---------------------------------------------------------------- points that are given (audit w775)

#: a table that is its points: each number the word of a float64, its low 32 bits first, by rows; the limit their count. An
#: engine whose sample no closed form of a point's number gives (PoissonDisk, an engine with an `optimization`) reaches
#: integrate.qmc_quad and the laws of randstreams/qmc_laws.mojo as one.
comptime QMC_GIVEN = 4


def given_table(d: Int, wide: List[UInt64]) -> QmcTable:
    """The table of the points `wide` (float64 words by rows of d). Once per sample."""
    var count = len(wide)
    var words = List[UInt32](length=2 * count, fill=UInt32(0))
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)

    def task(u: Int) {imm wide, mut words, imm count, imm chunk}:
        for e in range(u * chunk, min((u + 1) * chunk, count)):  # this task's numbers
            words[2 * e] = UInt32(wide[e] & 0xFFFFFFFF)
            words[2 * e + 1] = UInt32(wide[e] >> 32)

    host_parallelize(task, tasks)
    return QmcTable(QMC_GIVEN, d, words^, UInt64(count // d))


@always_inline
def _joined(low: UInt32, high: UInt32) -> UInt64:
    return (UInt64(high) << 32) | UInt64(low)


@always_inline
def given_at(words: QmcWP, e: Int) -> UInt64:
    """Number e of the points, the word of a float64."""
    return _joined(words.unsafe_load(2 * e), words.unsafe_load(2 * e + 1))


@always_inline
def _given_as[W: DType](word: UInt64) -> Scalar[W]:
    """The word itself (W uint64), or the float32 nearest it."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](word)
    else:
        return rebind[Scalar[W]](dto_f32(word))


def _given_check(words: List[UInt32], d: Int, first: UInt64, n: Int) raises:
    if n < 0 or len(words) < 2 * d * (Int(first) + n):
        raise Error("RuntimeError: randstreams: a table of " + String(len(words)) + " words for " + String(Int(first) + n)
                    + " given points of " + String(d) + " dimensions")


def given_fill_host[W: DType](words: List[UInt32], d: Int, first: UInt64, n: Int,
                              dst: MutPointer[Scalar[W], MutUntrackedOrigin]) raises:
    """The points first .. first + n - 1 of a table's words into dst on the host cores."""
    _given_check(words, d, first, n)
    var count = n * d
    var tasks = max(host_predict_task_count_work(count, count), 1)
    var chunk = host_predict_chunk(count, tasks)
    var at = 2 * d * Int(first)

    def task(u: Int) {imm dst, imm words, imm at, imm count, imm chunk}:
        for e in range(u * chunk, min((u + 1) * chunk, count)):  # this task's numbers
            dst.unsafe_store(e, _given_as[W](_joined(words[at + 2 * e], words[at + 2 * e + 1])))

    host_parallelize(task, tasks)


def given_kernel[W: DType](dst: MutPointer[Scalar[W], MutAnyOrigin], words: QmcWP, count: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(count):
        return
    dst.unsafe_store(e, _given_as[W](given_at(words, e)))


def given_fill_device[W: DType](ctx: DeviceContext, words: List[UInt32], d: Int, first: UInt64, n: Int,
                                dst: MutPointer[Scalar[W], MutAnyOrigin]) raises:
    """The same into the device words at dst: uploads those points' words, enqueues, synchronizes."""
    _given_check(words, d, first, n)
    var count = n * d
    if count == 0:
        return
    var dev_table = ctx.enqueue_create_buffer[DType.uint32](2 * count)
    ctx.enqueue_copy(dst_buf=dev_table, src_ptr=words.unsafe_ptr() + 2 * d * Int(first))
    ctx.enqueue_function[given_kernel[W]](
        dst, dev_table.unsafe_ptr(), Int64(count),
        grid_dim=((count + QMC_TPB - 1) // QMC_TPB, 1, 1), block_dim=(QMC_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = dev_table^


# ---------------------------------------------------------------- fills


@always_inline
def qmc_element[W: DType = DType.float32](kind: Int, words: QmcWP, d: Int, first: UInt64, e: Int) -> Scalar[W]:
    """THE ONE BODY of a fill: element e of the row-major (n, d) slice starting at point `first`."""
    var r = e // d
    var j = e - r * d
    var i = first + UInt64(r)
    if kind == QMC_SOBOL:
        return sobol_at[W](words, d, j, i)
    return halton_at[W](words, j, i)


def qmc_admit(limit: UInt64, first: UInt64, n: Int) raises:
    if n < 0:
        raise Error("ValueError: randstreams: the point count must be >= 0, got " + String(n))
    if first + UInt64(n) > limit:
        raise Error("ValueError: randstreams: the sequence has " + String(limit) + " points; asked for points up to "
                    + String(first + UInt64(n)))


def qmc_table_check(kind: Int, d: Int, table_words: Int) raises:
    """The table's length for its kind and dimension (a request reads it by address)."""
    if kind != QMC_SOBOL and kind != QMC_HALTON:
        raise Error("RuntimeError: randstreams: unknown sequence kind " + String(kind))
    var want = d * (SOBOL_BITS + 1) if kind == QMC_SOBOL else d * HALTON_STRIDE
    if d < 1 or (table_words != want and not sobol_is_wide(kind, d, table_words)):
        raise Error("RuntimeError: randstreams: a sequence table of " + String(table_words) + " words for d = "
                    + String(d))


def qmc_fill_words_host[W: DType = DType.float32](
    kind: Int, d: Int, table: Int, table_words: Int, limit: UInt64, first: UInt64, n: Int,
    dst: MutPointer[Scalar[W], MutUntrackedOrigin]) raises:
    """Points `first .. first + n - 1` into dst (row-major, n x d) on the host cores, from the table words at
    address `table`. W: the word of a point's number, float32, or uint64 for the bits of a float64. A Latin hypercube's
    (integrate.qmc_quad's; its words say which) are its n points, from the first."""
    if kind == QMC_LATIN:
        qmc_admit(limit, first, n)
        latin_fill_host[W](d, table, table_words, n, dst)
        return
    qmc_table_check(kind, d, table_words)
    qmc_admit(limit, first, n)
    var count = n * d
    if count == 0:
        return
    var tasks = host_predict_task_count_work(count, count * 8)
    if tasks < 1:
        tasks = 1
    var chunk = host_predict_chunk(count, tasks)
    var p = dst.unsafe_origin_cast[MutAnyOrigin]()
    var w = QmcWP(unsafe_from_address=table)
    if sobol_is_wide(kind, d, table_words):

        def wide_task(u: Int) {imm p, imm w, imm d, imm first, imm count, imm chunk}:
            for e in range(u * chunk, min((u + 1) * chunk, count)):  # this task's elements
                p.unsafe_store(e, sobol_wide_at[W](w, d, e % d, first + UInt64(e // d)))

        host_parallelize(wide_task, tasks)
        return

    def task(u: Int) {imm p, imm w, imm kind, imm d, imm first, imm count, imm chunk}:
        for e in range(u * chunk, min((u + 1) * chunk, count)):  # this task's elements
            p.unsafe_store(e, qmc_element[W](kind, w, d, first, e))

    host_parallelize(task, tasks)


def qmc_kernel[W: DType](dst: MutPointer[Scalar[W], MutAnyOrigin], words: QmcWP, kind: Int32, d: Int32, first: Int64,
                         count: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(count):
        return
    dst.unsafe_store(e, qmc_element[W](Int(kind), words, Int(d), first.cast[DType.uint64](), e))


def sobol_wide_kernel[W: DType](dst: MutPointer[Scalar[W], MutAnyOrigin], words: QmcWP, d: Int32, first: Int64,
                                count: Int64):
    """`qmc_kernel` of a wide Sobol table."""
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(count):
        return
    dst.unsafe_store(e, sobol_wide_at[W](words, Int(d), e % Int(d), first.cast[DType.uint64]() + UInt64(e // Int(d))))


def qmc_fill_words_device[W: DType = DType.float32](
    ctx: DeviceContext, kind: Int, d: Int, table: Int, table_words: Int, limit: UInt64, first: UInt64, n: Int,
    dst: MutPointer[Scalar[W], MutAnyOrigin]) raises:
    """The same points into the device words at dst: uploads the table, enqueues, synchronizes (the table buffer
    is the call's own)."""
    if kind == QMC_LATIN:
        qmc_admit(limit, first, n)
        latin_fill_device[W](ctx, d, table, table_words, n, dst)
        return
    qmc_table_check(kind, d, table_words)
    qmc_admit(limit, first, n)
    var count = n * d
    if count == 0:
        return
    var dev_table = ctx.enqueue_create_buffer[DType.uint32](table_words)
    var src = QmcWP(unsafe_from_address=table)
    ctx.enqueue_copy(dst_buf=dev_table, src_ptr=src)
    var tp = QmcWP(unsafe_from_address=Int(dev_table.unsafe_ptr()))
    if sobol_is_wide(kind, d, table_words):
        ctx.enqueue_function[sobol_wide_kernel[W]](
            dst, tp, Int32(d), first.cast[DType.int64](), Int64(count),
            grid_dim=((count + QMC_TPB - 1) // QMC_TPB, 1, 1), block_dim=(QMC_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[qmc_kernel[W]](
            dst, tp, Int32(kind), Int32(d), first.cast[DType.int64](), Int64(count),
            grid_dim=((count + QMC_TPB - 1) // QMC_TPB, 1, 1), block_dim=(QMC_TPB, 1, 1),
        )
    ctx.synchronize()
    _ = dev_table^


def latin_fill_host[W: DType = DType.float32](d: Int, table: Int, table_words: Int, n: Int,
                                              dst: MutPointer[Scalar[W], MutUntrackedOrigin]) raises:
    """A Latin hypercube's n x d points on the host cores, from its words at address `table` (`latin_table`)."""
    if table_words != LATIN_WORDS:
        raise Error("RuntimeError: randstreams: a Latin hypercube of " + String(table_words) + " words")
    var count = n * d
    if count == 0:
        return
    var tasks = max(host_predict_task_count_work(count, count * 64), 1)
    var chunk = host_predict_chunk(count, tasks)
    var w = QmcWP(unsafe_from_address=table)

    def task(u: Int) {imm dst, imm w, imm d, imm count, imm chunk}:
        for e in range(u * chunk, min((u + 1) * chunk, count)):  # this task's elements
            dst.unsafe_store(e, latin_at[W](w, e % d, UInt64(e // d)))

    host_parallelize(task, tasks)


def latin_kernel[W: DType](dst: MutPointer[Scalar[W], MutAnyOrigin], words: QmcWP, d: Int32, count: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(count):
        return
    dst.unsafe_store(e, latin_at[W](words, e % Int(d), UInt64(e // Int(d))))


def latin_fill_device[W: DType = DType.float32](ctx: DeviceContext, d: Int, table: Int, table_words: Int, n: Int,
                                                dst: MutPointer[Scalar[W], MutAnyOrigin]) raises:
    """The same points into the device words at dst: uploads the words, enqueues, synchronizes."""
    if table_words != LATIN_WORDS:
        raise Error("RuntimeError: randstreams: a Latin hypercube of " + String(table_words) + " words")
    var count = n * d
    if count == 0:
        return
    var dev_table = ctx.enqueue_create_buffer[DType.uint32](table_words)
    var src = QmcWP(unsafe_from_address=table)
    ctx.enqueue_copy(dst_buf=dev_table, src_ptr=src)
    var tp = QmcWP(unsafe_from_address=Int(dev_table.unsafe_ptr()))
    ctx.enqueue_function[latin_kernel[W]](
        dst, tp, Int32(d), Int64(count),
        grid_dim=((count + QMC_TPB - 1) // QMC_TPB, 1, 1), block_dim=(QMC_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = dev_table^


def qmc_fill_host[W: DType = DType.float32](t: QmcTable, first: UInt64, n: Int,
                                            dst: MutPointer[Scalar[W], MutUntrackedOrigin]) raises:
    """Points `first .. first + n - 1` of the table's sequence into dst (row-major, n x d), host cores."""
    if t.kind == QMC_GIVEN:
        given_fill_host[W](t.words, t.d, first, n, dst)
        return
    qmc_fill_words_host[W](t.kind, t.d, Int(t.words.unsafe_ptr()), len(t.words), t.limit, first, n, dst)
    _ = len(t.words)


def qmc_fill_device[W: DType = DType.float32](ctx: DeviceContext, t: QmcTable, first: UInt64, n: Int,
                                              dst: MutPointer[Scalar[W], MutAnyOrigin]) raises:
    """The same on the device (uploads the table, enqueues, synchronizes)."""
    if t.kind == QMC_GIVEN:
        given_fill_device[W](ctx, t.words, t.d, first, n, dst)
        return
    qmc_fill_words_device[W](ctx, t.kind, t.d, Int(t.words.unsafe_ptr()), len(t.words), t.limit, first, n, dst)
    _ = len(t.words)
