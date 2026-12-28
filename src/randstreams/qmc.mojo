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
the linear matrix scramble) and shifts, or the Halton bases, digit counts and digit-scramble pairs. An engine's
first draw places it on the device once (`QmcTable.place`; lanes w793, w796), and every draw reads that field; every point
reads it. A search that fills several times from one table keeps it there for its call (`QmcTable.keep`). A
Sobol sequence of more than 37 dimensions that a device draws is held as its plan instead (the direction numbers), which
the placing sends and expands on the device by the body the host's table is made by (`sobol_expand_at`); a host fill
given a plan expands it on the cores.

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
from max.gpu.host import DeviceBuffer, DeviceContext
from std.bit import pop_count
from std.memory import ArcPointer, bitcast
from core.ctx_key import ctx_cache_key
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.d64_words import ddiv, dfrom_int, dmul, dto_f32
from randstreams.sobol_file import SOBOL_FILE_DIMS, SOBOL_FILE_ROW
from randstreams.sobol_numbers import sobol_rows_into
from randstreams.stream import RandStream, rs_stream, rs_u32_at, rs_unit, rs_integer_at, rs_permutation_at

comptime RS_TAG_SOBOL: UInt64 = 0x50B0100000000001
#: the digits past the 32nd of a wide Sobol table: SOBOL_LOW_DRAWS (below) u32 draws a dimension, two a row and the shift's
comptime RS_TAG_SOBOL_LOW: UInt64 = 0x50B0100000000002
comptime RS_TAG_HALTON: UInt64 = 0x4A17000000000001
comptime SOBOL_MAX_DIM = SOBOL_FILE_DIMS
#: the dimensions whose numbers are compiled in (`_sobol_rows`); the packaged file has those past them
comptime SOBOL_KEPT_DIM = 37
comptime SOBOL_BITS = 32
#: the binary digits of a table of more than 32 bits: a float64's
comptime SOBOL_WIDE_BITS = 53
comptime SOBOL_LOW_DRAWS = 2 * (SOBOL_WIDE_BITS - 32) + 1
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


struct QmcSent(Copyable, Movable):
    """A table on a device, for the launches of one call (`QmcTable.on`): they read `words`, which it holds. A copy shares the
    buffers."""
    var words: DeviceBuffer[DType.uint32]
    #: the plan that queued work expands into `words`: held to the caller's wait
    var plan: List[DeviceBuffer[DType.uint32]]

    def __init__(out self, var words: DeviceBuffer[DType.uint32]):
        self.words = words^
        self.plan = List[DeviceBuffer[DType.uint32]]()


struct QmcTable(Copyable, Movable):
    """One sequence's table (module note). A copy shares the words, which are only read, and the device's buffer."""
    var kind: Int
    var d: Int
    var limit: UInt64
    var words: ArcPointer[List[UInt32]]
    #: the table on the device of the context `key` names (core/ctx_key.mojo), set once by `keep` or `place`; a table that was
    #: not placed there is sent by each fill
    var placed: Optional[DeviceBuffer[DType.uint32]]
    var key: Int

    def __init__(out self, kind: Int, d: Int, var words: List[UInt32], limit: UInt64):
        self.kind = kind
        self.d = d
        self.limit = limit
        self.words = ArcPointer[List[UInt32]](words^)
        self.placed = Optional[DeviceBuffer[DType.uint32]]()
        self.key = 0

    def size(self) -> Int:
        """The words' count."""
        return len(self.words[])

    def at(self) -> QmcWP:
        """The words on the host; the caller names the table again after the last read."""
        return self.words[].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()

    def wide(self) -> Bool:
        """Whether it is a Sobol sequence of more than 32 bits, as a table or as its plan. Once per call."""
        return sobol_is_wide(self.kind, self.d, self.size()) or (
            self.kind == QMC_SOBOL and self.size() == _sobol_plan_words(self.d, True))

    def on(self, ctx: DeviceContext) raises -> QmcSent:
        """The table on `ctx`'s device: the placed one, a field, or one sent and (a plan) expanded by work this queues, which
        the caller holds to its wait. No lock."""
        if self.placed and self.key == ctx_cache_key(ctx):
            return QmcSent(self.placed.value().copy())
        var count = self.size()
        var up = ctx.enqueue_create_buffer[DType.uint32](max(count, 1))  # (no point given: one unread word)
        if count > 0:
            ctx.enqueue_copy(dst_buf=up, src_ptr=self.words[].unsafe_ptr())
        if not sobol_is_plan(self.kind, self.d, count):
            return QmcSent(up^)
        var made = ctx.enqueue_create_buffer[DType.uint32](_sobol_table_words(self.d, self.wide()))
        if self.wide():
            _sobol_expand_device[True](ctx, up, made, self.d)
        else:
            _sobol_expand_device[False](ctx, up, made, self.d)
        var sent = QmcSent(made^)
        sent.plan.append(up^)
        return sent^

    def keep(mut self, ctx: DeviceContext) raises -> QmcSent:
        """Keep the table on `ctx`'s device for every later fill there, by work this queues: the caller holds the table and the
        answer to its next wait."""
        var sent = self.on(ctx)
        self.placed = sent.words.copy()
        self.key = ctx_cache_key(ctx)
        return sent^

    def place(mut self, ctx: DeviceContext) raises:
        """`keep`, for a table whose fills are other calls' too: its owner's step, once, before the first of them.
        Synchronizes."""
        var sent = self.keep(ctx)
        ctx.synchronize()
        _ = sent^  # (its plan is read to the wait)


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


#: a plan's words: the seed's two, whether to scramble, `bits`; then a row of the packaged file's form
#: (randstreams/sobol_numbers.mojo) for each dimension from 2 on: the polynomial, m_1 .. m_18; then, for more than SOBOL_BITS
#: bits, one unread word, so that a plan's length says which table it is of
comptime SOBOL_PLAN_SCRAMBLE = 2
comptime SOBOL_PLAN_BITS = 3
comptime SOBOL_PLAN_HEAD = 4


@always_inline
def _sobol_plan_words(d: Int, wide: Bool) -> Int:
    return SOBOL_PLAN_HEAD + (d - 1) * SOBOL_FILE_ROW + (1 if wide else 0)


def _sobol_plan(d: Int, scramble: Bool, seed: UInt64, bits: Int) raises -> List[UInt32]:
    """What a Sobol table is made of. The packaged rows are vouched for by the file's sha256 (tools/ops/gen_sobol_table.py
    checked each). Once per sequence object."""
    var words = List[UInt32](length=_sobol_plan_words(d, bits > SOBOL_BITS), fill=UInt32(0))
    words[0] = UInt32(seed & 0xFFFFFFFF)
    words[1] = UInt32(seed >> 32)
    words[SOBOL_PLAN_SCRAMBLE] = UInt32(1 if scramble else 0)
    words[SOBOL_PLAN_BITS] = UInt32(bits)
    var rows = _sobol_rows()
    var at = 0
    var to = SOBOL_PLAN_HEAD
    for j in range(1, min(d, SOBOL_KEPT_DIM)):  # driver-loop: over the compiled dimensions, once per sequence object
        var s = rows[at]
        words[to] = UInt32((1 << s) + 2 * rows[at + 1] + 1)
        for k in range(s):  # small-loop(the initial numbers, at most 7)
            var m = rows[at + 2 + k]
            if m % 2 != 1 or m >= (1 << (k + 1)):
                raise Error("RuntimeError: randstreams: Sobol table row " + String(j + 1) + " is not valid")
            words[to + 1 + k] = UInt32(m)
        at += 2 + s
        to += SOBOL_FILE_ROW
    if d > SOBOL_KEPT_DIM:
        sobol_rows_into(words, to, SOBOL_KEPT_DIM + 1, d)
    return words^


@always_inline
def _direction[WIDE: Bool](words: QmcWP, at: Int, half: Int) -> UInt64:
    """Word `at` of a table, its first binary digit in bit 63."""
    var low = UInt32(0)
    comptime if WIDE:
        low = words.unsafe_load(half + at)
    return _joined(low, words.unsafe_load(at))


@always_inline
def _set_direction[WIDE: Bool](words: QmcWP, at: Int, half: Int, word: UInt64):
    words.unsafe_store(at, UInt32(word >> 32))
    comptime if WIDE:
        words.unsafe_store(half + at, UInt32(word & 0xFFFFFFFF))


@always_inline
def sobol_expand_at[WIDE: Bool](plan: QmcWP, words: QmcWP, d: Int, j: Int):
    """THE ONE BODY of a Sobol table: dimension j's direction words and its shift, from its row of the plan (audit w789).

    The directions V_1 .. V_digits, V_k = m_k 2^-k: the first s from the numbers, the others by Joe and Kuo's recurrence,
    m_k = 2 a_1 m_{k-1} ^ .. ^ 2^{s-1} a_{s-1} m_{k-s+1} ^ 2^s m_{k-s} ^ m_{k-s} for x^s + a_1 x^{s-1} + .. + a_{s-1} x + 1:
    V_k = V_{k-s} ^ (V_{k-s} >> s) ^ xor a_t V_{k-t}, a_t the polynomial's bit s - t.

    The scramble, in place, the last digit first: output digit b is the parity of row b of the matrix and the input digits
    0 .. b, and no digit before b has been written yet. It costs no memory of the unit's own."""
    var digits = SOBOL_WIDE_BITS if WIDE else SOBOL_BITS
    var half = d * (digits + 1)
    var at = j * digits
    if j == 0:  # dimension 1: van der Corput
        for k in range(digits):
            _set_direction[WIDE](words, at + k, half, UInt64(1) << UInt64(63 - k))
    else:
        var row = SOBOL_PLAN_HEAD + (j - 1) * SOBOL_FILE_ROW
        var polynomial = plan.unsafe_load(row)
        var s = 1
        while (polynomial >> UInt32(s + 1)) != 0:  # small-loop(the degree, at most 18)
            s += 1
        for k in range(s):  # small-loop(the initial numbers, at most 18)
            var m = plan.unsafe_load(row + 1 + k)
            _set_direction[WIDE](words, at + k, half, UInt64(m) << UInt64(63 - k))
        for k in range(s, digits):
            var x = _direction[WIDE](words, at + k - s, half)
            x = x ^ (x >> UInt64(s))
            for t in range(1, s):  # small-loop(the polynomial's middle terms)
                if ((polynomial >> UInt32(s - t)) & 1) == 1:
                    x = x ^ _direction[WIDE](words, at + k - t, half)
            _set_direction[WIDE](words, at + k, half, x)
    if plan.unsafe_load(SOBOL_PLAN_SCRAMBLE) == 0:
        _set_direction[WIDE](words, d * digits + j, half, 0)
        return
    var kept = min(Int(plan.unsafe_load(SOBOL_PLAN_BITS)), digits)
    var seed = _joined(plan.unsafe_load(0), plan.unsafe_load(1))
    var high = rs_stream(seed, RS_TAG_SOBOL)
    var low = rs_stream(seed, RS_TAG_SOBOL_LOW)
    for b in range(digits - 1, -1, -1):  # the output digits, the last first
        # row b: the diagonal bit and random bits above it; no bit for a digit past `bits`, which is then 0
        var diagonal = UInt64(1) << UInt64(63 - b)
        var mask = UInt64(0)
        if b < kept:
            var draw: UInt64
            if b < 32:
                draw = UInt64(rs_u32_at(high, UInt64(j * 33 + b))) << 32
            else:
                var pair = UInt64(j * SOBOL_LOW_DRAWS + 2 * (b - 32))
                draw = _joined(rs_u32_at(low, pair + 1), rs_u32_at(low, pair))
            mask = (draw & ~(diagonal | (diagonal - 1))) | diagonal
        for k in range(digits):  # the directions
            var x = _direction[WIDE](words, at + k, half)
            # lane w794: the parity of the 64 bits as two 32-bit counts. A 64-bit `pop_count` in an Apple kernel is not
            # confirmed (x_neighbors/fp_cells.mojo counts the halves for the same reason, and NVIDIA's popc.b64 is two
            # popc.b32); a parity is a whole number, so no bit of any table depends on the split.
            var digit = UInt64((pop_count(UInt32((mask & x) >> 32)) ^ pop_count(UInt32((mask & x) & 0xFFFFFFFF))) & 1) << UInt64(63 - b)
            _set_direction[WIDE](words, at + k, half, (x & ~diagonal) | digit)
    var shift = UInt64(rs_u32_at(high, UInt64(j * 33 + 32))) << 32
    comptime if WIDE:
        shift = shift | UInt64(rs_u32_at(low, UInt64(j * SOBOL_LOW_DRAWS + SOBOL_LOW_DRAWS - 1)))
    _set_direction[WIDE](words, d * digits + j, half, shift & (~UInt64(0) << UInt64(64 - kept)))


@always_inline
def _sobol_table_words(d: Int, wide: Bool) -> Int:
    return 2 * d * (SOBOL_WIDE_BITS + 1) if wide else d * (SOBOL_BITS + 1)


def _sobol_expand_host[WIDE: Bool](plan: QmcWP, d: Int) -> List[UInt32]:
    """The table of a plan on the host cores, a part of the dimensions a core."""
    var words = List[UInt32](length=_sobol_table_words(d, WIDE), fill=UInt32(0))
    var to = QmcWP(unsafe_from_address=Int(words.unsafe_ptr()))
    var digits = SOBOL_WIDE_BITS if WIDE else SOBOL_BITS
    var tasks = max(host_predict_task_count_work(d, d * digits * digits * 4), 1)
    var chunk = host_predict_chunk(d, tasks)

    def task(u: Int) {imm plan, imm to, imm d, imm chunk}:
        for j in range(u * chunk, min((u + 1) * chunk, d)):  # this task's dimensions
            sobol_expand_at[WIDE](plan, to, d, j)

    host_parallelize(task, tasks)
    _ = len(words)  # written through its pointer
    return words^


def _sobol_expanded(plan: QmcWP, d: Int, wide: Bool) -> List[UInt32]:
    if wide:
        return _sobol_expand_host[True](plan, d)
    return _sobol_expand_host[False](plan, d)


def sobol_table(d: Int, scramble: Bool, seed: UInt64, bits: Int = SOBOL_BITS, on_device: Bool = False) raises -> QmcTable:
    """The Sobol table of `d` dimensions, 2**bits points (SciPy's `bits`, 1 to 64). Up to 32 bits: d * 32 direction words,
    then d shifts. Past them (lane w788) the words have SOBOL_WIDE_BITS digits, all a float64 holds: their high 32 bits in
    that layout, d * 53 and d, then their low ones in the same. A scrambled table's words keep their top `bits` bits, so
    every point is a multiple of 2**-bits as SciPy's `bits`-bit generator's are: output digit c of the linear matrix
    scramble reads input digits 0 .. c only, so the top bits are a `bits`-digit scramble and shift (and a wide table's high
    words begin with the 32-bit table's of the same seed). An unscrambled table needs no mask: its directions for points
    below 2**bits have zero low bits. Once per sequence object, a part of the dimensions a core; every point's body only
    reads the words.

    ON THE DEVICE (audit w789). For a sequence a device draws (`on_device`) of more dimensions than are compiled in, the
    words are the plan (`_sobol_plan`: the numbers, 19 words a dimension for the table's 33 or 108), and `QmcTable.place`
    expands it on the device (a fill does, of a table that is not placed), a thread a dimension: at 21,201
    dimensions the table is 700,000 words (2.3 million wide), work of the data's size. Up to
    SOBOL_KEPT_DIM dimensions it is 16 KB at most, made once here on either column."""
    if d > SOBOL_MAX_DIM:
        raise Error("ValueError: Maximum supported dimensionality is " + String(SOBOL_MAX_DIM) + ".")
    if d < 1:
        raise Error("ValueError: randstreams: Sobol needs 1 <= d <= " + String(SOBOL_MAX_DIM) + ", got " + String(d))
    if bits < 1 or bits > 64:
        raise Error("ValueError: Maximum supported 'bits' is 64")
    # (a count of points is a float64 at the C interface: past 53 bits it ends where whole numbers do)
    var limit = UInt64(1) << UInt64(min(bits, SOBOL_WIDE_BITS))
    var plan = _sobol_plan(d, scramble, seed, bits)
    if on_device and d > SOBOL_KEPT_DIM:
        return QmcTable(QMC_SOBOL, d, plan^, limit)
    var words = _sobol_expanded(QmcWP(unsafe_from_address=Int(plan.unsafe_ptr())), d, bits > SOBOL_BITS)
    _ = len(plan)  # read through its pointer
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
        var low = _sobol_half_at(words.unsafe_offset(d * (SOBOL_WIDE_BITS + 1)), d, j, g)
        return rebind[Scalar[W]](dmul(dfrom_int(Int(_joined(low, high) >> 11)), QMC_TWO_POW_M53_BITS64))
    else:
        return rebind[Scalar[W]](rs_unit(high))


@always_inline
def sobol_is_wide(kind: Int, d: Int, table_words: Int) -> Bool:
    """Whether a table is a Sobol one of more than 32 bits: its length says so. Once per call."""
    return kind == QMC_SOBOL and table_words == _sobol_table_words(d, True)


@always_inline
def sobol_is_plan(kind: Int, d: Int, table_words: Int) -> Bool:
    """Whether a table is a Sobol plan that the fill expands (`sobol_table` on_device): its length says so, 19 d - 15 words
    or one more, below every expanded table's 33 d. Once per call."""
    return kind == QMC_SOBOL and (table_words == _sobol_plan_words(d, False) or table_words == _sobol_plan_words(d, True))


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


def latin_begin(mut table: QmcTable, seed: UInt64, call: UInt64):
    """A table's own seed, of the hypercube that starts at point `call` of an engine of `seed`: all that the place changes.
    The caller's own table, not yet copied or drawn from."""
    _latin_seed(table.words[], seed, call)


def _latin_seed(mut words: List[UInt32], seed: UInt64, call: UInt64):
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
    _latin_seed(words, seed, call)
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
    var seed = (UInt64(words[unsafe_offset=1]) << 32) | UInt64(words[unsafe_offset=0])
    var n = UInt64(words[unsafe_offset=2])
    var p = UInt64(words[unsafe_offset=3])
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
    if words[unsafe_offset=4] != 0:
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
    ctx.enqueue_copy(dst_buf=dev_table, src_ptr=words.unsafe_ptr().unsafe_offset(2 * d * Int(first)))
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
    if d < 1 or (table_words != want and not sobol_is_wide(kind, d, table_words) and not sobol_is_plan(kind, d, table_words)):
        raise Error("RuntimeError: randstreams: a sequence table of " + String(table_words) + " words for d = "
                    + String(d))


def qmc_fill_host[W: DType = DType.float32](t: QmcTable, first: UInt64, n: Int,
                                            dst: MutPointer[Scalar[W], MutUntrackedOrigin]) raises:
    """Points `first .. first + n - 1` of the table's sequence into dst (row-major, n x d) on the host cores. W: the word of
    a point's number, float32, or uint64 for the bits of a float64. A Latin hypercube's (integrate.qmc_quad's; its words say
    which) are its n points, from the first."""
    var kind = t.kind
    var d = t.d
    if kind == QMC_GIVEN:
        given_fill_host[W](t.words[], d, first, n, dst)
        return
    if kind == QMC_LATIN:
        qmc_admit(t.limit, first, n)
        latin_fill_host[W](t, n, dst)
        return
    qmc_table_check(kind, d, t.size())
    qmc_admit(t.limit, first, n)
    var count = n * d
    if count == 0:
        return
    var tasks = host_predict_task_count_work(count, count * 8)
    if tasks < 1:
        tasks = 1
    var chunk = host_predict_chunk(count, tasks)
    var p = dst.unsafe_origin_cast[MutAnyOrigin]()
    var w = t.at()
    var made = List[UInt32]()
    var wide = t.wide()
    if sobol_is_plan(kind, d, t.size()):  # (an engine made for a device, drawn here)
        made = _sobol_expanded(w, d, wide)
        w = QmcWP(unsafe_from_address=Int(made.unsafe_ptr()))
    if wide:

        def wide_task(u: Int) {imm p, imm w, imm d, imm first, imm count, imm chunk}:
            for e in range(u * chunk, min((u + 1) * chunk, count)):  # this task's elements
                p.unsafe_store(e, sobol_wide_at[W](w, d, e % d, first + UInt64(e // d)))

        host_parallelize(wide_task, tasks)
        _ = len(made) + t.size()  # read through their pointers
        return

    def task(u: Int) {imm p, imm w, imm kind, imm d, imm first, imm count, imm chunk}:
        for e in range(u * chunk, min((u + 1) * chunk, count)):  # this task's elements
            p.unsafe_store(e, qmc_element[W](kind, w, d, first, e))

    host_parallelize(task, tasks)
    _ = len(made) + t.size()  # read through their pointers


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


def qmc_fill_device[W: DType = DType.float32](ctx: DeviceContext, t: QmcTable, first: UInt64, n: Int,
                                              dst: MutPointer[Scalar[W], MutAnyOrigin]) raises:
    """The same points into the device words at dst, from the table where it is placed, or sent for this fill; enqueues,
    synchronizes."""
    if t.kind == QMC_GIVEN:
        given_fill_device[W](ctx, t.words[], t.d, first, n, dst)
        return
    if t.kind == QMC_LATIN:
        qmc_admit(t.limit, first, n)
        latin_fill_device[W](ctx, t, n, dst)
        return
    qmc_table_check(t.kind, t.d, t.size())
    qmc_admit(t.limit, first, n)
    var count = n * t.d
    if count == 0:
        return
    var sent = t.on(ctx)
    _fill_launch[W](ctx, t.kind, t.wide(), t.d, sent.words, first, count, dst)
    ctx.synchronize()
    _ = sent^  # read by the launch, to the wait


def sobol_expand_kernel[WIDE: Bool](plan: QmcWP, words: QmcWP, d: Int32):
    """Dimension j of a table from its plan, a thread a dimension."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j >= Int(d):
        return
    sobol_expand_at[WIDE](plan, words, Int(d), j)


def _sobol_expand_device[WIDE: Bool](
    ctx: DeviceContext, mut plan: DeviceBuffer[DType.uint32], mut words: DeviceBuffer[DType.uint32], d: Int
) raises:
    """The table of a plan's device words, enqueued; the caller holds both to its wait."""
    ctx.enqueue_function[sobol_expand_kernel[WIDE]](
        plan.unsafe_ptr(), words.unsafe_ptr(), Int32(d),
        grid_dim=((d + QMC_TPB - 1) // QMC_TPB, 1, 1), block_dim=(QMC_TPB, 1, 1),
    )


def _fill_launch[W: DType](ctx: DeviceContext, kind: Int, wide: Bool, d: Int, mut table: DeviceBuffer[DType.uint32],
                           first: UInt64, count: Int, dst: MutPointer[Scalar[W], MutAnyOrigin]) raises:
    """The launch of one fill, enqueued; the caller holds the table to its wait."""
    if wide:
        ctx.enqueue_function[sobol_wide_kernel[W]](
            dst, table.unsafe_ptr(), Int32(d), first.cast[DType.int64](), Int64(count),
            grid_dim=((count + QMC_TPB - 1) // QMC_TPB, 1, 1), block_dim=(QMC_TPB, 1, 1),
        )
    else:
        ctx.enqueue_function[qmc_kernel[W]](
            dst, table.unsafe_ptr(), Int32(kind), Int32(d), first.cast[DType.int64](), Int64(count),
            grid_dim=((count + QMC_TPB - 1) // QMC_TPB, 1, 1), block_dim=(QMC_TPB, 1, 1),
        )


def latin_fill_host[W: DType = DType.float32](t: QmcTable, n: Int,
                                              dst: MutPointer[Scalar[W], MutUntrackedOrigin]) raises:
    """A Latin hypercube's n x d points on the host cores, from its words (`latin_table`)."""
    if t.size() != LATIN_WORDS:
        raise Error("RuntimeError: randstreams: a Latin hypercube of " + String(t.size()) + " words")
    var d = t.d
    var count = n * d
    if count == 0:
        return
    var tasks = max(host_predict_task_count_work(count, count * 64), 1)
    var chunk = host_predict_chunk(count, tasks)
    var w = t.at()

    def task(u: Int) {imm dst, imm w, imm d, imm count, imm chunk}:
        for e in range(u * chunk, min((u + 1) * chunk, count)):  # this task's elements
            dst.unsafe_store(e, latin_at[W](w, e % d, UInt64(e // d)))

    host_parallelize(task, tasks)
    _ = t.size()  # read through its pointer


def latin_kernel[W: DType](dst: MutPointer[Scalar[W], MutAnyOrigin], words: QmcWP, d: Int32, count: Int64):
    var e = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if e >= Int(count):
        return
    dst.unsafe_store(e, latin_at[W](words, e % Int(d), UInt64(e // Int(d))))


def latin_fill_device[W: DType = DType.float32](ctx: DeviceContext, t: QmcTable, n: Int,
                                                dst: MutPointer[Scalar[W], MutAnyOrigin]) raises:
    """The same points into the device words at dst; enqueues, synchronizes. The five words are one hypercube's, sent for its
    one fill."""
    if t.size() != LATIN_WORDS:
        raise Error("RuntimeError: randstreams: a Latin hypercube of " + String(t.size()) + " words")
    var count = n * t.d
    if count == 0:
        return
    var sent = t.on(ctx)
    ctx.enqueue_function[latin_kernel[W]](
        dst, sent.words.unsafe_ptr(), Int32(t.d), Int64(count),
        grid_dim=((count + QMC_TPB - 1) // QMC_TPB, 1, 1), block_dim=(QMC_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = sent^  # read by the launch, to the wait
