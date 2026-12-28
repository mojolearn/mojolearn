# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE EXACT INTEGER CONVOLUTION BY TRANSFORM (lane w705b, 2026-12-22): scipy.signal.convolve / correlate of two integer
or bool inputs in O(L log L), the same integers as the direct sum (signal/sig_body.mojo "INTEGERS") in every bit. The
units here are the one body of the host column (signal/host/ntt_host.mojo) and of the device kernels
(signal/device/ntt_device.mojo); no GPU import.

THE METHOD. A number-theoretic transform is a discrete Fourier transform over the integers modulo a prime p, whose root
of unity is an integer: every step is exact, so no rounding is undone at the end. The convolution is computed modulo
several primes and each output integer rebuilt from its residues (the Chinese remainder theorem).

ONE LINE FOR EVERY RANK. Both inputs are laid out in the array of the FULL result's extents f_d = s1_d + s2_d - 1
(C order, zeros elsewhere). An index i of in1 plus an index m of in2 stays below f_d on every axis, so no coordinate
carries into the next, and the 1-D convolution of the two flattened arrays is the N-d convolution. The line is padded to
the power of two L >= f_0 f_1 ... (at most 2^NTT_MAX_LOG), so the cyclic convolution of the transform is the linear one.

THE PRIMES (each below 2^32, each 1 modulo 2^26, so a root of unity of order L exists; g is a quadratic non-residue, so
g^((p - 1) / L) has order exactly L):
    0  3489660929 = 13 2^28 + 1, g 3      1  3221225473 = 3 2^30 + 1, g 5     2  2281701377 = 17 2^27 + 1, g 3
    3  2013265921 = 15 2^27 + 1, g 31     4  1811939329 = 27 2^26 + 1, g 13
HOW MANY. A sum of at most 2^26 products needs 2 |V| below the primes' product: a bool sum is below the first prime's
half (1 prime); int32 inputs give |V| <= 2^62 2^26 = 2^88 (the first 3: 2^94.3); int64 inputs |V| <= 2^126 2^26 = 2^152
(all 5: 2^156). The sum is then V itself, stored as the direct sum stores it: int64 wrapped modulo 2^64, int32 modulo
2^32, bool nonzero (`conv_int_store`).

THE ARITHMETIC is Montgomery's (R = 2^32): `ntt_mul(a, b)` is a b / R mod p for a b < p R, from two 32 x 32 -> 64 bit
products, no division. The words of a transform are in Montgomery form (x R mod p).

THE STAGES. Forward: decimation in frequency, natural order in, bit-reversed order out; the products are taken in that
order; inverse: decimation in time, bit-reversed in, natural out: no reordering pass. A pass runs up to NTT_PASS stages
in one unit's own registers over 2^k words (L / 2^k independent units), so a transform of L words is
ceil(log2 L / NTT_PASS) passes.

THE CONSTANTS of one prime (`ntt_constants`, UInt32 words made once per call on the host): [0] p, [1] 1 / p mod 2^32,
[2] R mod p, [3] R^2 mod p, [4] R^3 mod p, [5] 1 / L mod p, [6 + b] w^(2^b) in Montgomery form, w = g^((p - 1) / L).
THE RECONSTRUCTION TABLE (`ntt_crt_table`, UInt64 words): per prime i, NTT_CRT_ROW words: p_i, 1 / p_i mod 2^32,
(p_i - 1) / 2, the product of the primes before it mod 2^64; then the product of all mod 2^64; then the P x P words
1 / p_j mod p_i in Montgomery form (row i, column j).

State: none. A second binary that compiles this file holds nothing.
"""
from signal.sig_body import CONV_OUT_BOOL, CONV_OUT_I32, SigLPtr, conv_int_store

comptime NttPtr = MutPointer[UInt32, MutAnyOrigin]
comptime NttWPtr = MutPointer[UInt64, MutAnyOrigin]

#: log2 of the longest transform: every prime above has a root of unity of order 2^26
comptime NTT_MAX_LOG = 26
#: stages one unit runs in its registers (2^4 words)
comptime NTT_PASS = 4
comptime NTT_PASS_WORDS = 1 << NTT_PASS
comptime NTT_PRIMES = 5
comptime NTT_CONST_HEAD = 6
comptime NTT_CONST_WORDS = NTT_CONST_HEAD + NTT_MAX_LOG
comptime NTT_CRT_ROW = 4
#: The direct sum's terms that take as long as one launch (`ntt_pays`): about 10 microseconds a launch against about
#: 10^11 64-bit multiply-adds a second of a GPU running one thread an output: 10^6. An estimate from the two costs, not
#: from any input; its measurement is owed (docs/plans/OPEN_WORK_0.9.2.md section G).
comptime NTT_LAUNCH_TERMS = 1 << 20


# ---------------------------------------------------------------- the host's tables (once per call)


def ntt_prime(i: Int) -> UInt64:
    if i == 0:
        return UInt64(3489660929)
    if i == 1:
        return UInt64(3221225473)
    if i == 2:
        return UInt64(2281701377)
    if i == 3:
        return UInt64(2013265921)
    return UInt64(1811939329)


def ntt_generator(i: Int) -> UInt64:
    """A quadratic non-residue modulo prime i (by reciprocity, p = 1 mod 4: p is a non-residue modulo it)."""
    if i == 0 or i == 2:
        return UInt64(3)
    if i == 1:
        return UInt64(5)
    if i == 3:
        return UInt64(31)
    return UInt64(13)


def ntt_prime_count(kind: Int) -> Int:
    """The primes an output dtype needs (module docstring HOW MANY); `kind` is sig_body.mojo's CONV_OUT_*."""
    if kind == CONV_OUT_BOOL:
        return 1
    if kind == CONV_OUT_I32:
        return 3
    return NTT_PRIMES


def ntt_pow(base: UInt64, exponent: UInt64, p: UInt64) -> UInt64:
    """base^exponent mod p; p below 2^32, so every product fits 64 bits."""
    var result = UInt64(1)
    var b = base % p
    var e = exponent
    while e > 0:  # small-loop(the exponent's bits)
        if e & 1 == 1:
            result = result * b % p
        b = b * b % p
        e = e >> 1
    return result


def _inverse_2_32(p: UInt64) -> UInt32:
    """1 / p modulo 2^32 for an odd p: Newton's step doubles the right bits (3, 6, 12, 24, 48)."""
    var q = p.cast[DType.uint32]()
    var x = q
    for _ in range(4):  # small-loop(Newton's steps)
        x = x * (UInt32(2) - q * x)
    return x


def ntt_constants(i: Int, log_len: Int) -> List[UInt32]:
    """THE CONSTANTS of prime i for a transform of 2^log_len words (module docstring)."""
    var p = ntt_prime(i)
    var r1 = (UInt64(1) << 32) % p
    var r2 = r1 * r1 % p
    var words = List[UInt32](length=NTT_CONST_WORDS, fill=UInt32(0))
    words[0] = p.cast[DType.uint32]()
    words[1] = _inverse_2_32(p)
    words[2] = r1.cast[DType.uint32]()
    words[3] = r2.cast[DType.uint32]()
    words[4] = (r2 * r1 % p).cast[DType.uint32]()
    words[5] = ntt_pow((UInt64(1) << UInt64(log_len)) % p, p - 2, p).cast[DType.uint32]()
    var w = ntt_pow(ntt_generator(i), (p - 1) >> UInt64(log_len), p)
    for b in range(NTT_MAX_LOG):  # small-loop(the powers w^(2^b))
        words[NTT_CONST_HEAD + b] = (w * r1 % p).cast[DType.uint32]()
        w = w * w % p
    return words^


def ntt_crt_words(count: Int) -> Int:
    return NTT_CRT_ROW * count + 1 + count * count


def ntt_crt_table(count: Int) -> List[UInt64]:
    """THE RECONSTRUCTION TABLE of the first `count` primes (module docstring)."""
    var words = List[UInt64](length=ntt_crt_words(count), fill=UInt64(0))
    var before = UInt64(1)
    for i in range(count):  # small-loop(at most five primes)
        var p = ntt_prime(i)
        words[NTT_CRT_ROW * i] = p
        words[NTT_CRT_ROW * i + 1] = _inverse_2_32(p).cast[DType.uint64]()
        words[NTT_CRT_ROW * i + 2] = (p - 1) >> 1
        words[NTT_CRT_ROW * i + 3] = before
        before = before * p  # modulo 2^64
        var r1 = (UInt64(1) << 32) % p
        for j in range(i):  # small-loop(the primes before it)
            words[NTT_CRT_ROW * count + 1 + i * count + j] = ntt_pow(ntt_prime(j), p - 2, p) * r1 % p
    words[NTT_CRT_ROW * count] = before
    return words^


def ntt_length_log(g: MutPointer[Int64, MutUntrackedOrigin]) -> Int:
    """log2 of the transform's length for THE GEOMETRY g (sig_body.mojo's convolve note), or -1 where the full result
    is longer than the longest transform."""
    var r = Int(g[unsafe_offset=0])
    var full = 1
    for d in range(r):  # small-loop(the axes: at most 8)
        full *= Int(g[unsafe_offset=1 + d]) + Int(g[unsafe_offset=1 + r + d]) - 1
        if full > (1 << NTT_MAX_LOG):
            return -1
    var log_len = 0
    while (1 << log_len) < full:  # small-loop(at most 26 doublings)
        log_len += 1
    return log_len


def ntt_launches(log_len: Int, kind: Int) -> Int:
    """The launches of one transform convolution (signal/device/ntt_device.mojo `ntt_conv_device`; on the host column the
    same count of fork-joins): per prime the twiddles, the two loads, the product, the take and three transforms of
    ceil(log2 L / NTT_PASS) passes; then the rebuild."""
    return ntt_prime_count(kind) * (5 + 3 * ((log_len + NTT_PASS - 1) // NTT_PASS)) + 1


def ntt_pays(g: MutPointer[Int64, MutUntrackedOrigin], log_len: Int, kind: Int) -> Bool:
    """method='auto': whether the transform costs less than the direct sum, from operation counts (both answer the same
    integers, so the choice moves no word). It reads the sizes only through the two counts, so neighbouring shapes get
    neighbouring costs and nothing is decided at one size.
      * The direct sum of the mode's window: at most prod_d (outputs_d min(s1_d, s2_d)) terms, each a 64-bit
        multiply-add and its index step: n x m where the transform is L log L.
      * The transform's work: three transforms a prime of L / 2 log2 L butterflies, each two wide products, two modular
        additions and its loads and stores, counted as four terms.
      * The transform's launches (`ntt_launches`), where the direct sum has one: NTT_LAUNCH_TERMS terms each, so that
        a short transform, whose butterflies are nothing beside its passes, is not taken for a sum one launch ends."""
    var r = Int(g[unsafe_offset=0])
    comptime most = 1 << 61
    var terms = 1
    for d in range(r):  # small-loop(the axes: at most 8)
        var s1 = Int(g[unsafe_offset=1 + d])
        var s2 = Int(g[unsafe_offset=1 + r + d])
        var axis = min(Int(g[unsafe_offset=1 + 2 * r + d]) * min(s1, s2), s1 * s2)
        terms = terms * axis if terms <= most // axis else most
    return terms > (6 * ntt_prime_count(kind) * (1 << log_len) * log_len
                    + ntt_launches(log_len, kind) * NTT_LAUNCH_TERMS)


# ---------------------------------------------------------------- modular words


@always_inline
def ntt_mul(a: UInt32, b: UInt32, p: UInt32, pinv: UInt32) -> UInt32:
    """a b / 2^32 mod p, below p, for a b < p 2^32: with m = (a b mod 2^32) / p mod 2^32, a b - m p is a multiple of
    2^32 and its high word is high(a b) - high(m p), above -p."""
    var t = a.cast[DType.uint64]() * b.cast[DType.uint64]()
    var m = t.cast[DType.uint32]() * pinv
    var high = (t >> 32).cast[DType.uint32]()
    var back = ((m.cast[DType.uint64]() * p.cast[DType.uint64]()) >> 32).cast[DType.uint32]()
    return high - back if high >= back else high + (p - back)


@always_inline
def ntt_add(a: UInt32, b: UInt32, p: UInt32) -> UInt32:
    """a + b mod p of two words below p (the primes are above 2^30, so a + b may pass 2^32: compared, never added)."""
    var room = p - b
    return a - room if a >= room else a + b


@always_inline
def ntt_sub(a: UInt32, b: UInt32, p: UInt32) -> UInt32:
    return a - b if a >= b else a + (p - b)


@always_inline
def ntt_word(x: Int64, c: NttPtr) -> UInt32:
    """x mod p in Montgomery form: with x = low + 2^32 high - 2^64 (x < 0), its three parts times R, R^2 and R^3."""
    var p = c.unsafe_load(0)
    var pinv = c.unsafe_load(1)
    var u = x.cast[DType.uint64]()
    var low = ntt_mul(u.cast[DType.uint32](), c.unsafe_load(3), p, pinv)
    var high = ntt_mul((u >> 32).cast[DType.uint32](), c.unsafe_load(4), p, pinv)
    var v = ntt_add(low, high, p)
    return ntt_sub(v, c.unsafe_load(4), p) if x < Int64(0) else v


# ---------------------------------------------------------------- units


@always_inline
def ntt_twiddle_unit(j: Int, c: NttPtr, tw: NttPtr):
    """tw[j] = w^j in Montgomery form, j < L / 2: the product of the kept powers w^(2^b) over j's bits."""
    var p = c.unsafe_load(0)
    var pinv = c.unsafe_load(1)
    var acc = c.unsafe_load(2)
    var rest = j
    var b = 0
    while rest > 0:  # small-loop(j's bits: at most 25)
        if rest & 1 == 1:
            acc = ntt_mul(acc, c.unsafe_load(NTT_CONST_HEAD + b), p, pinv)
        rest = rest >> 1
        b += 1
    tw.unsafe_store(j, acc)


@always_inline
def ntt_load_unit(t: Int, src: SigLPtr, dst: NttPtr, g: SigLPtr, which: Int, flip: Bool, c: NttPtr):
    """Word t of the padded line of input `which` (0 in1, 1 in2; `flip`: its words reversed, correlate's kernel):
    t's coordinates over the full extents, the input's word there or 0 outside it."""
    var r = Int(g.unsafe_load(0))
    var rest = t
    var at = 0
    var stride = 1
    var inside = True
    var d = r - 1
    while d >= 0:  # small-loop(the axes: at most 8), the last one fastest
        var s = Int(g.unsafe_load(1 + which * r + d))
        var f = Int(g.unsafe_load(1 + d)) + Int(g.unsafe_load(1 + r + d)) - 1
        var q = rest % f
        rest = rest // f
        if q >= s:
            inside = False
        at += q * stride
        stride *= s
        d -= 1
    if rest > 0 or not inside:
        dst.unsafe_store(t, UInt32(0))
        return
    dst.unsafe_store(t, ntt_word(src.unsafe_load(stride - 1 - at if flip else at), c))


@always_inline
def ntt_pass_unit[INVERSE: Bool](u: Int, a: NttPtr, tw: NttPtr, c: NttPtr, log_half: Int, stages: Int, log_len: Int):
    """Unit u of one pass: `stages` stages (at most NTT_PASS) over 2^stages words of a, whose largest butterfly spans
    2^log_half words and whose smallest spans 2^(log_half - stages + 1). Forward from the largest down, inverse from the
    smallest up. The butterfly at distance h multiplies by w^(j L / (2 h)), j its place in its block; an inverse one by
    that root's inverse, -w^(L / 2 - j L / (2 h)) for a nonzero exponent, so the one table serves both."""
    var p = c.unsafe_load(0)
    var pinv = c.unsafe_load(1)
    var low = log_half - stages + 1
    var j0 = u & ((1 << low) - 1)
    var base = ((u >> low) << (log_half + 1)) + j0
    var count = 1 << stages
    var v = Array[UInt32, NTT_PASS_WORDS](fill=UInt32(0))
    for t in range(count):  # small-loop(the unit's words)
        v[t] = a.unsafe_load(base + (t << low))
    for s in range(stages):  # small-loop(the pass's stages)
        var stage = s
        comptime if INVERSE:
            stage = stages - 1 - s
        var bit = 1 << (stages - 1 - stage)
        var shift = log_len - 1 - (log_half - stage)
        for t in range(count):  # small-loop(the unit's words)
            if t & bit != 0:
                continue
            var e = (((t & (bit - 1)) << low) + j0) << shift
            var x = v[t]
            var y = v[t | bit]
            comptime if INVERSE:
                if e == 0:
                    v[t] = ntt_add(x, y, p)
                    v[t | bit] = ntt_sub(x, y, p)
                else:
                    y = ntt_mul(y, tw.unsafe_load((1 << (log_len - 1)) - e), p, pinv)
                    v[t] = ntt_sub(x, y, p)
                    v[t | bit] = ntt_add(x, y, p)
            else:
                v[t] = ntt_add(x, y, p)
                v[t | bit] = ntt_mul(ntt_sub(x, y, p), tw.unsafe_load(e), p, pinv)
    for t in range(count):  # small-loop(the unit's words)
        a.unsafe_store(base + (t << low), v[t])


@always_inline
def ntt_product_unit(i: Int, a: NttPtr, b: NttPtr, c: NttPtr):
    """Word i of the transform of the convolution, into a."""
    a.unsafe_store(i, ntt_mul(a.unsafe_load(i), b.unsafe_load(i), c.unsafe_load(0), c.unsafe_load(1)))


@always_inline
def ntt_take_unit(o: Int, a: NttPtr, dst: NttPtr, g: SigLPtr, c: NttPtr):
    """Output word o's residue: the full result's word at the output's place plus the mode's starts, over L (the
    product by the plain 1 / L leaves Montgomery form)."""
    var r = Int(g.unsafe_load(0))
    var rest = o
    var at = 0
    var stride = 1
    var d = r - 1
    while d >= 0:  # small-loop(the axes: at most 8), the last one fastest
        var od = Int(g.unsafe_load(1 + 2 * r + d))
        var q = rest % od
        rest = rest // od
        at += (q + Int(g.unsafe_load(1 + 3 * r + d))) * stride
        stride *= Int(g.unsafe_load(1 + d)) + Int(g.unsafe_load(1 + r + d)) - 1
        d -= 1
    dst.unsafe_store(o, ntt_mul(a.unsafe_load(at), c.unsafe_load(5), c.unsafe_load(0), c.unsafe_load(1)))


@always_inline
def ntt_rebuild_unit(o: Int, res: NttPtr, total: Int, count: Int, t: NttWPtr, y: MutPointer[UInt8, MutAnyOrigin],
                     kind: Int):
    """Output word o from its `count` residues (res[i total + o] modulo prime i), stored in the output's dtype. Garner's
    digits: V mod M = d0 + d1 p0 + d2 p0 p1 + ..., 0 <= d_i < p_i. V is negative where that is above (M - 1) / 2, whose
    own digits are (p_i - 1) / 2, so the digits are compared from the last down."""
    var digit = Array[UInt32, NTT_PRIMES](fill=UInt32(0))
    var inverse_at = NTT_CRT_ROW * count + 1
    var value = UInt64(0)
    for i in range(count):  # small-loop(at most five primes)
        var p = t.unsafe_load(NTT_CRT_ROW * i).cast[DType.uint32]()
        var pinv = t.unsafe_load(NTT_CRT_ROW * i + 1).cast[DType.uint32]()
        var x = res.unsafe_load(i * total + o)
        for j in range(i):  # small-loop(the digits before it)
            x = ntt_mul(ntt_sub(x, digit[j] % p, p),
                        t.unsafe_load(inverse_at + i * count + j).cast[DType.uint32](), p, pinv)
        digit[i] = x
        value = value + x.cast[DType.uint64]() * t.unsafe_load(NTT_CRT_ROW * i + 3)
    var i = count - 1
    while i >= 0:  # small-loop(the digits, the last first)
        var half = t.unsafe_load(NTT_CRT_ROW * i + 2).cast[DType.uint32]()
        if digit[i] != half:
            if digit[i] > half:
                value = value - t.unsafe_load(NTT_CRT_ROW * count)
            break
        i -= 1
    conv_int_store(y, kind, o, value.cast[DType.int64]())
