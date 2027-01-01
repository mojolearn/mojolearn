# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The stream layout and the ONE body of every draw (lane nf-randstreams, 2026-12-01; contract:
randstreams/INTERFACE.md).

    key     = (seed_lo, seed_hi)
    counter = (block_lo, block_hi, stream_lo, stream_hi)

over `core/philox.mojo` `philox4x32_10`, the generator the forests, the bootstrap and `mojolearn.Generator` use (no
second generator: that function already gives draw i of stream s as a pure function of (seed, s, i)). With
`stream_hi = 0` a block is `core/philox_neural.mojo` `neural_block`, and the unit maps and the Box-Muller normal are
that file's bodies, called here, not copied.

Every function is `@always_inline` and takes values only (no reference to a struct, no pointer), so it inlines into a
device kernel, a host loop or another family's fused kernel and is the same statements on every column (AGENTS.md
"One body per operation"; the NVIDIA rule on struct fields read through a reference in a `@no_inline` callee does
not arise). Every product goes through `identical_mul` or `identical_mul_add` (never contracted by the compiler),
every transcendental through the `identical_*` seams of checks/numerics.mojo (portable, fixed order, in an
`identical` build), and every float result through `ftz`.

THE DECISIONS (the family's rows of the paper's hazards table):
  * gamma accept / reject: `1 + c z <= 0` rejects; then the squeeze `u < 1 - 0.0331 z^4` accepts, else
    `log(u) < 0.5 z^2 + d ((1 - v) + log v)`, strict: equality rejects; at most 256 attempts (each accepts with
    probability >= 0.951: the cap is never reached, < 1e-330), then the pinned value `d * scale`.
  * integers: Lemire's rejection `low64 < (2^64 - range) mod range` on integer words; two tries, then the second
    try's value.
  * permutation: cycle walking `while y >= n`, integer words only.
  * Poisson and binomial (lane w530-t18): inversion by sequential search (at most 1024 terms, or until the float32 sum
    stops growing: below a mean of 10 the mass past 1024 terms is far below float32's rounding, so the bound is never
    what stops it); PTRS / BTRS accept-reject by Hormann's tests against Loader's log mass, at most 64 attempts, then
    the pinned value (Poisson: floor(lam); binomial: the mode floor((n + 1) p')). An attempt accepts with probability
    at least 0.75 (PTRS: 1 / invalpha, 0.75 at lam = 10 and rising with lam) or about 0.7 (BTRS at n p' = 10, rising),
    so all 64 reject with probability below 0.3^64 < 1e-33: the pinned value never biases a draw.
  * choice: bisection of the cumulative table (`cdf <= u`, u on the 2^-24 grid: an entry's probability is resolved
    to float32's 2^-24); the weighted key's float order as u32.
Every rejection loop reads its attempts' blocks by (draw index, attempt) alone, so every column takes the same number
of proposals per element.
No other draw makes a decision (beta, standard_t, Dirichlet read the gamma decision; lognormal and the multivariate
normal read the normal).
No module state.
"""
from std.bit import count_leading_zeros
from std.math import floor
from std.memory import bitcast
from core.philox import philox4x32_10
from core.philox_neural import neural_unit, neural_unit_open, neural_normal_words
from core.special_scalar import special_lgamma_pos
from checks.numerics import (
    ftz,
    identical_div,
    identical_exp,
    identical_log,
    identical_log1p,
    identical_mul,
    identical_mul_add,
    identical_sqrt,
)

#: draws per Philox block, by kind (the fill's grouping; a draw's block is its index divided by this)
comptime RS_PER_BLOCK_WORD = 4
comptime RS_PER_BLOCK_NORMAL = 2
#: blocks reserved per gamma draw (one per attempt) and the attempt cap
comptime RS_GAMMA_ATTEMPTS = 256
comptime RS_GAMMA_SHIFT: UInt64 = 8
#: gamma draw indices are below 2^56 so that `i * 256 + a` is a 64-bit block index
comptime RS_GAMMA_MAX_INDEX: UInt64 = UInt64(1) << 56
#: integers: the widest range (2^32) and the largest permutation length
comptime RS_MAX_RANGE: UInt64 = UInt64(1) << 32
comptime RS_MAX_PERMUTATION: UInt64 = UInt64(1) << 32
#: float32 1/3, correctly rounded (0x3EAAAAAB)
comptime RS_ONE_THIRD_BITS: UInt32 = 0x3EAAAAAB
#: float32 -inf (the log of a zero gamma)
comptime RS_NEG_INF_BITS: UInt32 = 0xFF800000
#: Poisson and binomial draws: blocks reserved per draw (one per rejection attempt) and the attempt cap. PTRS accepts
#: an attempt with probability at least 0.75 (lam >= 10) and BTRS about 0.7 or more (n p' >= 10), so 64 rejections have
#: probability below 1e-33; then the pinned value (module note). Draw indices are below 2^58 so that `i * 64 + a` is a
#: 64-bit block index.
comptime RS_COUNT_SHIFT: UInt64 = 6
comptime RS_COUNT_ATTEMPTS = 64
comptime RS_COUNT_MAX_INDEX: UInt64 = UInt64(1) << 58
#: the inversion arm's term bound (the sum of the masses also stops when it no longer grows in float32)
comptime RS_COUNT_SEARCH = 1024
#: the largest Poisson mean and binomial count: 2^24, below which every count is an exact float32 integer
comptime RS_COUNT_MAX = 16777216
#: below this mean (lam, or n min(p, 1 - p)) the count is drawn by inversion; at and above it by transformed rejection
comptime RS_COUNT_SMALL = Float32(10.0)
#: float32 0.5 log(2 pi) and Stirling's series S0..S4 (1/12, 1/360, 1/1260, 1/1680, 1/1188)
comptime RS_HALF_LOG_2PI = Float32(0.9189385332046727)
comptime RS_S0 = Float32(0.08333333333333333)
comptime RS_S1 = Float32(0.002777777777777778)
comptime RS_S2 = Float32(0.0007936507936507937)
comptime RS_S3 = Float32(0.0005952380952380953)
comptime RS_S4 = Float32(0.0008417508417508417)


@fieldwise_init
struct RandStream(ImplicitlyCopyable, Movable):
    """One stream: the 64-bit seed (the Philox key) and the 64-bit stream id (the counter's high half)."""
    var seed_lo: UInt32
    var seed_hi: UInt32
    var stream_lo: UInt32
    var stream_hi: UInt32


@always_inline
def rs_stream(seed: UInt64, stream: UInt64) -> RandStream:
    return RandStream(
        UInt32(seed & 0xFFFFFFFF),
        UInt32((seed >> 32) & 0xFFFFFFFF),
        UInt32(stream & 0xFFFFFFFF),
        UInt32((stream >> 32) & 0xFFFFFFFF),
    )


@always_inline
def rs_stream_words(seed_lo: UInt32, seed_hi: UInt32, stream_lo: UInt32, stream_hi: UInt32) -> RandStream:
    """The stream from its four words (a kernel receives them as four scalars)."""
    return RandStream(seed_lo, seed_hi, stream_lo, stream_hi)


@always_inline
def rs_block(s: RandStream, block: UInt64) -> SIMD[DType.uint32, 4]:
    """The four words of block `block` of stream `s`."""
    var ctr = SIMD[DType.uint32, 4](
        UInt32(block & 0xFFFFFFFF),
        UInt32((block >> 32) & 0xFFFFFFFF),
        s.stream_lo,
        s.stream_hi,
    )
    var key = SIMD[DType.uint32, 2](s.seed_lo, s.seed_hi)
    return philox4x32_10(ctr, key)


@always_inline
def rs_word(w: SIMD[DType.uint32, 4], q: Int) -> UInt32:
    """Word `q` (0..3) of a block, by a chain of compares (no dynamic vector index on the device)."""
    if q == 1:
        return w[1]
    if q == 2:
        return w[2]
    if q == 3:
        return w[3]
    return w[0]


@always_inline
def rs_unit(w: UInt32) -> Float32:
    """`(w >> 8) * 2^-24` in [0, 1), exact (`neural_unit`)."""
    return neural_unit(w)


@always_inline
def rs_unit_open(w: UInt32) -> Float32:
    """`((w >> 8) + 1) * 2^-24` in (0, 1], exact (`neural_unit_open`)."""
    return neural_unit_open(w)


@always_inline
def rs_normal_words(w0: UInt32, w1: UInt32) -> Float32:
    """The standard normal of two words: Box-Muller's cosine branch, `neural_normal_words` (the one body)."""
    return neural_normal_words(w0, w1)


# ---------------------------------------------------------------- the word transforms (one draw from its words)


@always_inline
def rs_uniform_word(w: UInt32, low: Float32, span: Float32) -> Float32:
    """`fma(unit(w), span, low)`: one rounding, the form `neural_uniform_at` uses."""
    return ftz(identical_mul_add(rs_unit(w), ftz(span), ftz(low)))


@always_inline
def rs_normal_value(z: Float32, loc: Float32, scale: Float32) -> Float32:
    """`fma(scale, z, loc)`: the form `neural_normal_at` uses."""
    return ftz(identical_mul_add(ftz(scale), z, ftz(loc)))


@always_inline
def rs_exponential_word(w: UInt32, scale: Float32) -> Float32:
    """`(0 - log(unit_open(w))) * scale`. `0 - x` (not `-x`) so that `u = 1` gives +0, never -0."""
    var l = identical_log(rs_unit_open(w))
    var e = ftz(Float32(0.0) - l)
    return ftz(identical_mul(e, ftz(scale)))


# ---------------------------------------------------------------- one draw at its index


@always_inline
def rs_u32_at(s: RandStream, i: UInt64) -> UInt32:
    return rs_word(rs_block(s, i >> 2), Int(i & 3))


@always_inline
def rs_uniform_at(s: RandStream, i: UInt64, low: Float32, span: Float32) -> Float32:
    return rs_uniform_word(rs_u32_at(s, i), low, span)


@always_inline
def rs_normal_at(s: RandStream, i: UInt64, loc: Float32, scale: Float32) -> Float32:
    var w = rs_block(s, i >> 1)
    var z: Float32
    if (i & 1) == 1:
        z = rs_normal_words(w[2], w[3])
    else:
        z = rs_normal_words(w[0], w[1])
    return rs_normal_value(z, loc, scale)


@always_inline
def rs_exponential_at(s: RandStream, i: UInt64, scale: Float32) -> Float32:
    return rs_exponential_word(rs_u32_at(s, i), scale)


# ---------------------------------------------------------------- gamma (Marsaglia and Tsang 2000)


@always_inline
def rs_gamma_consts(shape: Float32) -> SIMD[DType.float32, 2]:
    """(d, c) of a gamma call, computed ONCE per call on the host and handed to every draw (so both columns read
    the same two words): k = shape, or shape + 1 below one (the boost); d = k - 1/3; c = 1 / sqrt(9 d)."""
    var k = shape
    if shape < Float32(1.0):
        k = ftz(shape + Float32(1.0))
    var third = bitcast[DType.float32](RS_ONE_THIRD_BITS)
    var d = ftz(k - third)
    var nine_d = ftz(identical_mul(Float32(9.0), d))
    var c = ftz(identical_div(Float32(1.0), ftz(identical_sqrt(nine_d))))
    return SIMD[DType.float32, 2](d, c)


@always_inline
def rs_gamma_parts(s: RandStream, i: UInt64, shape: Float32, d: Float32, c: Float32) -> SIMD[DType.float32, 2]:
    """THE ONE GAMMA SAMPLER (Marsaglia and Tsang 2000): the two parts of Gamma(shape, 1) draw `i` (i < 2^56), shape
    > 0: (dv, lbs) with the draw = dv * exp(lbs). dv = d * v of the accepted attempt; lbs = log(ub) / shape of that
    attempt's boost uniform when shape < 1, else 0. Attempt `a` reads block `i * 256 + a`: words 0 and 1 the normal z,
    word 2 the acceptance uniform, word 3 the boost uniform. DECISION: after `1 + c z > 0`, accept iff
    `u < 1 - 0.0331 z^4` (the squeeze, strict) or `log(u) < 0.5 z^2 + d ((1 - v) + log v)` (strict: equality
    rejects). The loop is bounded by RS_GAMMA_ATTEMPTS = 256; an attempt accepts with probability at least 0.951 for
    every k = shape (or shape + 1) >= 1, so the cap is reached with probability below 0.049^256 (< 1e-330: never);
    past it the pinned parts (d, 0). `rs_gamma_at` (the value) and `rs_gamma_log_at` (its log, which never underflows:
    Dirichlet, beta, standard_t) both read these parts, so the gamma decision is written once. Audit w530-t18a: the
    squeeze is back (the folded copies had it; without it every attempt paid two logarithms): bits change for every
    gamma draw, on every column together."""
    var boosted = shape < Float32(1.0)
    var base = i << RS_GAMMA_SHIFT
    var dv = d
    var lbs = Float32(0.0)
    var a = 0
    while a < RS_GAMMA_ATTEMPTS:  # bounded: at most 256 blocks, the first acceptance ends it
        var w = rs_block(s, base + UInt64(a))
        var z = rs_normal_words(w[0], w[1])
        var t = ftz(Float32(1.0) + ftz(identical_mul(c, z)))
        if t > Float32(0.0):
            var v = ftz(identical_mul(ftz(identical_mul(t, t)), t))
            var u = rs_unit_open(w[2])
            var zz = ftz(identical_mul(z, z))
            # Marsaglia and Tsang's squeeze (audit w530-t18a): `u < 1 - 0.0331 z^4` accepts without a logarithm (about
            # nine attempts in ten), so the folded callers (scVI's counts, LDA's start) pay no log they did not pay
            var squeeze = ftz(Float32(1.0) - ftz(identical_mul(Float32(0.0331), ftz(identical_mul(zz, zz)))))
            var accept = u < squeeze
            if not accept:
                var lu = identical_log(u)
                var lv = identical_log(v)
                var half_zz = ftz(identical_mul(Float32(0.5), zz))
                var inner = ftz(ftz(Float32(1.0) - v) + lv)
                var rhs = ftz(half_zz + ftz(identical_mul(d, inner)))
                accept = lu < rhs
            if accept:
                dv = ftz(identical_mul(d, v))
                if boosted:
                    var lb = identical_log(rs_unit_open(w[3]))
                    lbs = ftz(identical_div(lb, shape))
                break
        a += 1
    return SIMD[DType.float32, 2](dv, lbs)


@always_inline
def rs_gamma_at(s: RandStream, i: UInt64, shape: Float32, scale: Float32, d: Float32, c: Float32) -> Float32:
    """Gamma(shape, scale) draw `i` (i < 2^56): `(dv * scale) * exp(lbs)` of `rs_gamma_parts` (the same operations in
    the same order as before the parts were split out; the squeeze of audit w530-t18a changed the parts' bits). Shape 0
    gives 0 (NumPy's)."""
    if shape == Float32(0.0):
        return Float32(0.0)  # numpy's gamma(0) is 0
    var parts = rs_gamma_parts(s, i, shape, d, c)
    var x = ftz(identical_mul(parts[0], ftz(scale)))
    if shape < Float32(1.0):
        x = ftz(identical_mul(x, ftz(identical_exp(parts[1]))))  # exp(0) = 1 past the attempt cap: x unchanged
    return x


@always_inline
def rs_gamma_log_at(s: RandStream, i: UInt64, shape: Float32, d: Float32, c: Float32) -> Float32:
    """log Gamma(shape, 1) draw `i`: `log(dv) + lbs` of `rs_gamma_parts`. A draw whose value underflows float32 (shape
    far below one) keeps a finite log, so a ratio of gammas (Dirichlet, beta) never divides 0 by 0. Shape 0: -inf."""
    if shape == Float32(0.0):
        return bitcast[DType.float32](RS_NEG_INF_BITS)
    var parts = rs_gamma_parts(s, i, shape, d, c)
    return ftz(identical_log(parts[0]) + parts[1])


# ---------------------------------------------------------------- integers (Lemire 2019, 64-bit words)


@always_inline
def rs_lemire(x: UInt64, r: UInt64) -> Tuple[UInt64, UInt64]:
    """`(x * r) >> 64` and `(x * r) mod 2^64` for r <= 2^32, from two exact 64-bit products (no 128-bit type):
    hi = (x >> 32) * r <= (2^32 - 1) 2^32 and lo = (x & 0xFFFFFFFF) * r < 2^64; mid = hi + (lo >> 32) < 2^64."""
    var lo = (x & 0xFFFFFFFF) * r
    var hi = (x >> 32) * r
    var mid = hi + (lo >> 32)
    return (mid >> 32, (mid << 32) | (lo & 0xFFFFFFFF))


@always_inline
def rs_integer_threshold(r: UInt64) -> UInt64:
    """`(2^64 - r) mod r`, once per call (the fill hoists it)."""
    return (UInt64(0) - r) % r


@always_inline
def rs_integer_words(w: SIMD[DType.uint32, 4], low: Int64, r: UInt64, threshold: UInt64) -> Int64:
    """One integer in [low, low + r) from one block. DECISION: try (w0, w1) and accept iff its low word is
    >= threshold; else (w2, w3), whose value is returned either way (a second rejection has probability <= 2^-64)."""
    var x0 = w[0].cast[DType.uint64]() | (w[1].cast[DType.uint64]() << 32)
    var m0 = rs_lemire(x0, r)
    if m0[1] >= threshold:
        return low + m0[0].cast[DType.int64]()
    var x1 = w[2].cast[DType.uint64]() | (w[3].cast[DType.uint64]() << 32)
    var m1 = rs_lemire(x1, r)
    return low + m1[0].cast[DType.int64]()


@always_inline
def rs_integer_at(s: RandStream, i: UInt64, low: Int64, r: UInt64) -> Int64:
    """Integer draw `i` in [low, low + r), 1 <= r <= 2^32: block i."""
    return rs_integer_words(rs_block(s, i), low, r, rs_integer_threshold(r))


# ---------------------------------------------------------------- permutation (Feistel bijection, cycle walking)


@always_inline
def rs_permutation_half(n: UInt64) -> Int:
    """h: the half width of the Feistel domain 4^h, the smallest with 4^h >= n (at least 1). Once per call."""
    if n <= 1:
        return 1
    var bits = 64 - Int(count_leading_zeros(n - 1))
    var h = (bits + 1) // 2
    return h if h > 0 else 1


@always_inline
def rs_feistel(s: RandStream, x: UInt64, h: Int) -> UInt64:
    """One application of the 4-round balanced Feistel network on 2h bits (h <= 16). Round r's function is word 0
    of the block at counter (right, r, stream_lo, stream_hi), masked to h bits."""
    var mask = (UInt64(1) << UInt64(h)) - 1
    var left = x >> UInt64(h)
    var right = x & mask
    var key = SIMD[DType.uint32, 2](s.seed_lo, s.seed_hi)
    for r in range(4):
        var ctr = SIMD[DType.uint32, 4](UInt32(right & 0xFFFFFFFF), UInt32(r), s.stream_lo, s.stream_hi)
        var f = philox4x32_10(ctr, key)[0].cast[DType.uint64]()
        var next_right = (left ^ f) & mask
        left = right
        right = next_right
    return (left << UInt64(h)) | right


@always_inline
def rs_permutation_walk(s: RandStream, n: UInt64, h: Int, j: UInt64) -> UInt64:
    """Element j (< n) of the permutation of [0, n). DECISION: re-apply the network while the value is >= n
    (cycle walking; it ends because the cycle through j holds j < n)."""
    var y = rs_feistel(s, j, h)
    while y >= n:  # bounded by the cycle through j; at most 4 steps expected
        y = rs_feistel(s, y, h)
    return y


@always_inline
def rs_permutation_at(s: RandStream, n: UInt64, j: UInt64) -> UInt64:
    return rs_permutation_walk(s, n, rs_permutation_half(n), j)


@always_inline
def rs_permutation_chain(seed: UInt64, first: UInt64, n: UInt64, h: Int, r: Int, j: UInt64) -> UInt64:
    """Element j of repeat r of a list shuffled again and again (lane w830; permutation_importance, whose repeats each
    shuffle the previous one): stream `first + r`'s permutation applied to repeat r - 1, from the identity. Repeat r at
    j is therefore stream `first`'s element at (... at stream `first + r`'s element at j): r + 1 walks, any element
    alone. `h` = rs_permutation_half(n)."""
    var at = j
    for back in range(r + 1):  # small-loop(the repeats up to r, the last first)
        at = rs_permutation_walk(rs_stream(seed, first + UInt64(r - back)), n, h, at)
    return at


# ---------------------------------------------------------------- the draws of NumPy Generator's further methods
# (lane w530-t18, task T18). Each is ONE body here, read by the public RandomStream method (randstreams/draws.mojo, both
# columns) and by every library site that draws from the same distribution (randstreams/INTERFACE.md "Folded sites").
# Every product goes through identical_mul / identical_div / identical_mul_add, every transcendental through the
# identical_* seams, every float result through ftz, as above. The stream is Mojolearn's own: a draw is a pure function
# of (seed, stream, index) and does not reproduce NumPy's numbers; the distribution is the contract.

comptime RsP = MutPointer[Float32, MutAnyOrigin]


@always_inline
def _rm(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(a, b))


@always_inline
def _rd(a: Float32, b: Float32) -> Float32:
    return ftz(identical_div(a, b))


@always_inline
def _ra(a: Float32, b: Float32) -> Float32:
    return ftz(a + b)


@always_inline
def _rs(a: Float32, b: Float32) -> Float32:
    return ftz(a - b)


@always_inline
def _rl(x: Float32) -> Float32:
    return ftz(identical_log(x))


@always_inline
def rs_stirlerr(k: Float32) -> Float32:
    """`lgamma(k + 1) - (k + 1/2) log k + k - log sqrt(2 pi)`, k >= 1 (Loader 2000, "Fast and accurate computation
    of binomial probabilities"): below 16 directly (the float32 lgamma of a small argument is accurate), from 16
    Stirling's series to S4, one fixed formula."""
    if k < Float32(16.0):
        var lgk = special_lgamma_pos(_ra(k, Float32(1.0)))
        return _rs(_ra(_rs(lgk, _rm(_ra(k, Float32(0.5)), _rl(k))), k), RS_HALF_LOG_2PI)
    var kk = _rm(k, k)
    var t = _rs(RS_S3, _rd(RS_S4, kk))
    t = _rs(RS_S2, _rd(t, kk))
    t = _rs(RS_S1, _rd(t, kk))
    t = _rs(RS_S0, _rd(t, kk))
    return _rd(t, k)


@always_inline
def rs_bd0(x: Float32, mean: Float32, delta: Float32) -> Float32:
    """Loader's deviance term `x log(x / mean) + mean - x` (x > 0, mean > 0), with `delta = x - mean` given by the
    caller, who forms it without cancellation. Near the mean (|delta| < 0.1 (x + mean)) the series in
    v = delta / (x + mean) to six terms (v^2 < 0.01, so the seventh is below float32's rounding: a fixed count, no
    test of convergence); else `x log1p(delta / mean) - delta`."""
    var total = _ra(x, mean)
    if abs(delta) < _rm(Float32(0.1), total):
        var v = _rd(delta, total)
        var acc = _rm(delta, v)
        var ej = _rm(_rm(Float32(2.0), x), v)
        var v2 = _rm(v, v)
        for j in range(1, 7):  # small-loop(six series terms, a fixed count)
            ej = _rm(ej, v2)
            acc = _ra(acc, _rd(ej, Float32(2 * j + 1)))
        return acc
    return _rs(_rm(x, ftz(identical_log1p(_rd(delta, mean)))), delta)


# ---------------------------------------------------------------- Poisson (inversion below 10, PTRS from 10)


@always_inline
def rs_poisson_consts(lam: Float32) -> SIMD[DType.float32, 8]:
    """The words of a Poisson draw that depend on lam alone, once per lam (the fill hoists them per parameter
    element): [0] exp(-lam) (the inversion's first mass), PTRS's [1] b, [2] a, [3] v_r, [4] log(1 / alpha) (Hormann
    1993, the constants NumPy's random_poisson_ptrs uses), [5] floor(lam), [6] lam - floor(lam) (exact), [7] unused.
    Only the words of lam's own arm are computed (audit w530-t18a: the scVI count sampler calls this per element, and
    its folded copy computed one arm's set-up only); the other arm's words stay 0 and no draw reads them."""
    var k8 = SIMD[DType.float32, 8](0.0)
    if lam < RS_COUNT_SMALL:
        k8[0] = ftz(identical_exp(Float32(0.0) - lam))
        return k8
    var slam = ftz(identical_sqrt(lam))
    var b = _ra(Float32(0.931), _rm(Float32(2.53), slam))
    var a = _ra(Float32(-0.059), _rm(Float32(0.02483), b))
    var invalpha = _ra(Float32(1.1239), _rd(Float32(1.1328), _rs(b, Float32(3.4))))
    k8[1] = b
    k8[2] = a
    k8[3] = _rs(Float32(0.9277), _rd(Float32(3.6224), _rs(b, Float32(2.0))))
    k8[4] = _rl(invalpha)
    var fl = floor(lam)
    k8[5] = fl
    k8[6] = _rs(lam, fl)
    return k8


@always_inline
def rs_poisson_logpmf(k: Float32, delta: Float32, lam: Float32) -> Float32:
    """log P(K = k) of Poisson(lam), k >= 0 an integer, delta = k - lam: -lam at 0, else
    `-stirlerr(k) - bd0(k, lam) - log sqrt(2 pi k)` (Loader 2000: no cancellation between terms of size k log k)."""
    if k == Float32(0.0):
        return Float32(0.0) - lam
    var tail = _ra(RS_HALF_LOG_2PI, _rm(Float32(0.5), _rl(k)))
    return _rs(_rs(Float32(0.0) - rs_stirlerr(k), rs_bd0(k, lam, delta)), tail)


@always_inline
def rs_poisson_at(s: RandStream, i: UInt64, lam: Float32, k8: SIMD[DType.float32, 8]) -> Int64:
    """THE ONE POISSON SAMPLER: Poisson(lam) draw `i` (i < 2^58), 0 <= lam <= 2^24, `k8` = rs_poisson_consts(lam).
    lam 0 gives 0. lam < 10: inversion of the CDF by sequential search with ONE uniform u = unit(word 0 of block
    i * 64): k = the least count with u <= F(k), F accumulated as p_k = p_(k-1) lam / k from exp(-lam); the search
    stops at 1024 terms or when F no longer grows in float32 (the mass left is below float32's rounding of F).
    lam >= 10: PTRS (Hormann 1993; NumPy's random_poisson_ptrs, its constants and tests): attempt a reads block
    i * 64 + a, U = unit(word 0) - 1/2, V = unit(word 1); k = floor(lam) + floor((2a / u_s + b) U + frac(lam) + 0.43)
    (integer part kept apart, so every count is exact); DECISION: accept at once when u_s >= 0.07 and V <= v_r; reject
    k < 0, or u_s < 0.013 with V > u_s; else accept iff log V + log(1 / alpha) - log(a / u_s^2 + b) <= log P(k)
    (rs_poisson_logpmf). At most 64 attempts, then the pinned floor(lam)."""
    if lam == Float32(0.0):
        return 0
    var base = i << RS_COUNT_SHIFT
    if lam < RS_COUNT_SMALL:
        var u = rs_unit(rs_block(s, base)[0])
        var pk = k8[0]
        var f = pk
        var k = 0
        while u > f and k < RS_COUNT_SEARCH:  # small-loop(at most 1024 terms of one draw's CDF)
            k += 1
            pk = _rd(_rm(pk, lam), Float32(k))
            var g = _ra(f, pk)
            if g == f:
                break
            f = g
        return Int64(k)
    var b = k8[1]
    var a = k8[2]
    var vr = k8[3]
    var log_ia = k8[4]
    var fl = k8[5]
    var frac = k8[6]
    var two_a = _rm(Float32(2.0), a)
    var att = 0
    while att < RS_COUNT_ATTEMPTS:  # bounded: at most 64 blocks, the first acceptance ends it
        var w = rs_block(s, base + UInt64(att))
        att += 1
        var uu = _rs(rs_unit(w[0]), Float32(0.5))
        var vv = rs_unit(w[1])
        var us = _rs(Float32(0.5), abs(uu))
        if not (us > Float32(0.0)):
            continue
        var ft = floor(_ra(_ra(_rm(_ra(_rd(two_a, us), b), uu), frac), Float32(0.43)))
        var kk = Int64(Int(fl)) + Int64(Int(ft))
        if us >= Float32(0.07) and vv <= vr:
            return kk
        if kk < 0 or (us < Float32(0.013) and vv > us):
            continue
        var lhs = _rs(_ra(_rl(vv), log_ia), _rl(_ra(_rd(a, _rm(us, us)), b)))
        if lhs <= rs_poisson_logpmf(Float32(Int(kk)), _rs(ft, frac), lam):
            return kk
    return Int64(Int(fl))


# ---------------------------------------------------------------- binomial (inversion below 10, BTRS from 10)


@always_inline
def rs_binomial_logpmf(k: Float32, nf: Float32, p: Float32, mean: Float32, qmean: Float32, delta: Float32,
                       stirl_n: Float32, log_n: Float32) -> Float32:
    """log P(K = k) of Binomial(n, p), k an integer in [0, n], mean = n p, qmean = n - n p, delta = k - mean (Loader's
    form: `stirlerr(n) - stirlerr(k) - stirlerr(n - k) - bd0(k, np) - bd0(n - k, nq) + log sqrt(n / (2 pi k (n - k)))`;
    n log q at 0, n log p at n). `stirl_n`, `log_n`: stirlerr(n) and log n, which a draw forms once."""
    if k == Float32(0.0):
        return _rm(nf, ftz(identical_log1p(Float32(0.0) - p)))
    var nk = _rs(nf, k)
    if nk == Float32(0.0):
        return _rm(nf, _rl(p))
    var t = _rs(_rs(stirl_n, rs_stirlerr(k)), rs_stirlerr(nk))
    t = _rs(_rs(t, rs_bd0(k, mean, delta)), rs_bd0(nk, qmean, Float32(0.0) - delta))
    var lg = _rm(Float32(0.5), _rs(log_n, _ra(_rl(k), _rl(nk))))
    return _rs(_ra(t, lg), RS_HALF_LOG_2PI)


@always_inline
def rs_binomial_at(s: RandStream, i: UInt64, n: Int64, p_in: Float32) -> Int64:
    """THE ONE BINOMIAL SAMPLER: Binomial(n, p) draw `i` (i < 2^58), 0 <= n <= 2^24, 0 <= p <= 1. As NumPy, p > 1/2
    draws n - Binomial(n, 1 - p). With p' = min(p, 1 - p): n p' < 10, inversion of the CDF with ONE uniform
    u = unit(word 0 of block i * 64) (first mass q^n = exp(n log1p(-p')), then p_k = p_(k-1) (n - k + 1) / k
    p' / q; at most min(n, 1024) terms, stopping when F no longer grows in float32); n p' >= 10, BTRS (Hormann 1993,
    "The generation of binomial random variates", the transformed rejection TensorFlow and JAX use): attempt a reads
    block i * 64 + a, U = unit(word 0) - 1/2, V = unit(word 1), k = floor(n p' + 1/2) + floor((2a / u_s + b) U +
    frac(n p' + 1/2)); DECISION: reject k outside [0, n]; accept at once when u_s >= 0.07 and V <= v_r; else accept
    iff log(V alpha / (a / u_s^2 + b)) <= log P(k) - log P(m), m = floor((n + 1) p') (rs_binomial_logpmf). At most
    64 attempts, then the pinned m."""
    if n == 0 or p_in == Float32(0.0):
        return 0
    if p_in == Float32(1.0):
        return n
    var flip = p_in > Float32(0.5)
    var p = _rs(Float32(1.0), p_in) if flip else p_in
    var q = _rs(Float32(1.0), p)
    var nf = Float32(Int(n))  # exact: n <= 2^24
    var mean = _rm(nf, p)
    var base = i << RS_COUNT_SHIFT
    var k: Int64
    if mean < RS_COUNT_SMALL:
        var u = rs_unit(rs_block(s, base)[0])
        var pk = ftz(identical_exp(_rm(nf, ftz(identical_log1p(Float32(0.0) - p)))))
        var f = pk
        var r = _rd(p, q)
        var j = 0
        var limit = min(Int(n), RS_COUNT_SEARCH)
        while u > f and j < limit:  # small-loop(at most min(n, 1024) terms of one draw's CDF)
            j += 1
            pk = _rm(pk, _rm(_rd(Float32(Int(n) - j + 1), Float32(j)), r))
            var g = _ra(f, pk)
            if g == f:
                break
            f = g
        k = Int64(j)
    else:
        var spq = ftz(identical_sqrt(_rm(mean, q)))
        var b = _ra(Float32(1.15), _rm(Float32(2.53), spq))
        var a = _ra(_ra(Float32(-0.0873), _rm(Float32(0.0248), b)), _rm(Float32(0.01), p))
        var vr = _rs(Float32(0.92), _rd(Float32(4.2), b))
        var qmean = _rs(nf, mean)
        var c = _ra(mean, Float32(0.5))
        var cfl = floor(c)
        var cfr = _rs(c, cfl)
        var m = floor(_rm(_ra(nf, Float32(1.0)), p))
        # what the logarithmic test alone reads, formed by the first attempt that comes to it: most draws are accepted before
        var ready = False
        var log_alpha = Float32(0.0)
        var stirl_n = Float32(0.0)
        var log_n = Float32(0.0)
        var lm = Float32(0.0)
        var two_a = _rm(Float32(2.0), a)
        k = Int64(Int(m))
        var att = 0
        while att < RS_COUNT_ATTEMPTS:  # bounded: at most 64 blocks, the first acceptance ends it
            var w = rs_block(s, base + UInt64(att))
            att += 1
            var uu = _rs(rs_unit(w[0]), Float32(0.5))
            var vv = rs_unit(w[1])
            var us = _rs(Float32(0.5), abs(uu))
            if not (us > Float32(0.0)):
                continue
            var ft = floor(_ra(_rm(_ra(_rd(two_a, us), b), uu), cfr))
            var kk = Int64(Int(cfl)) + Int64(Int(ft))
            # Hormann's order (and TensorFlow's): a count outside [0, n] is rejected BEFORE the quick acceptance
            # (audit w530-t18a; for n p' >= 10 the quick region cannot leave [0, n], so no draw changes)
            if kk < 0 or kk > n:
                continue
            if us >= Float32(0.07) and vv <= vr:
                k = kk
                break
            if not ready:
                ready = True
                log_alpha = _rl(_rm(_ra(Float32(2.83), _rd(Float32(5.1), b)), spq))
                stirl_n = rs_stirlerr(nf)
                log_n = _rl(nf)
                lm = rs_binomial_logpmf(m, nf, p, mean, qmean, _rs(m, mean), stirl_n, log_n)
            var kf = Float32(Int(kk))  # exact: kk <= n <= 2^24
            var lhs = _rs(_ra(_rl(vv), log_alpha), _rl(_ra(_rd(a, _rm(us, us)), b)))
            if lhs <= _rs(rs_binomial_logpmf(kf, nf, p, mean, qmean, _rs(kf, mean), stirl_n, log_n), lm):
                k = kk
                break
    return n - k if flip else k


# ---------------------------------------------------------------- beta, standard_t, lognormal


@always_inline
def rs_beta_at(s: RandStream, i: UInt64, a: Float32, b: Float32, da: Float32, ca: Float32, db: Float32,
               cb: Float32) -> Float32:
    """THE ONE BETA SAMPLER: Beta(a, b) draw `i` (i < 2^55), a > 0, b > 0: X = Ga / (Ga + Gb) of the gamma draws 2i
    (shape a, consts (da, ca)) and 2i + 1 (shape b), formed from their logs (rs_gamma_log_at): with l = log Gb -
    log Ga, X = 1 / (1 + exp(l)) for l <= 0, else e / (1 + e) with e = exp(-l), so a pair of gammas that underflow
    float32 (a, b far below one) never gives 0 / 0."""
    var la = rs_gamma_log_at(s, i << 1, a, da, ca)
    var lb = rs_gamma_log_at(s, (i << 1) | 1, b, db, cb)
    var l = _rs(lb, la)
    if l <= Float32(0.0):
        return _rd(Float32(1.0), _ra(Float32(1.0), ftz(identical_exp(l))))
    var e = ftz(identical_exp(Float32(0.0) - l))
    return _rd(e, _ra(Float32(1.0), e))


@always_inline
def rs_t_shape(df: Float32) -> Float32:
    """The gamma shape of a t draw, df / 2 (exact: a product by one half); the caller's consts are of this shape."""
    return _rm(Float32(0.5), df)


@always_inline
def rs_standard_t_at(s: RandStream, i: UInt64, df: Float32, d: Float32, c: Float32) -> Float32:
    """THE ONE STUDENT T SAMPLER: t(df) draw `i` (i < 2^55), df > 0, (d, c) the gamma consts of shape df / 2: NumPy's
    rule `sqrt(df / 2) N / sqrt(G)`, G = Gamma(df / 2, 1) the gamma draw 2i, N the normal of words 0 and 1 of the first
    block of gamma draw 2i + 1 (a block no gamma attempt of this draw reads), formed as N exp((log(df / 2) - log G) /
    2): a G that underflows float32 gives a large finite t."""
    var half_df = rs_t_shape(df)
    var lg = rs_gamma_log_at(s, i << 1, half_df, d, c)
    var w = rs_block(s, ((i << 1) | 1) << RS_GAMMA_SHIFT)
    var z = rs_normal_words(w[0], w[1])
    return _rm(z, ftz(identical_exp(_rm(Float32(0.5), _rs(_rl(half_df), lg)))))


@always_inline
def rs_lognormal_value(z: Float32, mean: Float32, sigma: Float32) -> Float32:
    """exp(fma(sigma, z, mean)): the log-normal of the standard normal z (the normal draw's own `rs_normal_value`)."""
    return ftz(identical_exp(rs_normal_value(z, mean, sigma)))


# ---------------------------------------------------------------- Dirichlet, multivariate normal, choice


@always_inline
def rs_dirichlet_row(s: RandStream, row: UInt64, k: Int, alpha: RsP, consts: RsP, stride: Int, dst: RsP):
    """THE ONE DIRICHLET SAMPLER: row `row` of Dirichlet(alpha) draws into dst[0 .. k) (row * k + k <= 2^56; dst
    apart from alpha and consts): cell j is the log of gamma draw row * k + j of shape alpha[j * stride]
    (consts[2 j stride], consts[2 j stride + 1] its (d, c); stride 0: one concentration for every cell, the HMM's
    symmetric start); then x_j = exp(l_j - max l) / sum, the sum folded over j ascending. A zero alpha gives exactly 0
    (exp(-inf)), as NumPy; the logs keep every row finite where NumPy switches to stick-breaking for small alpha (the
    same distribution)."""
    var mx = bitcast[DType.float32](RS_NEG_INF_BITS)
    for j in range(k):  # small-loop(the k cells of one row)
        var a = j * stride
        var lj = rs_gamma_log_at(s, row * UInt64(k) + UInt64(j), alpha[unsafe_offset=a], consts[unsafe_offset=2 * a], consts[unsafe_offset=2 * a + 1])
        dst[unsafe_offset=j] = lj
        if lj > mx:
            mx = lj
    var total = Float32(0.0)
    for j in range(k):  # small-loop(the k cells of one row)
        var e = ftz(identical_exp(_rs(dst[unsafe_offset=j], mx)))
        dst[unsafe_offset=j] = e
        total = _ra(total, e)
    for j in range(k):  # small-loop(the k cells of one row)
        dst[unsafe_offset=j] = _rd(dst[unsafe_offset=j], total)


@always_inline
def rs_mvn_cell(o: Int, k: Int, mean: RsP, factor: RsP, z: RsP) -> Float32:
    """THE ONE MULTIVARIATE NORMAL BODY: output cell o = row * k + i of mean + F z, z the standard normal draws
    row * k .. row * k + k - 1 of the stream (the normal fill), F the k x k factor (row-major): mean_i + sum_j
    F[i, j] z_j folded j ascending, one rounding per term (fma)."""
    var row = o // k
    var i = o - row * k
    var acc = mean[unsafe_offset=i]
    for j in range(k):  # small-loop(the k terms of one cell)
        acc = ftz(identical_mul_add(factor[unsafe_offset=i * k + j], z[unsafe_offset=row * k + j], acc))
    return acc


@always_inline
def rs_cdf_index(cdf: RsP, n: Int, u: Float32) -> Int:
    """`searchsorted(cdf, u, side='right')` of NumPy's choice: the count of entries of the nondecreasing cdf that are
    <= u, by bisection. cdf[n - 1] is 1 and u < 1, so the answer is below n."""
    var lo = 0
    var hi = n
    while lo < hi:  # small-loop(ceil(log2(n + 1)) halvings)
        var mid = (lo + hi) >> 1
        if cdf[unsafe_offset=mid] <= u:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def rs_weighted_key(w: UInt32, logp: Float32) -> UInt32:
    """The sort key of one population entry of a weighted draw without replacement: log E - log p, E = 0 - log(
    unit_open(w)) the entry's exponential (the exponential race of Efraimidis and Spirakis: the entries in ascending
    key are a successive weighted draw without replacement, NumPy's distribution), as the u32 whose unsigned order is
    the float's order (a p of 0 gives +inf: last)."""
    var e = ftz(Float32(0.0) - identical_log(rs_unit_open(w)))
    var key = _rs(_rl(e), logp)
    var bits = bitcast[DType.uint32](key)
    if (bits >> 31) == 1:
        return ~bits
    return bits | UInt32(0x80000000)
